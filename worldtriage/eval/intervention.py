"""Budgeted repair: which score finds the evidence worth removing?

Four things had to be right before this measurement meant anything, and each was
wrong in an earlier version, so they are stated here.

The risk must be a function of the window alone. The training loss uses InfoNCE
with in-batch negatives, so a window's loss depends on which other windows share
its batch, and a counterfactual evaluated in a differently composed batch is not
comparable to the baseline. We score retrieval against a fixed gallery instead
(see risk.py), which makes the risk a per-window quantity.

The model must stay at the operating point it was trained at. Replacing the
stochastic latent by its mean, the natural way to make a counterfactual exact,
moves the model somewhere it has never been (risk 10.35 against 6.81), and there
the belief is pathological: every deletion looks helpful, and the sign of the
effect flips. We keep the latent sampled and pair the Monte-Carlo draws under
common random numbers, so the counterfactual difference is a paired estimate.

Selection and evaluation must not share their noise. An oracle that ranks events
by a noisy V and is then scored on the same draws is scored on the noise it
selected for. That is a winner's curse, and it is not a small one: with a
per-event noise of sigma the top-1 of n events earns about 1.9*sigma nats for
free, which on this data is the entire effect. Every policy here therefore
produces a *set*, and every set -- learned, random, oracle -- is scored on a
held-out block of Monte-Carlo draws with independent noise.

Headroom is not the sum of individual drop values, because deletions interact. We
report a one-shot ranking oracle and a sequential greedy oracle that re-measures
after each deletion, and the gap between them quantifies the interaction.

  python -m worldtriage.eval.intervention ckpt=... out=iv.json
"""
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from ..data import corruptions as corr
from ..data.events import EventWindowDataset, split_videos
from ..models.core import Config, EventWorldModel
from ..utils import seed_all
from .risk import FixedGalleryRisk
from .sampling import video_balanced_indices, video_ids_for_indices
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNO = str(EPIC_ANNOTATIONS)
BUDGETS = (0.05, 0.10, 0.20)
POLICIES = ["IV head (ours)", "reliability", "quality", "innovation",
            "early video (heuristic)", "random", "corruption labels"]
ORACLES = ["oracle (individual)", "oracle (greedy)"]

SELECT, EVAL, REPEAT = 0, 1, 2          # independent CRN blocks


def drop_in_place(batch, drops):
    """Copy of the batch where row b loses the events listed in drops[b].

    The batch keeps its composition, so each window is still scored against the
    same fixed gallery; only the evidence changes.
    """
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    for b, ds in drops.items():
        for i in ds:
            out["mask"][b, i] = False
    return out


@torch.no_grad()
def per_event_values(risk, batch, obs_idx, block=SELECT):
    """V[b][j] = L(E_b) - L(E_b \\ e_j) for every window, in ~max_events passes.

    Each pass masks the j-th observation of every window at once: one
    counterfactual per row, batch intact.
    """
    L0 = risk(batch, crn_block=block)
    V = {b: np.zeros(len(idx)) for b, idx in obs_idx.items()}
    for j in range(max(len(v) for v in obs_idx.values())):
        drops = {b: [idx[j]] for b, idx in obs_idx.items() if j < len(idx)}
        if not drops:
            continue
        Lj = risk(drop_in_place(batch, drops), crn_block=block)
        for b in drops:
            V[b][j] = float(L0[b]) - float(Lj[b])
    return L0, V


def sets_from_order(obs_idx, order, k):
    """The top-k% of each window's observations under a ranking."""
    out = {}
    for b, idx in obs_idx.items():
        kk = max(int(round(k * len(idx))), 1)
        out[b] = [idx[j] for j in order[b][:kk]]
    return out


@torch.no_grad()
def greedy_select(risk, batch, obs_idx, k, block=SELECT):
    """Sequentially delete whichever remaining event most lowers the risk.

    Selection only. The chosen set is scored later on the held-out draws, so the
    adaptivity here cannot pay itself out of the evaluation noise.
    """
    chosen = {b: [] for b in obs_idx}
    Lcur = {b: float(v) for b, v in
            zip(obs_idx, risk(batch, crn_block=block)[list(obs_idx)])}
    ks = {b: max(int(round(k * len(idx))), 1) for b, idx in obs_idx.items()}
    for _ in range(max(ks.values())):
        rest = {b: [i for i in obs_idx[b] if i not in chosen[b]]
                for b in obs_idx if len(chosen[b]) < ks[b]}
        rest = {b: r for b, r in rest.items() if r}
        if not rest:
            break
        best = {b: (None, Lcur[b]) for b in rest}
        for j in range(max(len(r) for r in rest.values())):
            drops = {b: chosen[b] + [r[j]] for b, r in rest.items() if j < len(r)}
            Lj = risk(drop_in_place(batch, drops), crn_block=block)
            for b in drops:
                if float(Lj[b]) < best[b][1]:
                    best[b] = (drops[b][-1], float(Lj[b]))
        for b, (i, L) in best.items():
            if i is not None:
                chosen[b].append(i)
                Lcur[b] = L
    return chosen


@torch.no_grad()
def score_sets(risk, batch, obs_idx, sets, block=EVAL):
    """Gain of a chosen set, on draws that had no part in choosing it."""
    L0 = risk(batch, crn_block=block)
    Lk = risk(drop_in_place(batch, sets), crn_block=block)
    return {b: float(L0[b]) - float(Lk[b]) for b in obs_idx}


def video_bootstrap(vals, vids, n=2000, seed=0):
    """Resample videos, not windows: windows from one video overlap."""
    vals, vids = np.asarray(vals, float), np.asarray(vids)
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(vids)
    if len(uniq) < 3:
        se = float(vals.std() / max(len(vals), 1) ** 0.5)
        m = float(vals.mean())
        return m, m - 1.96 * se, m + 1.96 * se
    rng = np.random.default_rng(seed)
    means = [np.mean(np.concatenate([vals[vids == v]
                                     for v in rng.choice(uniq, len(uniq), True)]))
             for _ in range(n)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    seed_all(int(cli.get("seed", 2027)))
    ck = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = OmegaConf.to_container(cfg.model)
    mcfg.pop("arch", None)
    model = EventWorldModel(Config(**mcfg)).to(device).eval()
    model.load_state_dict(ck["model"])          # the latent stays stochastic

    cache = cli.get("cache", cfg.data.cache)
    val_ids = split_videos(ANNO, "validation")
    base = EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s)
    rng = np.random.default_rng(0)
    bank = []
    for _ in range(256):
        v = base.videos[rng.integers(len(base.videos))]
        for m, (ts, embs) in v.obs.items():
            if len(ts):
                bank.append((m, embs[rng.integers(len(embs))]))
    sev = int(cli.get("severity", 3))
    pipe = corr.CorruptionPipeline(["conflict", "stale", "noise", "delay"],
                                   p_apply=1.0, severity=(sev, sev),
                                   conflict_bank=bank)
    mk = lambda cp: EventWindowDataset(cache, val_ids, window_s=cfg.data.window_s,
                                       corruption=cp, stride_s=8.0, seed=23)
    ds, dsc = mk(pipe), mk(None)
    bs, nb = int(cli.get("bs", 24)), int(cli.get("batches", 8))
    n_mc = int(cli.get("mc", 8))
    do_greedy = bool(cli.get("greedy", True))

    risk = FixedGalleryRisk(model, DataLoader(dsc, batch_size=32), device,
                            gallery_size=int(cli.get("gallery", 512)), n_mc=n_mc)
    eval_indices = video_balanced_indices(ds, bs * nb, seed=73)
    win_vid = video_ids_for_indices(ds, eval_indices)

    gains = {p: {b: [] for b in BUDGETS} for p in POLICIES + ORACLES}
    vids = {b: [] for b in BUDGETS}
    allV, allV2, allC, allIV, allR, allQ = [], [], [], [], [], []
    deg = []
    rng2 = np.random.default_rng(7)

    for bi, (bx, bc) in enumerate(zip(
            DataLoader(Subset(ds, eval_indices), batch_size=bs, num_workers=2),
            DataLoader(Subset(dsc, eval_indices), batch_size=bs, num_workers=2))):
        if bi >= nb:
            break
        bx = {k: v.to(device) for k, v in bx.items()}
        bc = {k: v.to(device) for k, v in bc.items()}
        deg += (risk(bx, crn_block=EVAL) - risk(bc, crn_block=EVAL)).cpu().tolist()

        _, tr = model.filter(bx, collect=True)
        st = lambda k: torch.stack(tr[k], 1).detach()
        mod, msk = st("mod"), st("mask")
        obs = msk & (mod < 3)
        obs_idx = {b: torch.where(obs[b])[0].tolist() for b in range(mod.shape[0])}
        obs_idx = {b: v for b, v in obs_idx.items() if len(v) >= 4}
        if not obs_idx:
            continue

        # --- selection block: V is measured here and nowhere else -----------
        _, V = per_event_values(risk, bx, obs_idx, block=SELECT)
        # --- and once more, on independent noise, to ask whether V is real ---
        _, V2 = per_event_values(risk, bx, obs_idx, block=REPEAT)
        for b in obs_idx:
            allV2 += V2[b].tolist()

        # A two-line control. The head turns out to delete early video events --
        # the cheapest thing to lose on a redundant 1 Hz stream -- rather than
        # harmful ones, so we score that heuristic directly. If it matches the
        # head, the head has no content beyond a modality-and-position prior.
        pos = (torch.arange(mod.shape[1], device=mod.device)
               .float() / max(mod.shape[1] - 1, 1)).expand_as(mod.float())
        early_video = (mod == 0).float() - pos
        sc = {"IV head (ours)": st("iv"), "reliability": -st("r"),
              "quality": st("q_logit"), "innovation": -st("alpha"),
              "early video (heuristic)": early_video,
              "corruption labels": st("corrupted").float()}
        for b, idx in obs_idx.items():
            allV += V[b].tolist()
            allC += st("corrupted")[b, idx].cpu().numpy().astype(float).tolist()
            allIV += st("iv")[b, idx].cpu().tolist()
            allR += st("r")[b, idx].cpu().tolist()
            allQ += st("q_logit")[b, idx].cpu().tolist()

        order = {}
        for name in POLICIES:
            if name == "random":
                order[name] = {b: np.argsort(-rng2.normal(size=len(idx)))
                               for b, idx in obs_idx.items()}
            else:
                order[name] = {b: np.argsort(-sc[name][b, idx].cpu().numpy())
                               for b, idx in obs_idx.items()}
        order["oracle (individual)"] = {b: np.argsort(-V[b]) for b in obs_idx}

        # --- evaluation block: independent noise, identical for every policy --
        for k in BUDGETS:
            for name in POLICIES + ["oracle (individual)"]:
                g = score_sets(risk, bx, obs_idx,
                               sets_from_order(obs_idx, order[name], k))
                gains[name][k] += [g[b] for b in obs_idx]
            if do_greedy:
                gsel = greedy_select(risk, bx, obs_idx, k, block=SELECT)
                gg = score_sets(risk, bx, obs_idx, gsel)
                gains["oracle (greedy)"][k] += [gg[b] for b in obs_idx]
            vids[k] += [win_vid[min(bi * bs + b, len(win_vid) - 1)]
                        for b in obs_idx]
        print(f"batch {bi}: {len(gains['random'][0.10])} windows", flush=True)

    V, V2, C = np.array(allV), np.array(allV2), np.array(allC)
    dg = np.array(deg)
    pos = V > 0

    # Split-half reliability of V. Two independent noise blocks measure the same
    # per-event quantity, so their correlation is the fraction of the variance of
    # V that is signal rather than Monte-Carlo noise. If this is ~0 there is no
    # per-event intervention value to learn, no matter what head is placed on it,
    # and every statistic conditioned on the sign of V is vacuous.
    from scipy.stats import pearsonr, spearmanr
    r_half = float(pearsonr(V, V2)[0]) if len(V) > 3 else float("nan")
    rho_half = float(spearmanr(V, V2).correlation) if len(V) > 3 else float("nan")
    # Spearman-Brown: reliability of the average of the two halves
    r_sb = (2 * r_half / (1 + r_half)) if r_half > -1 else float("nan")
    sd_tot = float(V.std())
    sd_signal = float(sd_tot * max(r_half, 0.0) ** 0.5)
    res = {"ckpt": str(cli.ckpt), "severity": sev, "n_mc": n_mc,
           "held_out_eval_draws": True,
           "n_windows": len(gains["random"][0.10]), "n_events": len(V),
           "degradation_per_window": float(dg.mean()),
           "degradation_se": float(dg.std() / max(len(dg), 1) ** 0.5),
           "frac_positive_V": float(pos.mean()),
           "frac_corrupted_overall": float(C.mean()),
           "frac_corrupted_among_positive":
               float(C[pos].mean()) if pos.any() else float("nan"),
           "V_split_half_pearson": r_half,
           "V_split_half_spearman": rho_half,
           "V_reliability_spearman_brown": r_sb,
           "V_sd_total": sd_tot, "V_sd_signal": sd_signal,
           # raw values, so the distribution of V for corrupted and for clean
           # observations can be drawn side by side: the claim is that they are
           # the same distribution, and a reader should be able to see that.
           "V_raw": [round(float(x), 5) for x in V[:8000]],
           "C_raw": [int(x) for x in C[:8000]],
           # per-window gains, so two policies can be compared on the SAME windows.
           # A difference of two independently bootstrapped means throws away the
           # pairing and is far too blunt to resolve the few-hundredths-of-a-nat
           # effects that decide whether a learned score does anything at all.
           "gains_raw": {p: {str(b): [round(float(x), 5) for x in gains[p][b]]
                             for b in BUDGETS} for p in POLICIES + ORACLES},
           "gain_vids": {str(b): list(map(str, vids[b])) for b in BUDGETS},
           "curves": {}}
    res["spearman_vs_V"] = {
        "IV head": float(spearmanr(allIV, V).correlation),
        "reliability": float(spearmanr(-np.array(allR), V).correlation),
        "quality": float(spearmanr(allQ, V).correlation),
        "corruption labels": float(spearmanr(C, V).correlation)}

    print(f"\nsplit-half reliability of V: pearson {r_half:+.3f} "
          f"spearman {rho_half:+.3f} (Spearman-Brown {r_sb:+.3f})")
    print(f"  sd(V) total {sd_tot:.3f} of which signal {sd_signal:.3f}, "
          f"noise {(sd_tot**2 - sd_signal**2)**0.5:.3f}")
    print("  ~0 would mean there is no per-event intervention value to learn.")
    print(f"\ncorruption degradation/window {dg.mean():+.4f} "
          f"+/- {dg.std()/max(len(dg),1)**0.5:.4f}")
    print(f"events whose removal helps: {100*pos.mean():.1f}%; corrupted among "
          f"them {100*res['frac_corrupted_among_positive']:.1f}% "
          f"(base {100*C.mean():.1f}%)")
    print("Spearman vs V (selection draws):",
          {k: round(v, 3) for k, v in res["spearman_vs_V"].items()})
    print("\nGains are scored on HELD-OUT Monte-Carlo draws: an oracle cannot be "
          "paid by the noise it selected on.")
    print(f"\n{'policy':22s} " + "  ".join(f"{int(b*100):>24d}%" for b in BUDGETS))
    for name in POLICIES + ORACLES:
        cells = []
        for b in BUDGETS:
            g = gains[name][b]
            if not g:
                cells.append(f"{'n/a':>25s}")
                continue
            m, lo, hi = video_bootstrap(g, vids[b][:len(g)])
            cells.append(f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]")
            res["curves"].setdefault(name, []).append([b, m, lo, hi, len(g)])
        print(f"{name:22s} " + "  ".join(cells), flush=True)

    with open(cli.get("out", "iv.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\nWROTE", cli.get("out", "iv.json"), flush=True)


if __name__ == "__main__":
    main()
