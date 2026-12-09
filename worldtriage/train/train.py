"""Training entry point.

  python -m worldtriage.train.train cfg=configs/world_epic.yaml run.name=... [dot.overrides]

Stages are additive loss switches (cfg.loss.*), so "Stage N" in the plan is
just a config preset; every baseline/ablation is a preset too (configs/).
"""
import copy
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from ..data import corruptions as corr
from ..data.events import (EventWindowDataset, observed_modalities,
                           source_video_ids, split_videos)
from ..models.core import Config, EventWorldModel
from ..models.sync_baseline import SyncBaseline
from ..utils import gaussian_kl, seed_all
from worldtriage.paths import ANNO as EPIC_ANNOTATIONS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANNO = str(EPIC_ANNOTATIONS)


def build_conflict_bank(ds, n=512, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(n):
        v = ds.videos[rng.integers(len(ds.videos))]
        for mod, (ts, embs) in v.obs.items():
            if len(ts):
                bank.append((mod, embs[rng.integers(len(embs))]))
    return bank


def make_loaders(cfg):
    if str(cfg.data.get("source", "epic")) == "sim":
        import glob
        allp = sorted(os.path.basename(p)[:-8] for p in
                      glob.glob(os.path.join(cfg.data.cache, "*.parquet")))
        train_ids = [v for v in allp if not v.startswith("SIMV")]
        val_ids = [v for v in allp if v.startswith("SIMV")]
    elif str(cfg.data.get("source", "epic")) == "epic":
        train_ids = split_videos(ANNO, "train")
        val_ids = split_videos(ANNO, "validation")
    else:
        train_ids = source_video_ids(cfg.data.cache, cfg.data.source, "train")
        val_ids = source_video_ids(
            cfg.data.cache, cfg.data.source, "validation")
    if cfg.data.max_videos:
        train_ids = train_ids[: cfg.data.max_videos]
        val_ids = val_ids[: max(cfg.data.max_videos // 4, 4)]
    horizons = tuple(cfg.model.horizons)
    base = EventWindowDataset(cfg.data.cache, train_ids,
                              window_s=cfg.data.window_s, horizons=horizons,
                              corruption=None)
    bank = build_conflict_bank(base) if "conflict" in str(cfg.data.corruption) or \
        cfg.data.corruption == "all" else None
    # p_apply is the train-time exposure to corruption. It is the knob that sets
    # how much structured model gap survives training, which the theory says is
    # what any intervention has to close -- so it is the axis of the phase sweep.
    cpipe = corr.build(cfg.data.corruption, conflict_bank=bank,
                       mods=observed_modalities(base),
                       p_apply=float(cfg.data.get("corrupt_p", 0.9)))
    ke = int(cfg.data.get("keep_every", 1))
    train_ds = EventWindowDataset(cfg.data.cache, train_ids,
                                  window_s=cfg.data.window_s,
                                  horizons=horizons,
                                  corruption=cpipe, seed=cfg.run.seed,
                                  keep_every=ke)
    val_ds = EventWindowDataset(cfg.data.cache, val_ids,
                                window_s=cfg.data.window_s,
                                horizons=horizons,
                                corruption=None, stride_s=16.0,
                                keep_every=ke)
    mk = lambda ds, sh: DataLoader(ds, batch_size=cfg.train.bs, shuffle=sh,
                                   num_workers=cfg.train.workers, drop_last=sh,
                                   pin_memory=True, persistent_workers=cfg.train.workers > 0)
    return mk(train_ds, True), mk(val_ds, False)


class EMA:
    def __init__(self, model, tau=0.995):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tau = tau

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(self.tau).add_(p, alpha=1 - self.tau)


def sample_shapley_subset(n_mods=3, rng=None):
    """Sample (target, predecessors) under the permutation-prefix Shapley law."""
    import random
    rng = rng or random
    target = rng.randrange(n_mods)
    others = [m for m in range(n_mods) if m != target]
    rng.shuffle(others)
    # A target's position in a uniform random permutation is uniform.
    prefix_len = rng.randrange(n_mods)
    return target, tuple(others[:prefix_len])


def utility_step(model, ema, batch, cfg, risk=None):
    """Future-utility supervision for the reliability head.

    LOO uses the lower-variance all-other-modalities context. Shapley mode
    samples a random-permutation predecessor set and is an unbiased
    single-sample Shapley estimator. Both use EMA passes on S and S+{m}.

    When a fixed-gallery risk is supplied the two passes are scored against it
    under common random numbers, exactly as the intervention target is. This
    baseline is the one the paper compares against, so it must not be handicapped
    by a noisier or batch-coupled target: the two heads should differ only in
    what their target means, not in how cleanly it was measured.
    """
    estimator = cfg.loss.get("utility_estimator", "loo")
    if estimator == "loo":
        import random
        m = random.randrange(3)
        subset = tuple(x for x in range(3) if x != m)
    elif estimator == "shapley":
        m, subset = sample_shapley_subset(3)
    else:
        raise ValueError(f"unknown utility_estimator: {estimator}")
    drop_s = tuple(x for x in range(3) if x not in subset)
    subset_m = subset + (m,)
    drop_sm = tuple(x for x in range(3) if x not in subset_m)
    with torch.no_grad():
        if risk is not None:
            risk.refresh(ema.model)
            la = risk(batch, ema.model, drop_mod=drop_s)
            lb = risk(batch, ema.model, drop_mod=drop_sm)
        else:
            bel_a, _ = ema.model.filter(batch, drop_mod=drop_s)
            la, _ = ema.model.future_loss(
                ema.model.rollout_predict(bel_a, batch), batch, reduce_batch=False)
            bel_b, _ = ema.model.filter(batch, drop_mod=drop_sm)
            lb, _ = ema.model.future_loss(
                ema.model.rollout_predict(bel_b, batch), batch, reduce_batch=False)
        U = (la - lb)                                   # [B] >0: m helps
        if cfg.loss.get("utility_nowcast", 0.0) and model.cfg.nowcast:
            import random
            # Predict another modality while keeping that target hidden from
            # both evidence sets. This is a cross-modal conditional marginal,
            # not an identity reconstruction shortcut.
            target = 1 if m == 0 else 0 if m == 1 else random.randrange(2)
            other = [x for x in range(3) if x not in (m, target)]
            subset_now = tuple(other if random.random() < 0.5 else ())
            drop_now_s = tuple(x for x in range(3) if x not in subset_now)
            drop_now_sm = tuple(x for x in range(3)
                                if x not in subset_now + (m,))
            bel_na, _ = ema.model.filter(batch, drop_mod=drop_now_s)
            na = ema.model.nowcast_loss(bel_na, batch, target,
                                        reduce_batch=False)
            bel_nb, _ = ema.model.filter(batch, drop_mod=drop_now_sm)
            nb = ema.model.nowcast_loss(bel_nb, batch, target,
                                        reduce_batch=False)
            U = U + cfg.loss.utility_nowcast * (na - nb)
        Uz = ((U - U.mean()) / (U.std() + 1e-6)).clamp(-3, 3)
    bel, traces = model.filter(batch)
    r = torch.stack(traces["r"], 1)                     # [B,M]
    mods = torch.stack(traces["mod"], 1)
    msk = torch.stack(traces["mask"], 1) & (mods == m)
    r_m = (r * msk).sum(1) / msk.sum(1).clamp(min=1)    # mean r on m-events
    has = msk.any(1)
    if has.sum() < 4:
        return torch.zeros((), device=r.device), bel, traces
    reg = F.smooth_l1_loss(r_m[has], Uz[has])
    # pairwise ranking on all pairs within batch
    ri, rj = r_m[has].unsqueeze(0), r_m[has].unsqueeze(1)
    ui, uj = Uz[has].unsqueeze(0), Uz[has].unsqueeze(1)
    sgn = torch.sign(ui - uj)
    comparable = sgn != 0
    rank = (-F.logsigmoid((ri - rj) * sgn)[comparable].mean()
            if comparable.any() else r_m.sum() * 0.0)
    rpen = (r ** 2 * torch.stack(traces["mask"], 1).float()).mean()
    return 0.3 * reg + rank + 1e-2 * rpen, bel, traces


def within_window_rank_loss(pred, target, window_ids):
    """Ranking/regression loss aligned with a per-window top-k policy.

    A deletion budget never compares events from different windows.  Cross-window
    pairs teach the head window difficulty instead of which event to remove, and
    were the dominant pairs in the original implementation.  Centering both the
    prediction and target also removes offsets that cannot affect a within-window
    ranking.
    """
    pred_c, target_c = pred.clone(), target.clone()
    for wid in torch.unique(window_ids):
        same = window_ids == wid
        pred_c[same] -= pred[same].mean()
        centered = target[same] - target[same].mean()
        target_c[same] = centered / (centered.std(unbiased=False) + 1e-6)
    reg = F.smooth_l1_loss(pred_c, target_c)
    same_window = window_ids.unsqueeze(0) == window_ids.unsqueeze(1)
    sgn = torch.sign(target_c.unsqueeze(0) - target_c.unsqueeze(1))
    pairs = same_window & (sgn != 0)
    if pairs.sum() < 2:
        return reg
    diff = pred.unsqueeze(0) - pred.unsqueeze(1)
    rank = -F.logsigmoid(diff * sgn)[pairs].mean()
    return 0.3 * reg + rank


def intervention_step(model, batch, cfg, risk, n_win=None, n_probe=None):
    """Supervise the intervention-value head on counterfactual drop targets.

    The head must regress the quantity it is later scored on, so the target is
    the same risk the evaluation uses: retrieval against a fixed gallery, at the
    stochastic operating point the dynamics were trained at, with the two draws
    paired under common random numbers.

    Neither property is cosmetic. Freezing the latent to its mean, the obvious
    way to make a counterfactual exact, moves the model to an operating point it
    never saw, where every deletion looks helpful and the sign of the target
    flips; and with in-batch negatives a row's loss depends on its batch, so the
    probed rows could not be gathered into a batch of their own. A head trained
    against either artifact learns something other than intervention value.

    All counterfactual variants are stacked into one batch, which is what makes
    the target affordable during training: the cost is 2 x n_mc forward passes
    over the probed rows, not one pass per probe.
    """
    import random
    n_win = int(n_win or cfg.loss.get("iv_n_win", 16))
    n_probe = int(n_probe or cfg.loss.get("iv_n_probe", 4))
    dev = batch["mod"].device
    risk.refresh(model)                     # cproj_targ moved since the last step
    with torch.no_grad():
        _, tr0 = model.filter(batch, collect=True)
        mod = torch.stack(tr0["mod"], 1)
        msk = torch.stack(tr0["mask"], 1) & (mod < 3)
        B = msk.shape[0]
        wins = random.sample(range(B), min(n_win, B))
        picks = []
        for b in wins:
            idx = torch.where(msk[b])[0].tolist()
            if idx:
                for i in random.sample(idx, min(n_probe, len(idx))):
                    picks.append((b, i))
        if len(picks) < 4:
            return torch.zeros((), device=dev)

        # the fixed gallery makes the risk a per-window quantity, so the probed
        # rows can be gathered into a batch of their own
        rows = [b for b, _ in picks]
        sub = {k: (v[rows] if torch.is_tensor(v) and v.shape[0] == B else v)
               for k, v in batch.items()}
        cf = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sub.items()}
        for row, (_, i) in enumerate(picks):
            cf["mask"][row, i] = False

        L0 = risk(sub, model)                                        # [P]
        Ld = risk(cf, model)                                         # [P], same noise
        tgt = L0 - Ld                                # >0: dropping helps

    _, tr = model.filter(batch, collect=True)
    iv = torch.stack(tr["iv"], 1)                                   # [B,N]
    pred = torch.stack([iv[b, i] for (b, i) in picks])
    window_ids = torch.tensor([b for b, _ in picks], device=dev)
    return within_window_rank_loss(pred, tgt, window_ids)


def evaluate(model, loader, device, max_batches=50):
    model.eval()
    agg = {}
    n = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            bel, _ = model.filter(batch)
            preds = model.rollout_predict(bel, batch)
            cs_v = F.cosine_similarity(preds["video"], batch["fut_video"], -1)
            ok_v = batch["fut_video_ok"].float()
            # sanity baselines: persistence (last seen video emb) and batch mean
            is_vid = (batch["mod"] == 0) & batch["mask"]
            last_idx = (is_vid.float() * torch.arange(
                is_vid.shape[1], device=is_vid.device)).argmax(1)
            last_emb = batch["emb_video"][torch.arange(len(last_idx)), last_idx]
            cs_pers = F.cosine_similarity(last_emb.unsqueeze(1),
                                          batch["fut_video"], -1)
            mean_emb = batch["fut_video"].flatten(0, 1).mean(0, keepdim=True)
            cs_mean = F.cosine_similarity(mean_emb.unsqueeze(0),
                                          batch["fut_video"], -1)
            cs_a = F.cosine_similarity(preds["audio"], batch["fut_audio"], -1)
            ok_a = batch["fut_audio_ok"].float()
            nll_vb = F.binary_cross_entropy_with_logits(
                preds["verbs"], batch["fut_verbs"], reduction="none").mean()
            nll_sd = F.binary_cross_entropy_with_logits(
                preds["sounds"], batch["fut_sounds"], reduction="none").mean()
            p = torch.sigmoid(preds["sounds"])
            brier = ((p - batch["fut_sounds"]) ** 2).mean()
            for k, v in dict(fut_vid_cos=(cs_v * ok_v).sum() / ok_v.sum().clamp(min=1),
                             pers_vid_cos=(cs_pers * ok_v).sum() / ok_v.sum().clamp(min=1),
                             mean_vid_cos=(cs_mean * ok_v).sum() / ok_v.sum().clamp(min=1),
                             fut_aud_cos=(cs_a * ok_a).sum() / ok_a.sum().clamp(min=1),
                             nll_verbs=nll_vb, nll_sounds=nll_sd,
                             brier_sounds=brier,
                             belief_std_h1=preds["belief_std"][:, 0].mean(),
                             belief_std_hmax=preds["belief_std"][:, -1].mean(),
                             pred_sigma_h1=preds["video_logvar"][:, 0].mul(0.5).exp().mean(),
                             pred_sigma_hmax=preds["video_logvar"][:, -1].mul(0.5).exp().mean()).items():
                agg[k] = agg.get(k, 0.0) + float(v)
            n += 1
    model.train()
    if n == 0:
        return {"empty": 1.0}
    return {k: v / n for k, v in agg.items()}


def main():
    cli = OmegaConf.from_cli(sys.argv[1:])
    base = OmegaConf.load(cli.pop("cfg", os.path.join(REPO, "configs", "world_epic.yaml")))
    cfg = OmegaConf.merge(base, cli)
    seed_all(cfg.run.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = os.path.join(cfg.run.out_root, cfg.run.name)
    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))

    mc = OmegaConf.to_container(cfg.model)
    arch = mc.pop("arch", "event")
    mcfg = Config(**mc)
    model = (SyncBaseline if arch == "sync" else EventWorldModel)(mcfg).to(device)
    ema = EMA(model, cfg.train.ema_tau)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=1e-4)
    train_loader, val_loader = make_loaders(cfg)
    print(f"train windows {len(train_loader.dataset)} val {len(val_loader.dataset)}",
          flush=True)

    # The counterfactual targets are scored against a fixed gallery, so that a
    # dropped event changes a window's own risk and not its batch's negatives.
    risk = None
    if cfg.loss.get("intervention", 0.0) or cfg.loss.get("utility", 0.0):
        from ..eval.risk import FixedGalleryRisk
        risk = FixedGalleryRisk(model, train_loader, device,
                                gallery_size=int(cfg.loss.get("cf_gallery", 512)),
                                n_mc=int(cfg.loss.get("cf_mc", 4)))
        print(f"counterfactual gallery {risk.raw_v.shape[0]} "
              f"mc {risk.n_mc}", flush=True)

    step, t0 = 0, time.time()
    best, last_util, last_now = -1e9, 0.0, 0.0
    log_path = os.path.join(out_dir, "log.jsonl")
    while step < cfg.train.steps:
        for batch in train_loader:
            if step >= cfg.train.steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device, torch.bfloat16, enabled=cfg.train.bf16):
                if (cfg.loss.utility and step >= cfg.loss.utility_warmup
                        and step % cfg.loss.utility_every == 0):
                    l_util, bel, traces = utility_step(model, ema, batch, cfg, risk)
                else:
                    l_util = torch.zeros((), device=device)
                    bel, traces = model.filter(batch)
                preds = model.rollout_predict(bel, batch)
                l_fut, parts = model.future_loss(preds, batch)
                kls = torch.stack(traces["kl"], 1)
                msks = torch.stack(traces["mask"], 1).float()
                l_dyn = (kls * msks).sum() / msks.sum().clamp(min=1)
                if float(l_util.detach()) != 0.0:
                    last_util = float(l_util.detach())
                loss = l_fut + cfg.loss.dyn * l_dyn + cfg.loss.utility * l_util
                if (cfg.loss.get("nowcast", 0.0)
                        and step % cfg.loss.get("nowcast_every", 2) == 0):
                    import random
                    now_mod = random.randrange(2)
                    bel_now, _ = model.filter(batch, drop_mod=now_mod)
                    l_now = model.nowcast_loss(bel_now, batch, now_mod)
                    loss = loss + cfg.loss.nowcast * l_now
                else:
                    l_now = torch.zeros((), device=device)
                if float(l_now.detach()) != 0.0:
                    last_now = float(l_now.detach())
                if cfg.loss.get("imagine", 0.0):
                    ok_im = batch["fut_step_ok"]
                    if ok_im.any():
                        acts = batch["fut_act_seq"].clamp(min=0)
                        r_mu, r_std = model.imagine_actions(bel, acts)
                        l_im = (((r_mu - batch["fut_step_reward"]) ** 2
                                 / (2 * r_std ** 2) + r_std.log())
                                * ok_im.float()).sum() / ok_im.float().sum().clamp(min=1)
                        loss = loss + cfg.loss.imagine * l_im
                if cfg.loss.get("intervention", 0.0) and step % 2 == 0:
                    l_iv = intervention_step(model, batch, cfg, risk)
                    loss = loss + cfg.loss.intervention * l_iv
                if cfg.loss.get("quality", 0.0):
                    ql = torch.stack(traces["q_logit"], 1)
                    cr = torch.stack(traces["corrupted"], 1).float()
                    l_q = (F.binary_cross_entropy_with_logits(ql, cr, reduction="none")
                           * msks).sum() / msks.sum().clamp(min=1)
                    loss = loss + cfg.loss.quality * l_q
                if cfg.loss.subset and step % 2 == 0:
                    import random
                    bel_s, _ = model.filter(batch, drop_mod=random.randrange(3))
                    l_sub = gaussian_kl(bel_s.mu[:, 0], bel_s.std[:, 0].clamp(min=0.05),
                                        bel.mu[:, 0].detach(),
                                        bel.std[:, 0].detach().clamp(min=0.05)).mean() / mcfg.Z
                    loss = loss + cfg.loss.subset * l_sub
                if cfg.model.gate:
                    gts = torch.stack(traces["gate"], 1)
                    budget = (gts * msks).sum() / msks.sum().clamp(min=1)
                    loss = loss + cfg.loss.budget * F.relu(budget - cfg.loss.budget_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            ema.update(model)
            step += 1
            if step % cfg.run.log_every == 0:
                als = torch.stack(traces["alpha"], 1)
                rs = torch.stack(traces["r"], 1)
                used = msks.bool()
                diag = dict(alpha=float(als[used].mean().detach()),
                            r=float(rs[used].mean().detach()),
                            r_std=float(rs[used].std().detach()))
                rec = dict(step=step, loss=float(loss.detach()), l_fut=float(l_fut.detach()),
                           **diag,
                           l_dyn=float(l_dyn.detach()), l_util=last_util,
                           l_now=last_now,
                           sps=step / (time.time() - t0),
                           **{k: float(v.detach()) for k, v in parts.items()})
                print(json.dumps(rec), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            if step % cfg.run.eval_every == 0 or step == cfg.train.steps:
                ev = evaluate(model, val_loader, device)
                ev["step"] = step
                print("EVAL " + json.dumps(ev), flush=True)
                with open(log_path, "a") as f:
                    f.write(json.dumps({"eval": ev}) + "\n")
                score = (ev.get("fut_vid_cos", 0.0) + ev.get("fut_aud_cos", 0.0)
                         - ev.get("nll_sounds", 0.0))
                torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_container(cfg),
                            "step": step}, os.path.join(out_dir, "last.pt"))
                if score > best:
                    best = score
                    torch.save({"model": model.state_dict(),
                                "cfg": OmegaConf.to_container(cfg), "step": step},
                               os.path.join(out_dir, "best.pt"))
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
