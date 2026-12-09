"""WorldTriage belief world model.

One nn.Module implements the full method and, via config switches, every
ablation/baseline that shares the filtering skeleton:

  dynamics.mode : rssm | grud | odernn        (async propagation family)
  time.mode     : both | abs | delta | none   (time-encoding ablation)
  fusion.mode   : utility | invvar | equal | entropy | gate | quality
  belief.stochastic : True | False            (probabilistic belief ablation)
  belief.K      : 1 | 2                       (multi-hypothesis)
  gate.enabled  : efficiency update gate

Shapes: B batch, N padded events, D width. Events are consumed strictly in
arrival order (already sorted); each step propagates every batch element by
its own delta-t and fuses the arriving modality's posterior expert.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import SoftClamp, gaussian_kl, sym_kl, time_features

EMB_DIM = {"video": 1024, "audio": 768, "text": 384}
MODS = ("video", "audio", "text", "action")
N_VERBS, N_NOUNS, N_SOUNDS = 97, 300, 44


def mlp(i, h, o, layers=2):
    seq, d = [], i
    for _ in range(layers - 1):
        seq += [nn.Linear(d, h), nn.SiLU()]
        d = h
    seq += [nn.Linear(d, o)]
    return nn.Sequential(*seq)


class Config:
    def __init__(self, **kw):
        self.D = 512
        self.H = 1024          # deterministic state
        self.Z = 128           # stochastic latent
        self.tdim = 32
        self.time_mode = "both"
        self.dynamics = "rssm"
        self.fusion = "utility"
        self.stochastic = True
        self.K = 1
        self.gate = False
        self.free_bits = 1.0
        self.kl_balance = 0.8
        self.horizons = (1, 2, 4, 8)
        self.branch_symkl = 32.0
        self.merge_symkl = 4.0
        self.alpha_max = 4.0
        self.r_gate_thr = None     # test-time: alpha -> ~0 for events with r < thr
        self.alpha_scale = 1.0     # test-time: sharpen softplus(alpha_scale * r)
        self.residual_weight = 0.0 # overridden to 0.1 by the final recipe
        self.nowcast = False       # cross-modal masked-nowcasting auxiliary
        for k, v in kw.items():
            setattr(self, k, v)


class EventEmbedder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.ModuleDict({m: nn.Sequential(
            nn.LayerNorm(EMB_DIM[m]), nn.Linear(EMB_DIM[m], cfg.D))
            for m in ("video", "audio", "text")})
        self.verb = nn.Embedding(N_VERBS + 1, cfg.D // 2)
        self.noun = nn.Embedding(N_NOUNS + 1, cfg.D // 2)
        self.mod_emb = nn.Embedding(len(MODS), cfg.D)

    def forward(self, batch):
        """Merge obs + action events -> time-sorted [B, M, D] with metadata."""
        B, N = batch["mod"].shape
        A = batch["act_t"].shape[1]
        dev = batch["mod"].device
        u_obs = torch.zeros(B, N, self.cfg.D, device=dev)
        for i, m in enumerate(("video", "audio", "text")):
            sel = batch["mod"] == i
            if sel.any():
                u_obs = u_obs + torch.where(
                    sel.unsqueeze(-1), self.proj[m](batch[f"emb_{m}"]),
                    torch.zeros(1, device=dev))
        act_u = torch.cat([self.verb((batch["act_verb"] + 1).clamp(min=0)),
                           self.noun((batch["act_noun"] + 1).clamp(min=0))], -1)
        u = torch.cat([u_obs, act_u], 1)                              # [B, N+A, D]
        t = torch.cat([batch["t"], batch["act_t"]], 1)
        mod = torch.cat([batch["mod"],
                         torch.full((B, A), 3, dtype=torch.long, device=dev)], 1)
        mask = torch.cat([batch["mask"], batch["act_mask"]], 1)
        corrupted = torch.cat([batch["corrupted"],
                               torch.zeros(B, A, dtype=torch.bool, device=dev)], 1)
        # sort by time; pushed-out (masked) events go last
        t_sort = torch.where(mask, t, torch.full_like(t, 1e9))
        order = t_sort.argsort(dim=1, stable=True)
        def gather(x):
            if x.dim() == 3:
                return x.gather(1, order.unsqueeze(-1).expand_as(x))
            return x.gather(1, order)
        u, t, mod, mask, corrupted = map(gather, (u, t, mod, mask, corrupted))
        u = u + self.mod_emb(mod.clamp(min=0))
        return u, t, mod, mask, corrupted


class Dynamics(nn.Module):
    """h_prev, z_prev, dt -> h_minus (propagated deterministic state)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        inp = cfg.Z + cfg.tdim
        self.in_ln = nn.LayerNorm(inp)
        self.cell = nn.GRUCell(inp, cfg.H)
        if cfg.dynamics == "grud":
            self.decay = nn.Linear(cfg.tdim, cfg.H)
            self.h_rest = nn.Parameter(torch.zeros(cfg.H))
        if cfg.dynamics == "odernn":
            self.f = mlp(cfg.H, cfg.H, cfg.H)

    def time_feat(self, dt):
        tf = time_features(dt, self.cfg.tdim)
        if self.cfg.time_mode in ("none", "abs"):
            tf = torch.zeros_like(tf)
        return tf

    def forward(self, h, z, dt):
        tf = self.time_feat(dt)
        x = self.in_ln(torch.cat([z, tf], -1))
        if self.cfg.dynamics == "grud":
            gamma = torch.sigmoid(self.decay(time_features(dt, self.cfg.tdim)))
            h = gamma * h + (1 - gamma) * self.h_rest
            return self.cell(x, h)
        if self.cfg.dynamics == "odernn":
            steps = 4
            hh = h
            for _ in range(steps):
                hh = hh + (dt.clamp(max=8.0) / steps).unsqueeze(-1) * torch.tanh(self.f(hh))
            return self.cell(x, hh)
        return self.cell(x, h)  # rssm


class Beliefs:
    """Mixture belief: tensors shaped [B, K, ...] with log-weights."""

    def __init__(self, h, mu, std, logw):
        self.h, self.mu, self.std, self.logw = h, mu, std, logw

    @staticmethod
    def initial(B, K, cfg, device):
        return Beliefs(torch.zeros(B, K, cfg.H, device=device),
                       torch.zeros(B, K, cfg.Z, device=device),
                       torch.ones(B, K, cfg.Z, device=device),
                       torch.log(torch.ones(B, K, device=device) / K))

    def mean_state(self):
        w = self.logw.softmax(-1).unsqueeze(-1)
        return (w * self.h).sum(1), (w * self.mu).sum(1)


class EventWorldModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = EventEmbedder(cfg)
        self.dyn = Dynamics(cfg)
        self.prior = mlp(cfg.H, cfg.D, 2 * cfg.Z)
        self.post = nn.ModuleDict({m: mlp(cfg.H + cfg.D, cfg.D, 2 * cfg.Z)
                                   for m in MODS})
        self.stdact = SoftClamp()
        # reliability head g_psi: features -> r (higher = more useful)
        feat_dim = cfg.D + cfg.tdim + 3          # event emb, dt feat, innovation/agr/ent
        self.rel = mlp(feat_dim + cfg.H, cfg.D, 1)
        nn.init.zeros_(self.rel[-1].weight)
        nn.init.zeros_(self.rel[-1].bias)
        self.quality = mlp(cfg.D, cfg.D // 2, 1)  # supervised corruption detector (baseline)
        # Intervention-value head: predicts V_drop(e) = L(stream) - L(stream\e),
        # i.e. how much removing this observation would LOWER future loss. It sees
        # exactly the features the reliability head sees, so a comparison between
        # them isolates the target, not the inputs.
        self.iv_head = mlp(feat_dim + cfg.H, cfg.D, 1)
        nn.init.zeros_(self.iv_head[-1].weight)
        nn.init.zeros_(self.iv_head[-1].bias)
        self.gate_net = mlp(cfg.D + cfg.H + cfg.tdim, cfg.D // 4, 1)
        # readouts
        self.head_video = mlp(cfg.H + cfg.Z, cfg.D, EMB_DIM["video"] + 1)
        self.head_audio = mlp(cfg.H + cfg.Z, cfg.D, EMB_DIM["audio"] + 1)
        # The metric readout is residual-anchored. Start at exact persistence
        # rather than adding a random, untrained residual to a strong baseline.
        nn.init.zeros_(self.head_video[-1].weight)
        nn.init.zeros_(self.head_video[-1].bias)
        nn.init.zeros_(self.head_audio[-1].weight)
        nn.init.zeros_(self.head_audio[-1].bias)
        self.head_verbs = mlp(cfg.H + cfg.Z, cfg.D, N_VERBS)
        self.head_sounds = mlp(cfg.H + cfg.Z, cfg.D, N_SOUNDS)
        self.head_reward = mlp(cfg.H + cfg.Z, cfg.D, 2)
        # contrastive (InfoNCE) future prediction: retrieve the true future
        # latent among in-batch negatives. Predictor reads the belief only
        # (no persistence anchor), so future prediction must use assimilated
        # observations -- this is what makes modality utility non-degenerate.
        self.cdim = 128
        self.cproj_pred = nn.ModuleDict({
            m: mlp(cfg.H + cfg.Z, cfg.D, self.cdim) for m in ("video", "audio")})
        self.cproj_targ = nn.ModuleDict({
            m: nn.Sequential(nn.LayerNorm(EMB_DIM[m]), nn.Linear(EMB_DIM[m], self.cdim))
            for m in ("video", "audio")})
        self.nce_temp = 0.1
        if cfg.nowcast:
            self.now_pred = nn.ModuleDict({
                m: mlp(cfg.H + cfg.Z, cfg.D, self.cdim)
                for m in ("video", "audio")})
            # Fixed target maps avoid a learned target-space collapse and
            # make the auxiliary's geometry stable across training.
            g = torch.Generator().manual_seed(2027)
            for m in ("video", "audio"):
                mat = torch.randn(self.cdim, EMB_DIM[m], generator=g) \
                    / (EMB_DIM[m] ** 0.5)
                self.register_buffer(f"now_{m}_proj", mat, persistent=False)

    # ----- pieces -----------------------------------------------------------
    def _prior(self, h):
        mu, s = self.prior(h).chunk(2, -1)
        return mu, self.stdact(s)

    def _expert(self, mod_id, u, h):
        out = torch.zeros(*u.shape[:-1], 2 * self.cfg.Z, device=u.device)
        for i, m in enumerate(MODS):
            sel = mod_id == i
            if sel.any():
                o = self.post[m](torch.cat([h, u], -1))
                out = torch.where(sel.unsqueeze(-1), o, out)
        mu, s = out.chunk(2, -1)
        return mu, self.stdact(s)

    def _alpha(self, mode, u, h, dt_feat, p_mu, p_std, e_mu, e_std):
        """Fusion weight for the arriving expert, plus the raw reliability r."""
        innov = (((e_mu - p_mu) / p_std) ** 2).mean(-1, keepdim=True)
        agree = sym_kl(e_mu, e_std, p_mu, p_std).unsqueeze(-1) / self.cfg.Z
        ent = e_std.log().mean(-1, keepdim=True)
        feat = torch.cat([u.detach(), h.detach(), dt_feat, innov.detach(),
                          agree.detach(), ent.detach()], -1)
        r = self.rel(feat).squeeze(-1)
        self._last_feat = feat          # exactly what both heads read
        self._last_iv = self.iv_head(feat).squeeze(-1)
        if mode == "utility":
            alpha = (0.05 + F.softplus(self.cfg.alpha_scale * r)
                     .clamp(max=self.cfg.alpha_max)).detach()
            if self.cfg.r_gate_thr is not None:
                alpha = torch.where(r.detach() < self.cfg.r_gate_thr,
                                    torch.full_like(alpha, 0.01), alpha)
        elif mode == "gate":
            alpha = 0.05 + F.softplus(r).clamp(max=self.cfg.alpha_max)
        elif mode == "invvar":
            alpha = torch.ones_like(r)
        elif mode == "equal":
            alpha = torch.ones_like(r)
        elif mode == "entropy":
            alpha = (1.0 / e_std ** 2).mean(-1).clamp(max=self.cfg.alpha_max)
        elif mode == "quality":
            alpha = torch.sigmoid(-self.quality(u).squeeze(-1)) * 2.0
        else:
            raise ValueError(mode)
        return alpha, r

    @staticmethod
    def _poe(p_mu, p_std, e_mu, e_std, alpha, equal=False):
        if equal:  # ignore precisions: convex mean, prior std kept
            w = alpha.unsqueeze(-1) / (alpha.unsqueeze(-1) + 1)
            return p_mu * (1 - w) + e_mu * w, p_std
        lp, le = 1 / p_std ** 2, alpha.unsqueeze(-1) / e_std ** 2
        prec = lp + le
        mu = (lp * p_mu + le * e_mu) / prec
        return mu, prec.rsqrt()

    # ----- filtering --------------------------------------------------------
    def filter(self, batch, drop_mod=None, collect=False,
               collect_feat=False):
        """Run belief filtering; returns final Beliefs, per-event traces, aux."""
        cfg = self.cfg
        u, t, mod, mask, corrupted = self.embed(batch)
        if cfg.time_mode in ("none", "delta"):
            pass  # absolute time never enters: only dt is used downstream
        B, M, _ = u.shape
        M_eff = int(mask.sum(1).max().item()) if mask.any() else 0
        M = min(M, M_eff)
        K = cfg.K
        bel = Beliefs.initial(B, K, cfg, u.device)
        t_last = torch.zeros(B, device=u.device)
        traces = {"r": [], "alpha": [], "kl": [], "corrupted": [], "mod": [],
                  "mask": [], "gate": [], "symkl_prior": [], "q_logit": []}
        traces["expert_precision"] = []
        z_samp = torch.zeros(B, K, cfg.Z, device=u.device)

        for i in range(M):
            mi, ti, ui = mod[:, i], t[:, i], u[:, i]
            mk = mask[:, i]
            if drop_mod is not None:
                drops = (drop_mod,) if isinstance(drop_mod, int) else tuple(drop_mod)
                for dm in drops:
                    mk = mk & ~(mi == dm)
            dt = (ti - t_last).clamp(min=0)
            step = mk.float().unsqueeze(-1)

            # propagate every hypothesis
            h_new = self.dyn(bel.h.flatten(0, 1),
                             z_samp.flatten(0, 1),
                             dt.repeat_interleave(K)).view(B, K, cfg.H)
            h_minus = torch.where(step.unsqueeze(1) > 0, h_new, bel.h)
            p_mu, p_std = self._prior(h_minus)
            # A deterministic belief propagates the posterior mean below, but
            # still needs learned uncertainty to balance prior and evidence.
            # Collapsing p_std here makes prior precision dominate the PoE and
            # turns `stochastic=False` into an observation-ignoring pathology.

            dt_feat = time_features(dt, cfg.tdim)
            if cfg.time_mode == "none":
                dt_feat = torch.zeros_like(dt_feat)

            # efficiency gate
            hbar = h_minus.mean(1)
            g = torch.sigmoid(self.gate_net(
                torch.cat([ui, hbar, dt_feat], -1)).squeeze(-1))
            use = mk & ((g > 0.5) | (not cfg.gate))

            traces["q_logit"].append(self.quality(ui).squeeze(-1))
            traces.setdefault("iv", [])
            e_mu, e_std = self._expert(mi, ui, hbar)
            traces["expert_precision"].append((e_std ** -2).mean(-1))
            alpha, r = self._alpha(cfg.fusion, ui, hbar, dt_feat,
                                   p_mu[:, 0], p_std[:, 0], e_mu, e_std)
            traces["iv"].append(self._last_iv)
            if collect_feat:
                traces.setdefault("feat", []).append(self._last_feat)
            if cfg.gate:
                alpha = alpha * g  # soft gate in training

            # fuse into each hypothesis (expert shared; per-hyp priors differ)
            e_mu_k = e_mu.unsqueeze(1).expand(-1, K, -1)
            e_std_k = e_std.unsqueeze(1).expand(-1, K, -1)
            a_k = alpha.unsqueeze(1).expand(-1, K)
            q_mu, q_std = self._poe(p_mu, p_std, e_mu_k, e_std_k, a_k,
                                    equal=(cfg.fusion == "equal"))
            # hypothesis logic (K=2): branch on strong disagreement
            logw = bel.logw
            if K > 1:
                d_prior = sym_kl(e_mu_k, e_std_k, p_mu, p_std)      # [B,K]
                # predictive log-lik of expert mean under each hypothesis prior
                ll = -0.5 * (((e_mu_k - p_mu) ** 2 / (p_std ** 2 + e_std_k ** 2))
                             + (p_std ** 2 + e_std_k ** 2).log()).sum(-1)
                logw = torch.where(use.unsqueeze(-1), logw + 0.1 * ll, logw)
                logw = logw - logw.logsumexp(-1, keepdim=True)
                # branch: if the expert disagrees with ALL hyps and weights are
                # concentrated, respawn the weakest hypothesis from the expert.
                conflict = (d_prior.min(-1).values > self.cfg.branch_symkl) & use
                weak = logw.argmin(-1)
                if conflict.any():
                    # out-of-place respawn of the weakest hypothesis (autograd-safe)
                    bm = F.one_hot(weak, K).bool() & conflict.unsqueeze(-1)
                    q_mu = torch.where(bm.unsqueeze(-1),
                                       e_mu.unsqueeze(1).expand(-1, K, -1), q_mu)
                    q_std = torch.where(bm.unsqueeze(-1),
                                        e_std.unsqueeze(1).expand(-1, K, -1), q_std)
                    logw = torch.where(bm, torch.full_like(logw,
                                       float(torch.log(torch.tensor(0.3)))), logw)
                    logw = logw - logw.logsumexp(-1, keepdim=True)
                traces["symkl_prior"].append(d_prior.min(-1).values.detach())

            upd = (use.float()).unsqueeze(-1)
            new_mu = torch.where(upd.unsqueeze(1) > 0, q_mu, p_mu)
            new_std = torch.where(upd.unsqueeze(1) > 0, q_std, p_std)
            # skipped-but-masked events must not advance the clock
            t_last = torch.where(mk, ti, t_last)
            z_samp = new_mu + new_std * torch.randn_like(new_std) \
                if cfg.stochastic else new_mu
            bel = Beliefs(h_minus, new_mu, new_std, logw)

            if collect:
                kl = gaussian_kl(new_mu[:, 0].detach(), new_std[:, 0].detach(),
                                 p_mu[:, 0], p_std[:, 0])
                traces["kl"].append(kl)
                traces["r"].append(r)
                traces["alpha"].append(alpha)
                traces["gate"].append(g)
                traces["corrupted"].append(corrupted[:, i])
                traces["mod"].append(mi)
                traces["mask"].append(use)
            else:
                kl_q_mu, kl_q_std = new_mu[:, 0], new_std[:, 0]
                kl_fwd = gaussian_kl(kl_q_mu.detach(), kl_q_std.detach(),
                                     p_mu[:, 0], p_std[:, 0])
                kl_rev = gaussian_kl(kl_q_mu, kl_q_std,
                                     p_mu[:, 0].detach(), p_std[:, 0].detach())
                kl = self.cfg.kl_balance * kl_fwd + (1 - self.cfg.kl_balance) * kl_rev
                kl = torch.maximum(kl, torch.full_like(kl, self.cfg.free_bits))
                traces["kl"].append(kl * use.float())
                traces["r"].append(r)
                traces["alpha"].append(alpha)
                traces["gate"].append(g)
                traces["corrupted"].append(corrupted[:, i])
                traces["mod"].append(mi)
                traces["mask"].append(use)

        # advance belief to window end
        dt_end = (batch["window_end"].to(u.device) - t_last).clamp(min=0)
        h_end = self.dyn(bel.h.flatten(0, 1), z_samp.flatten(0, 1),
                         dt_end.repeat_interleave(K)).view(B, K, cfg.H)
        p_mu, p_std = self._prior(h_end)
        bel = Beliefs(h_end, p_mu, p_std, bel.logw)
        return bel, traces

    # ----- prediction -------------------------------------------------------
    @staticmethod
    def _last_obs(batch, mod_id, emb_name):
        sel = (batch["mod"] == mod_id) & batch["mask"]
        idx = (sel.float() * torch.arange(sel.shape[1], device=sel.device)).argmax(1)
        emb = batch[emb_name][torch.arange(len(idx)), idx]
        return emb * sel.any(1, keepdim=True).float()

    def rollout_predict(self, bel, batch=None):
        """Iterative 1 s imagination from window end; readouts per horizon.

        Latent means are predicted as residuals from the last observed
        embedding (persistence anchor) when `batch` is provided.
        """
        cfg = self.cfg
        anchor = {}
        if batch is not None:
            anchor["video"] = self._last_obs(batch, 0, "emb_video")
            anchor["audio"] = self._last_obs(batch, 1, "emb_audio")
        B, K = bel.h.shape[:2]
        h = bel.h.flatten(0, 1)
        mu, std = bel.mu.flatten(0, 1), bel.std.flatten(0, 1)
        w = bel.logw.softmax(-1)                                    # [B,K]
        preds = {k: [] for k in ("video", "audio", "verbs", "sounds")}  # + *_logvar lazily
        stds = []
        for hz in range(1, max(cfg.horizons) + 1):
            z = mu + std * torch.randn_like(std) if cfg.stochastic else mu
            h = self.dyn(h, z, torch.ones(h.shape[0], device=h.device))
            mu, std = self._prior(h)
            if hz in cfg.horizons:
                s = torch.cat([h, mu], -1)
                rw = self.head_reward(s).view(B, K, 2)
                rw = (w.unsqueeze(-1) * rw).sum(1)
                preds.setdefault("reward_mu", []).append(rw[..., 0])
                preds.setdefault("reward_logvar", []).append(rw[..., 1].clamp(-6, 6))
                for name, head in (("video", self.head_video),
                                   ("audio", self.head_audio),
                                   ("verbs", self.head_verbs),
                                   ("sounds", self.head_sounds)):
                    o = head(s).view(B, K, -1)
                    o = (w.unsqueeze(-1) * o).sum(1)                # mixture mean
                    if name in ("video", "audio"):
                        preds.setdefault(name + "_logvar", []).append(
                            o[..., -1].clamp(-6, 6))
                        o = o[..., :-1]
                        cp = self.cproj_pred[name](s).view(B, K, -1)
                        cp = (w.unsqueeze(-1) * cp).sum(1)
                        preds.setdefault("cproj_" + name, []).append(cp)
                        if name in anchor:
                            o = o + anchor[name]                   # metric only
                    preds[name].append(o)
                stds.append(std.view(B, K, -1).mean(1).mean(-1))
        preds = {k: torch.stack(v, 1) for k, v in preds.items()}    # [B,H,*]
        preds["belief_std"] = torch.stack(stds, 1)                  # [B,H]
        return preds

    def imagine_actions(self, bel, act_seq):
        """Imagined rollout fusing one action event per second (no observations).

        act_seq: [B, T] long verb ids. Returns per-step reward mean/std [B, T].
        """
        cfg = self.cfg
        B, K = bel.h.shape[:2]
        h = bel.h.flatten(0, 1)
        mu, std = bel.mu.flatten(0, 1), bel.std.flatten(0, 1)
        w = bel.logw.softmax(-1)
        r_mu, r_std = [], []
        for step_i in range(act_seq.shape[1]):
            z = mu + std * torch.randn_like(std) if cfg.stochastic else mu
            h = self.dyn(h, z, torch.ones(h.shape[0], device=h.device))
            p_mu, p_std = self._prior(h)
            a_tok = torch.cat([self.embed.verb(act_seq[:, step_i] + 1),
                               self.embed.noun(torch.zeros_like(act_seq[:, step_i]) + 1)],
                              -1) + self.embed.mod_emb.weight[3]
            a_tok = a_tok.repeat_interleave(K, 0)
            e_mu, e_std = self._expert(torch.full((a_tok.shape[0],), 3,
                                                  device=h.device, dtype=torch.long),
                                       a_tok, h)
            mu, std = self._poe(p_mu, p_std, e_mu, e_std,
                                torch.ones(a_tok.shape[0], device=h.device))
            out = self.head_reward(torch.cat([h, mu], -1)).view(B, K, 2)
            out = (w.unsqueeze(-1) * out).sum(1)
            r_mu.append(out[..., 0])
            r_std.append(out[..., 1].clamp(-6, 6).mul(0.5).exp())
        return torch.stack(r_mu, 1), torch.stack(r_std, 1)

    def _infonce(self, name, preds, tgt, ok):
        """Per-sample InfoNCE over in-batch negatives, summed over horizons.

        Query = belief-only prediction; keys = true future latents in the
        batch. Retrieving the correct future among distractors requires using
        the assimilated observations, so dropping an informative modality
        raises this loss -- the signal the reliability head is trained on.
        """
        P = F.normalize(preds["cproj_" + name], dim=-1)                # [B,H,d]
        T = F.normalize(self.cproj_targ[name](tgt), dim=-1)             # [B,H,d]
        B, H = P.shape[:2]
        out = torch.zeros(B, device=P.device)
        for h in range(H):
            valid = ok[:, h].bool()
            if valid.sum() < 2:
                continue
            logits = (P[:, h] @ T[:, h].t()) / self.nce_temp           # [B,B]
            logits = logits.masked_fill(~valid.unsqueeze(0), -1e4)
            labels = torch.arange(B, device=P.device)
            ce = F.cross_entropy(logits, labels, reduction="none") * valid
            out = out + ce
        return out / H

    def nowcast_embeddings(self, bel, batch, mod_id):
        """Return query, fixed target key, and validity for masked nowcasting."""
        name = ("video", "audio")[mod_id]
        h, z = bel.mean_state()
        q = F.normalize(self.now_pred[name](torch.cat([h, z], -1)), dim=-1)
        tgt = self._last_obs(batch, mod_id, f"emb_{name}")
        mat = getattr(self, f"now_{name}_proj")
        k = F.normalize(F.linear(tgt, mat), dim=-1)
        valid = ((batch["mod"] == mod_id) & batch["mask"]).any(1)
        return q, k, valid

    def nowcast_loss(self, bel, batch, mod_id, reduce_batch=True):
        """Retrieve a held-out modality from a belief built without it.

        ``bel`` must come from ``filter(batch, drop_mod=mod_id)``. Targets are
        the last observation of that modality; fixed random projections and
        in-batch negatives prevent identity regression and target collapse.
        """
        if not self.cfg.nowcast or mod_id not in (0, 1):
            return torch.zeros((), device=bel.h.device)
        q, k, valid = self.nowcast_embeddings(bel, batch, mod_id)
        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            empty = torch.zeros(len(q), device=q.device) + q.sum() * 0.0
            return empty.mean() if reduce_batch else empty
        logits = q[idx].float() @ k[idx].float().t() / self.nce_temp
        ce = F.cross_entropy(logits, torch.arange(idx.numel(), device=q.device),
                             reduction="none")
        out = torch.zeros(len(q), device=q.device, dtype=ce.dtype)
        out[idx] = ce
        return ce.mean() if reduce_batch else out

    def future_loss(self, preds, batch, reduce_batch=True):
        """Multi-horizon future prediction loss; returns (loss, parts).

        InfoNCE retrieval on video/audio latents (belief-only), plus
        pos-weighted BCE on verb/sound events (so predicting base rates is not
        optimal), plus reward NLL. Anchored-cosine is a reported metric, not a
        training target -- persistence solves it and would kill the utility
        signal.
        """
        okv, oka = batch["fut_video_ok"].float(), batch["fut_audio_ok"].float()
        lv = self._infonce("video", preds, batch["fut_video"], batch["fut_video_ok"])
        la = self._infonce("audio", preds, batch["fut_audio"], batch["fut_audio_ok"])
        lvb = F.binary_cross_entropy_with_logits(
            preds["verbs"], batch["fut_verbs"], reduction="none",
            pos_weight=torch.full((N_VERBS,), 20.0, device=lv.device)).mean(-1).mean(-1)
        lsd = F.binary_cross_entropy_with_logits(
            preds["sounds"], batch["fut_sounds"], reduction="none",
            pos_weight=torch.full((N_SOUNDS,), 20.0, device=lv.device)).mean(-1).mean(-1)
        lrw = torch.zeros_like(lvb)
        lrv = torch.zeros_like(lvb)
        lra = torch.zeros_like(lvb)
        if self.cfg.residual_weight:
            anchor_v = self._last_obs(batch, 0, "emb_video").unsqueeze(1)
            anchor_a = self._last_obs(batch, 1, "emb_audio").unsqueeze(1)
            # Explicitly supervise the delta. Without this term the metric
            # heads receive no gradient: InfoNCE trains separate cproj heads.
            rv = F.smooth_l1_loss(preds["video"] - anchor_v,
                                  batch["fut_video"] - anchor_v,
                                  reduction="none").mean(-1)
            ra = F.smooth_l1_loss(preds["audio"] - anchor_a,
                                  batch["fut_audio"] - anchor_a,
                                  reduction="none").mean(-1)
            lrv = (rv * okv).sum(-1) / okv.sum(-1).clamp(min=1)
            lra = (ra * oka).sum(-1) / oka.sum(-1).clamp(min=1)
        if "fut_reward" in batch:
            okr = batch["fut_reward_ok"].float()
            mu_r, lv_r = preds["reward_mu"], preds["reward_logvar"]
            lrw = (0.5 * (lv_r + (mu_r - batch["fut_reward"]) ** 2
                          * torch.exp(-lv_r)) * okr * 0.2).mean(-1)
        per_sample = (lv + la + 0.5 * lvb + 0.5 * lsd + lrw
                      + self.cfg.residual_weight * (lrv + lra))       # [B]
        parts = {"fut_video": lv.mean(), "fut_audio": la.mean(),
                 "fut_verbs": lvb.mean(), "fut_sounds": lsd.mean(),
                 "res_video": lrv.mean(), "res_audio": lra.mean()}
        return (per_sample.mean() if reduce_batch else per_sample), parts

    def forward(self, batch):
        bel, traces = self.filter(batch)
        preds = self.rollout_predict(bel, batch)
        l_fut, parts = self.future_loss(preds, batch)
        kls = torch.stack(traces["kl"], 1)
        masks = torch.stack(traces["mask"], 1).float()
        l_dyn = (kls * masks).sum() / masks.sum().clamp(min=1)
        parts.update(l_dyn=l_dyn, l_future=l_fut)
        return l_fut + 1e-3 * l_dyn * self.cfg.Z, parts, (bel, traces, preds)
