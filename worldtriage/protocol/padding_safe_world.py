"""Isolated inference correction: masked event slots are exact identity.

This subclass has exactly the original parameters and checkpoint format.  Its
filter copies EventWorldModel.filter, adding only preservation of the previous
mu/std/log-weights/latent sample when an event mask is false.  Original training,
checkpoints and source files are unchanged.  Real events rejected by the learned
gate still perform the original predictive-prior transition.

Random draws keep the original batched shape and ordering. This preserves exact
no-padding equivalence, but does not promise per-event random-number alignment
between streams of different lengths; paired evaluators use fixed seed streams.
"""

import torch
import torch.nn.functional as F

from worldtriage.models.core import Beliefs, EventWorldModel
from worldtriage.utils import gaussian_kl, sym_kl, time_features


class PaddingSafeWorld(EventWorldModel):
    """The frozen model with no belief update for padding/deleted event slots."""

    def filter(self, batch, drop_mod=None, collect=False, collect_feat=False):
        cfg = self.cfg
        u, t, mod, mask, corrupted = self.embed(batch)
        if cfg.time_mode in ("none", "delta"):
            pass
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
            h_new = self.dyn(bel.h.flatten(0, 1), z_samp.flatten(0, 1),
                             dt.repeat_interleave(K)).view(B, K, cfg.H)
            h_minus = torch.where(step.unsqueeze(1) > 0, h_new, bel.h)
            p_mu, p_std = self._prior(h_minus)
            dt_feat = time_features(dt, cfg.tdim)
            if cfg.time_mode == "none":
                dt_feat = torch.zeros_like(dt_feat)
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
                alpha = alpha * g
            e_mu_k = e_mu.unsqueeze(1).expand(-1, K, -1)
            e_std_k = e_std.unsqueeze(1).expand(-1, K, -1)
            a_k = alpha.unsqueeze(1).expand(-1, K)
            q_mu, q_std = self._poe(p_mu, p_std, e_mu_k, e_std_k, a_k,
                                    equal=(cfg.fusion == "equal"))
            logw = bel.logw
            if K > 1:
                d_prior = sym_kl(e_mu_k, e_std_k, p_mu, p_std)
                ll = -0.5 * (((e_mu_k - p_mu) ** 2 / (p_std ** 2 + e_std_k ** 2))
                             + (p_std ** 2 + e_std_k ** 2).log()).sum(-1)
                logw = torch.where(use.unsqueeze(-1), logw + 0.1 * ll, logw)
                logw = logw - logw.logsumexp(-1, keepdim=True)
                conflict = (d_prior.min(-1).values > self.cfg.branch_symkl) & use
                weak = logw.argmin(-1)
                if conflict.any():
                    bm = F.one_hot(weak, K).bool() & conflict.unsqueeze(-1)
                    q_mu = torch.where(bm.unsqueeze(-1),
                                       e_mu.unsqueeze(1).expand(-1, K, -1), q_mu)
                    q_std = torch.where(bm.unsqueeze(-1),
                                        e_std.unsqueeze(1).expand(-1, K, -1), q_std)
                    logw = torch.where(bm, torch.full_like(logw,
                                       float(torch.log(torch.tensor(0.3)))), logw)
                    logw = logw - logw.logsumexp(-1, keepdim=True)
                traces["symkl_prior"].append(d_prior.min(-1).values.detach())
            upd = use.float().unsqueeze(-1)
            new_mu = torch.where(upd.unsqueeze(1) > 0, q_mu, p_mu)
            new_std = torch.where(upd.unsqueeze(1) > 0, q_std, p_std)
            t_last = torch.where(mk, ti, t_last)

            # Sole semantic correction relative to the original filter:
            # mk=False is absence of an event, not a transition to its prior.
            # Draw with the unchanged shape/count so no-padding RNG is exact.
            proposed_z = new_mu + new_std * torch.randn_like(new_std) \
                if cfg.stochastic else new_mu
            valid_state = mk[:, None, None]
            new_mu = torch.where(valid_state, new_mu, bel.mu)
            new_std = torch.where(valid_state, new_std, bel.std)
            logw = torch.where(mk[:, None], logw, bel.logw)
            z_samp = torch.where(valid_state, proposed_z, z_samp)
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
                kl = cfg.kl_balance * kl_fwd + (1 - cfg.kl_balance) * kl_rev
                kl = torch.maximum(kl, torch.full_like(kl, cfg.free_bits))
                traces["kl"].append(kl * use.float())
                traces["r"].append(r)
                traces["alpha"].append(alpha)
                traces["gate"].append(g)
                traces["corrupted"].append(corrupted[:, i])
                traces["mod"].append(mi)
                traces["mask"].append(use)

        dt_end = (batch["window_end"].to(u.device) - t_last).clamp(min=0)
        h_end = self.dyn(bel.h.flatten(0, 1), z_samp.flatten(0, 1),
                         dt_end.repeat_interleave(K)).view(B, K, cfg.H)
        p_mu, p_std = self._prior(h_end)
        bel = Beliefs(h_end, p_mu, p_std, bel.logw)
        return bel, traces
