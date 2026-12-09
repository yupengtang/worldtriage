"""Synchronized-grid baselines (the 'convenient fiction' family).

Events are resampled onto a 1 Hz grid; missing slots are zero-filled or get a
learned missing token; a transformer encoder summarizes the window into the
final state, after which readouts/rollout are inherited from EventWorldModel so
all baselines share heads, dynamics, and parameter budget.

cfg.sync_mode: "token" | "zero" | "early"
  token/zero: one token per (slot, modality) with missing handling
  early     : one token per slot, concatenating all modality projections
"""
import torch
import torch.nn as nn

from ..utils import time_features
from .core import Beliefs, EventWorldModel


class SyncBaseline(EventWorldModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.sync_mode = getattr(cfg, "sync_mode", "token")
        D = cfg.D
        self.missing_tok = nn.Parameter(torch.zeros(3, D))
        layer = nn.TransformerEncoderLayer(D, 8, 4 * D, batch_first=True,
                                           norm_first=True, dropout=0.0)
        self.encoder = nn.TransformerEncoder(layer, 4)
        self.early_proj = nn.Linear(3 * D, D)
        self.to_h = nn.Linear(D, cfg.H)

    def filter(self, batch, drop_mod=None, collect=False):
        cfg = self.cfg
        u, t, mod, mask, corrupted = self.embed(batch)
        B, M, D = u.shape
        dev = u.device
        W = int(batch["window_end"].max().item())
        grid = torch.arange(W, device=dev).float() + 0.5          # [W]

        # nearest event per (slot, modality) within 0.5 s
        slots = []
        for mi in range(4):                                        # incl action
            sel = (mod == mi) & mask
            if drop_mod is not None and mi == drop_mod:
                sel = sel & False
            dist = (t.unsqueeze(1) - grid.view(1, -1, 1)).abs()    # [B,W,M]
            dist = dist.masked_fill(~sel.unsqueeze(1), 1e9)
            val, idx = dist.min(-1)                                # [B,W]
            tok = u.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))
            miss = val > 0.5
            if mi < 3:
                if self.sync_mode == "zero":
                    tok = tok.masked_fill(miss.unsqueeze(-1), 0.0)
                else:
                    tok = torch.where(miss.unsqueeze(-1),
                                      self.missing_tok[min(mi, 2)].view(1, 1, -1)
                                      .expand(B, W, -1), tok)
            else:
                tok = tok.masked_fill(miss.unsqueeze(-1), 0.0)
            slots.append(tok)

        tf = time_features(grid, cfg.tdim).view(1, W, -1).expand(B, -1, -1)
        pad = torch.zeros(B, W, cfg.D - cfg.tdim, device=dev)
        tpos = torch.cat([tf, pad], -1)
        if self.sync_mode == "early":
            x = self.early_proj(torch.cat(slots[:3], -1)) + slots[3] + tpos
        else:
            x = torch.stack(slots, 2).flatten(1, 2)                # [B, W*4, D]
            x = x + tpos.repeat_interleave(4, 1)
        enc = self.encoder(x)
        h = self.to_h(enc.mean(1)).unsqueeze(1)                    # [B,1,H]
        mu, std = self._prior(h)
        bel = Beliefs(h, mu, std,
                      torch.zeros(B, 1, device=dev))
        z = torch.zeros(B, M, device=dev)
        traces = {k: [torch.zeros(B, device=dev) if k != "mask" else
                      torch.zeros(B, dtype=torch.bool, device=dev)]
                  for k in ("r", "alpha", "kl", "gate")}
        traces["mask"] = [torch.ones(B, dtype=torch.bool, device=dev)]
        traces["corrupted"] = [torch.zeros(B, dtype=torch.bool, device=dev)]
        traces["mod"] = [torch.zeros(B, dtype=torch.long, device=dev)]
        return bel, traces
