"""A per-window risk, so that counterfactuals are well defined.

The training loss uses InfoNCE with in-batch negatives, which makes a window's
loss a function of the other windows in its batch. That is fine for training and
fatal for counterfactual analysis: L(E) and L(E\\e) computed in differently
composed batches are not comparable, and the difference is dominated by which
candidates happened to share the batch. Here the retrieval loss is scored against
a fixed gallery of future latents instead, so a window's risk depends only on
that window and a counterfactual may be evaluated on any subset of rows.

The stochastic latent is kept. The dynamics were trained with it, and evaluating
at the posterior mean moves the model to an operating point it never saw, where
the belief is pathological and the sign of every deletion effect flips. Instead
the Monte-Carlo draws are paired under common random numbers, so L(E) - L(E\\e)
is a paired estimate rather than a difference of two independent noisy numbers.

The same object serves training and evaluation, because the head must regress
the quantity it is later scored on. During training cproj_targ keeps moving, so
the gallery holds raw (frozen-encoder) future features and refresh() reprojects
them with the current head.
"""
import torch
import torch.nn.functional as F


class FixedGalleryRisk:
    """Per-window risk: retrieval against a fixed gallery, plus event BCE."""

    def __init__(self, model, loader, device, gallery_size=512, n_mc=8,
                 crn_seed=1234, temp=0.1):
        self.model, self.device = model, device
        self.n_mc, self.crn_seed, self.temp = n_mc, crn_seed, temp
        self.size = gallery_size
        self.raw_v = self.raw_a = None
        self.gal_v = self.gal_a = None
        if loader is not None:
            self.fit(loader)
            self.refresh()

    # -- gallery -------------------------------------------------------------
    def fit(self, loader):
        """Collect raw future features. They come from frozen encoders, so they
        are data and never go stale; only their projection does."""
        vids, auds = [], []
        n = 0
        with torch.no_grad():
            for b in loader:
                vids.append(b["fut_video"].flatten(0, 1))
                auds.append(b["fut_audio"].flatten(0, 1))
                n += vids[-1].shape[0]
                if n >= self.size:
                    break
        self.raw_v = torch.cat(vids)[:self.size].to(self.device)
        self.raw_a = torch.cat(auds)[:self.size].to(self.device)

    @torch.no_grad()
    def refresh(self, model=None):
        """Reproject the gallery with the current target head."""
        m = model or self.model
        self.gal_v = F.normalize(m.cproj_targ["video"](self.raw_v), dim=-1)
        self.gal_a = F.normalize(m.cproj_targ["audio"](self.raw_a), dim=-1)

    # -- risk ----------------------------------------------------------------
    @torch.no_grad()
    def _one_draw(self, batch, model, drop_mod=None):
        bel, _ = (model.filter(batch, drop_mod=drop_mod) if drop_mod is not None
                  else model.filter(batch))
        preds = model.rollout_predict(bel, batch)
        risk = torch.zeros(batch["mod"].shape[0], device=self.device)
        for name, gal in (("video", self.gal_v), ("audio", self.gal_a)):
            P = F.normalize(preds["cproj_" + name], dim=-1)           # [B,H,d]
            T = F.normalize(model.cproj_targ[name](batch[f"fut_{name}"]), dim=-1)
            ok = batch[f"fut_{name}_ok"].float()
            # the true future is scored against a FIXED gallery: no batch coupling
            pos = (P * T).sum(-1) / self.temp                          # [B,H]
            neg = torch.einsum("bhd,gd->bhg", P, gal) / self.temp      # [B,H,G]
            logits = torch.cat([pos.unsqueeze(-1), neg], -1)
            ce = -torch.log_softmax(logits, -1)[..., 0]
            risk = risk + (ce * ok).sum(1) / ok.sum(1).clamp(min=1)
        for name, n in (("verbs", 97), ("sounds", 44)):
            risk = risk + 0.5 * F.binary_cross_entropy_with_logits(
                preds[name], batch[f"fut_{name}"], reduction="none",
                pos_weight=torch.full((n,), 20.0, device=self.device)
            ).mean(-1).mean(-1)
        return risk

    @torch.no_grad()
    def __call__(self, batch, model=None, drop_mod=None, crn_block=0):
        """Paired Monte-Carlo risk per window, under common random numbers.

        The draws are pinned to a fixed seed so that two calls differing only in
        the evidence share their latent noise. That reseeds the global generator,
        which during training would silently freeze the model's own sampling, so
        the RNG state is saved and restored around the draws.

        crn_block selects a disjoint set of draws. Calls in the same block are
        paired; calls in different blocks have independent noise. Ranking events
        in one block and scoring the chosen set in another is what keeps an
        oracle from being paid by the noise it selected on.
        """
        m = model or self.model
        cpu_state = torch.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                      if torch.cuda.is_available() else None)
        try:
            tot = None
            for j in range(self.n_mc):
                torch.manual_seed(self.crn_seed + 100003 * crn_block + j)
                r = self._one_draw(batch, m, drop_mod)
                tot = r if tot is None else tot + r
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        return tot / self.n_mc

    @torch.no_grad()
    def _one_metric_draw(self, batch, model):
        """Per-window fixed-gallery retrieval and raw-space cosine metrics."""
        bel, _ = model.filter(batch)
        preds = model.rollout_predict(bel, batch)
        output = {}
        for name, gallery in (("video", self.gal_v), ("audio", self.gal_a)):
            projected = F.normalize(preds["cproj_" + name], dim=-1)
            target = F.normalize(model.cproj_targ[name](batch[f"fut_{name}"]), dim=-1)
            valid = batch[f"fut_{name}_ok"].float()
            positive = (projected * target).sum(-1)
            negative = torch.einsum("bhd,gd->bhg", projected, gallery).max(-1).values
            recall = (positive > negative).float()
            cosine = F.cosine_similarity(preds[name], batch[f"fut_{name}"], dim=-1)
            denom = valid.sum(1).clamp(min=1)
            output[f"{name}_r1"] = (recall * valid).sum(1) / denom
            output[f"{name}_cosine"] = (cosine * valid).sum(1) / denom
        return output

    @torch.no_grad()
    def metrics(self, batch, model=None, crn_block=0):
        """Monte-Carlo predictive metrics with the same CRN discipline as risk."""
        m = model or self.model
        cpu_state = torch.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                      if torch.cuda.is_available() else None)
        totals = None
        try:
            for j in range(self.n_mc):
                torch.manual_seed(self.crn_seed + 100003 * crn_block + j)
                values = self._one_metric_draw(batch, m)
                if totals is None:
                    totals = values
                else:
                    totals = {key: totals[key] + values[key] for key in totals}
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        return {key: value / self.n_mc for key, value in totals.items()}
