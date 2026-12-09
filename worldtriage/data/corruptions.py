"""Corruption protocol (idea.txt §7).

Each corruption operates on the in-window event list
  [(t_rel, mod_id, mod_name, emb), ...]
and returns (events, meta). Events gain a 5th field `corrupted` (bool) that is
never shown to the model; it is ground truth for reliability evaluation only.

Families:
  mcar          random per-event drop with prob p
  burst         contiguous sensor outage of one modality
  mnar          drop events near action boundaries (informative missingness)
  delay         shift one modality later by d seconds (+ jitter)
  stale         a delayed embedding presented with its ORIGINAL timestamp's
                content at a later arrival time
  noise         additive gaussian / dropout noise on embeddings
  conflict      swap one modality's embeddings with those from a different
                window (hard semantic conflict; label preserved for eval)
  joint         apply noise and suffix conflict to two distinct modalities
  noise_laplace unseen heavy-tailed embedding noise
  noise_student unseen Student-t embedding noise
  noise_impulse unseen sparse impulse embedding noise
  noise_quantize unseen finite-precision representation distortion
  noise_block unseen contiguous channel dropout
  conflict_interval foreign evidence in a middle interval rather than suffix
  conflict_disjoint foreign evidence in two separated intervals
  conflict_prefix foreign evidence at the beginning of the window
  conflict_random_interval randomized interior island, held out from routing
  conflict_gradual foreign evidence mixed in progressively over a suffix
  conflict_coherent one temporally ordered donor segment over the suffix
  joint_overlap noise and suffix conflict on the same modality

`CorruptionPipeline` composes families with per-sample random severity; a
frozen config makes train/test corruption splits disjoint (unseen-corruption
transfer).
"""
import numpy as np


def _mark(ev, flag=True):
    """Attach corruption ground truth and the pre-corruption event payload.

    Fields 5--6 are ignored by the model.  They let diagnostics measure the
    upper bound of value-preserving repair without trying to reconstruct a
    clean/corrupt pairing after timestamps or content have changed.
    """
    clean_t = ev[5] if len(ev) > 5 else ev[0]
    clean_emb = ev[6] if len(ev) > 6 else ev[3]
    return (ev[0], ev[1], ev[2], ev[3], flag, clean_t, clean_emb)


class CorruptionPipeline:
    def __init__(self, kinds, p_apply=0.9, severity=(1, 3), mods=("video", "audio", "text"),
                 conflict_bank=None, conflict_sequences=None,
                 preserve_clean=False):
        self.kinds = list(kinds)
        self.p_apply = p_apply
        self.severity = severity
        self.mods = mods
        self.conflict_bank = conflict_bank  # list of (mod, emb) from other windows
        # Each entry is (modality, ordered embeddings) from one donor video.
        self.conflict_sequences = conflict_sequences
        self.preserve_clean = bool(preserve_clean)

    def __call__(self, events, window_s, rng):
        events = [_mark(e, False) for e in events]
        meta = {"applied": 0.0, "kind": -1.0, "severity": 0.0}
        if not self.kinds or rng.random() > self.p_apply or not events:
            return (events if self.preserve_clean else [e[:5] for e in events]), meta
        kind = self.kinds[rng.integers(len(self.kinds))]
        sev = int(rng.integers(self.severity[0], self.severity[1] + 1))
        fn = getattr(self, f"c_{kind}")
        events = fn(events, window_s, sev, rng)
        meta.update(applied=1.0, kind=float(self.kinds.index(kind)), severity=float(sev))
        if not self.preserve_clean:
            events = [e[:5] for e in events]
        return events, meta

    # --- families -----------------------------------------------------------
    def c_mcar(self, events, W, sev, rng):
        p = {1: 0.1, 2: 0.3, 3: 0.5, 4: 0.7}[sev]
        return [e for e in events if rng.random() > p or e[2] == "text"] or events[:1]

    def c_burst(self, events, W, sev, rng):
        dur = {1: 1.0, 2: 2.0, 3: 4.0, 4: 8.0}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        t0 = rng.uniform(0, max(W - dur, 0.1))
        return [e for e in events if not (e[2] == mod and t0 <= e[0] < t0 + dur)] or events[:1]

    def c_mnar(self, events, W, sev, rng):
        """Drop the modality most informative near the densest event region."""
        p = {1: 0.3, 2: 0.5, 3: 0.7, 4: 0.9}[sev]
        ts = np.array([e[0] for e in events])
        center = float(np.median(ts))
        keep = []
        for e in events:
            near = abs(e[0] - center) < W * 0.2
            if near and e[2] == "video" and rng.random() < p:
                continue
            keep.append(e)
        return keep or events[:1]

    def c_delay(self, events, W, sev, rng):
        d = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        out = []
        for e in events:
            if e[2] == mod:
                nt = e[0] + d + rng.normal(0, 0.1 * d)
                if nt < W:
                    out.append((nt, e[1], e[2], e[3], True, e[5], e[6]))
            else:
                out.append(e)
        return out

    def c_stale(self, events, W, sev, rng):
        """Content from t-d arrives at t: replace embedding with an older one."""
        d = {1: 0.5, 2: 1.0, 3: 2.0, 4: 4.0}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        seq = [e for e in events if e[2] == mod]
        out = []
        for e in events:
            if e[2] != mod:
                out.append(e)
                continue
            older = [o for o in seq if o[0] <= e[0] - d]
            if older:
                out.append((e[0], e[1], e[2], older[-1][3], True,
                            e[5], e[6]))
            else:
                out.append(e)
        return out

    def c_noise(self, events, W, sev, rng):
        sigma = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        out = []
        for e in events:
            if e[2] == mod:
                emb = e[3].astype(np.float32)
                emb = emb + rng.normal(0, sigma * emb.std() + 1e-6, emb.shape).astype(np.float32)
                out.append((e[0], e[1], e[2], emb.astype(np.float16), True,
                            e[5], e[6]))
            else:
                out.append(e)
        return out

    def _noise_with_sampler(self, events, sev, rng, sampler):
        """Apply a variance-matched unseen noise law to one modality."""
        sigma = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        out = []
        for e in events:
            if e[2] == mod:
                emb = e[3].astype(np.float32)
                scale = sigma * emb.std() + 1e-6
                perturbation = sampler(rng, emb.shape).astype(np.float32) * scale
                out.append((e[0], e[1], e[2],
                            (emb + perturbation).astype(np.float16), True,
                            e[5], e[6]))
            else:
                out.append(e)
        return out

    def c_noise_laplace(self, events, W, sev, rng):
        # Laplace variance is 2b^2; divide by sqrt(2) to match Gaussian SD.
        return self._noise_with_sampler(
            events, sev, rng,
            lambda gen, shape: gen.laplace(0., 1. / np.sqrt(2.), shape))

    def c_noise_student(self, events, W, sev, rng):
        # Student-t(df=3) variance is 3; normalize to unit variance.
        return self._noise_with_sampler(
            events, sev, rng,
            lambda gen, shape: gen.standard_t(3., shape) / np.sqrt(3.))

    def c_noise_impulse(self, events, W, sev, rng):
        def sample(gen, shape):
            active = gen.random(shape) < .1
            # Unit marginal variance: p * amplitude^2 = 1.
            return active * gen.choice((-1., 1.), size=shape) / np.sqrt(.1)
        return self._noise_with_sampler(events, sev, rng, sample)

    def c_noise_quantize(self, events, W, sev, rng):
        """Quantize one modality without using the additive-noise generator."""
        levels = {1: 256, 2: 64, 3: 16, 4: 8}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        out = []
        for e in events:
            if e[2] != mod:
                out.append(e)
                continue
            emb = e[3].astype(np.float32)
            lo, hi = float(emb.min()), float(emb.max())
            step = (hi - lo) / max(1, levels - 1)
            quantized = (np.round((emb - lo) / max(step, 1e-6)) * step + lo)
            out.append((e[0], e[1], e[2], quantized.astype(np.float16),
                        True, e[5], e[6]))
        return out

    def c_noise_block(self, events, W, sev, rng):
        """Drop a shared contiguous channel block from one modality."""
        fraction = {1: .05, 2: .1, 3: .25, 4: .5}[sev]
        mod = self.mods[rng.integers(len(self.mods))]
        candidates = [e for e in events if e[2] == mod]
        if not candidates:
            return events
        width = max(1, int(round(candidates[0][3].size * fraction)))
        start = int(rng.integers(max(1, candidates[0][3].size - width + 1)))
        out = []
        for e in events:
            if e[2] != mod:
                out.append(e)
                continue
            emb = e[3].astype(np.float32).copy()
            emb[start:start + width] = 0.
            out.append((e[0], e[1], e[2], emb.astype(np.float16),
                        True, e[5], e[6]))
        return out

    def c_conflict(self, events, W, sev, rng):
        """Replace a suffix of one modality with independently sampled foreign events."""
        if not self.conflict_bank:
            return self.c_noise(events, W, sev, rng)
        mod = self.mods[rng.integers(len(self.mods))]
        bank = [b for b in self.conflict_bank if b[0] == mod]
        if not bank:
            return events
        frac = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}[sev]
        t_start = W * (1 - frac)
        out = []
        for e in events:
            if e[2] == mod and e[0] >= t_start:
                emb = bank[rng.integers(len(bank))][1]
                out.append((e[0], e[1], e[2], emb, True, e[5], e[6]))
            else:
                out.append(e)
        return out

    def _foreign_where(self, events, predicate, rng):
        """Replace one modality on a declared temporal support."""
        if not self.conflict_bank:
            return events
        mod = self.mods[rng.integers(len(self.mods))]
        bank = [b for b in self.conflict_bank if b[0] == mod]
        if not bank:
            return events
        out = []
        for e in events:
            if e[2] == mod and predicate(e[0]):
                emb = bank[rng.integers(len(bank))][1]
                out.append((e[0], e[1], e[2], emb, True, e[5], e[6]))
            else:
                out.append(e)
        return out

    def c_conflict_interval(self, events, W, sev, rng):
        """Unseen middle interval with the same total extent as training."""
        frac = {1: 0.25, 2: 0.5, 3: 0.75, 4: 0.9}[sev]
        start = .5 * W * (1. - frac)
        end = start + frac * W
        return self._foreign_where(
            events, lambda t: start <= t < end, rng)

    def c_conflict_disjoint(self, events, W, sev, rng):
        """Two separated foreign intervals, violating suffix contiguity."""
        width = {1: .125, 2: .25, 3: .375, 4: .45}[sev] * W
        return self._foreign_where(
            events,
            lambda t: (.1 * W <= t < .1 * W + width
                       or .9 * W - width <= t < .9 * W),
            rng)

    def c_conflict_prefix(self, events, W, sev, rng):
        """Foreign prefix; a clean last-trusted anchor is unavailable initially."""
        frac = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}[sev]
        return self._foreign_where(events, lambda t: t < frac * W, rng)

    def c_conflict_random_interval(self, events, W, sev, rng):
        """Held-out interior island with randomized location and extent."""
        max_frac = {1: .2, 2: .35, 3: .55, 4: .7}[sev]
        frac = rng.uniform(max(.15, .5 * max_frac), max_frac)
        # Keep clean observations on both sides; unlike training suffixes this
        # topology has no single last-trusted continuation to the window end.
        start = rng.uniform(.05 * W, max(.051 * W, (1. - frac - .05) * W))
        end = start + frac * W
        return self._foreign_where(
            events, lambda t: start <= t < end, rng)

    def c_conflict_gradual(self, events, W, sev, rng):
        """Progressively mix foreign evidence over the declared suffix."""
        if not self.conflict_bank:
            return events
        mod = self.mods[rng.integers(len(self.mods))]
        bank = [b for b in self.conflict_bank if b[0] == mod]
        if not bank:
            return events
        frac = {1: .25, 2: .5, 3: .75, 4: .9}[sev]
        start = W * (1. - frac)
        out = []
        for e in events:
            if e[2] != mod or e[0] < start:
                out.append(e)
                continue
            alpha = np.clip((e[0] - start) / max(W - start, 1e-6), .1, 1.)
            foreign = bank[rng.integers(len(bank))][1].astype(np.float32)
            emb = (1. - alpha) * e[3].astype(np.float32) + alpha * foreign
            out.append((e[0], e[1], e[2], emb.astype(np.float16),
                        True, e[5], e[6]))
        return out

    def c_conflict_coherent(self, events, W, sev, rng):
        """Replace a suffix by one temporally ordered foreign-video segment."""
        if not self.conflict_sequences:
            return events
        present = {event[2] for event in events}
        available = [entry for entry in self.conflict_sequences
                     if entry[0] in present and len(entry[1])]
        if not available:
            return events
        mod, sequence = available[rng.integers(len(available))]
        frac = {1: .25, 2: .5, 3: .75, 4: 1.}[sev]
        selected = [index for index, event in enumerate(events)
                    if event[2] == mod and event[0] >= W * (1. - frac)]
        if not selected:
            return events
        count = len(selected)
        if len(sequence) >= count:
            start = int(rng.integers(len(sequence) - count + 1))
            donor = sequence[start:start + count]
        else:
            # Preserve donor order when its sampling cadence is shorter.
            positions = np.rint(np.linspace(
                0, len(sequence) - 1, count)).astype(int)
            donor = sequence[positions]
        out = list(events)
        for index, embedding in zip(selected, donor):
            event = events[index]
            out[index] = (event[0], event[1], event[2], embedding,
                          True, event[5], event[6])
        return out

    def c_joint(self, events, W, sev, rng):
        """Compose noise and suffix conflict within the same event window.

        The two corruptions are assigned to distinct observed modalities so
        that success requires both typed repair branches rather than allowing
        one branch to overwrite the other on the same events.  As with
        ``c_conflict``, severity controls the conflict suffix length; the noise
        scale uses the matching severity.
        """
        present = [m for m in self.mods if any(e[2] == m for e in events)]
        conflict_mods = [m for m in present if self.conflict_bank and any(
            b[0] == m for b in self.conflict_bank)]
        if len(present) < 2 or not conflict_mods:
            # This fallback keeps the operator total for unusual single-stream
            # datasets; multimodal evaluations exercise the composed path.
            return self.c_noise(events, W, sev, rng)

        conflict_mod = conflict_mods[rng.integers(len(conflict_mods))]
        noise_mods = [m for m in present if m != conflict_mod]
        noise_mod = noise_mods[rng.integers(len(noise_mods))]
        sigma = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}[sev]
        frac = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}[sev]
        t_start = W * (1 - frac)
        bank = [b for b in self.conflict_bank if b[0] == conflict_mod]
        out = []
        for e in events:
            if e[2] == noise_mod:
                emb = e[3].astype(np.float32)
                emb = emb + rng.normal(
                    0, sigma * emb.std() + 1e-6, emb.shape).astype(np.float32)
                out.append((e[0], e[1], e[2], emb.astype(np.float16), True,
                            e[5], e[6]))
            elif e[2] == conflict_mod and e[0] >= t_start:
                emb = bank[rng.integers(len(bank))][1]
                out.append((e[0], e[1], e[2], emb, True, e[5], e[6]))
            else:
                out.append(e)
        return out

    def c_joint_overlap(self, events, W, sev, rng):
        """Noise and suffix conflict share a modality and overlap in time."""
        if not self.conflict_bank:
            return self.c_noise(events, W, sev, rng)
        present = [m for m in self.mods if any(e[2] == m for e in events)]
        candidates = [m for m in present if any(
            b[0] == m for b in self.conflict_bank)]
        if not candidates:
            return events
        mod = candidates[rng.integers(len(candidates))]
        bank = [b for b in self.conflict_bank if b[0] == mod]
        sigma = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}[sev]
        frac = {1: 0.25, 2: 0.5, 3: 0.75, 4: 1.0}[sev]
        t_start = W * (1. - frac)
        out = []
        for e in events:
            if e[2] != mod:
                out.append(e)
                continue
            base = (bank[rng.integers(len(bank))][1]
                    if e[0] >= t_start else e[3])
            value = base.astype(np.float32)
            value += rng.normal(
                0., sigma * value.std() + 1e-6, value.shape).astype(np.float32)
            out.append((e[0], e[1], e[2], value.astype(np.float16), True,
                        e[5], e[6]))
        return out


    def c_modout(self, events, W, sev, rng):
        """Whole-modality content outage: EVERY event of one modality is
        corrupted (noise at sev<=2, coherent foreign content at sev>=3).
        The tight-bottleneck regime where reliability weighting must act."""
        mod = self.mods[rng.integers(len(self.mods))]
        use_conflict = sev >= 3 and self.conflict_bank
        cands = [b for b in self.conflict_bank if b[0] == mod] \
            if use_conflict else None
        out = []
        for e in events:
            if e[2] != mod:
                out.append(e)
                continue
            if cands:
                emb = cands[rng.integers(len(cands))][1]
            else:
                x = e[3].astype(np.float32)
                emb = (x + rng.normal(0, 2.0 * x.std() + 1e-6, x.shape)
                       .astype(np.float32)).astype(np.float16)
            out.append((e[0], e[1], e[2], emb, True, e[5], e[6]))
        return out


TRAIN_KINDS = ("mcar", "burst", "delay", "stale", "noise")
TEST_SEEN = TRAIN_KINDS
TEST_UNSEEN = ("mnar", "conflict", "modout")


def build(name, conflict_bank=None, **kw):
    if name in (None, "none"):
        return None
    kinds = {"train": TRAIN_KINDS, "seen": TEST_SEEN, "unseen": TEST_UNSEEN,
             "all": TRAIN_KINDS + TEST_UNSEEN}[name]
    return CorruptionPipeline(kinds, conflict_bank=conflict_bank, **kw)
