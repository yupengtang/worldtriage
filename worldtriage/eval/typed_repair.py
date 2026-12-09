"""Typed contextual routing for conservative event repair."""
import torch
from torch import nn

from .temporal_repair import shrink_to_last_trusted, shrink_to_neighbors

FAMILIES = ("clean", "delay", "stale", "noise", "conflict")


class RepairRouter(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim),
                                 nn.Linear(input_dim, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, len(FAMILIES)))

    def forward(self, features):
        return self.net(features)


class BinaryRepairRouter(nn.Module):
    """Independent noise/conflict heads; delay and stale are abstention negatives."""
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(input_dim),
                                 nn.Linear(input_dim, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, 2))

    def forward(self, features):
        return self.net(features)


class SequenceRepairRouter(nn.Module):
    """Full-window router for set-aware, temporally coherent repair decisions."""
    def __init__(self, input_dim, hidden_dim=128, layers=2, max_events=96):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(input_dim),
                                   nn.Linear(input_dim, hidden_dim))
        self.modality = nn.Embedding(4, hidden_dim)
        self.position = nn.Embedding(max_events, hidden_dim)
        layer = nn.TransformerEncoderLayer(hidden_dim, 4, 4 * hidden_dim,
                                           batch_first=True, norm_first=True,
                                           dropout=0.1)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, features, mod, mask):
        positions = torch.arange(features.shape[1], device=features.device)
        safe_mod = mod.clamp(min=0, max=3)
        tokens = (self.input(features) + self.modality(safe_mod)
                  + self.position(positions)[None])
        encoded = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.output(encoded)


class WindowConflictRouter(nn.Module):
    """Set-level predictor of conflict presence, modality, and suffix fraction."""
    def __init__(self, input_dim, hidden_dim=128, layers=2, max_events=96):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim))
        self.modality = nn.Embedding(4, hidden_dim)
        self.position = nn.Embedding(max_events, hidden_dim)
        layer = nn.TransformerEncoderLayer(hidden_dim, 4, 4 * hidden_dim,
                                           batch_first=True, norm_first=True,
                                           dropout=.1)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.presence = nn.Linear(hidden_dim, 1)
        self.which_modality = nn.Linear(hidden_dim, 3)
        self.which_fraction = nn.Linear(hidden_dim, 4)

    def forward(self, features, mod, mask):
        positions = torch.arange(features.shape[1], device=features.device)
        tokens = (self.input(features) + self.modality(mod.clamp(0, 3))
                  + self.position(positions)[None])
        encoded = self.encoder(tokens, src_key_padding_mask=~mask)
        pooled = (encoded * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return (self.presence(pooled).squeeze(-1),
                self.which_modality(pooled), self.which_fraction(pooled))


def route_window_conflict(outputs, batch, threshold):
    presence, modality_logits, fraction_logits = outputs
    active = presence.sigmoid() >= threshold
    modality = modality_logits.argmax(-1)
    severity = fraction_logits.argmax(-1) + 1
    selected = torch.zeros_like(batch["mask"])
    fractions = batch["t"].new_tensor([.25, .5, .75, 1.])
    for row in torch.where(active)[0].tolist():
        start = batch["window_end"][row] * (1. - fractions[severity[row] - 1])
        selected[row] = (batch["mask"][row] & (batch["mod"][row] == modality[row])
                         & (batch["t"][row] >= start))
    return selected


def contextual_features(world, batch):
    """Align frozen belief-update features with the observation-only axis.

    The world model merges action tokens with observations and sorts the union
    by time.  Repair masks, however, index only the original observation axis.
    Select trace entries by their actual modality/mask before copying them back;
    a positional slice would shift every event following an inserted action.
    """
    _, traces = world.filter(batch, collect=True, collect_feat=True)
    input_dim = world.iv_head[0].in_features
    features = batch["t"].new_zeros(*batch["t"].shape, input_dim)
    if traces.get("feat"):
        values = torch.stack(traces["feat"], dim=1)
        modalities = torch.stack(traces["mod"], dim=1)
        valid = torch.stack(traces["mask"], dim=1) & (modalities < 3)
        for row in range(features.shape[0]):
            destinations = torch.where(batch["mask"][row])[0]
            observations = values[row, valid[row]]
            count = min(len(destinations), len(observations))
            features[row, destinations[:count]] = observations[:count]
    return features


def payload_features(world, batch):
    """Observation-only control: projected payload plus modality embedding."""
    features = batch["t"].new_zeros(
        *batch["t"].shape, world.cfg.D)
    names = ("video", "audio", "text")
    for mid, name in enumerate(names):
        selected = batch["mask"] & (batch["mod"] == mid)
        if selected.any():
            projected = (world.embed.proj[name](batch[f"emb_{name}"])
                         + world.embed.mod_emb.weight[mid])
            features = torch.where(selected.unsqueeze(-1), projected, features)
    return features


def features_for_router(world, batch, checkpoint):
    """Dispatch the declared router input; old checkpoints default to world state."""
    mode = checkpoint.get("feature_mode", "world")
    if mode == "world":
        return contextual_features(world, batch)
    if mode == "payload":
        return payload_features(world, batch)
    raise ValueError(f"unknown router feature_mode: {mode}")


def route_masks(logits, mask, threshold):
    probabilities = logits.softmax(-1)
    confidence, prediction = probabilities.max(-1)
    active = mask & (confidence >= threshold)
    return active & (prediction == 3), active & (prediction == 4)


def route_binary_masks(logits, mask, noise_threshold, conflict_threshold):
    probabilities = logits.sigmoid()
    noise = mask & (probabilities[..., 0] >= noise_threshold)
    conflict = mask & (probabilities[..., 1] >= conflict_threshold)
    both = noise & conflict
    prefer_conflict = probabilities[..., 1] > probabilities[..., 0]
    noise = noise & ~(both & prefer_conflict)
    conflict = conflict & ~(both & ~prefer_conflict)
    return noise, conflict


def route_conflict_suffix(logits, mod, mask, threshold, min_events=2):
    """Structured change-point decoder for single-modality conflict suffixes.

    A candidate suffix must be collectively confident; isolated high-scoring
    events cannot trigger a destructive last-trusted repair.
    """
    selected = torch.zeros_like(mask)
    probabilities = logits.sigmoid()
    for row in range(mask.shape[0]):
        best_score, best_suffix = float(threshold), None
        for mid in range(3):
            indices = torch.where(mask[row] & (mod[row] == mid))[0]
            if len(indices) < min_events:
                continue
            for start in range(1, len(indices)):
                suffix = indices[start:]
                if len(suffix) < min_events:
                    continue
                score = float(probabilities[row, suffix].mean())
                if score > best_score:
                    best_score, best_suffix = score, suffix
        if best_suffix is not None:
            selected[row, best_suffix] = True
    return selected


def route_similarity_suffix(batch, noise_mask, threshold, min_events=2,
                            noise_fraction=0.15):
    """Detect a distributional change in same-modality temporal continuity."""
    selected = torch.zeros_like(batch["mask"])
    names = ("video", "audio", "text")
    for row in range(batch["mask"].shape[0]):
        best_score, best_suffix = float(threshold), None
        for mid, name in enumerate(names):
            indices = torch.where(batch["mask"][row] & (batch["mod"][row] == mid))[0]
            if len(indices) < min_events + 1:
                continue
            if float(noise_mask[row, indices].float().mean()) >= noise_fraction:
                continue
            values = batch[f"emb_{name}"][row, indices]
            similarities = torch.nn.functional.cosine_similarity(values[1:], values[:-1], -1)
            discontinuity = 1.0 - similarities
            for start in range(1, len(indices) - min_events + 1):
                suffix = indices[start:]
                # Boundary jump plus within-suffix incoherence; both are large
                # for independently sampled foreign payloads.
                score = float(discontinuity[start - 1:].mean())
                if score > best_score:
                    best_score, best_suffix = score, suffix
        if best_suffix is not None:
            selected[row, best_suffix] = True
    return selected


def route_cosine_changepoint(batch, threshold, min_segment=2):
    """Route the strongest unsupervised payload-only suffix change point."""
    selected = torch.zeros_like(batch["mask"])
    names = ("video", "audio", "text")
    for row in range(batch["mask"].shape[0]):
        best_score, best_suffix = float(threshold), None
        for mid, name in enumerate(names):
            indices = torch.where(
                batch["mask"][row] & (batch["mod"][row] == mid))[0]
            if len(indices) < 2 * min_segment:
                continue
            values = torch.nn.functional.normalize(
                batch[f"emb_{name}"][row, indices], dim=-1)
            for start in range(min_segment, len(indices) - min_segment + 1):
                prefix = values[:start].mean(0)
                suffix = values[start:].mean(0)
                score = float(1.0 - torch.nn.functional.cosine_similarity(
                    prefix.unsqueeze(0), suffix.unsqueeze(0), dim=-1)[0])
                if score > best_score:
                    best_score, best_suffix = score, indices[start:]
        if best_suffix is not None:
            selected[row, best_suffix] = True
    return selected


def typed_conservative_repair(batch, noise_mask, conflict_mask,
                              noise_blend, conflict_blend):
    repaired = shrink_to_last_trusted(batch, conflict_mask, conflict_blend)
    return shrink_to_neighbors(repaired, noise_mask, noise_blend)
