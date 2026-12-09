import math
import random

import numpy as np
import torch


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def time_features(t: torch.Tensor, dim: int = 32, max_period: float = 64.0):
    """Sinusoidal features for absolute time or time gaps (seconds).

    t: [...] -> [..., dim]. Periods are log-spaced in [0.1, max_period] so both
    sub-second jitter and multi-second gaps are resolvable.
    """
    half = dim // 2
    periods = torch.exp(
        torch.linspace(math.log(0.1), math.log(max_period), half, device=t.device)
    )
    ang = 2 * math.pi * t.unsqueeze(-1) / periods
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class SoftClamp(torch.nn.Module):
    """Map raw std head output into [min_std, max_std] smoothly.

    The -2 shift makes zero-init heads start at std ~0.24 rather than the
    sigmoid midpoint: with Z=128, a std-5 sample has norm ~56 and saturates
    GRU gates, which froze the dynamics (diagnosed 2026-07-11).
    """

    def __init__(self, min_std=0.01, max_std=2.0):
        super().__init__()
        self.min_std, self.max_std = min_std, max_std

    def forward(self, x):
        return self.min_std + (self.max_std - self.min_std) * torch.sigmoid(x - 2.0)


def gaussian_kl(mu1, std1, mu2, std2):
    """KL(N1||N2) per-dim summed over last dim."""
    v1, v2 = std1 ** 2, std2 ** 2
    return 0.5 * ((v1 / v2) + (mu2 - mu1) ** 2 / v2 - 1 + 2 * (torch.log(std2) - torch.log(std1))).sum(-1)


def sym_kl(mu1, std1, mu2, std2):
    return 0.5 * (gaussian_kl(mu1, std1, mu2, std2) + gaussian_kl(mu2, std2, mu1, std1))
