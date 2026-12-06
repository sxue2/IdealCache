"""Model-independent cache state and the patch / restore helpers."""

from __future__ import annotations

import types
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .schedules import full_step_mask


class StepCache:
    """Tracks the denoising step and holds the residuals cached at the last full pass.

    ``branches`` names the transformer calls made in one denoising step, in order
    (e.g. ``("positive", "negative")`` for true classifier-free guidance); each branch keeps
    its own residuals. ``keys`` names the residual tensors kept per branch.
    """

    def __init__(self, path: List[int], branches: Sequence[str], keys: Sequence[str]):
        self.path = list(path)
        self.full_steps = full_step_mask(self.path)
        self.branches = tuple(branches)
        self.keys = tuple(keys)
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.call = 0
        self.residuals: Dict[str, Dict[str, Optional[torch.Tensor]]] = {
            b: {k: None for k in self.keys} for b in self.branches
        }

    @property
    def full_passes(self) -> int:
        """Full transformer passes per generation (the first step always runs in full)."""
        return int(sum(self.full_steps)) + (0 if self.full_steps[0] else 1)

    def advance(self):
        """Call once per transformer call; returns (run_in_full, residuals_for_this_branch)."""
        if self.step == 0 and self.call == 0:  # a new generation starts: drop old residuals
            self.reset()
        run_full = self.full_steps[self.step]
        residual = self.residuals[self.branches[self.call]]
        self.call += 1
        if self.call == len(self.branches):
            self.call = 0
            self.step = (self.step + 1) % len(self.full_steps)
        return run_full, residual


def reuse(residual: Dict[str, Optional[torch.Tensor]], **current: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
    """``current + residual`` for every key, or None if no matching residual is cached yet."""
    for key, x in current.items():
        r = residual[key]
        if r is None or r.shape != x.shape:
            return None
    return {key: x + residual[key] for key, x in current.items()}


def store(residual: Dict[str, Optional[torch.Tensor]], before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor]) -> None:
    """Remember what the full transformer pass added to each tensor."""
    for key in before:
        residual[key] = after[key] - before[key]


def enable(pipe, forward: Callable, path: List[int], branches: Sequence[str], keys: Sequence[str]) -> StepCache:
    """Swap ``pipe.transformer.forward`` for ``forward`` driven by a fresh StepCache."""
    t = pipe.transformer
    if not hasattr(t, "_idealcache_original_forward"):
        t._idealcache_original_forward = t.forward
    t.idealcache = StepCache(path, branches, keys)
    t.forward = types.MethodType(forward, t)
    return t.idealcache


def disable(pipe) -> None:
    """Restore the original transformer forward."""
    t = pipe.transformer
    if hasattr(t, "_idealcache_original_forward"):
        t.forward = t._idealcache_original_forward
    t.idealcache = None
