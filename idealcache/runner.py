"""Command-line plumbing shared by the three task scripts."""

from __future__ import annotations

import argparse
import os
import time
from typing import Callable, Dict, List

import torch

from .schedules import DEFAULT_STEPS, NUM_INFERENCE_STEPS


def add_schedule_args(p: argparse.ArgumentParser, schedules: Dict[int, List[int]], seed: int) -> None:
    p.add_argument("--steps", type=int, choices=sorted(schedules), default=DEFAULT_STEPS,
                   help="Number of full transformer passes B out of 50 steps (default: %(default)s).")
    p.add_argument("--seed", type=int, default=seed)


def add_runtime_args(p: argparse.ArgumentParser, default_model: str) -> None:
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--model-path", type=str, default=default_model, help="Hugging Face id or local folder.")
    p.add_argument("--also-full50", action="store_true", help="Also run the 50-step pipeline and report the speedup.")


def timed_call(pipe, inputs: dict, device: str, seed: int, extract: Callable):
    """Run the pipeline once with a fresh seeded generator; return (result, seconds)."""
    generator = torch.Generator(device=device).manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = pipe(**inputs, generator=generator)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return extract(out), time.perf_counter() - t0


def run(args, pipe, *, cache_module, schedules: Dict[int, List[int]], inputs: dict,
        extract: Callable, save: Callable, kind: str) -> None:
    """Cached generation, then (with --also-full50) the 50-step baseline and the speedup."""
    path = schedules[args.steps]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    state = cache_module.enable(pipe, path)
    print(f"IdealCache: B={args.steps}, {state.full_passes} full passes out of {NUM_INFERENCE_STEPS} steps, "
          f"path={path}", flush=True)
    result, t_cache = timed_call(pipe, inputs, args.device, args.seed, extract)
    cache_module.disable(pipe)
    save(result, args.output)
    print(f"IdealCache {kind} saved: {args.output}  ({t_cache:.2f} s)", flush=True)

    if args.also_full50:
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        result50, t_full = timed_call(pipe, inputs, args.device, args.seed, extract)
        root, ext = os.path.splitext(args.output)
        save(result50, f"{root}_full50{ext}")
        print(f"50-step {kind} saved: {root}_full50{ext}  ({t_full:.2f} s)", flush=True)
        print(f"Wall-clock speedup: {t_full / t_cache:.2f}x", flush=True)
