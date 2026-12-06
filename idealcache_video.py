"""
IdealCache for text-to-video (HunyuanVideo): B full transformer passes out of the standard 50 steps.

Usage:
  python idealcache_video.py --prompt "..." --output out.mp4                  # B = 10 (default)
  python idealcache_video.py --prompt "..." --output out.mp4 --steps 14
  python idealcache_video.py --prompt "..." --output out.mp4 --also-full50    # also run the 50-step pipeline, report speedup
"""

from __future__ import annotations

import argparse

import torch
from diffusers import HunyuanVideoPipeline
from diffusers.utils import export_to_video

from idealcache import hunyuan, runner, schedules

DEFAULT_MODEL = "hunyuanvideo-community/HunyuanVideo"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HunyuanVideo text-to-video with IdealCache (B full passes / 50 steps).")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--output", type=str, required=True, help="Output .mp4 path.")
    runner.add_schedule_args(p, schedules.VIDEO, seed=42)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--num-frames", type=int, default=61, help="(n - 1) must be divisible by 4.")
    p.add_argument("--guidance-scale", type=float, default=6.0)
    p.add_argument("--fps", type=int, default=15)
    runner.add_runtime_args(p, DEFAULT_MODEL)
    args = p.parse_args()
    if (args.num_frames - 1) % 4 != 0:
        p.error(f"--num-frames must satisfy (n - 1) % 4 == 0 (e.g. 61, 129); got {args.num_frames}")
    return args


def main() -> None:
    args = parse_args()
    pipe = HunyuanVideoPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipe.vae.enable_tiling()
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=None)

    inputs = dict(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        guidance_scale=args.guidance_scale,
        num_inference_steps=schedules.NUM_INFERENCE_STEPS,
    )
    runner.run(
        args, pipe,
        cache_module=hunyuan, schedules=schedules.VIDEO, inputs=inputs,
        extract=lambda out: out.frames[0] if isinstance(out.frames, list) else out.frames,
        save=lambda frames, path: export_to_video(frames, path, fps=args.fps),
        kind="video",
    )


if __name__ == "__main__":
    main()
