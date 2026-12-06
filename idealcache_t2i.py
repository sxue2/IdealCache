"""
IdealCache for text-to-image (Qwen-Image): B full transformer passes out of the standard 50 steps.

Usage:
  python idealcache_t2i.py --prompt "..." --output out.png                  # B = 10 (default)
  python idealcache_t2i.py --prompt "..." --output out.png --steps 7
  python idealcache_t2i.py --prompt "..." --output out.png --also-full50    # also run the 50-step pipeline, report speedup
"""

from __future__ import annotations

import argparse

import torch
from diffusers import QwenImagePipeline

from idealcache import qwen, runner, schedules

DEFAULT_MODEL = "Qwen/Qwen-Image"
POSITIVE_MAGIC = {"en": "Ultra HD, 4K, cinematic composition.", "zh": "超清，4K，电影级构图"}


def add_positive_magic(prompt: str) -> str:
    lang = "zh" if any("一" <= ch <= "鿿" for ch in prompt) else "en"
    return prompt + " " + POSITIVE_MAGIC[lang]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen-Image text-to-image with IdealCache (B full passes / 50 steps).")
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--output", type=str, required=True, help="Output image path.")
    runner.add_schedule_args(p, schedules.T2I, seed=42)
    p.add_argument("--width", type=int, default=1664)
    p.add_argument("--height", type=int, default=928)
    p.add_argument("--negative-prompt", type=str, default="")
    runner.add_runtime_args(p, DEFAULT_MODEL)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pipe = QwenImagePipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=None)

    inputs = dict(
        prompt=add_positive_magic(args.prompt),
        negative_prompt=args.negative_prompt,
        true_cfg_scale=4.0,
        width=args.width,
        height=args.height,
        num_inference_steps=schedules.NUM_INFERENCE_STEPS,
    )
    runner.run(
        args, pipe,
        cache_module=qwen, schedules=schedules.T2I, inputs=inputs,
        extract=lambda out: out.images[0],
        save=lambda image, path: image.save(path),
        kind="image",
    )


if __name__ == "__main__":
    main()
