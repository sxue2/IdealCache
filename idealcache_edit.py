"""
IdealCache for image editing (Qwen-Image-Edit): B full transformer passes out of the standard 50 steps.

Usage:
  python idealcache_edit.py --input-image in.png --prompt "..." --output out.png                  # B = 10 (default)
  python idealcache_edit.py --input-image in.png --prompt "..." --output out.png --steps 7
  python idealcache_edit.py --input-image in.png --prompt "..." --output out.png --also-full50    # also run the 50-step pipeline, report speedup
"""

from __future__ import annotations

import argparse

import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

from idealcache import qwen, runner, schedules

DEFAULT_MODEL = "Qwen/Qwen-Image-Edit"

# Inputs larger than this are downscaled first (same limits as the GEdit-Bench runs).
MAX_LONG_EDGE = 1800
MAX_PIXELS = 1_800_000


def load_input_image(path: str) -> Image.Image:
    image = Image.open(path).convert("RGB")
    w, h = image.size
    s = min(1.0, MAX_LONG_EDGE / max(w, h), (MAX_PIXELS / float(w * h)) ** 0.5)
    if s < 1.0:
        image = image.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
    return image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen-Image-Edit image editing with IdealCache (B full passes / 50 steps).")
    p.add_argument("--input-image", type=str, required=True)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--output", type=str, required=True, help="Output image path.")
    runner.add_schedule_args(p, schedules.EDIT, seed=0)
    runner.add_runtime_args(p, DEFAULT_MODEL)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pipe = QwenImageEditPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    pipe.vae.enable_tiling()
    pipe.to(args.device)
    pipe.set_progress_bar_config(disable=None)

    image = load_input_image(args.input_image)
    m = pipe.vae_scale_factor * 2
    inputs = dict(
        image=image,
        prompt=args.prompt,
        negative_prompt=" ",
        true_cfg_scale=4.0,
        width=image.width // m * m,
        height=image.height // m * m,
        num_inference_steps=schedules.NUM_INFERENCE_STEPS,
    )

    def save(result: Image.Image, path: str) -> None:
        # Save at the (possibly downscaled) input size.
        if result.size != image.size:
            result = result.resize(image.size, Image.Resampling.LANCZOS)
        result.save(path)

    runner.run(
        args, pipe,
        cache_module=qwen, schedules=schedules.EDIT, inputs=inputs,
        extract=lambda out: out.images[0],
        save=save,
        kind="image",
    )


if __name__ == "__main__":
    main()
