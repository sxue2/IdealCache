<<<<<<< HEAD
<div align="center">

# IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories

**NeurIPS 2026**

**Shang Xue**<sup>1\*</sup> · **Li Zhu**<sup>2\*</sup> · **Ping Chen**<sup>3†</sup>

<sup>1</sup>Independent Researcher, Santa Clara, CA &nbsp;&nbsp; <sup>2</sup>Independent Researcher, Mountain View, CA &nbsp;&nbsp; <sup>3</sup>University of Electronic Science and Technology of China

<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author

[![Paper](https://img.shields.io/badge/arXiv-2611.10340-b31b1b.svg)](https://arxiv.org/abs/2611.10340)
[![Poster](https://img.shields.io/badge/Poster-PDF-1f6feb.svg)](assets/IdealCache_poster.pdf)
[![Video](https://img.shields.io/badge/Video-4%20min-ff8a4c.svg)](assets/IdealCache_film_720p.mp4)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

<img src="assets/teaser.jpg" width="85%" alt="IdealCache outputs on Qwen-Image, Qwen-Image-Edit and HunyuanVideo">

</div>

## Introduction

**IdealCache** is a training-free framework that decides **when** a Diffusion Transformer should run in full and when it can reuse cached features.

Feature caching speeds up DiTs by reusing intermediate computations across denoising steps. Existing methods share a blind spot: they treat the standard 50-step denoising trajectory as the target, approximate its per-step states, and so inherit its output as an implicit quality ceiling. We argue that this target is arbitrary. What matters is the **ideal result**, not the intermediate path taken to reach it.

IdealCache anchors caching on **ideal trajectories** built from target results. It aggregates their geometry into a single graph and finds the best non-uniform schedule for a budget of **B** full transformer passes as a constrained shortest path on that graph. Without retraining, IdealCache reaches **6.35×** speedup on Qwen-Image, **5.84×** on Qwen-Image-Edit and **4.32×** on HunyuanVideo, with competitive or better quality. In image editing it can even beat the 50-step pipeline, because the source image itself is the target.

## 🔥 News

- **[2026.12]** Code, schedules, poster and video released. IdealCache is accepted at **NeurIPS 2026**.

## 🎬 Video

<div align="center">
<a href="assets/IdealCache_film_720p.mp4"><img src="assets/film_thumbnail.jpg" width="70%" alt="IdealCache video (click to play)"></a>
<br><sub>A 4-minute walkthrough of the problem, the method and the results. Click to play.</sub>
</div>

## Method

<div align="center">
<img src="assets/method.png" width="100%" alt="IdealCache method overview">
</div>

**Offline, once per model and budget**

1. **Reference trajectory.** Noise the target result $x_0^*$ to every timestep along the straight path $x_t^* = (1-t)\,x_0^* + t\,\epsilon$.
2. **Edge weights.** Run one full pass at step $t$, then reuse that cache down to step $k$. The distance between where the cached rollout lands and $x_k^*$ is the weight $w(k \to t)$.
3. **Mean graph.** Average the weights over $R$ runs into a DAG over $M = 50$ candidate timesteps.
4. **Shortest path.** Dynamic programming picks the minimum-weight path through exactly $B$ nodes, which is the schedule.

**Online, every generation.** The transformer runs in full only at the $B$ selected steps. At every other step it adds the residual cached at the most recent full pass. There is no training and no change to the model.

**One prompt is enough.** A schedule built from a single prompt ($R = 1$, about 80 s for a 50-node graph) transfers to the whole dataset and performs almost the same as a 1000-run mean graph (paper Table 5).

## Results

All speedups are wall-clock, relative to the 50-step pipeline on a single NVIDIA H800.

<div align="center">
<img src="assets/results.png" width="100%" alt="IdealCache results on text-to-image, image editing and text-to-video">
</div>

<details open>
<summary><b>Text-to-image · Qwen-Image · DrawBench</b> (paper Table 3)</summary>

| Method | Latency (s) ↓ | Wall-clock speedup ↑ | FLOPs speedup ↑ | ImageReward ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla, 50 steps | 46.54 | 1.00× | 1.00× | 1.2092 | – | – |
| HyCa (N=3) | 21.95 | 2.12× | 2.78× | 1.1914 | 0.763 | 0.247 |
| **IdealCache (B=17)** | **16.07** | **2.90×** | **2.93×** | 1.1767 | **0.830** | **0.213** |
| HyCa (N=6) | 13.41 | 3.47× | 5.00× | 1.1506 | 0.709 | 0.320 |
| **IdealCache (B=9)** | **8.98** | **5.18×** | **5.51×** | **1.1814** | **0.755** | 0.327 |
| HyCa (N=8) | 8.65 | 5.38× | 6.25× | 1.0419 | 0.600 | 0.433 |
| **IdealCache (B=7)** | **7.33** | **6.35×** | **7.07×** | **1.1068** | **0.666** | 0.457 |

</details>

<details open>
<summary><b>Image editing · Qwen-Image-Edit · GEdit-Bench</b> (paper Table 1)</summary>

| Method | Latency (s) ↓ | Wall-clock speedup ↑ | FLOPs speedup ↑ | EN SC ↑ | EN PQ ↑ | EN OS ↑ | CN OS ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla, 50 steps | 268.94 | 1.00× | 1.00× | 7.82 | 7.54 | 7.54 | 7.41 |
| HyCa (N=6) | 59.44 | 4.52× | 5.00× | 7.77 | 7.47 | 7.45 | 7.50 |
| **IdealCache (B=9)** | **56.62** | **4.75×** | **5.46×** | **7.86** | **7.59** | **7.62** | **7.52** |
| HyCa (N=8) | 48.30 | 5.57× | 6.24× | 7.80 | 7.36 | 7.42 | 7.44 |
| **IdealCache (B=7)** | **46.05** | **5.84×** | **6.98×** | **7.87** | **7.55** | **7.59** | **7.51** |

SC: semantic consistency, PQ: perceptual quality, OS: overall score. At B=9, IdealCache scores above the 50-step pipeline on GEdit-EN.

On FlowEdit (paper Table 2), background preservation (SSIM to the input image) is 0.687 at B=25 and 0.679 at B=10, versus 0.665 for 50 steps.

</details>

<details open>
<summary><b>Text-to-video · HunyuanVideo · VBench</b> (paper Table 4, 61 frames, 320×512)</summary>

| Method | Latency (s) ↓ | Wall-clock speedup ↑ | LPIPS ↓ | SSIM ↑ |
|---|---:|---:|---:|---:|
| Vanilla, 50 steps | 80.94 | 1.00× | – | – |
| TeaCache (l=0.33) | 26.03 | 3.11× | 0.363 | 0.651 |
| DiCache (δ=0.8) | 26.03 | 3.11× | 0.382 | 0.701 |
| **IdealCache (B=14)** | **24.97** | **3.24×** | **0.159** | **0.817** |
| TaylorSeer (N=7, O=1) | 24.07 | 3.36× | 0.480 | 0.595 |
| **IdealCache (B=10)** | **18.74** | **4.32×** | **0.206** | **0.760** |

LPIPS and SSIM are measured against the 50-step video.

</details>

Bold marks the better result within each speed tier. See the paper for the full tables, including FORA, ToCa, DuCa and step-reduction baselines.

## Gallery

<details open>
<summary><b>Text-to-image (B=7, 6.35× faster) and image editing (B=7, 5.84× faster)</b></summary>
<div align="center"><img src="assets/gallery_t2i_edit.jpg" width="100%"></div>
</details>

<details>
<summary><b>Image editing: input · 50-step pipeline · IdealCache (B=10, about 4.2× faster)</b></summary>
<div align="center"><img src="assets/gallery_edit_fig3.jpg" width="80%"></div>
</details>

<details>
<summary><b>Text-to-video: HunyuanVideo with IdealCache</b></summary>
<div align="center">
<img src="assets/gallery_video1.jpg" width="80%"><br><br>
<img src="assets/gallery_video2.jpg" width="80%">
</div>
</details>

## Poster

<div align="center"><a href="assets/IdealCache_poster.pdf"><img src="assets/poster.jpg" width="100%" alt="IdealCache NeurIPS 2026 poster"></a></div>

## Supported Models

| Task | Model | Script | `--steps` (B) |
|---|---|---|---|
| Text-to-image | [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | [`idealcache_t2i.py`](idealcache_t2i.py) | 7, 9, 10 (default), 17 |
| Image editing | [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) | [`idealcache_edit.py`](idealcache_edit.py) | 7, 9, 10 (default), 25 |
| Text-to-video | [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo) | [`idealcache_video.py`](idealcache_video.py) | 10 (default), 14 |

The three scripts share the small `idealcache/` package. All schedules are in [`idealcache/schedules.py`](idealcache/schedules.py), as node ids on the 50-step grid.

## Installation

```bash
git clone <this-repo-url> IdealCache
cd IdealCache
pip install -r requirements.txt
```

Install a [PyTorch](https://pytorch.org/get-started/locally/) build that matches your CUDA version first. The model weights download from Hugging Face on first use; to use a local copy, pass `--model-path /path/to/model`.

## Quick Start

**Text-to-image (Qwen-Image)**

```bash
python idealcache_t2i.py --prompt "A bald eagle soaring over a mountain valley at sunrise" --output eagle.png
python idealcache_t2i.py --prompt "..." --output out.png --steps 7
```

**Image editing (Qwen-Image-Edit)**

```bash
python idealcache_edit.py --input-image assets/examples/santa.jpg \
    --prompt "Change the man's gesture to raising his hands." --output santa_edit.png
python idealcache_edit.py --input-image in.png --prompt "..." --output out.png --steps 9
```

**Text-to-video (HunyuanVideo)**

```bash
python idealcache_video.py --prompt "A white horse galloping through shallow ocean waves at sunset" --output horse.mp4
python idealcache_video.py --prompt "..." --output out.mp4 --steps 14 --num-frames 129
```

**Compare with the 50-step pipeline.** Add `--also-full50` to any script. It also saves the 50-step result next to the output (`*_full50.*`) and prints the wall-clock speedup.

**Common options**

| Option | Meaning |
|---|---|
| `--steps` | Number of full transformer passes B out of 50 steps |
| `--seed` | Random seed (42 for text-to-image and video, 0 for editing) |
| `--device` | Torch device, default `cuda:0` |
| `--model-path` | Hugging Face id or local folder |
| `--also-full50` | Also run the 50-step pipeline and report the speedup |

Task-specific options: `--width`, `--height`, `--negative-prompt` (text-to-image); `--input-image` (editing); `--width`, `--height`, `--num-frames`, `--guidance-scale`, `--fps` (video).

## Finding a schedule

[`tools/calculate_mean_graph_and_shortest_path.py`](tools/calculate_mean_graph_and_shortest_path.py) averages a folder of per-prompt deviation graphs (NetworkX pickles) into a mean graph and returns the minimum-weight path through B nodes:

```bash
python tools/calculate_mean_graph_and_shortest_path.py --pkl-dir /path/to/graphs --k-internal-plus-2 12   # B = 10
python tools/calculate_mean_graph_and_shortest_path.py --pkl-dir /path/to/graphs --one-shot --k-internal-plus-2 11   # B = 9 from one random prompt
```

`--k-internal-plus-2` is B + 2 (the path includes a source and a sink node). Add the printed `path after [1:-1][::-1]` to the matching dictionary (`T2I`, `EDIT` or `VIDEO`) in `idealcache/schedules.py`; it then becomes a `--steps` choice. Only load pickles you trust.

## Repository Structure

```
IdealCache/
├── idealcache_t2i.py      # Qwen-Image text-to-image
├── idealcache_edit.py     # Qwen-Image-Edit image editing
├── idealcache_video.py    # HunyuanVideo text-to-video
├── idealcache/
│   ├── schedules.py       # B -> schedule for each task
│   ├── cache.py           # step tracking and residual cache, patch / restore
│   ├── qwen.py            # transformer patch for Qwen-Image and Qwen-Image-Edit
│   ├── hunyuan.py         # transformer patch for HunyuanVideo
│   └── runner.py          # shared command-line options and run loop
├── tools/
│   └── calculate_mean_graph_and_shortest_path.py
├── assets/                # figures, poster, video, example input
├── requirements.txt
└── LICENSE
```

## Acknowledgement

This repository builds on [Diffusers](https://github.com/huggingface/diffusers), [Qwen-Image](https://github.com/QwenLM/Qwen-Image) and [HunyuanVideo](https://github.com/Tencent/HunyuanVideo). The residual-caching forward in the scripts is adapted from [LeMiCa](https://github.com/UnicomAI/LeMiCa), which builds on [TeaCache](https://github.com/ali-vilab/TeaCache); IdealCache replaces the step schedule. The k-node shortest-path routine follows CoTj. We thank the authors for releasing their code.

## License

This project is released under the [Apache 2.0 License](LICENSE).

## 📖 Citation

If you find IdealCache useful, please cite:

```bibtex
@inproceedings{xue2026idealcache,
  title     = {IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories},
  author    = {Xue, Shang and Zhu, Li and Chen, Ping},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Contact

Shang Xue (shangxue.sdu@gmail.com), Li Zhu (lizhu2@alumni.cmu.edu), Ping Chen (redcping@gmail.com)
=======
# IdealCache
IdealCache: Rethinking Cache Scheduling in Diffusion Transformers via Ideal Trajectories
>>>>>>> db3a81da81f909d3a35667a371db5e69c4ef414c
