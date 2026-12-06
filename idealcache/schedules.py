"""IdealCache schedules: which denoising steps run the full transformer.

A schedule is a list of node ids on the 50-node grid. Denoising step ``i`` (0 = first, noisiest)
runs in full when node ``MAX_NODE - i - 1`` is in the list; every other step reuses the residual
cached at the most recent full pass.
"""

from __future__ import annotations

from typing import Dict, List

NUM_INFERENCE_STEPS = 50
MAX_NODE = 50
DEFAULT_STEPS = 10

# All schedules are mean-graph paths (shortest path on the graph averaged over many prompts).

# Qwen-Image, text-to-image. B = 7, 9, 17: paper Table 3 (DrawBench); B = 7 is also the poster showcase.
T2I: Dict[int, List[int]] = {
    7: [49, 47, 42, 36, 29, 21, 11],
    9: [49, 47, 44, 40, 35, 29, 23, 15, 7],
    10: [49, 47, 44, 40, 36, 31, 26, 20, 14, 7],
    17: [49, 48, 46, 44, 42, 40, 38, 35, 32, 29, 26, 23, 19, 15, 11, 7, 3],
}

# Qwen-Image-Edit, image editing. B = 7, 9: paper Table 1 (GEdit-Bench); B = 10, 25: paper Table 2
# (FlowEdit); B = 10: paper Fig. 3; B = 7 is also the poster showcase.
EDIT: Dict[int, List[int]] = {
    7: [49, 47, 44, 38, 31, 22, 11],
    9: [49, 47, 44, 40, 35, 29, 22, 14, 7],
    10: [49, 47, 45, 42, 38, 33, 27, 20, 12, 5],
    25: [49, 48, 47, 46, 45, 44, 42, 40, 38, 36, 34, 32, 29, 26, 23, 20, 17, 14, 12, 9, 7, 5, 3, 1, 0],
}

# HunyuanVideo, text-to-video. B = 10, 14: paper Table 4 (VBench) and the poster showcase.
VIDEO: Dict[int, List[int]] = {
    10: [49, 48, 46, 42, 36, 30, 23, 16, 10, 5],
    14: [49, 48, 47, 45, 42, 37, 32, 27, 22, 17, 12, 8, 4, 1],
}


def full_step_mask(path: List[int], num_steps: int = NUM_INFERENCE_STEPS, max_node: int = MAX_NODE) -> List[bool]:
    """Per-step flags: True where the transformer runs in full."""
    return [(max_node - i - 1) in path for i in range(num_steps)]
