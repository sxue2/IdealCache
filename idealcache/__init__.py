"""IdealCache: target-anchored cache schedules for Diffusion Transformers.

Model patches are imported on demand (``from idealcache import qwen`` or ``from idealcache import hunyuan``)
so that each script only needs the diffusers classes it uses.
"""

from . import schedules
from .cache import StepCache

__all__ = ["schedules", "StepCache"]
