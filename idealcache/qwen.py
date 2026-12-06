"""IdealCache for Qwen-Image and Qwen-Image-Edit (QwenImageTransformer2DModel).

Adapted from LeMiCa (https://github.com/UnicomAI/LeMiCa, Apache-2.0); modified to use IdealCache
schedules and the shared StepCache.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers

from . import cache

logger = logging.get_logger(__name__)

# True classifier-free guidance calls the transformer twice per step: positive, then negative prompt.
BRANCHES = ("positive", "negative")
KEYS = ("hidden", "encoder")


def forward(
    self,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor = None,
    encoder_hidden_states_mask: torch.Tensor = None,
    timestep: torch.LongTensor = None,
    img_shapes: Optional[List[Tuple[int, int, int]]] = None,
    txt_seq_lens: Optional[List[int]] = None,
    guidance: torch.Tensor = None,
    attention_kwargs: Optional[Dict] = None,
    return_dict: bool = True,
) -> Union[torch.Tensor, Transformer2DModelOutput]:
    """QwenImageTransformer2DModel.forward that skips the transformer blocks on cached steps."""
    if attention_kwargs is not None:
        attention_kwargs = attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
    else:
        lora_scale = 1.0
    if USE_PEFT_BACKEND:
        scale_lora_layers(self, lora_scale)
    elif attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
        logger.warning("Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective.")

    hidden_states = self.img_in(hidden_states)
    timestep = timestep.to(hidden_states.dtype)
    encoder_hidden_states = self.txt_norm(encoder_hidden_states)
    encoder_hidden_states = self.txt_in(encoder_hidden_states)
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = (
        self.time_text_embed(timestep, hidden_states)
        if guidance is None
        else self.time_text_embed(timestep, guidance, hidden_states)
    )
    image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)

    run_full, residual = self.idealcache.advance()
    cached = None if run_full else cache.reuse(residual, hidden=hidden_states, encoder=encoder_hidden_states)
    if cached is not None:
        hidden_states, encoder_hidden_states = cached["hidden"], cached["encoder"]
    else:
        before = {"hidden": hidden_states, "encoder": encoder_hidden_states}
        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
            )
        cache.store(residual, before, {"hidden": hidden_states, "encoder": encoder_hidden_states})

    hidden_states = self.norm_out(hidden_states, temb)
    output = self.proj_out(hidden_states)

    if USE_PEFT_BACKEND:
        unscale_lora_layers(self, lora_scale)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def enable(pipe, path: List[int]) -> cache.StepCache:
    return cache.enable(pipe, forward, path, BRANCHES, KEYS)


disable = cache.disable
