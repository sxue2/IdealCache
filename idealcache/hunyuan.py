"""IdealCache for HunyuanVideo (HunyuanVideoTransformer3DModel).

Adapted from LeMiCa (https://github.com/UnicomAI/LeMiCa, Apache-2.0); modified to use IdealCache
schedules and the shared StepCache.
"""

from __future__ import annotations

from typing import List

import torch
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from . import cache

# HunyuanVideo uses embedded guidance: one transformer call per step.
BRANCHES = ("cond",)
KEYS = ("hidden",)


def forward(
    self,
    hidden_states,
    timestep,
    encoder_hidden_states,
    encoder_attention_mask,
    pooled_projections,
    guidance=None,
    attention_kwargs=None,
    return_dict=True,
):
    """HunyuanVideoTransformer3DModel.forward that skips the transformer blocks on cached steps."""
    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    p, p_t = self.config.patch_size, self.config.patch_size_t
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p
    post_patch_width = width // p
    first_frame_num_tokens = 1 * post_patch_height * post_patch_width

    image_rotary_emb = self.rope(hidden_states)
    temb, token_replace_emb = self.time_text_embed(timestep, pooled_projections, guidance)
    hidden_states = self.x_embedder(hidden_states)
    encoder_hidden_states = self.context_embedder(encoder_hidden_states, timestep, encoder_attention_mask)

    latent_seq_len = hidden_states.shape[1]
    cond_seq_len = encoder_hidden_states.shape[1]
    seq_len = latent_seq_len + cond_seq_len
    attention_mask = torch.ones(batch_size, seq_len, device=hidden_states.device, dtype=torch.bool)
    eff_cond = encoder_attention_mask.sum(dim=1, dtype=torch.int)
    eff_seq = latent_seq_len + eff_cond
    idx = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
    attention_mask = attention_mask.masked_fill(idx >= eff_seq.unsqueeze(1), False)
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)

    run_full, residual = self.idealcache.advance()
    cached = None if run_full else cache.reuse(residual, hidden=hidden_states)
    if cached is not None:
        hidden_states = cached["hidden"]
    else:
        before = {"hidden": hidden_states}
        block_args = (temb, attention_mask, image_rotary_emb, token_replace_emb, first_frame_num_tokens)
        for block in list(self.transformer_blocks) + list(self.single_transformer_blocks):
            hidden_states, encoder_hidden_states = block(hidden_states, encoder_hidden_states, *block_args)
        cache.store(residual, before, {"hidden": hidden_states})

    hidden_states = self.norm_out(hidden_states, temb)
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states.reshape(
        batch_size, post_patch_num_frames, post_patch_height, post_patch_width, -1, p_t, p, p
    )
    hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
    hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if not return_dict:
        return (hidden_states,)
    return Transformer2DModelOutput(sample=hidden_states)


def enable(pipe, path: List[int]) -> cache.StepCache:
    return cache.enable(pipe, forward, path, BRANCHES, KEYS)


disable = cache.disable
