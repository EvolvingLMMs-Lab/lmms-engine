#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2026 The OpenBMB Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.nn.utils.parametrize as P
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

from .mrope_canvas import (
    CanvasImageSpec,
    CanvasStreamPositions,
    compute_llm_grid,
    uses_mrope_canvas,
)

logger = logging.getLogger(__name__)


def get_env_flag(name: str, default: bool) -> bool:
    """Read a 0/1-style environment flag. Unset or unparseable falls back to `default`."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _shared_batch_group():
    """Process group whose ranks must agree on every sampled token, or None when not parallel.

    Ranks of a tensor/expert parallel group hold the same batch; a token sampled
    differently on one of them makes the next forward shapes differ (a single text token
    on one rank, the TTS embedding slab on another), and the expert-parallel all_reduce
    that follows hangs on the mismatch.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return None
    return dist.group.WORLD if dist.get_world_size() > 1 else None


def _broadcast_sampled_token(token_id: torch.Tensor) -> torch.Tensor:
    """Make every rank of the shared-batch group take rank 0's sampled token."""
    group = _shared_batch_group()
    if group is None:
        return token_id
    dist.broadcast(token_id, src=0, group=group)
    return token_id


def _dc_full_indices(cache):
    """Indices of full-attention layers that currently hold key tensors."""
    return [i for i, layer in enumerate(cache.layers) if getattr(layer, "keys", None) is not None]


def _dc_first_key(cache):
    for i in _dc_full_indices(cache):
        return _dc_key(cache, i)
    return None


def _dc_has_kv(cache):
    k = _dc_first_key(cache) if hasattr(cache, "layers") else None
    return k is not None and k.numel() > 0


def _dc_seq_len(cache):
    """Number of cached tokens (full-attention seq length); hybrid-safe."""
    if not hasattr(cache, "layers"):
        return 0
    k = _dc_first_key(cache)
    if k is not None and k.numel() > 0:
        return int(k.shape[2])
    if hasattr(cache, "get_seq_length"):
        try:
            n = int(cache.get_seq_length())
            if n:
                return n
        except Exception:
            pass
    return 0


def _dc_key(cache, i):
    return cache.layers[i].keys


def _dc_value(cache, i):
    return cache.layers[i].values


def _dc_set_key(cache, i, tensor):
    cache.layers[i].keys = tensor


def _dc_set_value(cache, i, tensor):
    cache.layers[i].values = tensor


def torch_clone_recursive(obj):
    """Recursively clone nested containers of torch.Tensors.

    Supported container types: dict, list, tuple. Non-container non-Tensor
    objects are returned as-is.
    """
    if torch.is_tensor(obj):
        return obj.clone()
    elif isinstance(obj, dict):
        return {k: torch_clone_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [torch_clone_recursive(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(torch_clone_recursive(v) for v in obj)
    else:
        raise ValueError(f"Unsupported type: {type(obj)}")


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input for RoPE."""
    dim = x.shape[-1]
    x1 = x[..., : dim // 2]
    x2 = x[..., dim // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# tts
@dataclass
class TTSSamplingParams:
    top_p: float = 0.85
    min_p: float = 0.01
    top_k: int = 25
    repetition_penalty: float = 1.05
    temperature: float = 0.8
    win_size: int = 16
    tau_r: float = 0.1


class TTSStreamingGenerator:
    """
    Streaming generator for TTS that processes chunks and yields audio tokens in real-time.

    Supported attention types:
    - full_attention: Full attention, all tokens can attend to each other
    - sliding_window: Sliding window attention, KV cache is truncated to fixed size (token_window_size)
    - sliding_recompute: Sliding recompute, only keep previous chunk and recompute with current chunk
    - reindex: Keep first chunk as sink, reindex sliding window positions via RoPE rotation
    """

    def __init__(
        self,
        model,
        temperature: float,
        eos_token: Union[int, torch.Tensor],
        chunk_size: int = 25,  # s3tokenizer 1s = 25token
        first_chunk_extra: int = 0,  # extra tokens in the FIRST yielded batch (token2wav lookahead when no silence prefix is pre-inserted)
        tts_last_turn_tokens: torch.Tensor = None,
        logits_processors=None,
        logits_warpers=None,
    ):
        self.tts = model
        self.device = model.device
        self.temperature = torch.tensor([temperature], dtype=torch.float, device=self.device)
        self.eos_token = (
            torch.tensor(eos_token, device=self.device) if isinstance(eos_token, int) else eos_token.to(self.device)
        )

        self.num_vq = model.num_vq
        self.num_audio_tokens = model.num_audio_tokens
        self.recomputed_chunks = model.recomputed_chunks
        self.emb_code = model.emb_code
        self.head_code = model.head_code

        # Attention type and window sizes
        self.attention_type = model.attention_type  # "full_attention", "sliding_window", "sliding_recompute", "reindex"
        self.chunk_window_size = model.chunk_window_size  # chunk-level window for sliding_recompute (default 2)
        self.token_window_size = model.token_window_size  # token-level window for sliding_window/reindex (default 300)

        # RoPE config (for reindex mode)
        self.rope_theta = get_rope_theta(model.model.config)
        self.head_dim = model.model.config.hidden_size // model.model.config.num_attention_heads

        # Logits processors
        self.logits_processors = logits_processors if logits_processors is not None else []
        # Logits warpers (like TopP/TopK), separate from processors
        self.logits_warpers = logits_warpers if logits_warpers is not None else []

        # initialize state
        self.past_key_values = None
        self.text_start_pos = 0
        self.idx = -1  # start from -1, become 0 when first called
        self.all_conditions = []
        self.all_generated_tokens = []
        self.tts_last_turn_tokens = tts_last_turn_tokens
        self.spk_emb = None

        audio_bos = [self.tts.audio_bos_token_id]
        audio_bos = torch.Tensor(audio_bos).to(self.tts.emb_text.weight.device, dtype=torch.long)

        self.audio_bos_embeds = self.tts.emb_text(audio_bos).unsqueeze(0)
        self.text_eos_embed = self.tts.emb_text(
            torch.tensor(
                [self.tts.config.text_eos_token_id],
                device=self.tts.emb_text.weight.device,
                dtype=torch.long,
            )
        ).unsqueeze(0)

        # buffer related, used to fill up chunk_size and yield to outside
        self.chunk_size = chunk_size
        self.first_chunk_extra = first_chunk_extra
        self._first_yield_done = False
        self._token_buffer: List[torch.Tensor] = []

        # Chunk info tracking for sliding_recompute and reindex
        self._chunk_info: List[dict] = []
        self._total_seq_len = 0

        # Reindex mode: track sink (first chunk) length
        self._sink_kv_len = 0

    def _build_recompute_inputs(self, current_condition: torch.Tensor) -> torch.Tensor:
        """Build recompute inputs for sliding_recompute mode."""
        if len(self._chunk_info) == 0:
            return current_condition

        prev_chunk = self._chunk_info[-1]
        prev_condition = prev_chunk["condition"]
        prev_audio_tokens = prev_chunk["audio_tokens"]

        recompute_list = [prev_condition]
        if len(prev_audio_tokens) > 0:
            prev_audio_embeds = torch.cat([self.emb_code[0](tok) for tok in prev_audio_tokens], dim=1)
            recompute_list.append(prev_audio_embeds)

        recompute_list.append(current_condition)
        return torch.cat(recompute_list, dim=1)

    def _truncate_kv_cache_sliding_window(self):
        """Truncate KV cache for sliding_window mode."""
        if self.past_key_values is None:
            return

        current_kv_len = self.past_key_values.get_seq_length()

        if current_kv_len <= self.token_window_size:
            return

        for layer_idx in _dc_full_indices(self.past_key_values):
            key = _dc_key(self.past_key_values, layer_idx)[:, :, -self.token_window_size :, :].contiguous()
            value = _dc_value(self.past_key_values, layer_idx)[:, :, -self.token_window_size :, :].contiguous()
            _dc_set_key(self.past_key_values, layer_idx, key)
            _dc_set_value(self.past_key_values, layer_idx, value)

    @staticmethod
    def _apply_rope_rotation(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply RoPE rotation to tensor."""
        return x * cos + rotate_half(x) * sin

    def _compute_rope_cos_sin(self, positions: torch.Tensor, device: torch.device, dtype: torch.dtype):
        """Compute RoPE cos and sin for given positions."""
        dim_half = self.head_dim // 2
        freq_seq = torch.arange(0, dim_half, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (self.rope_theta ** (freq_seq / dim_half))

        # positions: [seq_len]
        angles = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [seq_len, dim_half]
        angles = torch.cat([angles, angles], dim=-1)  # [seq_len, head_dim]

        cos = angles.cos().to(dtype)
        sin = angles.sin().to(dtype)
        return cos, sin

    def _reindex_kv_cache(self):
        """
        Reindex KV cache for reindex mode:
        1. Keep first chunk as attention sink
        2. Keep last chunk
        3. Discard middle chunks
        4. Reindex the last chunk's key positions to be right after sink via RoPE rotation
        """
        if self.past_key_values is None or len(self._chunk_info) < 2:
            return

        # Get current KV cache length
        current_kv_len = self.past_key_values.get_seq_length()

        # Calculate sink length (first chunk)
        sink_len = self._chunk_info[0]["condition_len"] + self._chunk_info[0]["audio_token_count"]

        # Last chunk length
        last_chunk = self._chunk_info[-1]
        last_chunk_len = last_chunk["condition_len"] + last_chunk["audio_token_count"]

        keep_len = sink_len + last_chunk_len

        # Get device and dtype
        device = _dc_first_key(self.past_key_values).device
        dtype = _dc_first_key(self.past_key_values).dtype

        if current_kv_len <= keep_len:
            last_chunk_kv_len = current_kv_len - sink_len
            if last_chunk_kv_len <= 0:
                return
            self.text_start_pos = current_kv_len
            return

        # Step 1: Truncate KV cache - keep sink and last chunk (modify in place on
        # full-attention layers; linear-attention layers are left untouched).
        original_start_pos = current_kv_len - last_chunk_len
        new_start_pos = sink_len
        delta = new_start_pos - original_start_pos  # This is a scalar constant
        delta_positions = torch.full((last_chunk_len,), delta, dtype=torch.float32, device=device)

        # Compute rotation cos/sin
        cos, sin = self._compute_rope_cos_sin(delta_positions, device, dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
        sin = sin.unsqueeze(0).unsqueeze(0)

        for layer_idx in _dc_full_indices(self.past_key_values):
            key_full = _dc_key(self.past_key_values, layer_idx)
            value_full = _dc_value(self.past_key_values, layer_idx)

            # Extract sink and last chunk
            key_sink = key_full[:, :, :sink_len, :]
            value_sink = value_full[:, :, :sink_len, :]
            key_last = key_full[:, :, -last_chunk_len:, :]
            value_last = value_full[:, :, -last_chunk_len:, :]

            # Apply RoPE rotation to reindex key positions
            key_last_reindexed = self._apply_rope_rotation(key_last, cos, sin)

            # Concatenate sink and reindexed last chunk
            key = torch.cat([key_sink, key_last_reindexed], dim=2)
            value = torch.cat([value_sink, value_last], dim=2)

            _dc_set_key(self.past_key_values, layer_idx, key)
            _dc_set_value(self.past_key_values, layer_idx, value)

        # Update text_start_pos to reflect new positions
        self.text_start_pos = sink_len + last_chunk_len

    @torch.inference_mode()
    def generate_with_buffer(
        self,
        condition: torch.Tensor,
        text_finished: bool = False,
        max_new_token: int = 500,
        max_audio_tokens_per_text_token: int = 30,
        min_audio_tokens: int = 75,
    ):
        """input a condition embedding chunk, generate audio token each time,
        and accumulate to buffer, only yield when buffer satisfies chunk_size.

        Yields:
            torch.Tensor of shape [chunk_size] (2D: [1, chunk_size])
        """
        self.idx += 1
        self.device = self.tts.device

        # Length-proportional audio-token budget for THIS text chunk. Without it the
        # acoustic decoder can fail to sample EOS and run all the way to the flat
        # ``max_new_token`` (500 ≈ 20s at 25 tok/s), producing long stretches of
        # repeated single-syllable garbage (observed on short utterances). The spoken
        # audio:text ratio tops out around ~16 audio tokens/text token even on short
        # clips, so ~30/token plus a floor keeps a comfortable margin while bounding
        # runaways. ``condition`` here is still just the chunk's merged text embeds
        # (Text EOS / Audio BOS are appended below), so its length == #text tokens.
        num_chunk_text_tokens = condition.shape[1]
        audio_token_budget = max(min_audio_tokens, num_chunk_text_tokens * max_audio_tokens_per_text_token)
        effective_max_new_token = min(max_new_token, audio_token_budget)

        # if text finished, first concatenate Text EOS
        if text_finished:
            condition = torch.cat([condition, self.text_eos_embed], dim=1)

        # always concatenate Audio BOS
        condition = torch.cat([condition, self.audio_bos_embeds], dim=1).to(self.device)

        self.all_conditions.append(condition)

        # Initialize current chunk info
        current_chunk_info = {
            "condition_len": condition.shape[1],
            "audio_token_count": 0,
            "condition": condition.clone(),
            "audio_tokens": [],
        }

        # Handle different attention types
        if self.attention_type == "sliding_recompute" and self.idx >= 1:
            # sliding_recompute: discard KV cache, recompute with previous + current chunk
            self.past_key_values = None
            current_condition = self._build_recompute_inputs(condition)
            self.text_start_pos = 0
        elif self.attention_type == "reindex" and self.idx >= 1:
            # reindex: truncate KV cache keeping sink + last chunk, reindex positions via RoPE
            self._reindex_kv_cache()
            current_condition = condition
            # Always update text_start_pos based on actual KV cache length (like reference code)
            if self.past_key_values is not None:
                self.text_start_pos = self.past_key_values.get_seq_length()
        else:
            current_condition = condition

        condition_length = current_condition.shape[1]
        prefill_len = condition_length
        finished = torch.zeros(1, dtype=torch.bool, device=self.device)
        chunk_generated_tokens = []

        for t in range(effective_max_new_token):
            if t == 0:
                inputs_embeds = current_condition
                pos_ids = torch.arange(
                    self.text_start_pos,
                    self.text_start_pos + condition_length,
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)
            else:
                last = self.all_generated_tokens[-1]
                # last: [1,1], directly as code id
                inputs_embeds = self.emb_code[0](last)
                pos_ids = torch.tensor(
                    [self.text_start_pos + prefill_len + t - 1],
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)

            outputs = self.tts.model(
                position_ids=pos_ids,
                cache=self.past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=True,
            )
            hidden_states = outputs.last_hidden_state

            # Handle KV cache based on attention type
            if self.attention_type == "sliding_window":
                self.past_key_values = outputs.cache
                self._truncate_kv_cache_sliding_window()
            else:
                self.past_key_values = outputs.cache

            with P.cached():
                logits = torch.empty(
                    hidden_states.size(0),
                    hidden_states.size(1),
                    self.num_audio_tokens,
                    self.num_vq,
                    dtype=torch.float,
                    device=self.device,
                )
                for num_vq_iter in range(self.num_vq):
                    x: torch.Tensor = self.head_code[num_vq_iter](hidden_states)
                    logits[..., num_vq_iter] = x
                    del x

            del hidden_states

            logits = logits[:, -1].float()

            logits = logits.permute(0, 2, 1)
            logits = logits.reshape(-1, logits.size(2))

            logits /= self.temperature

            audio_bos = len(self.all_generated_tokens) == 0 and t == 0

            if not audio_bos:
                # use generated tokens (current chunk) as input for processor/warper (align with modeling_minicpmo)
                all_generated_tokens = torch.cat(self.all_generated_tokens, dim=1).to(self.device)  # [1, T]
                for processor in self.logits_processors:
                    logits = processor(all_generated_tokens, logits)

                for warper in self.logits_warpers:
                    logits = warper(all_generated_tokens, logits)
                del all_generated_tokens

            # sample next token (only use first codebook, same as generate)
            scores = F.softmax(logits, dim=-1)
            idx_next = _broadcast_sampled_token(torch.multinomial(scores, num_samples=1))  # [(B*num_vq), 1]
            next_id = idx_next.view(-1, self.num_vq)[:, 0:1]  # only take first codebook → [B, 1]
            del scores

            if next_id.eq(
                self.eos_token
            ).any():  # generated audio eos token, means this chunk is finished, no longer generate new tokens
                finished[:] = True
            else:  # eos token cannot be added to buffer, he does not speak.
                # convert next_id to correct shape [1, 1], no num_vq dimension
                if next_id.dim() == 0:  # if scalar
                    next_tok = next_id.unsqueeze(0).unsqueeze(0)  # [1, 1]
                elif next_id.dim() == 1:  # if 1D [1]
                    next_tok = next_id.unsqueeze(0)  # [1, 1]
                else:
                    next_tok = next_id

                self.all_generated_tokens.append(next_tok)
                chunk_generated_tokens.append(next_tok)

                # Update chunk info for sliding_recompute
                current_chunk_info["audio_tokens"].append(next_tok.clone())
                current_chunk_info["audio_token_count"] += 1

                self._token_buffer.append(next_tok)

            if len(self._token_buffer) == 0:
                # case 1: if last text chunk, yield None
                if text_finished:
                    yield torch.empty(1, 0, dtype=torch.long, device=self.device), True
                    break
                # case 2: if not last text chunk, break directly
                else:
                    break
            else:  # buffer has something
                # case 1: if buffer is larger/equal to chunk_size, yield out
                # (the first batch carries first_chunk_extra additional tokens so a
                # prefix-less token2wav consumer gets its lookahead without waiting
                # for the second batch)
                yield_size = self.chunk_size + (0 if self._first_yield_done else self.first_chunk_extra)
                if len(self._token_buffer) >= yield_size:
                    batch = torch.cat(self._token_buffer[:yield_size], dim=1)  # [1, yield_size]
                    yield batch, False  # → [1, yield_size]
                    # discard yielded part
                    self._token_buffer = self._token_buffer[yield_size:]
                    self._first_yield_done = True

                # case 2: if buffer is smaller than chunk_size
                else:
                    # if generation finished, and is the last text chunk, yield all remaining tokens, then break
                    if finished.all():
                        if text_finished:
                            batch = torch.cat(self._token_buffer, dim=1)  # [1, chunk_size]
                            yield batch, True  # → [1, chunk_size]
                            self._token_buffer = []
                            break
                        else:
                            # not the last text chunk, need to wait for next text chunk to fill up buffer, then this call ends
                            break
                    else:  # generation of this audio chunk is not finished, continue generating
                        continue
        else:
            # Loop ran to the budget without ever ``break``-ing, i.e. the acoustic
            # decoder never sampled EOS for this chunk. Audio is truncated here to
            # bound runaways; warn so it is visible in logs.
            logger.warning(
                "TTS streaming chunk hit audio-token budget (%d) without EOS "
                "(text_tokens=%d, text_finished=%s); truncating to avoid runaway.",
                effective_max_new_token,
                num_chunk_text_tokens,
                text_finished,
            )

        # Save current chunk info for sliding_recompute and reindex
        self._chunk_info.append(current_chunk_info)
        self._total_seq_len += condition.shape[1] + len(chunk_generated_tokens)

        # Update text_start_pos based on attention type
        if self.attention_type == "sliding_recompute":
            # sliding_recompute: will be reset at next chunk start, update normally here
            self.text_start_pos += prefill_len + len(chunk_generated_tokens)
        elif self.attention_type == "reindex":
            # reindex: position based on actual KV cache length (positions have been reindexed to be continuous)
            if self.past_key_values is not None:
                self.text_start_pos = self.past_key_values.get_seq_length()
            else:
                self.text_start_pos += condition.shape[1] + len(chunk_generated_tokens)
        else:
            self.text_start_pos += condition.shape[1] + len(chunk_generated_tokens)
        # note: remaining tokens in buffer will be kept, and accumulated next time


def get_kv_cache_length(cache) -> int:
    """Get the sequence length of a KV cache.

    Args:
        cache: DynamicCache or EncoderDecoderCache

    Returns:
        The number of tokens in the cache
    """
    if cache is None:
        return 0

    self_attention_cache = getattr(cache, "self_attention_cache", None)
    if self_attention_cache is not None:
        return _dc_seq_len(self_attention_cache)

    return _dc_seq_len(cache)


def get_rope_theta(config) -> float:
    rope_parameters = getattr(config, "rope_parameters", None)
    if rope_parameters is not None:
        return float(rope_parameters["rope_theta"])
    return float(config.rope_theta)


# stream decoder
def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float("inf")):
    logits = logits.clone()

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    # Top-p (nucleus) filtering
    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        # keep the first token that exceeds top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[0, indices_to_remove] = filter_value

    return logits


def _download_url_to_tempfile(url: str, suffix: str = "", timeout: int = 60) -> str:
    """
    Download a URL to a temporary file and return the path.

    Args:
        url: HTTP/HTTPS URL to download
        suffix: File suffix (e.g., ".jpg", ".wav", ".mp4")
        timeout: Download timeout in seconds

    Returns:
        Path to the downloaded temporary file
    """
    import tempfile

    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(response.content)
        return f.name


def _is_url(path: str) -> bool:
    return path.startswith(("http://", "https://"))


def normalize_content_item(item) -> Union[str, Any, List[Any]]:
    """Normalize structured content item to native format.

    Supports:
    - Native format: str, PIL.Image, np.ndarray (pass through)
    - OpenAI structured format:
        - {"type": "text", "text": "..."} -> str
        - {"type": "image_url", "image_url": {"url": "..."}} -> PIL.Image
        - {"type": "audio_url", "audio_url": {"url": "..."}} -> np.ndarray
        - {"type": "video_url", "video_url": {"url": "...", ...}} -> List[Image, ndarray, ...]

    URL formats supported:
        - Local file path: "/path/to/file.jpg"
        - HTTP/HTTPS URL: "https://example.com/image.jpg"

    Args:
        item: Content item to normalize

    Returns:
        Normalized item. For video_url, returns a tuple ("__video_contents__", list)
        that will be flattened by normalize_content().

    Raises:
        ValueError: If content type is unknown or unsupported
    """
    import os

    import numpy as np
    from PIL import Image

    if isinstance(item, str):
        return item
    if isinstance(item, Image.Image):
        return item
    if isinstance(item, np.ndarray):
        return item

    if isinstance(item, dict):
        item_type = item.get("type")

        if item_type == "text":
            return item.get("text", "")

        elif item_type == "image_url":
            image_url_obj = item.get("image_url", {})
            url = image_url_obj.get("url", "") if isinstance(image_url_obj, dict) else image_url_obj

            if _is_url(url):
                # Download to temp file
                temp_path = _download_url_to_tempfile(url, suffix=".jpg", timeout=30)
                img = Image.open(temp_path)
                os.unlink(temp_path)
                return img
            else:
                return Image.open(url)
        elif item_type == "audio_url":
            import librosa

            audio_url_obj = item.get("audio_url", {})
            url = audio_url_obj.get("url", "") if isinstance(audio_url_obj, dict) else audio_url_obj

            if _is_url(url):
                # Download to temp file
                temp_path = _download_url_to_tempfile(url, suffix=".wav", timeout=60)
                audio_np, _ = librosa.load(temp_path, sr=16000, mono=True)
                os.unlink(temp_path)
                return audio_np
            else:
                audio_np, _ = librosa.load(url, sr=16000, mono=True)
                return audio_np
        elif item_type == "video_url":
            # Video processing - returns a LIST of items (frames + audio segments)
            # Note: Unlike image_url/audio_url which return single items,
            # video_url returns a list that will be flattened into the content
            from importlib import import_module

            get_video_frame_audio_segments = import_module("minicpmo.utils").get_video_frame_audio_segments

            video_url_obj = item.get("video_url", {})
            if isinstance(video_url_obj, dict):
                video_url = video_url_obj.get("url", "")
                # Get optional parameters from video_url object (OpenAI style)
                stack_frames = video_url_obj.get("stack_frames", 1)
                use_ffmpeg = video_url_obj.get("use_ffmpeg", True)
                use_audio = video_url_obj.get("use_audio", True)
            else:
                video_url = video_url_obj
                stack_frames = 1
                use_ffmpeg = True
                use_audio = True

            # Handle HTTP/HTTPS URL - download to temp file
            temp_video_path = None
            if _is_url(video_url):
                temp_video_path = _download_url_to_tempfile(video_url, suffix=".mp4", timeout=120)
                video_path = temp_video_path
            else:
                video_path = video_url

            # Extract frames and audio segments
            video_frames, audio_segments, stacked_frames = get_video_frame_audio_segments(
                video_path, stack_frames=stack_frames, use_ffmpeg=use_ffmpeg, use_audio=use_audio
            )

            # Clean up temp file if downloaded
            if temp_video_path is not None:
                os.unlink(temp_video_path)

            # Build omni_contents (interleaved frames and audio, or frames only)
            omni_contents = []
            for i in range(len(video_frames)):
                omni_contents.append(video_frames[i])
                if use_audio and audio_segments is not None:
                    omni_contents.append(audio_segments[i])
                if stacked_frames is not None and i < len(stacked_frames) and stacked_frames[i] is not None:
                    omni_contents.append(stacked_frames[i])

            # Return as a special marker to be flattened later
            return "__video_contents__", omni_contents
        else:
            raise ValueError(f"Unknown content type: {item_type}")

    raise ValueError(f"Cannot normalize content item of type: {type(item)}")


def normalize_content(content) -> list:
    """Normalize message content to list of native items.

    Input formats:
    - str: "hello" -> ["hello"]
    - list of native items: [str, Image, np.ndarray] -> pass through with normalization
    - list of structured items: [{"type": "text", ...}] -> normalize each
    - video type: automatically expanded to omni_contents
    - mixed: works too

    Args:
        content: Message content in any supported format

    Returns:
        List of native items (str, PIL.Image, np.ndarray)

    Examples:
        >>> normalize_content("hello")
        ["hello"]

        >>> normalize_content([{"type": "text", "text": "hi"}])
        ["hi"]

        >>> normalize_content([{"type": "video", "video": "/path/to/video.mp4"}])
        [<PIL.Image>, <np.ndarray>, <PIL.Image>, <np.ndarray>, ...]
    """
    import numpy as np
    from PIL import Image

    if isinstance(content, str):
        return [content]

    if isinstance(content, list):
        result = []
        for item in content:
            normalized = normalize_content_item(item)
            # Handle video content (returns tuple with marker)
            if isinstance(normalized, tuple) and len(normalized) == 2 and normalized[0] == "__video_contents__":
                # Flatten video contents into result
                result.extend(normalized[1])
            else:
                result.append(normalized)
        return result

    # Single non-list item (Image or np.ndarray)
    if isinstance(content, (Image.Image, np.ndarray)):
        return [content]

    normalized = normalize_content_item(content)
    if isinstance(normalized, tuple) and len(normalized) == 2 and normalized[0] == "__video_contents__":
        return normalized[1]
    return [normalized]


class CustomRepetitionPenaltyLogitsProcessorRepeat:
    def __init__(self, penalty: float, max_input_ids: int, past_window: int):
        if not isinstance(penalty, float) or not (penalty > 0):
            raise ValueError(f"`penalty` has to be a strictly positive float, but is {penalty}")

        self.penalty = penalty
        self.max_input_ids = max_input_ids
        self.past_window = past_window

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.size(1) > self.past_window:
            input_ids = input_ids.narrow(1, -self.past_window, self.past_window)
        freq = F.one_hot(input_ids, scores.size(1)).sum(1)
        if freq.size(0) > self.max_input_ids:
            freq.narrow(0, self.max_input_ids, freq.size(0) - self.max_input_ids).zero_()
        alpha = torch.pow(self.penalty, freq)
        scores = scores.contiguous()
        inp = scores.multiply(alpha)
        oth = scores.divide(alpha)
        con = scores < 0
        out = torch.where(con, inp, oth)
        del inp, oth, scores, con, alpha
        return out


def gen_logits(num_code: int, top_p=0.7, top_k=20, repetition_penalty=1.0):
    logits_warpers = []

    if top_p is not None:
        logits_warpers.append(TopPLogitsWarper(top_p, min_tokens_to_keep=3))

    if top_k is not None:
        logits_warpers.append(TopKLogitsWarper(top_k, min_tokens_to_keep=3))

    logits_processors = []
    if repetition_penalty is not None and repetition_penalty != 1:
        logits_processors.append(CustomRepetitionPenaltyLogitsProcessorRepeat(repetition_penalty, num_code, 16))

    return logits_warpers, logits_processors


T2W_SILENCE_TOKEN = 4218
T2W_CHUNK_SIZE = 25


def get_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric %s=%r, using %s", name, raw, default)
        return default


@dataclass
class LSDecisionConfig:
    """Configuration of the listen/speak decision at the head of every <unit>.

    Resolved from the environment on every `prepare()` so a long-running server picks up a
    change between sessions. Every field can also be overridden per call through the
    corresponding `streaming_generate` keyword argument.

    Env vars:
        MINICPMO_LS_FIX             0 | 1                 (default 1)
            Master switch. 0 keeps the historical behaviour exactly: `listen_id` is the
            tokenizer eos, control tokens are fed to the text repetition penalty, that
            penalty divides regardless of sign, `listen_prob_scale` multiplies the logit,
            the chunk_eos pre-sample runs at the decision position, and <|listen|>/<|speak|>
            stay reachable inside the chunk. 1 enables the F1/F2/F3/F5/F6 fixes and lets the
            three knobs below take effect. `binary` mode implies 1.
        MINICPMO_LS_DECISION_MODE   "legacy" | "binary"   (default "binary")
            legacy: the decision token is drawn from the full 248k vocabulary with the text
                    sampling parameters, exactly as before.
            binary: the decision is taken by renormalising over {<|listen|>, <|speak|>} only
                    and comparing against MINICPMO_LS_SPEAK_THRESHOLD. This mirrors the
                    training objective, which supervises that position with those two labels
                    and nothing else. Text generation inside the chunk keeps sampling.
        MINICPMO_LS_SPEAK_THRESHOLD  float in (0, 1)      (default 0.3)
            Speak when P(speak | listen, speak) exceeds this. 0.5 is argmax/greedy. Training
            sees roughly one speak position per 55 listen positions and does not rebalance
            them, so the calibrated operating point is usually well below 0.5 for
            recall-oriented tasks such as proactive reminders. Sweep it offline on the
            p_speak values reported in the result dict.
        MINICPMO_LS_LOG_PROB         0 | 1                (default = MINICPMO_LS_FIX)
            Report `p_speak` in the streaming_generate result dict. One extra device sync per
            unit (i.e. per second of audio), negligible next to the forward pass. Safe to
            enable on its own: it only reads logits, it never changes the decision.
        MINICPMO_LS_STRICT_UNIT      0 | 1                (default = MINICPMO_LS_FIX)
            Enforce the two structural invariants that hold in every training sample:
            (a) <|chunk_eos|> is never the label at the decision position, so the un-truncated
                chunk_eos pre-sample is disabled there;
            (b) <|listen|>/<|speak|> only ever occur at the decision position, so both are
                masked out for the rest of the chunk. This also removes the path where a
                <|turn_eos|> mid-chunk re-enabled <|listen|> and the whole chunk was dropped.
    """

    fix_enabled: bool = True
    mode: str = "binary"
    speak_threshold: float = 0.3
    log_prob: bool = True
    strict_unit: bool = True

    @classmethod
    def from_env(cls) -> "LSDecisionConfig":
        fix_enabled = get_env_flag("MINICPMO_LS_FIX", True)
        mode = (os.environ.get("MINICPMO_LS_DECISION_MODE") or ("binary" if fix_enabled else "legacy")).strip().lower()
        if mode not in ("legacy", "binary"):
            logger.warning("Unknown MINICPMO_LS_DECISION_MODE=%r, falling back to 'binary'", mode)
            mode = "binary"
        if mode == "binary" and not fix_enabled:
            # binary reads logits[listen_id]; with the legacy id that is <|im_end|> and the
            # probability would be meaningless. Turning the master switch on is the only
            # coherent reading of "give me binary".
            logger.warning("MINICPMO_LS_DECISION_MODE=binary implies MINICPMO_LS_FIX=1; enabling it")
            fix_enabled = True
        threshold = get_env_float("MINICPMO_LS_SPEAK_THRESHOLD", 0.3)
        if not 0.0 < threshold < 1.0:
            logger.warning("MINICPMO_LS_SPEAK_THRESHOLD=%s out of (0, 1), clamping", threshold)
            threshold = min(max(threshold, 1e-6), 1.0 - 1e-6)
        return cls(
            fix_enabled=fix_enabled,
            mode=mode,
            speak_threshold=threshold,
            # Both default to the master switch, so MINICPMO_LS_FIX=0 alone is a faithful
            # replay of the original path, while each can still be flipped independently.
            log_prob=get_env_flag("MINICPMO_LS_LOG_PROB", fix_enabled),
            strict_unit=get_env_flag("MINICPMO_LS_STRICT_UNIT", fix_enabled),
        )


@dataclass(frozen=True)
class T2WFlushPolicy:
    silence_prefix: int = 3
    mel_flat_prefix: bool = True
    mel_flat_frames: int = 2
    seam_notch_half_ms: float = 30.0
    first_flush_min: Optional[int] = 10
    short_turn_pad_to: int = 8
    left_pad_non_final_to_1s: bool = True
    flush_empty_final_chunk: bool = True
    arm_mel_floor_mode: Literal["per_stream_call", "on_reset"] = "per_stream_call"


@dataclass
class VisionFeedResult:
    n_tokens: int
    audit_token_ids: List[int]
    schema_items: List[Any]
    logits: Optional[torch.Tensor] = None
    cost_process: float = 0.0
    cost_embed: float = 0.0
    cost_feed: float = 0.0
    geometry: Optional[Tuple[Any, ...]] = None


@dataclass
class AudioFeedResult:
    success: bool
    reason: str = ""
    n_tokens: int = 0
    embeds: Optional[torch.Tensor] = None
    cost_process: float = 0.0
    cost_embed: float = 0.0
    consumed_samples: int = 0


def resolve_model_device(model: Any, device: Optional[str] = None) -> str:
    if device is not None:
        return device
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        try:
            return str(next(params_fn()).device)
        except StopIteration:
            return "cuda"
    model_dev = getattr(model, "device", None)
    return str(model_dev) if model_dev is not None else "cpu"


def ensure_model_processor(model: Any) -> Tuple[Any, Any]:
    name_or_path = getattr(getattr(model, "config", None), "_name_or_path", "") or ""
    processor = getattr(model, "processor", None)
    tokenizer = getattr(processor, "tokenizer", None) if processor is not None else None

    if processor is None:
        if not name_or_path:
            raise RuntimeError(
                "model.processor is not initialized and model.config._name_or_path is empty; set it first via "
                "`model.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)`"
            )
        from .processing_minicpmo import MiniCPMOProcessor

        processor = MiniCPMOProcessor.from_pretrained(name_or_path, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None)

    if tokenizer is None:
        if not name_or_path:
            raise RuntimeError(
                "model.processor.tokenizer is not initialized and model.config._name_or_path is empty; initialize the tokenizer first"
            )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
        processor.tokenizer = tokenizer

    model.processor = processor
    return processor, tokenizer


def resolve_forbidden_token_ids(
    tokenizer: Any,
    *,
    allow_tts_pad: bool = False,
) -> List[int]:
    bad_token_ids = [tid for tid in getattr(tokenizer, "bad_token_ids", []) if tid is not None]
    if allow_tts_pad:
        return bad_token_ids
    tts_pad_id = tokenizer.convert_tokens_to_ids("<|tts_pad|>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if tts_pad_id is None or (unk_id is not None and tts_pad_id == unk_id):
        return bad_token_ids
    return [tts_pad_id] + bad_token_ids


class StreamDecoder:
    # Control tokens of the duplex protocol. They are emitted by the model but are
    # not part of the spoken text, so they must never be fed to the text repetition
    # penalty (see `decode`). Kept as token strings so a missing token in an older
    # tokenizer simply drops out instead of raising.
    DUPLEX_CONTROL_TOKENS = (
        "<|listen|>",
        "<|speak|>",
        "<|tts_bos|>",
        "<|tts_eos|>",
        "<|tts_pad|>",
        "<|chunk_eos|>",
        "<|chunk_tts_eos|>",
        "<|turn_eos|>",
        "<|interrupt|>",
        "<|draft|>",
        "<|spk_bos|>",
        "<unit>",
        "</unit>",
        # omni-agent slot protocol. Structural boundaries, never spoken text. Absent
        # from a 248144-entry tokenizer, in which case they drop out below.
        "<user_video_slot>",
        "</user_video_slot>",
        "<user_audio_slot>",
        "</user_audio_slot>",
        "<ai_spoken_slot>",
        "</ai_spoken_slot>",
    )

    def __init__(self, llm, tokenizer, special_token_ids=None, forbidden_token_ids=None, fix_enabled=None):
        self.m = llm
        self.tokenizer = tokenizer

        self.chunk_eos_id = self.tokenizer.convert_tokens_to_ids("<|chunk_eos|>")
        self.chunk_tts_eos_id = self.tokenizer.convert_tokens_to_ids("<|chunk_tts_eos|>")
        self.turn_eos_id = self.tokenizer.convert_tokens_to_ids("<|turn_eos|>")
        self.speak_id = self.tokenizer.convert_tokens_to_ids("<|speak|>")

        unk_id = getattr(self.tokenizer, "unk_token_id", None)

        # `<|listen|>` is what training supervises at the decision position. The original
        # code used `tokenizer.eos_token_id` (i.e. <|im_end|>), so both `listen_prob_scale`
        # and `listen_top_k` operated on an unrelated token, and `listen_top_k` would emit
        # <|im_end|> — not a chunk terminator, hence forwarded to TTS as if it were text.
        # Both ids are kept so MINICPMO_LS_FIX=0 reproduces the original behaviour exactly.
        self.legacy_listen_id = self.tokenizer.eos_token_id
        fixed_listen_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
        if fixed_listen_id is None or (unk_id is not None and fixed_listen_id == unk_id):
            logger.warning("StreamDecoder: <|listen|> not found in tokenizer, falling back to eos_token_id")
            fixed_listen_id = self.legacy_listen_id
            self.ls_decision_available = False
        else:
            self.ls_decision_available = self.speak_id is not None and (unk_id is None or self.speak_id != unk_id)
        self.fixed_listen_id = fixed_listen_id

        # The duplex control-token set. The original code defaulted `special_token_ids` to
        # an empty list, so every control token the model emitted was appended to
        # `generated_tokens` and then hit by the text repetition penalty.
        default_control_ids = []
        for token in self.DUPLEX_CONTROL_TOKENS:
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and (unk_id is None or token_id != unk_id):
                default_control_ids.append(token_id)
        self.default_control_token_ids = default_control_ids

        # `special_token_ids=None` means "let the fix flag decide"; an explicit list always
        # wins, so a caller can pin the behaviour regardless of the environment.
        self._explicit_special_token_ids = None if special_token_ids is None else list(special_token_ids)
        self.set_fix_enabled(get_env_flag("MINICPMO_LS_FIX", True) if fix_enabled is None else bool(fix_enabled))

        if forbidden_token_ids is None:
            self.forbidden_token_ids = []
        elif isinstance(forbidden_token_ids, int):
            self.forbidden_token_ids = [forbidden_token_ids]
        else:
            # copy: appending chunk_eos below used to mutate the caller's list in place,
            # so re-constructing a StreamDecoder kept growing `model.forbidden_token_ids`.
            self.forbidden_token_ids = list(forbidden_token_ids)
        if self.chunk_eos_id not in self.forbidden_token_ids:
            self.forbidden_token_ids.append(self.chunk_eos_id)

        assert isinstance(self.forbidden_token_ids, list)

        self.cache = None
        self.context = ""
        self.generated_tokens = []  # track generated tokens
        self.generated_special_tokens = []  # track generated special tokens
        self.canvas_enabled = uses_mrope_canvas(getattr(getattr(self.m, "config", None), "mrope_mode", None))
        self._canvas_positions = CanvasStreamPositions()
        self.reset()
        self.embeds = None
        self.system_embeds = None

    def set_fix_enabled(self, enabled: bool):
        """Switch the listen/speak decision path between legacy and fixed behaviour.

        `enabled=False` (what MINICPMO_LS_FIX=0 selects) reproduces the original decoder bit for
        bit: `listen_id` is the tokenizer eos, control tokens are allowed into
        `generated_tokens`, the repetition penalty divides regardless of sign, and
        `listen_prob_scale` multiplies the logit. `enabled=True` (the default) turns on
        F1/F2/F3/F6.

        Callable at runtime so a single process can sweep both settings without reloading
        the model — the flags below are read fresh on every `decode()`.
        """
        self.fix_enabled = bool(enabled)
        self.listen_id = self.fixed_listen_id if self.fix_enabled else self.legacy_listen_id
        if self._explicit_special_token_ids is not None:
            self.special_token_ids = list(self._explicit_special_token_ids)
        else:
            self.special_token_ids = list(self.default_control_token_ids) if self.fix_enabled else []
        return self.fix_enabled

    def reset(self):
        self.context = ""
        self.cache = None
        self.generated_tokens = []
        self.generated_special_tokens = []
        self.embeds = None
        self.system_embeds = None
        llm_runner = getattr(self.m, "_llm_runner", None)
        if llm_runner is not None:
            llm_runner.reset()

        if hasattr(self, "_canvas_positions"):
            self._canvas_positions.reset()

    def get_cache_length(self) -> int:
        llm_runner = getattr(self.m, "_llm_runner", None)
        if llm_runner is not None:
            return int(llm_runner.get_seq_length())
        if self.cache is None:
            return 0
        return _dc_seq_len(self.cache)

    def get_context(self):
        return self.context

    def embed_token(self, tid):
        if isinstance(tid, int):
            tid = torch.tensor([tid], device=self.m.device)
        return self.m.model.embed_tokens(tid)

    def embed_tokens(self, token_ids: List[int]) -> torch.Tensor:
        """batch embed multiple tokens

        Args:
            token_ids: list of token ids

        Returns:
            embeddings tensor [L, H]
        """
        if not token_ids:
            return torch.empty(0, self.m.config.hidden_size, device=self.m.device)
        tids = torch.tensor(token_ids, device=self.m.device)
        return self.m.model.embed_tokens(tids)

    @torch.no_grad()
    def feed(self, embeds: torch.Tensor, return_logits: bool = False, canvas_position_ids=None):
        """
        embeds : [L, H]   —— new embedding sequence fed into model at once

        When ``config.mrope_mode == "canvas"``, positions are ``[text, T, H, W]``
        from the running canvas cursor, not from the KV length.
        """
        L = embeds.size(0)
        device = embeds.device

        if self.canvas_enabled:
            block = canvas_position_ids if canvas_position_ids is not None else self._canvas_positions.text(L)
            pos_ids = block.to(device=device, dtype=torch.long)
        else:
            past_len = self.get_cache_length()
            pos_ids = torch.arange(past_len, past_len + L, device=device).unsqueeze(0)  # [1, L]

        llm_runner = getattr(self.m, "_llm_runner", None)
        if llm_runner is not None:
            if L == 1:
                hidden = llm_runner.decode(embeds.unsqueeze(0), position_ids=pos_ids)
            else:
                hidden = llm_runner.prefill(embeds.unsqueeze(0), position_ids=pos_ids)
            self.cache = llm_runner.cache
            if return_logits:
                logits = self.m.lm_head(hidden[:, -1:])[:, -1]
                return logits, hidden
            return

        out = self.m(
            inputs_embeds=embeds.unsqueeze(0),  # [1, L, H]
            position_ids=pos_ids,
            cache=self.cache,
            # use_cache = True,
            return_dict=True,
            output_hidden_states=True,
            # attention_mask=attention_mask
        )
        self.cache = out.cache

        if return_logits:
            logits = self.m.lm_head(out.hidden_states[-1][:, -1:])[:, -1]  # [1, vocab]
            return logits, out.hidden_states[-1]

    @torch.no_grad()
    def feed_image_group(self, embeds: torch.Tensor, spec, return_logits: bool = False):
        """Feed one complete image group with canvas H/W. Falls back to ``feed`` when canvas is off."""
        if not self.canvas_enabled:
            return self.feed(embeds, return_logits=return_logits)

        if embeds.size(0) != spec.num_tokens:
            raise ValueError(
                f"image group embeds have {embeds.size(0)} tokens but spec describes "
                f"{spec.num_tokens}; canvas positions would be misaligned"
            )
        block = self._canvas_positions.image(spec)
        return self.feed(
            embeds,
            return_logits=return_logits,
            canvas_position_ids=block,
        )

    @torch.no_grad()
    def decode(
        self,
        logits,
        mode: Literal["sampling", "greedy"] = "sampling",
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        listen_top_k=None,
        listen_prob_scale=1.0,
        text_repetition_penalty=1.05,
        text_repetition_window_size=512,
        extra_forbidden_token_ids=None,
        allow_chunk_eos_presample=True,
    ):
        """
        Args:
            logits:
            mode: sampling or greedy
            temperature:
            top_k:
            top_p:
            listen_top_k: force listen_id to be in top-k to keep
            listen_prob_scale: multiplier on the listen probability (<1 decreases, >1 increases).
                Applied as an additive log-shift on the logit so the sign of the logit does not
                flip the direction of the adjustment.
            text_repetition_penalty: repetition penalty coefficient, >1.0 means decrease repetition, <1.0 means increase repetition
            text_repetition_window_size: repetition penalty window size
            extra_forbidden_token_ids: extra token ids masked out for this step only. Used by the
                caller to forbid <|listen|>/<|speak|> at non-decision positions, where training
                never places them.
            allow_chunk_eos_presample: whether the un-truncated chunk_eos pre-sample below may run.
                Must be False at the listen/speak decision position: training never labels that
                position with <|chunk_eos|>, so a hit there is pure out-of-distribution noise.

        Sampling strategy:
            1. first sample all tokens with original logits (apply temperature)
            2. if sampled chunk_eos, return directly (keep the original model's decision of when to stop)
            3. if not sampled chunk_eos, mask it (set logit to -inf), continue sampling text tokens
            4. apply repetition penalty, top-k, top-p, etc. to the text tokens for the final sampling
        """

        logits = logits.clone()

        if extra_forbidden_token_ids:
            logits[:, list(extra_forbidden_token_ids)] = float("-inf")

        # 0. independently check chunk_eos before sampling
        eos_id = self.chunk_eos_id

        with torch.no_grad():
            if allow_chunk_eos_presample:
                if mode == "greedy":
                    sampled_token = torch.argmax(logits[0]).item()
                else:
                    original_probs = F.softmax(logits[0], dim=-1)
                    sampled_token = _broadcast_sampled_token(torch.multinomial(original_probs, num_samples=1)).item()

                # if sampled chunk_eos, return directly
                if sampled_token == eos_id:
                    next_token_id = torch.tensor([eos_id], device=logits.device)

                    return next_token_id

        # if not sampled chunk_eos, set its logit to -inf
        if self.forbidden_token_ids:
            logits[:, self.forbidden_token_ids] = float("-inf")

        # 1. apply repetition penalty
        if text_repetition_penalty != 1.0 and len(self.generated_tokens) > 0:
            # get recent tokens (within window size) considering special tokens and normal tokens
            recent_tokens = self.generated_tokens[-text_repetition_window_size:]

            # make it unique
            recent_tokens = list(set(recent_tokens))

            # apply penalty to repeated tokens.
            # Sign-safe form (same as HF `RepetitionPenaltyLogitsProcessor`): dividing a
            # negative logit by a penalty > 1 *raises* it, which inverts the intent and, on
            # the control tokens, systematically flattened the listen/speak margin. The
            # legacy `/=` branch is kept so MINICPMO_LS_FIX=0 is bit-identical to the
            # original decoder.
            for token_id in recent_tokens:
                if token_id < logits.size(-1):  # ensure token_id is in vocabulary range
                    if self.fix_enabled:
                        logit = logits[0, token_id]
                        logits[0, token_id] = torch.where(
                            logit > 0, logit / text_repetition_penalty, logit * text_repetition_penalty
                        )
                    elif text_repetition_penalty > 1.0:
                        logits[0, token_id] /= text_repetition_penalty
                    else:
                        logits[0, token_id] *= 1.0 / text_repetition_penalty

        if listen_prob_scale != 1.0:  # modify listen token logit separately
            if self.fix_enabled:
                # Additive in log space: p(listen) is scaled by `listen_prob_scale` regardless
                # of the sign of the logit. The legacy `*=` moved negative logits the wrong way.
                logits[0, self.listen_id] += math.log(listen_prob_scale)
            else:
                logits[0, self.listen_id] *= listen_prob_scale

        if listen_top_k is not None:
            # Guarded: this used to run unconditionally, costing a full-vocab comparison plus a
            # device sync on every decoded token even though `listen_top_k` is normally None.
            listen_rank = (logits[0] > logits[0, self.listen_id]).sum().item()

            if listen_rank < listen_top_k:  # listen_id is in top-k, return directly
                next_token_id = torch.tensor([self.listen_id], device=logits.device)
                # Under the legacy path `listen_id` is <|im_end|>, whose decoded string is not
                # "<|listen|>", so the original appended it to the context verbatim. Preserved
                # so MINICPMO_LS_FIX=0 stays faithful even on this normally-unused branch.
                next_token_str = self.tokenizer.decode(next_token_id)
                if next_token_str == "<|listen|>":
                    self.context += " "
                else:
                    self.context += next_token_str

                return next_token_id

        if mode == "greedy":
            next_token_id = torch.argmax(logits, dim=-1)
        elif mode == "sampling":
            logits = logits / temperature
            logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(logits, dim=-1)
            next_token_id = _broadcast_sampled_token(torch.multinomial(probs, num_samples=1).squeeze(1))
        else:
            raise ValueError(f"Unsupported decode mode: {mode}")

        if next_token_id.item() not in self.special_token_ids:
            self.generated_tokens.append(next_token_id.item())
        else:
            self.generated_special_tokens.append(next_token_id.item())

        return next_token_id

    @torch.no_grad()
    def speak_probability(self, logits) -> float:
        """P(speak | listen, speak) at a listen/speak decision position.

        Training (`ls_handler_v2.convert_to_explicit_ls` + `build_target`) supervises the
        position right after the last <audio> of a <unit> with exactly one of two labels,
        <|listen|> or <|speak|>. Renormalising over just those two logits reproduces the
        binary margin the loss was computed on, instead of reading the decision off a
        248k-way softmax that has been reshaped by temperature, top-p and repetition
        penalty. Returns a plain float so callers can log it and sweep a threshold offline.

        Always reads `fixed_listen_id`, never the legacy eos alias, so the number stays
        meaningful (and comparable) even when MINICPMO_LS_FIX=0 is replaying the old path.
        """
        pair = torch.stack([logits[0, self.fixed_listen_id], logits[0, self.speak_id]]).float()
        return torch.softmax(pair, dim=-1)[1].item()


def build_stream_decoder(
    model: Any,
    tokenizer: Any,
    *,
    forbidden_token_ids: Optional[Sequence[int]] = None,
) -> StreamDecoder:
    filtered = None if forbidden_token_ids is None else [tid for tid in forbidden_token_ids if tid is not None]
    return StreamDecoder(
        llm=model.llm,
        tokenizer=tokenizer,
        forbidden_token_ids=filtered,
    )


def ensure_llm_vocab_size(
    model: Any,
    required: int,
    *,
    allow_resize: bool,
) -> Dict[str, Any]:
    llm = model.llm
    current = int(llm.get_input_embeddings().weight.shape[0])
    head = llm.get_output_embeddings()
    head_rows = int(head.weight.shape[0]) if head is not None else 0
    info: Dict[str, Any] = {
        "old_vocab": current,
        "new_vocab": current,
        "resized": False,
        "need": required,
    }
    if min(current, head_rows) >= required:
        return info
    if not allow_resize:
        raise ValueError(
            f"FC requires trained embedding and lm_head rows >= {required}; "
            f"checkpoint has embedding={current}, lm_head={head_rows}. "
            "Load the FC checkpoint; random resize is prohibited."
        )
    target = max(current, head_rows, required)
    llm.resize_token_embeddings(target)
    new_size = int(llm.get_input_embeddings().weight.shape[0])
    new_head = llm.get_output_embeddings()
    new_head_rows = int(new_head.weight.shape[0]) if new_head is not None else 0
    if min(new_size, new_head_rows) < required:
        raise ValueError(
            f"resize_token_embeddings did not satisfy required rows >= {required}; "
            f"got embedding={new_size}, lm_head={new_head_rows}."
        )
    info.update(new_vocab=new_size, resized=True)
    logger.warning(
        "[FcDuplex] resized token embeddings %d -> %d to satisfy SDK O5 required size "
        "(max special id + 1). Newly added random embedding/lm_head rows are "
        "smoke-test-only and MUST NOT be used for FC quality evaluation.",
        current,
        new_size,
    )
    return info


def init_duplex_t2w_state(host: Any, *, reset_cache: bool = True) -> None:
    host.tts_text_start_pos = 0
    host.tts_past_key_values = None
    host.token2wav_buffer = []
    host._pending_first_flush = False
    host.token2wav_turn_flushed = False
    host._t2w_prefix_floor_left = 0
    host._token2wav_stream_armed = False
    if reset_cache:
        host.token2wav_initialized = False
        host._token2wav_prompt_wav_path = None
        host._token2wav_tokenizer_ref = None
        host.flow_cache_base = None
        host.hift_cache_base = None
        host.pre_lookahead = 0
    model = getattr(host, "model", None)
    if model is not None:
        release_token2wav_stream(model)


def t2w_floor_budget(silence_prefix: int, mel_flat_prefix: bool, mel_flat_frames: int) -> int:
    if not mel_flat_prefix:
        return 0
    return min(mel_flat_frames or 2 * silence_prefix, 2 * silence_prefix)


def t2w_notch_spec(
    silence_prefix: int,
    seam_notch_half_ms: float,
    *,
    validate: bool = False,
) -> Optional[Tuple[int, float]]:
    if silence_prefix <= 0 or seam_notch_half_ms <= 0:
        return None
    if validate:
        prefix_ms = silence_prefix * 40.0
        if seam_notch_half_ms > prefix_ms:
            raise ValueError(
                f"t2w_seam_notch_half_ms ({seam_notch_half_ms}) must not exceed the "
                f"silence prefix ({silence_prefix} tokens = {prefix_ms:g} ms)"
            )
    return (2 * silence_prefix, seam_notch_half_ms * 24.0 / 480.0)


def validate_t2w_params(policy: T2WFlushPolicy, *, pre_lookahead: Optional[int] = None) -> None:
    if policy.mel_flat_frames < 0 or policy.seam_notch_half_ms < 0:
        raise ValueError(
            f"t2w_mel_flat_frames ({policy.mel_flat_frames}) and t2w_seam_notch_half_ms "
            f"({policy.seam_notch_half_ms}) must be >= 0"
        )
    if policy.silence_prefix < 0 or policy.short_turn_pad_to < 0:
        raise ValueError(
            f"t2w_silence_prefix ({policy.silence_prefix}) and t2w_short_turn_pad_to "
            f"({policy.short_turn_pad_to}) must be >= 0"
        )
    prefix_ms = policy.silence_prefix * 40.0
    if policy.silence_prefix and policy.seam_notch_half_ms > prefix_ms:
        raise ValueError(
            f"t2w_seam_notch_half_ms ({policy.seam_notch_half_ms}) must not exceed the "
            f"silence prefix ({policy.silence_prefix} tokens = {prefix_ms:g} ms)"
        )
    if policy.first_flush_min is not None and pre_lookahead is not None and policy.first_flush_min <= pre_lookahead:
        raise ValueError(
            f"t2w_first_flush_min ({policy.first_flush_min}) must be > the token2wav " f"lookahead ({pre_lookahead})"
        )


def init_tts_sampling_objects(
    model: Any,
    *,
    repetition_penalty: float,
    device: str,
) -> Tuple[Any, Optional[torch.Tensor]]:
    tts = getattr(model, "tts", None)
    if tts is None:
        return None, None
    logits_processors = gen_logits(
        num_code=tts.config.num_audio_tokens,
        repetition_penalty=repetition_penalty,
    )
    eos_token = torch.tensor(
        [tts.config.num_audio_tokens - 1],
        dtype=torch.long,
        device=device,
    )
    return logits_processors, eos_token


def ensure_tts_sampling_objects(host: Any) -> None:
    if getattr(host, "tts_eos_token", None) is not None and getattr(host, "tts_logits_processors", None) is not None:
        return
    model = getattr(host, "model", None)
    tts = getattr(model, "tts", None)
    if getattr(getattr(tts, "config", None), "num_audio_tokens", None) is None:
        return
    device = getattr(host, "device", None) or resolve_model_device(model)
    rep_pen = getattr(host, "tts_repetition_penalty", 1.05)
    logits_processors, eos_token = init_tts_sampling_objects(
        model,
        repetition_penalty=rep_pen,
        device=device,
    )
    if getattr(host, "tts_logits_processors", None) is None:
        host.tts_logits_processors = logits_processors
    if getattr(host, "tts_eos_token", None) is None:
        host.tts_eos_token = eos_token


def build_half_duplex_tts_embeds(
    model: Any,
    token_ids: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    tts = model.tts
    llm_embeds = tts.emb_text(token_ids)
    hidden_embeds = tts.projector_semantic(hidden_states)
    if getattr(tts.config, "normalize_projected_hidden", False):
        if hasattr(model, "_normalize_projected"):
            hidden_embeds = model._normalize_projected(hidden_embeds, tts.projector_semantic_norm)
        else:
            hidden_embeds = F.normalize(hidden_embeds, p=2, dim=-1)
    return llm_embeds + hidden_embeds


def build_tts_condition(
    model: Any,
    results: Sequence[Any],
    *,
    end_of_turn: bool = False,
    append_text_eos: bool = True,
) -> torch.Tensor:
    tts = model.tts
    device = tts.emb_text.weight.device

    def _emb(token_id: int) -> torch.Tensor:
        return tts.emb_text(torch.tensor([token_id], device=device, dtype=torch.long))

    parts: List[torch.Tensor] = []
    if results:
        tokens = torch.tensor([x[0] for x in results], device=device, dtype=torch.long)
        hidden = torch.cat([x[1].squeeze(0) for x in results], dim=0)
        hidden = tts.projector_semantic(hidden)
        if getattr(tts.config, "normalize_projected_hidden", False) and hasattr(model, "_normalize_projected"):
            hidden = model._normalize_projected(hidden, tts.projector_semantic_norm)
        else:
            hidden = F.normalize(hidden, p=2, dim=-1)
        parts.append(tts.emb_text(tokens) + hidden)
    if end_of_turn and append_text_eos:
        parts.append(_emb(tts.config.text_eos_token_id))
    parts.append(_emb(tts.audio_bos_token_id))
    return torch.cat(parts, dim=0).unsqueeze(0)


def release_token2wav_stream(model: Any) -> None:
    tokenizer = getattr(getattr(model, "tts", None), "audio_tokenizer", None)
    if tokenizer is not None:
        tokenizer.stream_cache = None
        tokenizer.hift_cache_dict = {}
        tokenizer.prefix_mel_floor_frames = 0
        tokenizer.prefix_wave_notch = None


def init_token2wav_cache(
    host: Any,
    prompt_wav_path: str,
    policy: T2WFlushPolicy,
    *,
    lazy_init_tts: bool = False,
    model_dir: Optional[str] = None,
    enable_float16: bool = False,
    n_timesteps: Optional[int] = None,
    canonicalize_path: bool = True,
) -> str:
    tts = getattr(host.model, "tts", None)
    if tts is None:
        raise RuntimeError("TTS is not initialized; call `model.init_tts(...)` before enabling generate_audio")
    if getattr(tts, "audio_tokenizer", None) is None:
        if not lazy_init_tts:
            raise RuntimeError("TTS audio_tokenizer is not initialized; call `model.init_tts(...)`")
        steps = (
            n_timesteps
            if n_timesteps is not None
            else getattr(host.model.config.tts_config, "s3_stream_n_timesteps", 10)
        )
        host.model.init_tts(
            model_dir=model_dir,
            enable_float16=enable_float16,
            n_timesteps=steps,
        )
    ensure_tts_sampling_objects(host)
    t2w = tts.audio_tokenizer
    pre_lookahead = int(t2w.flow.pre_lookahead_len)
    validate_t2w_params(policy, pre_lookahead=pre_lookahead)
    notch = t2w_notch_spec(
        policy.silence_prefix,
        policy.seam_notch_half_ms,
        validate=True,
    )
    resolved_path = os.path.realpath(prompt_wav_path) if canonicalize_path else prompt_wav_path
    t2w.cache = None
    t2w.prefix_wave_notch = notch
    if notch is None:
        logger.info(
            "duplex TTS turn start: seam notch off (silence_prefix=%d, half_ms=%s)",
            policy.silence_prefix,
            policy.seam_notch_half_ms,
        )
    else:
        logger.info(
            "duplex TTS turn start: silence_prefix=%d, mel floor %d frames, seam notch at mel " "frame %g +-%.1f ms",
            policy.silence_prefix,
            t2w_floor_budget(policy.silence_prefix, policy.mel_flat_prefix, policy.mel_flat_frames),
            notch[0],
            policy.seam_notch_half_ms,
        )
    flow_cache, hift_cache = t2w.set_stream_cache(resolved_path)
    host.flow_cache_base = torch_clone_recursive(flow_cache)
    host.hift_cache_base = torch_clone_recursive(hift_cache)
    host.pre_lookahead = pre_lookahead
    host._token2wav_prompt_wav_path = resolved_path
    host._token2wav_tokenizer_ref = t2w
    host.token2wav_initialized = True
    return resolved_path


def warm_token2wav_cache(
    host: Any,
    prompt_wav_path: str,
    policy: T2WFlushPolicy,
    *,
    lazy_init_tts: bool = True,
    model_dir: Optional[str] = None,
    enable_float16: bool = False,
    n_timesteps: Optional[int] = None,
    canonicalize_path: bool = True,
) -> str:
    resolved_path = os.path.realpath(prompt_wav_path) if canonicalize_path else prompt_wav_path
    cur_t2w = getattr(getattr(host.model, "tts", None), "audio_tokenizer", None)
    cached_ref = getattr(host, "_token2wav_tokenizer_ref", None)
    same_tokenizer = cached_ref is None or cached_ref is cur_t2w
    if (
        not getattr(host, "token2wav_initialized", False)
        or getattr(host, "_token2wav_prompt_wav_path", None) != resolved_path
        or getattr(host, "flow_cache_base", None) is None
        or getattr(host, "hift_cache_base", None) is None
        or cur_t2w is None
        or not same_tokenizer
    ):
        init_token2wav_cache(
            host,
            resolved_path,
            policy,
            lazy_init_tts=lazy_init_tts,
            model_dir=model_dir,
            enable_float16=enable_float16,
            n_timesteps=n_timesteps,
            canonicalize_path=False,
        )
    else:
        ensure_tts_sampling_objects(host)
        validate_t2w_params(policy, pre_lookahead=getattr(host, "pre_lookahead", None))
    reset_token2wav_turn(host, policy)
    return resolved_path


def ensure_token2wav_ready(
    host: Any,
    prompt_wav_path: Optional[str],
    policy: T2WFlushPolicy,
    *,
    lazy_init_tts: bool = True,
    model_dir: Optional[str] = None,
    enable_float16: bool = False,
    n_timesteps: Optional[int] = None,
    canonicalize_path: bool = True,
    warm_fn: Optional[Callable[[str], Any]] = None,
) -> Optional[str]:
    if not prompt_wav_path:
        return getattr(host, "_token2wav_prompt_wav_path", None)
    resolved_path = os.path.realpath(prompt_wav_path) if canonicalize_path else prompt_wav_path
    cur_t2w = getattr(getattr(host.model, "tts", None), "audio_tokenizer", None)
    cached_path = getattr(host, "_token2wav_prompt_wav_path", None)
    initialized = bool(getattr(host, "token2wav_initialized", False))
    armed = bool(getattr(host, "_token2wav_stream_armed", False))
    has_stream = getattr(cur_t2w, "stream_cache", None) is not None
    if initialized and cached_path is None and has_stream:
        return prompt_wav_path
    needs_warm = not initialized or cached_path != resolved_path or not armed or not has_stream
    if needs_warm:
        if warm_fn is not None:
            warm_fn(resolved_path)
        else:
            warm_token2wav_cache(
                host,
                resolved_path,
                policy,
                lazy_init_tts=lazy_init_tts,
                model_dir=model_dir,
                enable_float16=enable_float16,
                n_timesteps=n_timesteps,
                canonicalize_path=False,
            )
    return getattr(host, "_token2wav_prompt_wav_path", None) or resolved_path


def reset_token2wav_turn(host: Any, policy: T2WFlushPolicy) -> None:
    host._pending_first_flush = False
    if not getattr(host, "token2wav_initialized", False):
        return
    t2w = host.model.tts.audio_tokenizer
    t2w.stream_cache = torch_clone_recursive(host.flow_cache_base)
    t2w.hift_cache_dict = torch_clone_recursive(host.hift_cache_base)
    t2w.prefix_wave_notch = t2w_notch_spec(
        policy.silence_prefix,
        policy.seam_notch_half_ms,
        validate=False,
    )
    budget = t2w_floor_budget(
        policy.silence_prefix,
        policy.mel_flat_prefix,
        policy.mel_flat_frames,
    )
    host.token2wav_buffer = [T2W_SILENCE_TOKEN] * policy.silence_prefix
    host.token2wav_turn_flushed = False
    host._t2w_prefix_floor_left = budget
    if policy.arm_mel_floor_mode == "on_reset":
        t2w.prefix_mel_floor_frames = budget
    host._token2wav_stream_armed = True


def stream_token2wav_chunk(
    host: Any,
    tokens: List[int],
    prompt_wav_path: Optional[str],
    policy: T2WFlushPolicy,
    *,
    last_chunk: bool = False,
) -> bytes:
    t2w = host.model.tts.audio_tokenizer
    if policy.arm_mel_floor_mode == "per_stream_call":
        t2w.prefix_mel_floor_frames = int(getattr(host, "_t2w_prefix_floor_left", 0))
        try:
            return t2w.stream(tokens, prompt_wav=prompt_wav_path, last_chunk=last_chunk)
        finally:
            host._t2w_prefix_floor_left = int(t2w.prefix_mel_floor_frames)
            t2w.prefix_mel_floor_frames = 0
    return t2w.stream(tokens, prompt_wav=prompt_wav_path, last_chunk=last_chunk)


def flush_token2wav_tokens(
    host: Any,
    new_tokens: torch.Tensor,
    prompt_wav_path: Optional[str],
    policy: T2WFlushPolicy,
    *,
    is_last_chunk: bool = False,
    force_flush: bool = False,
    chunk_terminator_token_ids: Sequence[int] = (),
    stream_fn: Optional[Callable[..., bytes]] = None,
) -> Optional[np.ndarray]:
    if not getattr(host, "token2wav_initialized", False):
        logger.warning("token2wav_initialized is uninitialized")
        return None

    token_ids = torch.reshape(new_tokens, (-1,)).tolist()
    host.token2wav_buffer = list(host.token2wav_buffer) + token_ids

    def _call_stream(toks: List[int], *, last_chunk: bool = False) -> bytes:
        if stream_fn is not None:
            return stream_fn(toks, prompt_wav_path, last_chunk=last_chunk)
        return stream_token2wav_chunk(host, toks, prompt_wav_path, policy, last_chunk=last_chunk)

    has_chunk_eos = any(tid in chunk_terminator_token_ids for tid in token_ids) if chunk_terminator_token_ids else False

    pcm_bytes_list: List[bytes] = []

    if policy.first_flush_min is not None and (has_chunk_eos or force_flush):
        min_flush = policy.first_flush_min
        while len(host.token2wav_buffer) >= min_flush:
            chunk_to_process = min(T2W_CHUNK_SIZE + host.pre_lookahead, len(host.token2wav_buffer))
            pcm_bytes_list.append(_call_stream(host.token2wav_buffer[:chunk_to_process]))
            step = min(T2W_CHUNK_SIZE, chunk_to_process - host.pre_lookahead)
            host.token2wav_buffer = host.token2wav_buffer[step:]
            host.token2wav_turn_flushed = True
    else:
        while len(host.token2wav_buffer) >= T2W_CHUNK_SIZE + host.pre_lookahead:
            pcm_bytes_list.append(_call_stream(host.token2wav_buffer[: T2W_CHUNK_SIZE + host.pre_lookahead]))
            host.token2wav_buffer = host.token2wav_buffer[T2W_CHUNK_SIZE:]
            host.token2wav_turn_flushed = True

    if is_last_chunk:
        pad_to = policy.short_turn_pad_to
        if pad_to and not getattr(host, "token2wav_turn_flushed", False) and len(host.token2wav_buffer) < pad_to:
            host.token2wav_buffer = host.token2wav_buffer + [T2W_SILENCE_TOKEN] * (pad_to - len(host.token2wav_buffer))
        if host.token2wav_buffer or policy.flush_empty_final_chunk:
            pcm_bytes_list.append(_call_stream(host.token2wav_buffer, last_chunk=True))
            host.token2wav_buffer = []

    if not pcm_bytes_list:
        return None

    all_pcm = b"".join(pcm_bytes_list)
    if len(all_pcm) == 0:
        return None

    pcm_np = np.frombuffer(all_pcm, dtype="<i2")
    audio_waveform = pcm_np.astype(np.float32) / 32768.0

    if policy.left_pad_non_final_to_1s and not is_last_chunk and len(audio_waveform) < 24000:
        pad_length = 24000 - len(audio_waveform)
        audio_waveform = np.pad(audio_waveform, (pad_length, 0), mode="constant", constant_values=0)

    return audio_waveform


def generate_tts_chunk(
    host: Any,
    condition: torch.Tensor,
    *,
    end_of_turn: bool,
    max_new_token: int = 26,
) -> Tuple[torch.Tensor, float]:
    ensure_tts_sampling_objects(host)
    tts_start = time.time()
    min_new_tokens = 0 if end_of_turn or host.tts_text_start_pos == 0 else max_new_token
    new_tokens, old_kv = host.model.tts.generate_chunk(
        inputs_embeds=condition,
        temperature=host.tts_temperature,
        repetition_penalty=host.tts_repetition_penalty,
        eos_token=host.tts_eos_token,
        force_no_stop=False,
        max_new_token=max_new_token,
        min_new_tokens=min_new_tokens,
        past_key_values=host.tts_past_key_values,
        logits_processors=host.tts_logits_processors,
        text_start_pos=host.tts_text_start_pos,
    )
    tts_cost = time.time() - tts_start
    if end_of_turn:
        host.tts_text_start_pos = 0
        host.tts_past_key_values = None
    else:
        host.tts_past_key_values = old_kv
        host.tts_text_start_pos += condition.shape[1] + new_tokens.shape[1]
    return new_tokens, tts_cost


def synthesize_tts_unit(
    host: Any,
    results: Sequence[Any],
    prompt_wav_path: Optional[str],
    policy: T2WFlushPolicy,
    *,
    end_of_turn: bool,
    force_flush: bool = False,
    append_text_eos: bool = True,
    max_new_token: int = 26,
    chunk_terminator_token_ids: Sequence[int] = (),
    condition_fn: Optional[Callable[[Sequence[Any], bool], torch.Tensor]] = None,
    flush_fn: Optional[Callable[[torch.Tensor, Optional[str], bool, bool], Optional[np.ndarray]]] = None,
    reset_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    prep_start = time.time()
    if condition_fn is not None:
        condition = condition_fn(results, end_of_turn)
    else:
        condition = build_tts_condition(
            host.model,
            results,
            end_of_turn=end_of_turn,
            append_text_eos=append_text_eos,
        )
    cost_tts_prep = time.time() - prep_start
    new_tokens, cost_tts = generate_tts_chunk(
        host,
        condition,
        end_of_turn=end_of_turn,
        max_new_token=max_new_token,
    )
    wav_start = time.time()
    if flush_fn is not None:
        waveform = flush_fn(new_tokens, prompt_wav_path, end_of_turn, force_flush)
    else:
        waveform = flush_token2wav_tokens(
            host,
            new_tokens,
            prompt_wav_path,
            policy,
            is_last_chunk=end_of_turn,
            force_flush=force_flush,
            chunk_terminator_token_ids=chunk_terminator_token_ids,
        )
    cost_token2wav = time.time() - wav_start
    if end_of_turn:
        if reset_fn is not None:
            reset_fn()
        else:
            reset_token2wav_turn(host, policy)
    return {
        "audio_waveform": waveform,
        "audio_sample_rate": 24000 if waveform is not None else None,
        "n_tts_tokens": int(new_tokens.numel()),
        "cost_tts_prep": cost_tts_prep,
        "cost_tts": cost_tts,
        "cost_token2wav": cost_token2wav,
    }


@dataclass
class DuplexTokenTable:
    unit_start: Optional[int]
    unit_end: Optional[int]
    image_start: Optional[int]
    image_end: Optional[int]
    slice_start: Optional[int]
    slice_end: Optional[int]
    newline: Optional[int]
    listen: Optional[int]
    speak: Optional[int]
    tts_bos: Optional[int]
    tts_eos: Optional[int]
    tts_pad: Optional[int]
    chunk_eos: Optional[int]
    chunk_tts_eos: Optional[int]
    turn_eos: Optional[int]
    user_video_slot_start: Optional[int] = None
    user_video_slot_end: Optional[int] = None
    user_audio_slot_start: Optional[int] = None
    user_audio_slot_end: Optional[int] = None
    ai_spoken_slot_start: Optional[int] = None
    ai_spoken_slot_end: Optional[int] = None
    ai_non_spoken_slot_start: Optional[int] = None
    ai_non_spoken_slot_end: Optional[int] = None

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, *, slot_protocol: bool = False) -> "DuplexTokenTable":
        unk_id = getattr(tokenizer, "unk_token_id", None)

        def _tid(token: str) -> Optional[int]:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None or (unk_id is not None and token_id == unk_id):
                return None
            return token_id

        try:
            newline_ids = tokenizer.encode("\n", add_special_tokens=False)
            newline_id = newline_ids[0] if newline_ids else None
        except Exception:
            newline_id = None

        slot_tokens = {
            "user_video_slot_start": ("<user_video_slot>", _tid("<user_video_slot>")),
            "user_video_slot_end": ("</user_video_slot>", _tid("</user_video_slot>")),
            "user_audio_slot_start": ("<user_audio_slot>", _tid("<user_audio_slot>")),
            "user_audio_slot_end": ("</user_audio_slot>", _tid("</user_audio_slot>")),
            "ai_spoken_slot_start": ("<ai_spoken_slot>", _tid("<ai_spoken_slot>")),
            "ai_spoken_slot_end": ("</ai_spoken_slot>", _tid("</ai_spoken_slot>")),
        }
        missing = [tok for tok, tid in slot_tokens.values() if tid is None]
        if slot_protocol and missing:
            raise ValueError(
                "The slot protocol is enabled (config.duplex_slot_protocol or "
                "DUPLEX_SLOT_PROTOCOL) but this tokenizer is missing "
                f"{missing}. Use a 248168-entry tokenizer, or set "
                "DUPLEX_SLOT_PROTOCOL=0 to serve this directory with the old protocol."
            )

        return cls(
            unit_start=_tid("<unit>"),
            unit_end=_tid("</unit>"),
            image_start=_tid("<image>"),
            image_end=_tid("</image>"),
            slice_start=_tid("<slice>"),
            slice_end=_tid("</slice>"),
            newline=newline_id,
            listen=_tid("<|listen|>"),
            speak=_tid("<|speak|>"),
            tts_bos=_tid("<|tts_bos|>"),
            tts_eos=_tid("<|tts_eos|>"),
            tts_pad=_tid("<|tts_pad|>"),
            chunk_eos=_tid("<|chunk_eos|>"),
            chunk_tts_eos=_tid("<|chunk_tts_eos|>"),
            turn_eos=_tid("<|turn_eos|>"),
            user_video_slot_start=slot_tokens["user_video_slot_start"][1],
            user_video_slot_end=slot_tokens["user_video_slot_end"][1],
            user_audio_slot_start=slot_tokens["user_audio_slot_start"][1],
            user_audio_slot_end=slot_tokens["user_audio_slot_end"][1],
            ai_spoken_slot_start=slot_tokens["ai_spoken_slot_start"][1],
            ai_spoken_slot_end=slot_tokens["ai_spoken_slot_end"][1],
            ai_non_spoken_slot_start=_tid("<ai_non_spoken_slot>"),
            ai_non_spoken_slot_end=_tid("</ai_non_spoken_slot>"),
        )

    @property
    def slot_boundary_token_ids(self) -> List[int]:
        return [
            tid
            for tid in (
                self.user_video_slot_start,
                self.user_video_slot_end,
                self.user_audio_slot_start,
                self.user_audio_slot_end,
                self.ai_spoken_slot_start,
                self.ai_spoken_slot_end,
            )
            if tid is not None
        ]

    def verify_sdk_alignment(
        self,
        registry: Any,
        key_enum: Any,
        *,
        allow_missing: bool = False,
    ) -> int:
        pairs = (
            ("UNIT_START", self.unit_start),
            ("UNIT_END", self.unit_end),
            ("IMAGE_START", self.image_start),
            ("IMAGE_END", self.image_end),
            ("SLICE_START", self.slice_start),
            ("SLICE_END", self.slice_end),
            ("USER_VIDEO_SLOT_START", self.user_video_slot_start),
            ("USER_VIDEO_SLOT_END", self.user_video_slot_end),
            ("USER_AUDIO_SLOT_START", self.user_audio_slot_start),
            ("USER_AUDIO_SLOT_END", self.user_audio_slot_end),
            ("AI_SPOKEN_SLOT_START", self.ai_spoken_slot_start),
            ("AI_SPOKEN_SLOT_END", self.ai_spoken_slot_end),
            ("AI_NON_SPOKEN_SLOT_START", self.ai_non_spoken_slot_start),
            ("AI_NON_SPOKEN_SLOT_END", self.ai_non_spoken_slot_end),
            ("LISTEN", self.listen),
            ("SPEAK", self.speak),
            ("SPOKEN_SLOT_EOS", self.chunk_eos),
            ("SPOKEN_TURN_EOS", self.turn_eos),
            ("TTS_PAD", self.tts_pad),
        )
        checked = 0
        mismatches = []
        for key_name, hf_tid in pairs:
            if hf_tid is None:
                continue
            key = getattr(key_enum, key_name, None)
            if key is None:
                continue
            try:
                sdk_tid = registry.get(key).token_id
            except Exception:
                continue
            checked += 1
            if int(sdk_tid) != int(hf_tid):
                mismatches.append(f"{key_name}: hf={hf_tid} vs sdk={sdk_tid}")
        if mismatches:
            raise ValueError("HF tokenizer and O5 protocol special token IDs diverged: " + ", ".join(mismatches))
        if checked == 0:
            if allow_missing:
                logger.warning(
                    "Skipping HF/SDK special token alignment check: no overlapping tokens found while allow_resize is enabled"
                )
                return 0
            raise ValueError("No overlapping special tokens could be verified between HF tokenizer and the O5 protocol")
        return checked


def build_single_canvas_image_spec(
    *,
    thumb_tokens: int,
    thumb_tgt_size: Sequence[int],
    rows: int,
    cols: int,
    slice_tokens: int,
    slice_tgt_size: Optional[Sequence[int]],
    row_sep_len: int,
) -> Tuple[CanvasImageSpec, Tuple[int, int], Tuple[int, int]]:
    thumb_grid = compute_llm_grid(
        int(thumb_tokens),
        int(thumb_tgt_size[0]),
        int(thumb_tgt_size[1]),
    )
    if rows > 0 and cols > 0 and slice_tokens > 0 and slice_tgt_size is not None:
        slice_grid = compute_llm_grid(
            int(slice_tokens),
            int(slice_tgt_size[0]),
            int(slice_tgt_size[1]),
        )
    else:
        rows, cols, slice_tokens, slice_grid = 0, 0, 0, (0, 0)
    spec = CanvasImageSpec(
        thumb_tokens=int(thumb_tokens),
        thumb_grid=thumb_grid,
        rows=rows,
        cols=cols,
        slice_tokens=int(slice_tokens),
        slice_grid=slice_grid,
        row_sep_len=row_sep_len,
    )
    return spec, thumb_grid, slice_grid


def assemble_canvas_image_group(
    *,
    decoder: Any,
    vision_hidden: Sequence[torch.Tensor],
    target_sizes: Sequence[Sequence[int]],
    grid_rows: int,
    grid_cols: int,
    image_start_id: int,
    image_end_id: int,
    slice_start_id: Optional[int],
    slice_end_id: Optional[int],
    newline_token_id: Optional[int],
    canvas_enabled: bool,
    image_placeholder_id: Optional[int] = None,
    cast_hidden_dtype: bool = False,
) -> Tuple[
    List[Tuple[torch.Tensor, Optional[int]]],
    Optional[CanvasImageSpec],
    List[int],
    Tuple[int, int],
    Tuple[int, int],
]:
    slice_count = len(vision_hidden) - 1
    emit_row_sep = canvas_enabled and newline_token_id is not None and slice_count > 0

    spec: Optional[CanvasImageSpec] = None
    thumb_grid: Tuple[int, int] = (0, 0)
    slice_grid: Tuple[int, int] = (0, 0)
    if canvas_enabled:
        spec, thumb_grid, slice_grid = build_single_canvas_image_spec(
            thumb_tokens=int(vision_hidden[0].shape[0]),
            thumb_tgt_size=target_sizes[0],
            rows=grid_rows if slice_count > 0 else 0,
            cols=grid_cols if slice_count > 0 else 0,
            slice_tokens=int(vision_hidden[1].shape[0]) if slice_count > 0 else 0,
            slice_tgt_size=target_sizes[1] if slice_count > 0 else None,
            row_sep_len=1 if emit_row_sep else 0,
        )

    image_start = decoder.embed_token(image_start_id)
    image_end = decoder.embed_token(image_end_id)
    thumb_embed = vision_hidden[0].to(image_start.dtype) if cast_hidden_dtype else vision_hidden[0]
    ops: List[Tuple[torch.Tensor, Optional[int]]] = [
        (image_start, image_start_id),
        (thumb_embed, None),
        (image_end, image_end_id),
    ]
    audit_ids: List[int] = []
    if image_placeholder_id is not None:
        audit_ids.append(image_start_id)
        audit_ids.extend([image_placeholder_id] * int(vision_hidden[0].shape[0]))
        audit_ids.append(image_end_id)

    for slice_index, hidden in enumerate(vision_hidden[1:]):
        slice_embed = hidden.to(image_start.dtype) if cast_hidden_dtype else hidden
        ops.append((decoder.embed_token(slice_start_id), slice_start_id))
        ops.append((slice_embed, None))
        ops.append((decoder.embed_token(slice_end_id), slice_end_id))
        if image_placeholder_id is not None:
            audit_ids.append(slice_start_id)
            audit_ids.extend([image_placeholder_id] * int(hidden.shape[0]))
            audit_ids.append(slice_end_id)
        if emit_row_sep and grid_cols > 0 and (slice_index + 1) % grid_cols == 0 and slice_index + 1 < slice_count:
            ops.append((decoder.embed_token(newline_token_id), newline_token_id))
            if image_placeholder_id is not None:
                audit_ids.append(newline_token_id)

    return ops, spec, audit_ids, thumb_grid, slice_grid


def _cat_op_embeds(ops: Sequence[Tuple[torch.Tensor, Optional[int]]]) -> torch.Tensor:
    return torch.cat(
        [(e if e.dim() > 1 else e.unsqueeze(0)) for e, _tid in ops],
        dim=0,
    )


def feed_vision_frame_strict_canvas(
    *,
    processor: Any,
    model: Any,
    decoder: Any,
    frame: Any,
    device: str,
    max_slice_nums: int,
    image_start_id: int,
    image_end_id: int,
    image_placeholder_id: int,
    video_slot_start_id: int,
    video_slot_end_id: int,
    tokenizer: Any,
    newline_token_id: Optional[int],
    expected_geometry: Optional[Tuple[Any, ...]],
    feed_ids_fn: Callable[[List[int]], Any],
    output_ids: List[int],
) -> VisionFeedResult:
    if max_slice_nums is None:
        max_slice_nums = 1
    if isinstance(max_slice_nums, bool):
        raise ValueError("max_slice_nums must be an integer in [1, 9]")
    max_slice_nums = int(max_slice_nums)
    if not 1 <= max_slice_nums <= 9:
        raise ValueError("max_slice_nums must be an integer in [1, 9]")

    t0 = time.time()
    processed = processor.process_image([frame], max_slice_nums=max_slice_nums)
    pixel_values = processed["pixel_values"]
    if len(pixel_values) != 1 or not pixel_values[0]:
        raise ValueError("FC Omni produced no vision patches for the current Unit")
    patch_values = list(pixel_values[0])
    target_sizes = processed["tgt_sizes"][0]
    if len(target_sizes) != len(patch_values):
        raise ValueError(
            f"vision patch count and tgt_sizes count do not match: {len(patch_values)} vs {len(target_sizes)}"
        )
    data = {
        "pixel_values": [[torch.as_tensor(value, device=device) for value in patch_values]],
        "tgt_sizes": [torch.as_tensor(np.asarray(target_sizes), device=device)],
    }
    cost_process = time.time() - t0

    t1 = time.time()
    vision_hidden = model.get_vision_embedding(data)[0]
    cost_embed = time.time() - t1
    if len(vision_hidden) != len(patch_values):
        raise RuntimeError(
            f"vision hidden group count and patch count do not match: {len(vision_hidden)} vs {len(patch_values)}"
        )

    source_tokens = int(processed["source_image_visual_tokens"][0][0])
    source_hidden = vision_hidden[0]
    if int(source_hidden.shape[0]) != source_tokens:
        raise RuntimeError(
            f"source vision hidden count {int(source_hidden.shape[0])} does not match placeholder count {source_tokens}"
        )

    raw_grid = processed.get("grids", [[[0, 0]]])[0][0]
    grid_cols, grid_rows = (int(raw_grid[0]), int(raw_grid[1])) if raw_grid is not None else (0, 0)
    slice_count = len(vision_hidden) - 1
    if slice_count == 0:
        grid_rows, grid_cols = 0, 0
    elif grid_rows <= 0 or grid_cols <= 0 or grid_rows * grid_cols != slice_count:
        raise ValueError(f"slice grid does not match the vision patch count: grid={raw_grid}, slices={slice_count}")

    slice_tokens = int(vision_hidden[1].shape[0]) if slice_count else 0
    if slice_count:
        for index, hidden in enumerate(vision_hidden[1:], start=1):
            if int(hidden.shape[0]) != slice_tokens:
                raise ValueError(f"vision token count changed for slice {index} of the same frame")

    slice_start_id = slice_end_id = None
    if slice_count:
        if tokenizer is None:
            raise ValueError("vision slicing requires a tokenizer that can resolve the <slice> token")
        slice_start_id = tokenizer.convert_tokens_to_ids("<slice>")
        slice_end_id = tokenizer.convert_tokens_to_ids("</slice>")
        if slice_start_id is None or slice_end_id is None:
            raise ValueError("vision slicing requires the tokenizer to contain <slice> and </slice>")

    spec_preview, source_grid, slice_grid = build_single_canvas_image_spec(
        thumb_tokens=int(source_hidden.shape[0]),
        thumb_tgt_size=target_sizes[0],
        rows=grid_rows,
        cols=grid_cols,
        slice_tokens=slice_tokens,
        slice_tgt_size=target_sizes[1] if slice_count else None,
        row_sep_len=1 if newline_token_id is not None and slice_count else 0,
    )
    if min(source_grid) <= 0:
        raise ValueError("cannot derive the LLM grid from the source vision hidden and ViT grid")
    if slice_count and min(slice_grid) <= 0:
        raise ValueError("cannot derive the LLM grid from the slice vision hidden and ViT grid")

    if slice_count == 0:
        geometry: Tuple[Any, ...] = (int(source_hidden.shape[0]), source_grid)
    else:
        geometry = (
            int(source_hidden.shape[0]),
            source_grid,
            grid_rows,
            grid_cols,
            slice_tokens,
            slice_grid,
        )
    if expected_geometry is not None and expected_geometry != geometry:
        raise ValueError(
            f"video frame geometry must not change within a session: first frame {expected_geometry}, current frame {geometry}; "
            "keep capture resolution and max_slice_nums fixed"
        )

    t2 = time.time()
    feed_ids_fn([video_slot_start_id])
    ops, spec, group_ids, _, _ = assemble_canvas_image_group(
        decoder=decoder,
        vision_hidden=vision_hidden,
        target_sizes=target_sizes,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        image_start_id=image_start_id,
        image_end_id=image_end_id,
        slice_start_id=slice_start_id,
        slice_end_id=slice_end_id,
        newline_token_id=newline_token_id,
        canvas_enabled=True,
        image_placeholder_id=image_placeholder_id,
        cast_hidden_dtype=True,
    )
    group = _cat_op_embeds(ops)
    if group.shape[0] != spec_preview.num_tokens:
        raise RuntimeError(
            f"FC Omni image group token count does not match CanvasImageSpec: {group.shape[0]} vs {spec_preview.num_tokens}"
        )
    output_ids.extend(group_ids)
    decoder.feed_image_group(group, spec)
    feed_ids_fn([video_slot_end_id])
    cost_feed = time.time() - t2

    return VisionFeedResult(
        n_tokens=int(sum(int(hidden.shape[0]) for hidden in vision_hidden)),
        audit_token_ids=group_ids,
        schema_items=[],
        logits=None,
        cost_process=cost_process,
        cost_embed=cost_embed,
        cost_feed=cost_feed,
        geometry=geometry,
    )


def feed_vision_frames_duplex(
    *,
    processor: Any,
    model: Any,
    decoder: Any,
    frame_list: list,
    device: Optional[str],
    max_slice_nums: Union[int, List[int]],
    batch_vision_feed: bool,
    mode: str,
    slot_protocol: bool,
    image_start_token_id: int,
    image_end_token_id: int,
    slice_start_token_id: int,
    slice_end_token_id: int,
    newline_token_id: Optional[int],
    user_video_slot_start_token_id: Optional[int],
    user_video_slot_end_token_id: Optional[int],
) -> VisionFeedResult:
    t0 = time.time()
    if isinstance(max_slice_nums, int):
        max_slice_nums_list = [max_slice_nums] * len(frame_list)
    else:
        max_slice_nums_list = list(max_slice_nums)
        if len(max_slice_nums_list) != len(frame_list):
            raise ValueError(
                f"max_slice_nums list length ({len(max_slice_nums_list)}) "
                f"must match frame_list length ({len(frame_list)})"
            )

    if len(set(max_slice_nums_list)) == 1:
        processed_frames = processor.process_image(frame_list, max_slice_nums=max_slice_nums_list[0])
        if device:
            processed_frames = processed_frames.to(device)
    else:
        all_pixel_values = []
        all_tgt_sizes = []
        for frame, max_slices in zip(frame_list, max_slice_nums_list):
            pf = processor.process_image([frame], max_slice_nums=max_slices)
            if device:
                pf = pf.to(device)
            all_pixel_values.extend(pf["pixel_values"][0])
            if hasattr(pf["tgt_sizes"][0], "tolist"):
                all_tgt_sizes.extend(pf["tgt_sizes"][0].tolist())
            else:
                all_tgt_sizes.extend(list(pf["tgt_sizes"][0]))
        processed_frames = {
            "pixel_values": [all_pixel_values],
            "tgt_sizes": [torch.tensor(all_tgt_sizes) if all_tgt_sizes else []],
        }
    cost_process = time.time() - t0

    t1 = time.time()
    vision_hidden_states = model.get_vision_embedding(processed_frames)
    cost_embed = time.time() - t1

    schema_items: List[Any] = []
    pending_logits: Optional[torch.Tensor] = None
    cost_feed = 0.0
    total_tokens = 0

    if vision_hidden_states is not None and len(vision_hidden_states) > 0:
        t2 = time.time()
        slice_counts = []
        slice_grids = []
        for frame_idx, frame in enumerate(frame_list):
            max_slices = max_slice_nums_list[frame_idx]
            if hasattr(frame, "size"):
                grid = processor.image_processor.get_sliced_grid(frame.size, max_slices, nerver_split=False)
                if grid is not None:
                    slice_counts.append(1 + grid[0] * grid[1])
                    slice_grids.append((int(grid[1]), int(grid[0])))
                else:
                    slice_counts.append(1)
                    slice_grids.append((0, 0))
            else:
                slice_counts.append(1)
                slice_grids.append((0, 0))

        all_embeds = vision_hidden_states[0]
        canvas_on = decoder.canvas_enabled
        _ts = processed_frames["tgt_sizes"]
        tgt_sizes_flat = _ts[0] if isinstance(_ts, (list, tuple)) and len(_ts) else _ts

        feed_operations: List[Tuple[torch.Tensor, Optional[int]]] = []
        image_groups: List[Tuple[int, int, CanvasImageSpec]] = []

        embed_idx = 0
        for img_idx, num_slices in enumerate(slice_counts):
            if num_slices == 0:
                continue
            rows, cols = slice_grids[img_idx] if img_idx < len(slice_grids) else (0, 0)
            img_embeds = all_embeds[embed_idx : embed_idx + num_slices]
            img_tgt_sizes = tgt_sizes_flat[embed_idx : embed_idx + num_slices] if canvas_on else []
            embed_idx += num_slices
            total_tokens += sum(int(e.shape[0]) for e in img_embeds)

            group_op_start = len(feed_operations)
            group_ops, spec, _, _, _ = assemble_canvas_image_group(
                decoder=decoder,
                vision_hidden=img_embeds,
                target_sizes=img_tgt_sizes,
                grid_rows=rows,
                grid_cols=cols,
                image_start_id=image_start_token_id,
                image_end_id=image_end_token_id,
                slice_start_id=slice_start_token_id,
                slice_end_id=slice_end_token_id,
                newline_token_id=newline_token_id,
                canvas_enabled=canvas_on,
                image_placeholder_id=None,
                cast_hidden_dtype=False,
            )
            feed_operations.extend(group_ops)
            if canvas_on and spec is not None:
                image_groups.append((group_op_start, len(feed_operations), spec))

        slot_prefix_ops: List[Tuple[torch.Tensor, Optional[int]]] = []
        slot_suffix_ops: List[Tuple[torch.Tensor, Optional[int]]] = []
        if slot_protocol and feed_operations:
            slot_prefix_ops = [(decoder.embed_token(user_video_slot_start_token_id), user_video_slot_start_token_id)]
            slot_suffix_ops = [(decoder.embed_token(user_video_slot_end_token_id), user_video_slot_end_token_id)]
            if not canvas_on:
                feed_operations = slot_prefix_ops + feed_operations + slot_suffix_ops
                slot_prefix_ops = []
                slot_suffix_ops = []

        def _record_schema(ops: Sequence[Tuple[torch.Tensor, Optional[int]]]) -> None:
            for embed, token_id in ops:
                if token_id is not None:
                    schema_items.append(token_id)
                else:
                    embed_dim = embed.shape[0] if len(embed.shape) > 1 else 1
                    schema_items.append(("img", embed_dim))

        if canvas_on and image_groups:
            if slot_prefix_ops:
                decoder.feed(_cat_op_embeds(slot_prefix_ops))
                _record_schema(slot_prefix_ops)
            for gi, (op_start, op_end, spec) in enumerate(image_groups):
                group_embeds = _cat_op_embeds(feed_operations[op_start:op_end])
                last_group = gi == len(image_groups) - 1
                need_logits = mode == "VISION" and last_group and not slot_suffix_ops
                if need_logits:
                    pending_logits, _ = decoder.feed_image_group(group_embeds, spec, return_logits=True)
                else:
                    decoder.feed_image_group(group_embeds, spec)
            _record_schema(feed_operations)
            if slot_suffix_ops:
                if mode == "VISION":
                    pending_logits, _ = decoder.feed(_cat_op_embeds(slot_suffix_ops), return_logits=True)
                else:
                    decoder.feed(_cat_op_embeds(slot_suffix_ops))
                _record_schema(slot_suffix_ops)
        elif batch_vision_feed and feed_operations:
            all_embeds_to_feed = _cat_op_embeds(feed_operations)
            if mode == "VISION":
                pending_logits, _ = decoder.feed(all_embeds_to_feed, return_logits=True)
            else:
                decoder.feed(all_embeds_to_feed)
            _record_schema(feed_operations)
        else:
            last_idx = len(feed_operations) - 1
            for op_idx, (embed, token_id) in enumerate(feed_operations):
                if mode == "VISION" and op_idx == last_idx:
                    pending_logits, _ = decoder.feed(embed, return_logits=True)
                else:
                    decoder.feed(embed)
                if token_id is not None:
                    schema_items.append(token_id)
                else:
                    embed_dim = embed.shape[0] if len(embed.shape) > 1 else 1
                    schema_items.append(("img", embed_dim))

        cost_feed = time.time() - t2

    return VisionFeedResult(
        n_tokens=total_tokens,
        audit_token_ids=[],
        schema_items=schema_items,
        logits=pending_logits,
        cost_process=cost_process,
        cost_embed=cost_embed,
        cost_feed=cost_feed,
    )


def encode_audio_streaming(host: Any, audio_waveform: np.ndarray) -> AudioFeedResult:
    host.audio_buffer = np.concatenate([host.audio_buffer, audio_waveform])

    if host.audio_chunk_idx == 0:
        required_samples = int(host.FIRST_CHUNK_MS * host.SAMPLE_RATE / 1000)
        if len(host.audio_buffer) < required_samples:
            padding = np.zeros(required_samples - len(host.audio_buffer), dtype=np.float32)
            host.audio_buffer = np.concatenate([padding, host.audio_buffer])

    need_samples = host.processor.get_streaming_chunk_size()
    if len(host.audio_buffer) < need_samples:
        return AudioFeedResult(
            success=False,
            reason=f"audio not enough: need {need_samples} samples, only {len(host.audio_buffer)}",
        )

    audio_chunk = host.audio_buffer[:need_samples]

    t0 = time.time()
    batch_feature = host.processor.process_audio_streaming(
        audio_chunk,
        reset=False,
        return_batch_feature=True,
    )
    if batch_feature is None or batch_feature.audio_features.shape[-1] == 0:
        return AudioFeedResult(success=False, reason="streaming audio processing returned empty")

    batch_feature.chunk_idx = host.audio_chunk_idx
    batch_feature.use_extra_context = True
    batch_feature.prefix_extra_frames = 0 if host.audio_chunk_idx == 0 else 2
    batch_feature.suffix_extra_frames = 2
    batch_feature = batch_feature.to(host.device)
    cost_process = time.time() - t0

    t1 = time.time()
    embeds_nested = host.model.get_audio_embedding_streaming(
        batch_feature,
        use_extra_context=batch_feature.use_extra_context,
        prefix_extra_frames=batch_feature.prefix_extra_frames,
        suffix_extra_frames=batch_feature.suffix_extra_frames,
    )
    audio_embeds = torch.cat([t for g in embeds_nested for t in g], dim=0)
    cost_embed = time.time() - t1

    if host.audio_chunk_idx == 0:
        cfg = host.processor._streaming_mel_processor.get_config()
        consumed_ms = int(cfg.get("effective_first_chunk_ms", host.FIRST_CHUNK_MS))
        consumed_samples = int(consumed_ms * host.SAMPLE_RATE / 1000)
    else:
        consumed_samples = int(host.CHUNK_MS * host.SAMPLE_RATE / 1000)

    return AudioFeedResult(
        success=True,
        n_tokens=int(audio_embeds.shape[0]),
        embeds=audio_embeds,
        cost_process=cost_process,
        cost_embed=cost_embed,
        consumed_samples=consumed_samples,
    )


def encode_audio_chunk(processor: Any, model: Any, audio_waveform: Any) -> AudioFeedResult:
    if audio_waveform is None or len(audio_waveform) == 0:
        return AudioFeedResult(success=True, n_tokens=0, embeds=None)
    t0 = time.time()
    data = processor.process_audio([np.asarray(audio_waveform, dtype=np.float32)])
    cost_process = time.time() - t0
    t1 = time.time()
    nested = model.get_audio_embedding(data, chunk_length=model.config.audio_chunk_length)
    cost_embed = time.time() - t1
    if not nested:
        return AudioFeedResult(success=True, n_tokens=0, embeds=None, cost_process=cost_process, cost_embed=cost_embed)
    embeds = torch.cat([item for group in nested for item in group], dim=0)
    return AudioFeedResult(
        success=True,
        n_tokens=int(embeds.shape[0]),
        embeds=embeds,
        cost_process=cost_process,
        cost_embed=cost_embed,
    )


def hard_reset_duplex_session(
    host: Any,
    *,
    reset_token2wav_cache: bool = False,
    reset_decoder: bool = True,
) -> None:
    if reset_decoder:
        decoder = getattr(host, "decoder", None)
        if decoder is not None and hasattr(decoder, "reset"):
            decoder.reset()
    model = getattr(host, "model", None)
    if model is not None:
        release_token2wav_stream(model)
        if hasattr(model, "audio_past_key_values"):
            model.audio_past_key_values = None
        if hasattr(model, "reset_session"):
            model.reset_session(reset_token2wav_cache=reset_token2wav_cache)
