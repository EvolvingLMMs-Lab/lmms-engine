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

import inspect
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from threading import Thread
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torch import nn
from torch.nn.utils.parametrizations import weight_norm
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaModel,
    PreTrainedModel,
    Qwen3_5PreTrainedModel,
    TextIteratorStreamer,
)
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import WeightRenaming
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import (
    MiniCPMV4_7Merger,
    MiniCPMV4_7VisionModel,
)
from transformers.models.whisper.configuration_whisper import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from .configuration_minicpmo import MiniCPMOConfig, MiniCPMTTSConfig
from .mrope_canvas import (
    CanvasStreamPositions,
    expand_1d_position_ids_to_3d,
    get_rope_index,
    uses_mrope_canvas,
)
from .processing_minicpmo import MiniCPMOProcessor
from .utils import (
    TTSSamplingParams,
    gen_logits,
    get_kv_cache_length,
    torch_clone_recursive,
)

register_checkpoint_conversion_mapping(
    "MiniCPMO",
    [
        WeightRenaming(r"resampler\.mlp\.(\d+)\.mlp\.0\.", r"resampler.mlp.\1.linear_1."),
        WeightRenaming(r"resampler\.mlp\.(\d+)\.mlp\.2\.", r"resampler.mlp.\1.linear_2."),
        WeightRenaming(
            r"^vit_merger\.(self_attn|layer_norm1|pre_norm|linear_1|linear_2)\.",
            r"vpm.vit_merger.\1.",
        ),
    ],
    overwrite=True,
)

logger = logging.getLogger(__name__)


class BatchedMiniCPMOMerger(MiniCPMV4_7Merger):
    def forward(
        self,
        hidden_states: torch.Tensor,
        target_sizes: torch.IntTensor,
    ) -> list[torch.Tensor]:
        merge_h, merge_w = self.merge_kernel_size
        cur_sizes = []
        for batch_idx in range(len(target_sizes)):
            height, width = target_sizes[batch_idx]
            height = int(height.item() if hasattr(height, "item") else height)
            width = int(width.item() if hasattr(width, "item") else width)
            cur_sizes.append((height, width))

        cur_hidden = hidden_states[0]
        for i in range(self.merger_times):
            merged_inputs = []
            next_sizes = []
            start = 0
            embed_dim = cur_hidden.shape[-1]
            for height, width in cur_sizes:
                if height % merge_h != 0 or width % merge_w != 0:
                    raise ValueError(
                        f"Patch grid ({height}, {width}) must be divisible by merge kernel size "
                        f"{self.merge_kernel_size} at merge round {i}"
                    )
                num_patches = height * width
                merged_h, merged_w = height // merge_h, width // merge_w
                merged_inputs.append(
                    cur_hidden[start : start + num_patches]
                    .view(merged_h, merge_h, merged_w, merge_w, embed_dim)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(merged_h * merged_w, merge_h * merge_w * embed_dim)
                )
                next_sizes.append((merged_h, merged_w))
                start += num_patches
            cur_hidden = self.mlp[i](torch.cat(merged_inputs, dim=0))
            cur_sizes = next_sizes

        split_sizes = [h * w for h, w in cur_sizes]
        return list(torch.split(cur_hidden, split_sizes, dim=0))


class MiniCPMOPreTrainedModel(Qwen3_5PreTrainedModel):
    config_class = MiniCPMOConfig


class MiniCPMO(MiniCPMOPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        text_model_type = getattr(config, "text_model_type", "qwen3_5_text")
        text_config = AutoConfig.for_model(text_model_type)
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9:
            # torch._grouped_mm used by the default MoE grouped implementation is H100-only in torch 2.8.
            text_config._experts_implementation = "eager"
        for key, value in config.to_dict().items():
            if hasattr(text_config, key) and key not in (
                "model_type",
                "torch_dtype",
                "base_model_ep_plan",
                "base_model_tp_plan",
            ):
                setattr(text_config, key, value)
        if isinstance(getattr(text_config, "dtype", None), str):
            text_config.dtype = getattr(torch, text_config.dtype, None)
        self.llm = AutoModelForCausalLM.from_config(text_config, attn_implementation=config._attn_implementation)

        # Duplex StreamDecoder reads the inner LLM config. mrope_mode lives on
        # MiniCPMOConfig and is not a Qwen3.5 field, so copy it across.
        self.llm.config.mrope_mode = getattr(config, "mrope_mode", "disabled")

        self.embed_dim = self.llm.config.hidden_size

        if self.config.init_vision:
            self.insert_layer_id = int(getattr(self.config, "insert_layer_id", 6))
            self.vpm = self.init_vision_module()
            self.vision_dim = self.vpm.embed_dim
            self.resampler = self.init_resampler(self.embed_dim, self.vision_dim)

        # init audio module
        if self.config.init_audio:
            self.apm = self.init_audio_module()
            audio_output_dim = int(self.apm.config.encoder_ffn_dim // 4)
            self.audio_avg_pooler = nn.AvgPool1d(self.config.audio_pool_step, stride=self.config.audio_pool_step)
            self.audio_projection_layer = MultiModalProjector(in_dim=audio_output_dim, out_dim=self.embed_dim)
            self.audio_encoder_layer = -1

        # init tts module
        if self.config.init_tts:
            self.tts = self.init_tts_module()

        self.terminators = ["<|im_end|>", "<|endoftext|>", "<|tts_eos|>"]

        self.think_str = ""
        if self.llm.__class__.__name__ in {"Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"}:
            self.think_str = "<think>\\n\\n</think>\\n\\n"

        # for streaming
        self.reset_session(reset_token2wav_cache=True)

        # streaming audio processing constants
        self.SAMPLE_RATE = 16000
        self.CHUNK_MS = 1000  # regular chunk length (ms)
        self.FIRST_CHUNK_MS = 1035  # first chunk length (ms)
        self.CNN_REDUNDANCY_MS = 0  # CNN redundancy (ms)

        self._cached_special_token_ids: Optional[Dict[str, int]] = None

        # transformers >=5 requires post_init() to populate top-level properties such as
        # all_tied_weights_keys (used by the weight loader)
        self.post_init()

    def reset_session(self, reset_token2wav_cache=True):
        self.llm_past_key_values = None
        self.audio_past_key_values = None
        self.tts_last_turn_tokens = None
        self.llm_generated = False  # last turn generated by llm or not
        self.llm_generate_completed = False
        self.new_user_msg = True

        self.session_id = None
        self._hd_canvas_positions = CanvasStreamPositions()

        if reset_token2wav_cache:
            self.token2wav_cache = None

    def _ensure_hd_canvas_positions(self) -> CanvasStreamPositions:
        if not hasattr(self, "_hd_canvas_positions") or self._hd_canvas_positions is None:
            self._hd_canvas_positions = CanvasStreamPositions()
        return self._hd_canvas_positions

    def init_streaming_processor(self):
        self.prepare_processor(processor=None, tokenizer=None)

        if hasattr(self.processor, "set_streaming_mode"):
            self.processor.set_streaming_mode(
                mode="exact",
                chunk_ms=self.CHUNK_MS,
                first_chunk_ms=self.FIRST_CHUNK_MS,
                cnn_redundancy_ms=self.CNN_REDUNDANCY_MS,
                enable_sliding_window=True,
                slide_trigger_seconds=30.0,
                slide_stride_seconds=10.0,
            )
            self.processor.reset_streaming()
            self.audio_chunk_idx = 0

    def init_vision_module(self):
        if self.config._attn_implementation == "eager":
            self.config.vision_config._attn_implementation = "eager"
        else:
            try:
                import flash_attn  # noqa: F401

                has_flash_attn = True
            except Exception:
                has_flash_attn = False

            if has_flash_attn:
                self.config.vision_config._attn_implementation = "flash_attention_2"
            else:
                logger.warning("flash-attn is not available; vision tower falls back to sdpa attention.")
                self.config.vision_config._attn_implementation = "sdpa"

        self.config.vision_config.insert_layer_id = int(getattr(self.config, "insert_layer_id", 6))
        model = MiniCPMV4_7VisionModel(self.config.vision_config)
        if self.config.drop_vision_last_layer:
            model.encoder.layers = model.encoder.layers[:-1]

        setattr(model, "embed_dim", model.embeddings.embed_dim)
        setattr(model, "patch_size", model.embeddings.patch_size)

        return model

    def init_resampler(self, embed_dim, vision_dim):
        from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import (
            MiniCPMV4_7Config,
        )

        cfg = MiniCPMV4_7Config(
            text_config={"hidden_size": embed_dim, "model_type": "qwen3_5_text"},
            vision_config={"hidden_size": vision_dim, "model_type": "minicpmv4_7_vision"},
            merge_kernel_size=self.config.merge_kernel_size,
            merger_times=self.config.merger_times,
        )
        return BatchedMiniCPMOMerger(cfg)

    def load_state_dict(self, state_dict, *args, **kwargs):
        remapped = None
        for key, value in state_dict.items():
            if key.startswith("resampler."):
                suffix = key[len("resampler.") :]
                new_suffix = re.sub(r"(mlp\.\d+)\.mlp\.0", r"\1.linear_1", suffix)
                new_suffix = re.sub(r"(mlp\.\d+)\.mlp\.2", r"\1.linear_2", new_suffix)
                if new_suffix != suffix:
                    if remapped is None:
                        remapped = dict(state_dict)
                    del remapped[key]
                    remapped["resampler." + new_suffix] = value
            elif key.startswith(("vit_merger.mlp.", "vit_merger.layer_norm2.")):
                if remapped is None:
                    remapped = dict(state_dict)
                del remapped[key]
            elif re.match(r"^vit_merger\.(self_attn|layer_norm1|pre_norm|linear_1|linear_2)\.", key):
                if remapped is None:
                    remapped = dict(state_dict)
                del remapped[key]
                remapped["vpm." + key] = value
        if remapped is not None:
            state_dict = remapped
        return super().load_state_dict(state_dict, *args, **kwargs)

    def init_audio_module(self):
        if self.config._attn_implementation == "eager":
            self.config.audio_config._attn_implementation = "eager"
        else:
            # using flash_attention_2 will cause: RuntimeError: cu_seqlens_q must have shape (batch_size + 1)
            self.config.audio_config._attn_implementation = "sdpa"

        return MiniCPMWhisperEncoder(self.config.audio_config)

    def init_tts_module(self):
        if self.config._attn_implementation == "flash_attention_2":
            self.config.tts_config.attn_implementation = "flash_attention_2"
        else:
            self.config.tts_config.attn_implementation = "eager"

        return MiniCPMTTS(config=self.config.tts_config, audio_tokenizer=None)

    def _ensure_asset_dir(self, asset_subpath: str, model_dir: Optional[str] = None) -> str:
        """Ensure asset directory exists, downloading from HF if needed."""
        model_dir = model_dir or os.path.join(self.config._name_or_path, asset_subpath)
        if not os.path.exists(model_dir):
            from huggingface_hub import snapshot_download

            repo_dir = snapshot_download(
                repo_id="openbmb/MiniCPM-o-5",
                allow_patterns=[f"{asset_subpath}/**"],
            )
            model_dir = os.path.join(repo_dir, asset_subpath)
        assert os.path.exists(model_dir), f"Asset directory not found: {model_dir}"
        return model_dir

    def init_tts(self, model_dir=None, enable_float16=False, n_timesteps=10, **kwargs):
        try:
            from stepaudio2 import Token2wav
        except ImportError as exc:
            raise ImportError("Please install minicpmo-utils >= 2.0.1 with TTS dependencies") from exc

        if self.config.tts_config.audio_tokenizer_type != "s3tokenizer_step_audio":
            logger.warning("audio tokenizer type is set to s3tokenizer_step_audio")
            self.tts.config.audio_tokenizer_type = "s3tokenizer_step_audio"

        model_dir = self._ensure_asset_dir("assets/token2wav_causal_vocoder", model_dir)
        self.tts.audio_tokenizer = Token2wav(model_dir, float16=enable_float16, n_timesteps=n_timesteps)
        logger.info(
            "Token2wav FM=%s streaming_vocoder=%s config=%s nonstream_vocoder=%s",
            self.tts.audio_tokenizer.model_path,
            self.tts.audio_tokenizer.vocoder_checkpoint,
            self.tts.audio_tokenizer.vocoder_config,
            self.tts.audio_tokenizer.original_vocoder_checkpoint,
        )
        return self.tts.audio_tokenizer

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.llm.embed_tokens = value

    def get_output_embeddings(self):
        return self.llm.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.llm.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.llm = decoder

    def get_decoder(self):
        return self.llm

    @staticmethod
    def get_sys_prompt(ref_audio=None, mode="default", language="en", ref_audio_max_ms=None):
        if ref_audio is not None:
            if isinstance(ref_audio, str):
                import os

                import librosa

                if os.path.isfile(ref_audio):
                    duration = ref_audio_max_ms / 1000.0 if ref_audio_max_ms else None
                    ref_audio, _ = librosa.load(ref_audio, sr=16000, mono=True, duration=duration)
                else:
                    logger.error(f"Could not find {ref_audio}")
                    ref_audio = None

            assert isinstance(ref_audio, np.ndarray), "ref_audio error"

        if mode == "omni":
            if language == "zh":
                sys_prompt = ""
                vc_prompt_prefix = "模仿音频样本的音色并生成新的内容。"
                vc_prompt_suffix = "请用这种声音风格来为用户提供帮助。 请认真、高质量地回复用户的问题。 请用高自然度的方式和用户聊天。"
            else:
                sys_prompt = ""
                vc_prompt_prefix = sys_prompt + "Clone the voice in the provided audio prompt."
                vc_prompt_suffix = "As an assistant, you will speak using this voice style."

            if ref_audio is not None:
                sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio, vc_prompt_suffix]}
            else:
                sys_msgs = {"role": "system", "content": [sys_prompt]}

            return sys_msgs
        elif mode == "audio_assistant":
            if language == "zh":
                vc_prompt_prefix = "模仿音频样本的音色并生成新的内容。"
                vc_prompt_suffix = "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。"
            else:
                vc_prompt_prefix = "Clone the voice in the provided audio prompt."
                vc_prompt_suffix = "Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style. You are a helpful assistant developed by ModelBest: MiniCPM-Omni."

            if ref_audio is not None:
                sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio, vc_prompt_suffix]}
            else:
                logger.warning(
                    "Warning: ref_audio is None, speech generation will be performed based on the default voice."
                )
                sys_msgs = {"role": "system", "content": ["Use the <reserved_53> voice.", vc_prompt_suffix]}

            return sys_msgs
        elif mode == "audio_roleplay":
            if language == "zh":
                vc_prompt_prefix = "模仿输入音频中的声音特征。"
                vc_prompt_suffix = "假装你是上述音频中的人物，与我进行对话。"
            else:
                vc_prompt_prefix = "Clone the voice in the provided audio prompt."
                vc_prompt_suffix = "Try to role-play the character based on the audio prompt above."

            if ref_audio is not None:
                sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio, vc_prompt_suffix]}
            else:
                sys_msgs = {"role": "system", "content": ["Use the <reserved_53> voice.", vc_prompt_suffix]}

            return sys_msgs
        elif mode == "voice_cloning":
            if language == "zh":
                vc_prompt_prefix = "模仿输入音频中的声音特征。"
            else:
                vc_prompt_prefix = "Clone the voice in the provided audio prompt."

            if ref_audio is not None:
                sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio]}
            else:
                raise ValueError("ref_audio con't be None in voice_cloning mode.")

            return sys_msgs
        else:
            sys_prompt = "You are a helpful assistant. You can accept audio and text input and output voice and text."
            sys_msgs = {"role": "system", "content": [sys_prompt]}

            return sys_msgs

    @staticmethod
    def subsequent_chunk_mask(
        size: int,
        chunk_size: int,
        num_left_chunks: int = -1,
        device: torch.device = torch.device("cpu"),
        num_lookhead: int = 0,
    ) -> torch.Tensor:
        """Create mask for subsequent steps (size, size) with chunk size,
        this is for streaming encoder

        Args:
            size (int): size of mask
            chunk_size (int): size of chunk
            num_left_chunks (int): number of left chunks
                <0: use full chunk
                >=0: use num_left_chunks
            device (torch.device): "cpu" or "cuda" or torch.Tensor.device
            num_lookhead:

        Returns:
            torch.Tensor: mask
        """
        ret = torch.zeros(size, size, device=device, dtype=torch.bool)
        for i in range(size):
            if num_left_chunks < 0:
                start = 0
            else:
                start = max((i // chunk_size - num_left_chunks) * chunk_size, 0)
            ending = min((i // chunk_size + 1) * chunk_size + num_lookhead, size)
            ret[i, start:ending] = True
        return ret

    def _get_feat_extract_output_lengths(self, input_lengths: torch.LongTensor):
        """Computes the output length of the convolutional layers and the output length of the audio encoder"""
        input_lengths_after_cnn = (input_lengths - 1) // 2 + 1
        input_lengths_after_pooling = (
            input_lengths_after_cnn - self.config.audio_pool_step
        ) // self.config.audio_pool_step + 1
        input_lengths_after_pooling = input_lengths_after_pooling.to(dtype=torch.int32)

        return input_lengths_after_cnn, input_lengths_after_pooling

    def get_vision_embedding(self, data):
        if "vision_hidden_states" not in data:
            dtype = self.llm.model.embed_tokens.weight.dtype
            device = self.llm.model.embed_tokens.weight.device
            tgt_sizes = data["tgt_sizes"]
            pixel_values_list = data["pixel_values"]
            vision_hidden_states = []
            all_pixel_values = []
            img_cnt = []
            for pixel_values in pixel_values_list:
                img_cnt.append(len(pixel_values))
                all_pixel_values.extend(pixel_values)

            downsample_mode = getattr(self.config, "downsample_mode", "16x")
            use_vit_merger = downsample_mode != "4x"

            # exist image
            if all_pixel_values:
                tgt_sizes = [tgt_size for tgt_size in tgt_sizes if isinstance(tgt_size, torch.Tensor)]
                tgt_sizes = torch.vstack(tgt_sizes).type(torch.int32)

                all_pixel_values = torch.concat(all_pixel_values, dim=-1).unsqueeze(0).type(dtype)
                vision_outputs = self.vpm(
                    all_pixel_values,
                    target_sizes=tgt_sizes,
                    use_vit_merger=use_vit_merger,
                )
                if use_vit_merger:
                    tgt_sizes = tgt_sizes // 2
                vision_embedding = vision_outputs.last_hidden_state
                vision_embedding = self.resampler(vision_embedding, tgt_sizes)

                start = 0
                for pixel_values in pixel_values_list:
                    img_cnt = len(pixel_values)
                    if img_cnt > 0:
                        vision_hidden_states.append(vision_embedding[start : start + img_cnt])
                        start += img_cnt
                    else:
                        vision_hidden_states.append([])
            else:  # no image
                if self.training:
                    dummy_image = torch.zeros(
                        (1, 3, self.config.patch_size * 8, self.config.patch_size * 8),
                        device=device,
                        dtype=dtype,
                    )
                    tgt_sizes = torch.tensor([[8, 8]], dtype=torch.int32)
                    vision_outputs = self.vpm(
                        dummy_image,
                        target_sizes=tgt_sizes,
                        use_vit_merger=use_vit_merger,
                    )
                    if use_vit_merger:
                        tgt_sizes = tgt_sizes // 2
                    dummy_feature = self.resampler(vision_outputs.last_hidden_state, tgt_sizes)
                else:
                    dummy_feature = []
                for _ in range(len(pixel_values_list)):
                    vision_hidden_states.append(dummy_feature)
        else:
            vision_hidden_states = data["vision_hidden_states"]

        return vision_hidden_states

    def get_vllm_embedding(self, data):
        vision_hidden_states = self.get_vision_embedding(data)

        if hasattr(self.llm.config, "scale_emb"):
            vllm_embedding = self.llm.model.embed_tokens(data["input_ids"]) * self.llm.config.scale_emb
        else:
            vllm_embedding = self.llm.model.embed_tokens(data["input_ids"])

        vision_hidden_states = [
            i.type(vllm_embedding.dtype) if isinstance(i, torch.Tensor) else i for i in vision_hidden_states
        ]

        bs = len(data["input_ids"])
        for i in range(bs):
            cur_vs_hs = vision_hidden_states[i]
            if len(cur_vs_hs) > 0:
                cur_vllm_emb = vllm_embedding[i]
                cur_image_bound = data["image_bound"][i]
                if len(cur_image_bound) > 0:
                    for image_idx, (bound_start, bound_end) in enumerate(cur_image_bound):
                        image_indices = torch.arange(
                            bound_start,
                            bound_end,
                            dtype=torch.long,
                            device=vllm_embedding.device,
                        )
                        cur_vllm_emb[image_indices] = cur_vs_hs[image_idx].to(cur_vllm_emb.dtype)
                elif self.training:
                    cur_vllm_emb += cur_vs_hs[0].mean() * 0

        return vllm_embedding, vision_hidden_states

    @torch.no_grad()
    def get_audio_embedding_streaming(
        self,
        data,
        use_extra_context=False,
        prefix_extra_frames=1,
        suffix_extra_frames=1,
        cnn_min_length=None,
    ):
        """Extract audio embeddings in a streaming manner using cached key-value pairs.

        This method processes incoming audio features incrementally and stores/updates `past_key_values`
        for faster inference on subsequent audio frames. It only supports batch_size=1 and is intended
        for streaming scenarios.

        Args:
            data (dict):
                - **"audio_features"** (`torch.FloatTensor`): Input mel-spectrograms of shape `(batch_size, 80, frames)`.
                - **"audio_feature_lens"** (List[List[int]]): Lengths of each audio segment for each item in the batch.
            use_extra_context (bool): If True, assumes input contains extra frames for CNN context.
            prefix_extra_frames (int): Number of prefix extra frames.
            suffix_extra_frames (int): Number of suffix extra frames.
            cnn_min_length (int): Minimum length for CNN input padding.

        Returns:
            List[List[torch.Tensor]]: audio embeddings
        """
        wavforms = data.get("audio_features", [])  # (bs, 80, frames) or [], multi audios need filled in advance
        audio_feature_lens_raw = data.get("audio_feature_lens", [])  # list, [[x1, x2], [y1], [z1]]

        # exist audio
        if len(wavforms) > 0:
            audio_feature_lens = torch.hstack(audio_feature_lens_raw)
            batch_size, _, max_mel_seq_len = wavforms.shape
            assert batch_size == 1
            max_seq_len = (max_mel_seq_len - 1) // 2 + 1

            # whisper's past_key_values management (core)
            if self.audio_past_key_values is not None:
                cache_length = get_kv_cache_length(self.audio_past_key_values)
                apm_max_len = self.apm.embed_positions.weight.shape[0]
                if cache_length + max_seq_len >= apm_max_len:
                    logger.warning(
                        f"audio_past_key_values length {cache_length + max_seq_len} exceed {apm_max_len}, reset."
                    )
                    self.audio_past_key_values = None

            # build attention mask (bidirectional attention, same as offline mode)
            batch_size, _, max_mel_seq_len = wavforms.shape
            current_seq_len = (max_mel_seq_len - 1) // 2 + 1
            # if use extra context, need to adjust sequence length
            if use_extra_context:
                # calculate actual sequence length after removing redundancy
                # conv2's stride=2, so the mapping from mel frames to output frames is ceil(x/2)
                prefix_to_remove = (prefix_extra_frames + 1) // 2 if prefix_extra_frames > 0 else 0
                suffix_to_remove = (suffix_extra_frames + 1) // 2 if suffix_extra_frames > 0 else 0
                current_seq_len = current_seq_len - prefix_to_remove - suffix_to_remove
            # calculate history length (if there is KV cache)
            if self.audio_past_key_values is not None:
                past_len = get_kv_cache_length(self.audio_past_key_values)  # get history sequence length
                total_seq_len = past_len + current_seq_len
            else:
                past_len = 0
                total_seq_len = current_seq_len
            # create bidirectional attention mask (full attention)
            audio_attention_mask = torch.zeros(
                (batch_size, 1, current_seq_len, total_seq_len),
                dtype=self.apm.conv1.weight.dtype,
                device=wavforms.device,
            )

            # Step 1: APM processing
            audio_outputs = self.apm(
                wavforms,
                past_key_values=self.audio_past_key_values,
                use_cache=True,
                output_hidden_states=True,
                attention_mask=audio_attention_mask,
                use_extra_context=use_extra_context,
                prefix_extra_frames=prefix_extra_frames,
                suffix_extra_frames=suffix_extra_frames,
                cnn_min_length=cnn_min_length,
            )

            if hasattr(self, "audio_encoder_layer"):
                audio_states = audio_outputs.hidden_states[self.audio_encoder_layer]
            else:
                audio_states = audio_outputs.last_hidden_state

            self.audio_past_key_values = getattr(audio_outputs, "cache", None)
            if self.audio_past_key_values is None:
                self.audio_past_key_values = getattr(audio_outputs, "past_key_values", None)

            # Step 2: Projection
            audio_embeds = self.audio_projection_layer(audio_states)

            # Step 3: Pooling
            audio_embeds = audio_embeds.transpose(1, 2)
            audio_embeds = self.audio_avg_pooler(audio_embeds)
            audio_embeds = audio_embeds.transpose(1, 2)

            _, feature_lens_after_pooling = self._get_feat_extract_output_lengths(audio_feature_lens)

            num_audio_tokens = feature_lens_after_pooling

            final_audio_embeds = []
            idx = 0
            for i in range(len(audio_feature_lens_raw)):
                target_audio_embeds = []
                for _ in range(len(audio_feature_lens_raw[i])):
                    target_audio_embeds.append(audio_embeds[idx, : num_audio_tokens[idx], :])
                    idx += 1
                final_audio_embeds.append(target_audio_embeds)

                return final_audio_embeds
            else:
                return final_audio_embeds
        else:
            return []

    @torch.no_grad()
    def get_audio_embedding(self, data, chunk_length=-1, dummy=True):
        wavforms = data.get("audio_features", [])  # (bs, 80, frames) or [], multi audios need filled in advance
        audio_feature_lens_raw = data.get("audio_feature_lens", [])  # list, [[x1, x2], [y1], [z1]]

        if len(wavforms) > 0:
            non_empty_lens = [
                lens.to(dtype=torch.long, device=wavforms.device)
                if torch.is_tensor(lens)
                else torch.as_tensor(lens, dtype=torch.long, device=wavforms.device)
                for lens in audio_feature_lens_raw
                if len(lens) > 0
            ]
            if not non_empty_lens:
                return [[] for _ in range(len(audio_feature_lens_raw))]
            audio_feature_lens = torch.hstack(non_empty_lens)
            batch_size, _, max_mel_seq_len = wavforms.shape
            max_seq_len = (max_mel_seq_len - 1) // 2 + 1

            # Create a sequence tensor of shape (batch_size, max_seq_len)
            seq_range = (
                torch.arange(
                    0,
                    max_seq_len,
                    dtype=audio_feature_lens.dtype,
                    device=audio_feature_lens.device,
                )
                .unsqueeze(0)
                .expand(batch_size, max_seq_len)
            )
            lengths_expand = audio_feature_lens.unsqueeze(1).expand(batch_size, max_seq_len)
            # Create mask
            padding_mask = seq_range >= lengths_expand  # 1 for padded values

            audio_attention_mask_ = padding_mask.view(batch_size, 1, 1, max_seq_len).expand(
                batch_size, 1, max_seq_len, max_seq_len
            )
            audio_attention_mask = audio_attention_mask_.to(
                dtype=self.apm.conv1.weight.dtype, device=self.apm.conv1.weight.device
            )

            if chunk_length > 0:
                chunk_num_frame = int(chunk_length * 50)
                chunk_mask = self.subsequent_chunk_mask(
                    size=max_seq_len,
                    chunk_size=chunk_num_frame,
                    num_left_chunks=-1,
                    device=audio_attention_mask_.device,
                )
                audio_attention_mask_ = torch.logical_or(audio_attention_mask_, torch.logical_not(chunk_mask))

            audio_attention_mask[audio_attention_mask_] = float("-inf")
            audio_states = self.apm(
                wavforms, output_hidden_states=True, attention_mask=audio_attention_mask
            ).hidden_states[self.audio_encoder_layer]
            audio_embeds = self.audio_projection_layer(audio_states)

            audio_embeds = audio_embeds.transpose(1, 2)
            audio_embeds = self.audio_avg_pooler(audio_embeds)
            audio_embeds = audio_embeds.transpose(1, 2)

            _, feature_lens_after_pooling = self._get_feat_extract_output_lengths(audio_feature_lens)

            num_audio_tokens = feature_lens_after_pooling

            final_audio_embeds = []
            idx = 0
            for i in range(len(audio_feature_lens_raw)):
                target_audio_embeds = []
                for _ in range(len(audio_feature_lens_raw[i])):
                    target_audio_embeds.append(audio_embeds[idx, : num_audio_tokens[idx], :])
                    idx += 1
                final_audio_embeds.append(target_audio_embeds)
            return final_audio_embeds
        elif self.training and dummy:
            dtype = self.apm.embed_positions.weight.dtype
            device = self.apm.embed_positions.weight.device

            dummy_wavs = torch.zeros((1, 80, 100), device=device, dtype=dtype)
            audio_states = self.apm(dummy_wavs, output_hidden_states=True).hidden_states[self.audio_encoder_layer]

            audio_embeds = self.audio_projection_layer(audio_states)

            audio_embeds = audio_embeds.transpose(1, 2)
            audio_embeds = self.audio_avg_pooler(audio_embeds)
            audio_embeds = audio_embeds.transpose(1, 2)
            return [audio_embeds]
        else:
            return []

    def get_omni_embedding(self, data, input_embeddings, chunk_length=-1, stream_input=False):
        """
        Args:
            data:
            input_embeddings:
            chunk_length: whisper use full attention or chunk attention
            stream_input: use streaming audio embedding or not

        Returns:
            final embeddings with audio feature
        """
        if stream_input:
            audio_embeddings = self.get_audio_embedding_streaming(data)
        else:
            audio_embeddings = self.get_audio_embedding(data, chunk_length)

        bs = len(input_embeddings)
        if len(data.get("audio_features", [])) > 0:
            assert len(audio_embeddings) == len(input_embeddings)

            if len(audio_embeddings) > 0:
                audio_bounds = data["audio_bounds"]

                if self.config.stream_input:
                    if stream_input:
                        assert bs == 1, "audio stream_input mode only support batch size 1"
                    for i in range(bs):
                        if not audio_embeddings[i]:
                            continue
                        audio_embs = torch.cat(audio_embeddings[i], dim=0).to(
                            device=input_embeddings.device, dtype=input_embeddings.dtype
                        )
                        audio_start_pos = 0
                        for bound in audio_bounds[i]:
                            audio_len = bound[1] - bound[0]
                            input_embeddings[i, bound[0] : bound[1]] = audio_embs[
                                audio_start_pos : audio_start_pos + audio_len, :
                            ]
                            audio_start_pos += audio_len
                else:
                    for i in range(bs):
                        audio_embs = audio_embeddings[i]
                        bounds = audio_bounds[i]
                        for embs, bound in zip(audio_embs, bounds):
                            audio_indices = torch.arange(bound[0], bound[1], dtype=torch.long).to(
                                input_embeddings.device
                            )

                            if embs.shape[0] != len(audio_indices):
                                raise ValueError(
                                    f"Shape mismatch: Trying to assign embeddings of shape {embs.shape} "
                                    f"to input indices of length {len(audio_indices)}"
                                )
                            input_embeddings[i, audio_indices] = embs.to(input_embeddings.dtype)
        elif self.training:
            for i in range(bs):
                # dummy audio_embedings
                input_embeddings += audio_embeddings[0].mean() * 0

        return input_embeddings

    def _get_special_token_ids(self, tokenizer=None) -> Dict[str, int]:
        """Return the special-token-id dict needed by canvas M-RoPE."""
        if self._cached_special_token_ids is not None:
            return self._cached_special_token_ids
        if isinstance(tokenizer, (list, tuple)):
            tokenizer = None
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if tokenizer is None and hasattr(self, "processor") and self.processor is not None:
            tokenizer = self.processor.tokenizer
        if tokenizer is None:
            return {}
        ids: Dict[str, int] = {}
        _map = {
            "im_start_id": "<image>",
            "im_end_id": "</image>",
            "slice_start_id": "<slice>",
            "slice_end_id": "</slice>",
        }
        for key, token in _map.items():
            tid = tokenizer.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                ids[key] = tid
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        if newline_ids:
            ids["newline_id"] = newline_ids[0]
        self._cached_special_token_ids = ids
        return ids

    def _text_position_ids(self, input_ids, attention_mask, past_key_values_length=0):
        """Compute standard 1-D text position ids ``(batch, seq)``."""
        if attention_mask is not None:
            text_positions = attention_mask.long().cumsum(-1) - 1
            return text_positions.masked_fill(attention_mask == 0, 0)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        batch_size, seq_length = input_ids.shape
        return (
            torch.arange(past_key_values_length, past_key_values_length + seq_length, device=input_ids.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

    def _compute_canvas_position_ids(
        self, input_ids, attention_mask, image_bound, tgt_sizes, start_pos: int = 0, tokenizer=None
    ):
        """Compute (4, B, S) canvas M-RoPE position IDs: [text, T, H, W]."""
        bsz = input_ids.shape[0] if input_ids.ndim > 1 else 1
        device = input_ids.device
        empty = torch.zeros(0, 2, dtype=torch.long, device=device)

        def _normalize_per_sample(val):
            if val is None:
                return [empty] * bsz
            if isinstance(val, torch.Tensor):
                if val.ndim == 3:
                    return [val[b].to(device=device, dtype=torch.long) for b in range(val.shape[0])]
                if val.ndim == 2:
                    return [val.to(device=device, dtype=torch.long)] * bsz
                return [empty] * bsz
            if isinstance(val, (list, tuple)):
                if len(val) == 0:
                    return [empty] * bsz
                if (
                    bsz == 1
                    and isinstance(val[0], (list, tuple))
                    and len(val[0]) == 2
                    and isinstance(val[0][0], (int, float))
                ):
                    return [torch.tensor(val, dtype=torch.long, device=device)]
                out = []
                for item in val:
                    if isinstance(item, torch.Tensor):
                        out.append(
                            item.to(device=device, dtype=torch.long).reshape(-1, 2) if item.numel() > 0 else empty
                        )
                    elif hasattr(item, "__len__") and len(item) > 0:
                        out.append(torch.tensor(item, dtype=torch.long, device=device).reshape(-1, 2))
                    else:
                        out.append(empty)
                return out
            return [empty] * bsz

        image_bound = _normalize_per_sample(image_bound)
        tgt_sizes = _normalize_per_sample(tgt_sizes)
        has_images = any(b.numel() > 0 for b in image_bound) and any(t.numel() > 0 for t in tgt_sizes)

        special_token_ids = self._get_special_token_ids(tokenizer=tokenizer)
        required_keys = ("im_start_id", "im_end_id", "slice_start_id", "slice_end_id")
        if has_images and any(k not in special_token_ids for k in required_keys):
            missing = [k for k in required_keys if k not in special_token_ids]
            raise RuntimeError(
                f"Canvas M-RoPE requires special token IDs {missing}; "
                "pass `tokenizer` or initialize `model.processor` before multimodal forward/generate."
            )

        mrope_position_ids, rope_deltas = get_rope_index(
            input_ids,
            attention_mask,
            image_bound,
            tgt_sizes,
            special_token_ids,
            mrope_mode="canvas",
            start_pos=start_pos,
        )
        text_position_ids = self._text_position_ids(input_ids, attention_mask)
        position_ids = torch.cat([text_position_ids.unsqueeze(0), mrope_position_ids], dim=0)
        return position_ids, rope_deltas

    def _compute_position_ids(self, data):
        """Compute position IDs: canvas (4,B,S) M-RoPE [text,T,H,W] when enabled, else passthrough."""
        mrope_mode = getattr(self.config, "mrope_mode", None)
        if uses_mrope_canvas(mrope_mode) and "image_bound" in data:
            input_ids = data["input_ids"]
            attention_mask = data.get("attention_mask")
            image_bound = data["image_bound"]
            tgt_sizes = data.get("tgt_sizes")
            position_ids, _ = self._compute_canvas_position_ids(
                input_ids,
                attention_mask,
                image_bound,
                tgt_sizes,
            )
            return position_ids
        elif uses_mrope_canvas(mrope_mode):
            input_ids = data["input_ids"]
            attention_mask = data.get("attention_mask")
            mrope_3d = expand_1d_position_ids_to_3d(input_ids, attention_mask)
            text_pos = self._text_position_ids(input_ids, attention_mask)
            return torch.cat([text_pos.unsqueeze(0), mrope_3d], dim=0)
        else:
            position_ids = data["position_ids"]
            if position_ids.dtype != torch.int64:
                position_ids = position_ids.long()
            return position_ids

    def forward(self, data, **kwargs):
        vllm_embedding, vision_hidden_states = self.get_vllm_embedding(data)
        vllm_embedding = self.get_omni_embedding(
            data,
            input_embeddings=vllm_embedding,
            chunk_length=self.config.audio_chunk_length,
        )

        position_ids = self._compute_position_ids(data)

        return self.llm(
            input_ids=None,
            position_ids=position_ids,
            inputs_embeds=vllm_embedding,
            **kwargs,
        )

    def _decode(self, inputs_embeds, tokenizer, attention_mask, **kwargs):
        terminators = [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        outputs = self.llm.generate(
            inputs_embeds=inputs_embeds,
            pad_token_id=0,
            eos_token_id=terminators,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict_in_generate=True,
            **kwargs,
        )
        return outputs

    def _decode_stream(self, inputs_embeds, tokenizer, **kwargs):
        terminators = [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        streamer = TextIteratorStreamer(tokenizer=tokenizer, skip_special_tokens=True)
        generation_config = {
            "inputs_embeds": inputs_embeds,
            "pad_token_id": 0,
            "eos_token_id": terminators,
            "streamer": streamer,
        }
        kwargs.pop("streamer", None)
        generation_config.update(kwargs)
        thread = Thread(target=self.llm.generate, kwargs=generation_config)
        thread.start()
        return streamer

    def _generate_streamer_compatible(
        self,
        input_ids=None,
        pixel_values=None,
        tgt_sizes=None,
        audio_features=None,
        audio_feature_lens=None,
        image_bound=None,
        audio_bounds=None,
        spk_bounds=None,
        attention_mask=None,
        tokenizer=None,
        vision_hidden_states=None,
        streamer=None,
        stopping_criteria=None,
        generation_config=None,
        **kwargs,
    ):
        device = self.llm.model.embed_tokens.weight.device
        input_ids = self._to_device(input_ids, device)
        audio_features = self._to_device(audio_features, device)
        audio_feature_lens = self._to_device(audio_feature_lens, device)
        image_bound = self._to_device(image_bound, device)
        audio_bounds = self._to_device(audio_bounds, device)
        spk_bounds = self._to_device(spk_bounds, device)
        attention_mask = self._to_device(attention_mask, device)
        tgt_sizes = self._to_device(tgt_sizes, device)
        pixel_values = self._to_device(pixel_values, device)

        if input_ids is None:
            input_ids = torch.zeros(
                (len(audio_features) if audio_features is not None else 1, 0),
                dtype=torch.long,
                device=device,
            )

        batch_size = input_ids.shape[0]
        if pixel_values is None:
            pixel_values = [[] for _ in range(batch_size)]
        if tgt_sizes is None:
            tgt_sizes = [[] for _ in range(batch_size)]
        if image_bound is None:
            image_bound = [[] for _ in range(batch_size)]
        if audio_features is None:
            audio_features = []
        if audio_bounds is None:
            audio_bounds = [[] for _ in range(batch_size)]

        model_inputs = {
            "input_ids": input_ids,
            "audio_features": audio_features,
            "audio_feature_lens": audio_feature_lens,
            "image_bound": image_bound,
            "audio_bounds": audio_bounds,
            "spk_bounds": spk_bounds,
        }

        if vision_hidden_states is None:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["tgt_sizes"] = tgt_sizes
        else:
            model_inputs["vision_hidden_states"] = vision_hidden_states

        with torch.inference_mode():
            inputs_embeds, _ = self.get_vllm_embedding(model_inputs)
            inputs_embeds = self.get_omni_embedding(
                model_inputs,
                input_embeddings=inputs_embeds,
                chunk_length=self.config.audio_chunk_length,
            )

            gen_kwargs = {
                "inputs_embeds": inputs_embeds,
                "pad_token_id": 0,
            }
            resolved_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            if resolved_tokenizer is not None and not isinstance(resolved_tokenizer, (list, tuple)):
                gen_kwargs["tokenizer"] = resolved_tokenizer
            eos_token_id = self._streamer_eos_token_ids(tokenizer, generation_config)
            if eos_token_id is not None:
                gen_kwargs["eos_token_id"] = eos_token_id
            if attention_mask is not None:
                gen_kwargs["attention_mask"] = attention_mask
            if uses_mrope_canvas(getattr(self.config, "mrope_mode", None)):
                position_ids, _ = self._compute_canvas_position_ids(
                    input_ids,
                    attention_mask,
                    image_bound,
                    tgt_sizes,
                    tokenizer=tokenizer,
                )
                gen_kwargs["position_ids"] = position_ids
            if streamer is not None:
                gen_kwargs["streamer"] = streamer
            if stopping_criteria is not None:
                gen_kwargs["stopping_criteria"] = stopping_criteria
            if generation_config is not None:
                gen_kwargs["generation_config"] = generation_config
            kwargs.pop("image_sizes", None)
            kwargs.pop("return_dict_in_generate", None)
            gen_kwargs.update(kwargs)

            sequences = self.llm.generate(**gen_kwargs)
            sequences = getattr(sequences, "sequences", sequences)

        prefix = input_ids
        if prefix.shape[-1] == 0:
            return sequences
        return torch.cat([prefix, sequences], dim=-1)

    def _streamer_eos_token_ids(self, tokenizer, generation_config):
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        if tokenizer is not None:
            if isinstance(tokenizer, (list, tuple)):
                return tokenizer
            return [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        if generation_config is not None and generation_config.eos_token_id is not None:
            return generation_config.eos_token_id
        special_token_ids = self._get_special_token_ids()
        if special_token_ids:
            return [special_token_ids[i] for i in self.terminators if i in special_token_ids]
        return None

    @staticmethod
    def _to_device(value, device=None):
        if isinstance(value, (list, tuple)):
            converted = [MiniCPMO._to_device(item, device) for item in value]
            return type(value)(converted) if isinstance(value, tuple) else converted
        if isinstance(value, torch.Tensor):
            return value.to(device)
        return value

    def _decode_text(self, result_ids, tokenizer):
        terminators = [
            tid
            for tid in (tokenizer.convert_tokens_to_ids(i) for i in self.terminators)
            if isinstance(tid, int) and tid >= 0
        ]
        result_text = []
        for result in result_ids:
            result = result[result != 0]
            if result.numel() == 0:
                result_text.append("")
                continue
            if result[0] == tokenizer.bos_id:
                result = result[1:]
                if result.numel() == 0:
                    result_text.append("")
                    continue
            if terminators:
                term_tensor = torch.tensor(terminators, device=result.device, dtype=result.dtype)
                term_indices = torch.nonzero(torch.isin(result, term_tensor), as_tuple=False)
                if term_indices.numel() > 0:
                    result = result[: int(term_indices[0].item())]
                    if result.numel() == 0:
                        result_text.append("")
                        continue
            result_text.append(tokenizer.decode(result))
        return result_text

    @torch.inference_mode()
    def generate(
        self,
        input_ids=None,
        pixel_values=None,
        tgt_sizes=None,
        audio_features=None,
        audio_feature_lens=None,
        image_bound=None,
        audio_bounds=None,
        spk_bounds=None,
        attention_mask=None,
        tokenizer=None,
        vision_hidden_states=None,
        stream=False,
        **kwargs,
    ):
        if "stopping_criteria" in kwargs or kwargs.get("streamer") is not None:
            return self._generate_streamer_compatible(
                input_ids=input_ids,
                pixel_values=pixel_values,
                tgt_sizes=tgt_sizes,
                audio_features=audio_features,
                audio_feature_lens=audio_feature_lens,
                image_bound=image_bound,
                audio_bounds=audio_bounds,
                spk_bounds=spk_bounds,
                attention_mask=attention_mask,
                tokenizer=tokenizer,
                vision_hidden_states=vision_hidden_states,
                stopping_criteria=kwargs.pop("stopping_criteria", None),
                **kwargs,
            )
        assert input_ids is not None
        assert len(input_ids) == len(pixel_values)

        model_inputs = {
            "input_ids": input_ids,
            "audio_features": audio_features,
            "audio_feature_lens": audio_feature_lens,
            "image_bound": image_bound,
            "audio_bounds": audio_bounds,
            "spk_bounds": spk_bounds,
        }

        if vision_hidden_states is None:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["tgt_sizes"] = tgt_sizes
        else:
            model_inputs["vision_hidden_states"] = vision_hidden_states

        with torch.inference_mode():
            model_inputs["inputs_embeds"], vision_hidden_states = self.get_vllm_embedding(model_inputs)
            model_inputs["inputs_embeds"] = self.get_omni_embedding(
                model_inputs,
                input_embeddings=model_inputs["inputs_embeds"],
                chunk_length=self.config.audio_chunk_length,
            )

            # Canvas M-RoPE: compute (4, B, S) position IDs [text, T, H, W].
            # The LLM's forward (Qwen3.5/MoE) splits dim-0==4 into text_position_ids
            # and (3, B, S) M-RoPE internally.
            extra_gen_kwargs = {}
            mrope_mode = getattr(self.config, "mrope_mode", None)
            if uses_mrope_canvas(mrope_mode):
                kwargs.pop("special_token_ids", None)
                position_ids, _ = self._compute_canvas_position_ids(
                    input_ids,
                    attention_mask,
                    image_bound,
                    tgt_sizes,
                    tokenizer=tokenizer,
                )
                extra_gen_kwargs["position_ids"] = position_ids

            if stream:
                result = self._decode_stream(model_inputs["inputs_embeds"], tokenizer, **extra_gen_kwargs, **kwargs)
                outputs = {}  # if stream return TextIteratorStreamer and output is empty
            else:
                outputs = self._decode(
                    model_inputs["inputs_embeds"], tokenizer, attention_mask, **extra_gen_kwargs, **kwargs
                )
                result = self._decode_text(outputs.sequences, tokenizer)

        return result, outputs

    @staticmethod
    def prepare_generation_config(do_sample, max_new_tokens=50, min_new_tokens=0, **kwargs):
        num_beams = kwargs.get("num_beams", 3)
        generation_config = {
            "num_beams": num_beams,
            "top_p": 0.8,
            "top_k": 100,
            "temperature": 0.7,
            "do_sample": True,
            "repetition_penalty": 1.02,
        }

        if do_sample:
            generation_config.update(
                {
                    "top_p": 0.8,
                    "top_k": 100,
                    "temperature": 0.7,
                    "do_sample": True,
                    "repetition_penalty": 1.02,
                }
            )
        elif num_beams > 1:
            generation_config.update({"num_beams": num_beams, "repetition_penalty": 1.2, "do_sample": False})
        else:
            generation_config.update({"do_sample": False, "repetition_penalty": 1.02})

        generation_config.update((k, kwargs[k]) for k in generation_config.keys() & kwargs.keys())
        generation_config["min_new_tokens"] = min_new_tokens
        generation_config["max_new_tokens"] = max_new_tokens

        return generation_config

    def prepare_processor(self, processor=None, tokenizer=None):
        if processor is not None:
            self.processor = processor
        if not hasattr(self, "processor") or self.processor is None:
            self.processor = MiniCPMOProcessor.from_pretrained(self.config._name_or_path, trust_remote_code=True)
        if tokenizer is not None:
            self.processor.tokenizer = tokenizer

    def _normalize_projected(self, x, layer_norm_module):
        # Mirror training: normalize_projected_hidden_type selects L2 vs learned LayerNorm.
        norm_type = getattr(self.tts.config, "normalize_projected_hidden_type", "l2_norm")
        if norm_type == "l2_norm":
            return F.normalize(x, p=2, dim=-1)
        elif norm_type == "layer_norm":
            return layer_norm_module(x)
        raise ValueError(f"Unsupported normalize_projected_hidden_type: {norm_type}")

    @torch.inference_mode()
    def _generate_speech_non_streaming(
        self,
        outputs,
        tts_bound,
        tts_proj_layer,
        audio_prompt,
        spk_bound=None,
        output_tts_inputs_embeds_path=None,
        tts_sampling_params: TTSSamplingParams = TTSSamplingParams(),
    ):
        last_hidden_states = [hs[tts_proj_layer] for hs in outputs.hidden_states]
        last_hidden_states = torch.vstack([i[0] for i in last_hidden_states])

        # Speaker-embedding channel. The trained MiniCPM-o 4.6 checkpoint sets num_spk_embs=0
        # / disable_spk_emb, i.e. NO dedicated speaker embedding is fed to the TTS decoder
        # (voice identity flows via the LLM hidden states and the Token2wav prompt). The
        # channel is therefore only active when num_spk_embs > 0 (for future checkpoints).
        num_spk_embs = getattr(self.tts.config, "num_spk_embs", 0)
        spk_enabled = num_spk_embs and num_spk_embs > 0 and not getattr(self.tts.config, "disable_spk_emb", False)
        if (
            spk_enabled
            and spk_bound is not None
            and spk_bound[0] is not None
            and spk_bound[1] is not None
            and spk_bound[1] > spk_bound[0]
        ):
            spk_hidden = last_hidden_states[spk_bound[0] : spk_bound[1]]
            spk_embeds = self.tts.projector_spk(spk_hidden)
            if getattr(self.tts.config, "normalize_projected_hidden_spk", False):
                spk_embeds = self._normalize_projected(spk_embeds, self.tts.projector_spk_norm)
        else:
            spk_embeds = (
                torch.ones([0, self.tts.config.hidden_size]).to(last_hidden_states.device).to(last_hidden_states.dtype)
            )

        if self.tts.condition_type in ("tokens_and_hidden_merge", "hidden_text_merge"):
            # Guard: a missing <|tts_bos|> yields tts_bound[0] == -1 (e.g. the prompt was
            # built without use_tts_template, or teacher-forcing without the marker). A
            # negative start would silently slice the wrong region, so fail loudly.
            if tts_bound[0] is None or tts_bound[0] < 0:
                raise ValueError(
                    "TTS region start is invalid (no <|tts_bos|> found in the sequence). "
                    "Ensure use_tts_template=True so the prompt/target includes <|tts_bos|>."
                )
            if tts_bound[1] is None:
                raise ValueError(
                    "TTS region end is invalid (no <|tts_eos|>/<|im_end|>/<|endoftext|> found after "
                    "<|tts_bos|>). This usually means text generation did not terminate cleanly."
                )

            # last_hidden_states covers positions [0 .. len(full_sequences)-2]: the final
            # generated token has no recorded hidden state. Clamp the text region to the
            # available hidden length so the token ids and hidden states stay aligned
            # (otherwise an off-by-one mismatch can occur when the terminator is final).
            hidden_len = last_hidden_states.shape[0]
            start = tts_bound[0]
            end = tts_bound[1]
            end = min(end, hidden_len)
            start = min(start, end)

            llm_tokens = outputs["full_sequences"][0][start:end]
            llm_tokens = llm_tokens.to(device=self.tts.emb_text.weight.device, dtype=torch.long)
            llm_embeds = self.tts.emb_text(llm_tokens)  # make sure emb_text is compatible with llm vocab size

            hidden_embeds = last_hidden_states[start:end]
            hidden_embeds = self.tts.projector_semantic(hidden_embeds)

            # Match training: normalize the projected hidden by l2_norm or layer_norm.
            if self.tts.config.normalize_projected_hidden:
                hidden_embeds = self._normalize_projected(hidden_embeds, self.tts.projector_semantic_norm)

            tts_embeds = llm_embeds + hidden_embeds  # token + hidden merge (elementwise add)
        else:
            raise NotImplementedError(f"Unsupported tts condition_type: {self.tts.condition_type}")

        text_eos = torch.tensor(
            [self.tts.config.text_eos_token_id],
            device=self.tts.emb_text.weight.device,
            dtype=torch.long,
        )
        audio_bos = torch.tensor(
            [self.tts.audio_bos_token_id],
            device=self.tts.emb_text.weight.device,
            dtype=torch.long,
        )

        text_eos_embeds = self.tts.emb_text(text_eos)
        audio_bos_embeds = self.tts.emb_text(audio_bos)

        # Match the non-streaming training condition layout:
        # [spk_embeds | merged_text | text_eos | audio_bos].
        inputs_embeds = torch.cat([spk_embeds, tts_embeds, text_eos_embeds, audio_bos_embeds], dim=0).unsqueeze(0)

        # save inputs_embeds to file
        if output_tts_inputs_embeds_path:
            torch.save(inputs_embeds, output_tts_inputs_embeds_path)

        outputs = self.tts.generate(
            inputs_embeds=inputs_embeds,
            sampling_params=tts_sampling_params,
            eos_token=torch.tensor(
                [self.tts.config.num_audio_tokens - 1],
                dtype=torch.long,
                device=self.tts.device,
            ),
        )

        import io

        import soundfile as sf

        generated_tokens = outputs.new_ids.squeeze(-1)
        reference_audio = audio_prompt
        if reference_audio is None:
            raise ValueError("Non-streaming speech synthesis requires a reference audio prompt in messages.")
        prompt_wav_path = None
        try:
            logger.debug("use reference audio in data to generate waveform")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                prompt_wav_path = tmp_wav.name
                sf.write(prompt_wav_path, reference_audio, 16000)
            t2w = self.tts.audio_tokenizer
            if hasattr(t2w, "cache"):
                t2w.cache = None
            token_list = generated_tokens.squeeze(0).tolist()
            if hasattr(t2w, "_prepare_prompt") and hasattr(t2w, "_get_original_vocoder") and hasattr(t2w, "flow"):
                if not token_list:
                    raise ValueError("Non-stream inference requires at least one speech token")
                prompt_tokens, prompt_token_lens, spk_emb, prompt_mels, prompt_mel_lens = t2w._prepare_prompt(
                    prompt_wav_path
                )
                tokens = torch.tensor([token_list], dtype=torch.int32, device=t2w.device)
                token_lens = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=t2w.device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=t2w.float16):
                    mel = t2w.flow.inference(
                        tokens,
                        token_lens,
                        prompt_tokens,
                        prompt_token_lens,
                        prompt_mels,
                        prompt_mel_lens,
                        spk_emb,
                        t2w.n_timesteps,
                    )
                with torch.amp.autocast(t2w.device.type, enabled=False):
                    wav, _ = t2w._get_original_vocoder()(speech_feat=mel.float())
                return wav.squeeze(0).detach().cpu().to(torch.float32)
            wav_bytes = t2w(token_list, prompt_wav_path)
            waveform, sr = sf.read(io.BytesIO(wav_bytes))
            return torch.tensor(waveform, dtype=torch.float32)
        finally:
            if prompt_wav_path and os.path.exists(prompt_wav_path):
                os.unlink(prompt_wav_path)

    @torch.inference_mode()
    def init_token2wav_cache(self, prompt_speech_16k):
        import soundfile as sf

        if hasattr(self.tts.audio_tokenizer, "set_stream_cache"):
            self.tts.audio_tokenizer.cache = None
            # as_simplex() hands back the Token2wav a duplex session was using. Its turn-start
            # seam notch must not survive into simplex, where there is no silence prefix and the
            # dip would land on 60 ms of real speech.
            if hasattr(self.tts.audio_tokenizer, "prefix_wave_notch"):
                self.tts.audio_tokenizer.prefix_wave_notch = None
            prompt_wav_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                    prompt_wav_path = tmp_wav.name
                    sf.write(prompt_wav_path, prompt_speech_16k, 16000)
                flow_cache_base, hift_cache_base = self.tts.audio_tokenizer.set_stream_cache(prompt_wav_path)
            finally:
                if prompt_wav_path and os.path.exists(prompt_wav_path):
                    os.unlink(prompt_wav_path)

            self.token2wav_cache = {
                "flow_cache_base": torch_clone_recursive(flow_cache_base),
                "hift_cache_base": torch_clone_recursive(hift_cache_base),
            }
        else:
            model_input = self.tts.audio_tokenizer.frontend.frontend_token2wav(
                speech_tokens=torch.zeros(1, 1, dtype=torch.long, device=self.tts.device),
                speech_16k=None,
                prompt_speech_16k=prompt_speech_16k,
                resample_rate=self.tts.audio_tokenizer.sample_rate,
                prompt_speech=None,
            )

            prompt_token = model_input["flow_prompt_speech_token"]
            prompt_feat = model_input["prompt_speech_feat"]
            embedding = model_input["flow_embedding"]

            if self.tts.audio_tokenizer.fp16:
                prompt_feat = prompt_feat.to(torch.half)
                embedding = embedding.to(torch.half)

            prepared_cache = self.tts.audio_tokenizer.model.prepare_cache_from_prompt(
                prompt_token=prompt_token,
                prompt_feat=prompt_feat,
                embedding=embedding,
                n_timesteps=self.tts.config.s3_stream_n_timesteps,
                code_chunk_size=self.tts.config.s3_stream_chunk_size,
                chunk_prelook_size=self.tts.config.s3_stream_prelook_size,
                use_attn_idx=False,
            )

            self.token2wav_cache = prepared_cache

    def _get_kv_cache_length(self, cache=None):
        cache = cache if cache is not None else self.llm_past_key_values
        return get_kv_cache_length(cache)

    @torch.inference_mode()
    def chat(
        self,
        image=None,
        msgs=None,
        vision_hidden_states=None,
        max_new_tokens=4096,
        min_new_tokens=0,
        do_sample=True,
        max_inp_length=8192,
        max_slice_nums=None,
        use_image_id=None,
        enable_thinking=False,
        use_tts_template=False,
        generate_audio=False,
        output_audio_path=None,
        output_tts_inputs_embeds_path=None,
        omni_mode=False,
        teacher_forcing=False,
        return_prompt=False,
        tts_proj_layer=-1,
        tts_sampling_params: TTSSamplingParams = TTSSamplingParams(),
        merge_audio_from_same_content=True,
        stream=False,
        stream_input=False,
        tokenizer=None,
        processor=None,
        **kwargs,
    ):
        from .cap_simplex import ChatCapability

        return ChatCapability(self).chat(
            image=image,
            msgs=msgs,
            vision_hidden_states=vision_hidden_states,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=do_sample,
            max_inp_length=max_inp_length,
            max_slice_nums=max_slice_nums,
            use_image_id=use_image_id,
            enable_thinking=enable_thinking,
            use_tts_template=use_tts_template,
            generate_audio=generate_audio,
            output_audio_path=output_audio_path,
            output_tts_inputs_embeds_path=output_tts_inputs_embeds_path,
            omni_mode=omni_mode,
            teacher_forcing=teacher_forcing,
            return_prompt=return_prompt,
            tts_proj_layer=tts_proj_layer,
            tts_sampling_params=tts_sampling_params,
            merge_audio_from_same_content=merge_audio_from_same_content,
            stream=stream,
            stream_input=stream_input,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )

    @torch.inference_mode()
    def streaming_prefill(
        self,
        session_id,
        msgs,
        omni_mode=True,
        max_slice_nums=None,
        use_tts_template=True,
        enable_thinking=False,
        is_last_chunk=False,  # for audio chunk, if is the last chunk, set to True
        tokenizer=None,
        processor=None,
        **kwargs,
    ):
        from .cap_simplex import HalfDuplexCapability

        return HalfDuplexCapability(self).streaming_prefill(
            session_id=session_id,
            msgs=msgs,
            omni_mode=omni_mode,
            max_slice_nums=max_slice_nums,
            use_tts_template=use_tts_template,
            enable_thinking=enable_thinking,
            is_last_chunk=is_last_chunk,
            tokenizer=tokenizer,
            processor=processor,
            **kwargs,
        )

    @torch.inference_mode()
    def streaming_generate(
        self,
        session_id,
        bos_input=None,
        generate_audio=True,
        audio_token_chunk_size=25,  # 25 token/s
        tts_sampling_params: TTSSamplingParams = TTSSamplingParams(),
        max_new_tokens=256,
        enable_thinking=False,
        use_tts_template=True,
        do_sample=True,
        tokenizer=None,
        processor=None,
        # Teacher forcing (only for the "text → hidden → TTS condition" pipeline in streaming_generate)
        # When enabled: instead of letting the LLM auto-regressively generate the text to be spoken,
        # it forces the tokens from teacher_forcing_text to be fed in, using the hidden states
        # corresponding to these tokens to construct the TTS condition, ensuring the output audio matches the input text.
        teacher_forcing: bool = False,
        teacher_forcing_text: str = "",
        **kwargs,
    ):
        from .cap_simplex import HalfDuplexCapability

        yield from HalfDuplexCapability(self).streaming_generate(
            session_id=session_id,
            bos_input=bos_input,
            generate_audio=generate_audio,
            audio_token_chunk_size=audio_token_chunk_size,
            tts_sampling_params=tts_sampling_params,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
            use_tts_template=use_tts_template,
            do_sample=do_sample,
            tokenizer=tokenizer,
            processor=processor,
            teacher_forcing=teacher_forcing,
            teacher_forcing_text=teacher_forcing_text,
            **kwargs,
        )

    def as_duplex(self, device: Optional[str] = None, **kwargs) -> "MiniCPMODuplex":
        """Convert this MiniCPMO instance to MiniCPMODuplex for full-duplex streaming."""
        from .cap_duplex import MiniCPMODuplex

        return MiniCPMODuplex.from_existing_model(
            model=self,
            device=device,
            **kwargs,
        )

    def as_fc_duplex(self, device: Optional[str] = None, **kwargs) -> "FcDuplex":
        """Convert this MiniCPMO instance to FcDuplex for O5 slot-protocol streaming."""
        from .cap_fc_duplex import FcDuplex

        return FcDuplex.from_existing_model(
            model=self,
            device=device,
            **kwargs,
        )

    def enable_accel(self, **kwargs):
        from minicpmo.accel import enable_accel

        return enable_accel(self, **kwargs)

    def disable_accel(self):
        from minicpmo.accel import disable_accel

        return disable_accel(self)


class MiniCPMWhisperEncoderLayer(nn.Module):
    def __init__(self, config: WhisperConfig, layer_idx: int = None):
        super().__init__()
        self.embed_dim = config.d_model
        from transformers.models.whisper.modeling_whisper import WhisperAttention

        self.self_attn = WhisperAttention(
            embed_dim=self.embed_dim,
            num_heads=config.encoder_attention_heads,
            dropout=config.attention_dropout,
            config=config,
            layer_idx=layer_idx,
        )
        # transformers >= 5.2x spells the attention cache argument ``cache``;
        # earlier 5.x releases use ``past_key_values``.
        self._attn_cache_kwarg = (
            "cache" if "cache" in inspect.signature(WhisperAttention.forward).parameters else "past_key_values"
        )

        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        layer_head_mask: torch.Tensor,
        output_attentions: bool = False,
        past_key_values: Optional[EncoderDecoderCache] = None,
        use_cache: Optional[bool] = False,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        attn_outputs = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
            **{self._attn_cache_kwarg: past_key_values},
        )
        hidden_states = attn_outputs[0]
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = nn.functional.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16 and (
            torch.isinf(hidden_states).any() or torch.isnan(hidden_states).any()
        ):
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (attn_outputs[1],)

        if use_cache:
            outputs += (past_key_values,)

        return outputs


# Copied from from transformers.models.whisper.modeling_whisper.WhisperEncoder and add use_cache for streaming inference
class MiniCPMWhisperEncoder(WhisperEncoder):
    def __init__(self, config: WhisperConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [MiniCPMWhisperEncoderLayer(config, layer_idx=i) for i in range(config.encoder_layers)]
        )

    def forward(
        self,
        input_features,
        attention_mask=None,
        head_mask=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        past_key_values: Optional[EncoderDecoderCache] = None,
        use_cache: Optional[bool] = None,
        use_extra_context: Optional[bool] = False,
        prefix_extra_frames: Optional[int] = 1,
        suffix_extra_frames: Optional[int] = 1,
        cnn_min_length: Optional[int] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Ignore copy
        input_features = input_features.to(dtype=self.conv1.weight.dtype, device=self.conv1.weight.device)

        # Optional: pad short input to minimum length for CNN computation consistency
        original_length = input_features.shape[2]
        padded_for_cnn = False
        if cnn_min_length is not None and original_length < cnn_min_length:
            padded_features = torch.zeros(
                input_features.shape[0],
                input_features.shape[1],
                cnn_min_length,
                dtype=input_features.dtype,
                device=input_features.device,
            )
            padded_features[:, :, :original_length] = input_features
            input_features = padded_features
            padded_for_cnn = True

        conv1_output = self.conv1(input_features)
        inputs_embeds = nn.functional.gelu(conv1_output)
        conv2_output = self.conv2(inputs_embeds)
        inputs_embeds = nn.functional.gelu(conv2_output)
        # If padding was done before, now need to remove the effect of padding
        if padded_for_cnn:
            # Conv1: stride=1, output length=input length
            # Conv2: stride=2, output length=(input length+1)//2
            actual_cnn_output_length = (original_length + 1) // 2
            inputs_embeds = inputs_embeds[:, :, :actual_cnn_output_length]

        # If extra context is used, CNN operations need to remove redundant frames
        # conv2 stride=2, so the redundant frames in the input will be halved (upward rounding)
        if use_extra_context:
            # Input has prefix_extra_frames prefix frames and suffix_extra_frames suffix frames
            # conv2 stride=2, output length = ceil(input length / 2)
            # For 2 redundant frames, the output is 1 frame (ceil(2/2) = 1)
            prefix_to_remove = (prefix_extra_frames + 1) // 2 if prefix_extra_frames > 0 else 0
            suffix_to_remove = (suffix_extra_frames + 1) // 2 if suffix_extra_frames > 0 else 0

            # Remove redundant frames before and after (batch, channels, time)
            if prefix_to_remove > 0:
                inputs_embeds = inputs_embeds[:, :, prefix_to_remove:]
            if 0 < suffix_to_remove < inputs_embeds.shape[2]:
                inputs_embeds = inputs_embeds[:, :, :-suffix_to_remove]

        inputs_embeds = inputs_embeds.permute(0, 2, 1)

        embed_pos = self.embed_positions.weight
        past_key_values_length = 0
        if use_cache:
            if past_key_values is None:
                past_key_values = EncoderDecoderCache(DynamicCache(), DynamicCache())
            elif isinstance(past_key_values, DynamicCache):
                past_key_values = EncoderDecoderCache(past_key_values, DynamicCache())
            self_attention_cache = past_key_values.self_attention_cache
            past_key_values_length = self_attention_cache.get_seq_length()
            if inputs_embeds.shape[1] + past_key_values_length > embed_pos.shape[0]:
                logger.warning("seems the audio is longer than 30s. repeating the last part of the audio")
                embed_pos_front = embed_pos[past_key_values_length:, :]
                embed_pos = torch.cat(
                    (
                        embed_pos_front,
                        torch.repeat_interleave(
                            embed_pos[-1, :].unsqueeze(0),
                            inputs_embeds.shape[1] - embed_pos.shape[0] + past_key_values_length,
                            dim=0,
                        ),
                    )
                )
            else:
                embed_pos = embed_pos[past_key_values_length : inputs_embeds.shape[1] + past_key_values_length, :]
        else:
            embed_pos = embed_pos[: inputs_embeds.shape[1], :]

        hidden_states = inputs_embeds + embed_pos
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        # check if head_mask has a correct number of layers specified if desired
        if head_mask is not None:
            assert head_mask.size()[0] == (
                len(self.layers)
            ), f"The head_mask should be specified for {len(self.layers)} layers, but it is for {head_mask.size()[0]}."

        for idx, encoder_layer in enumerate(self.layers):
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            # add LayerDrop (see https://arxiv.org/abs/1909.11556 for description)
            to_drop = False
            if self.training:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:  # skip the layer
                    to_drop = True

            # Ignore copy
            if to_drop:
                layer_outputs = (None, None)
            else:
                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                        encoder_layer.__call__,
                        hidden_states,
                        attention_mask,
                        (head_mask[idx] if head_mask is not None else None),
                        output_attentions,
                        past_key_values,
                        use_cache,
                    )
                else:
                    layer_outputs = encoder_layer(
                        hidden_states,
                        attention_mask,
                        layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                        output_attentions=output_attentions,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                    )

                hidden_states = layer_outputs[0]

            if use_cache:
                next_encoder_cache = past_key_values
            else:
                next_encoder_cache = None

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        hidden_states = self.layer_norm(hidden_states)

        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)

        if not return_dict:
            result = tuple(v for v in [hidden_states, encoder_states, all_attentions] if v is not None)
            return result
        # transformers >= 5.2x renamed the output cache field to ``cache``;
        # earlier 5.x releases call it ``past_key_values``.
        cache_field = "cache" if "cache" in BaseModelOutputWithPast.__dataclass_fields__ else "past_key_values"
        result = BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            hidden_states=encoder_states,
            attentions=all_attentions,
            **{cache_field: next_encoder_cache},
        )

        return result


class MultiModalProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_features=in_dim, out_features=out_dim, bias=True)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(in_features=out_dim, out_features=out_dim, bias=True)

    def forward(self, audio_features):
        hidden_states = self.relu(self.linear1(audio_features))
        hidden_states = self.linear2(hidden_states)
        return hidden_states


class MiniCPMMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.in_dim = config.llm_hidden_size
        self.out_dim = config.hidden_size
        self.intermediate_size = config.llm_intermediate_size
        self.gate_proj = nn.Linear(self.in_dim, self.intermediate_size, bias=True)
        self.up_proj = nn.Linear(self.in_dim, self.intermediate_size, bias=True)
        self.down_proj = nn.Linear(self.intermediate_size, self.out_dim, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


@dataclass
class MiniCPMTTSGenerationOutput(ModelOutput):
    """
    Output class for MiniCPMTTS generation.

    Args:
        new_ids (torch.LongTensor): Newly generated audio code sequence, shape (batch_size, sequence_length, num_vq).
        audio_input_ids (torch.LongTensor): Updated input IDs including condition and generated audio codes, shape (batch_size, full_sequence_length, num_vq).
        past_key_values (Tuple[Tuple[torch.FloatTensor]]): Tuple containing pre-computed keys and values used for attention mechanism. Each element has shape (batch_size, num_heads, sequence_length, embed_size_per_head).
        finished (bool): Boolean indicating whether generation is complete.
    """

    new_ids: torch.LongTensor = None
    audio_input_ids: torch.LongTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    past_input_ids: Optional[torch.LongTensor] = None
    finished: bool = None


class MiniCPMTTS(PreTrainedModel):
    config_class = MiniCPMTTSConfig

    def __init__(self, config: MiniCPMTTSConfig, audio_tokenizer: None):
        super().__init__(config)

        self.use_llm_hidden_state = config.use_llm_hidden_state

        self.use_text = config.use_text
        self.streaming = config.streaming
        self.streaming_text_chunk_min = config.streaming_text_chunk_min
        self.streaming_text_chunk_max = config.streaming_text_chunk_max
        self.streaming_audio_chunk_size = config.streaming_audio_chunk_size
        self.streaming_text_reserved_len = config.streaming_text_reserved_len
        # streaming tts
        self.streaming_text_chunk_size = config.streaming_text_chunk_max
        self.audio_bos_token_id = config.audio_bos_token_id
        self.num_mel_bins = config.num_mel_bins
        self.num_vq = config.num_vq
        self.num_audio_tokens = config.num_audio_tokens

        self.top_p = config.top_p
        self.top_k = config.top_k
        self.repetition_penalty = config.repetition_penalty

        self.interleaved = config.interleaved
        self.attention_type = config.attention_type
        self.recomputed_chunks = config.recomputed_chunks

        # Two different window size concepts:
        # 1. chunk_window_size: number of chunks for sliding_recompute mode (default 2)
        # 2. token_window_size: number of tokens for sliding_window mode (default 300)
        self.chunk_window_size = config.window_size  # chunk-level window for sliding_recompute
        self.token_window_size = (
            config.streaming_sliding_window_audio_window_size
        )  # token-level window for sliding_window

        # Legacy aliases (for backward compatibility with existing code)
        self.window_size = self.chunk_window_size  # used in generate_streaming for sliding_recompute
        self.sliding_window_size = self.token_window_size  # used in TTSStreamingGenerator for sliding_window

        if self.attention_type == "sliding_recompute" and self.chunk_window_size <= self.recomputed_chunks:
            raise ValueError(
                f"sliding_recompute requires chunk_window_size > recomputed_chunks, "
                f"but got chunk_window_size={self.chunk_window_size} and recomputed_chunks={self.recomputed_chunks}"
            )

        if config.backbone_model == "llama":
            model_config = LlamaConfig(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_attention_heads=config.num_attention_heads,
                num_hidden_layers=config.num_hidden_layers,
                num_key_value_heads=config.num_key_value_heads,
                max_position_embeddings=config.max_position_embeddings,
                attn_implementation=config.attn_implementation,
            )

            self.emb_text = nn.Embedding(config.num_text_tokens, config.hidden_size)

            model = LlamaModel(model_config)
            self.model = model
        else:
            raise ValueError(f"Unsupported backbone model: {config.backbone_model}")

        self.projector_spk = self.create_projector(config)
        self.projector_semantic = self.create_projector(config)
        # Optional learned LayerNorms over the projector outputs. They are only applied when
        # normalize_projected_hidden_type == "layer_norm"; with "l2_norm" (the 4.6 training
        # default) they stay unused. eps=1e-4 matches the training definition.
        self.projector_spk_norm = nn.LayerNorm(config.hidden_size, eps=1e-4, elementwise_affine=True)
        self.projector_semantic_norm = nn.LayerNorm(config.hidden_size, eps=1e-4, elementwise_affine=True)
        self.num_spk_embs = getattr(config, "num_spk_embs", 0)

        self.audio_tokenizer = audio_tokenizer

        self.emb_code = nn.ModuleList(
            [nn.Embedding(config.num_audio_tokens, config.hidden_size) for _ in range(config.num_vq)]
        )

        self.head_code = nn.ModuleList(
            [
                weight_norm(
                    nn.Linear(config.hidden_size, config.num_audio_tokens, bias=False),
                    name="weight",
                )
                for _ in range(config.num_vq)
            ]
        )

        self.condition_type = config.condition_type

        return

    @staticmethod
    def create_projector(config):
        if config.projector_type == "mlp":
            return MultiModalProjector(config.llm_dim, config.hidden_size)
        elif config.projector_type == "minicpm":
            return MiniCPMMLP(config)
        elif config.projector_type == "default":
            return nn.Linear(config.llm_dim, config.hidden_size, bias=False)
        else:
            raise ValueError(f"Unsupported projector type: {config.projector_type}")

    # non-streaming
    @torch.inference_mode()
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        eos_token: Union[int, torch.Tensor],
        force_no_stop=False,
        min_new_token=50,
        max_new_token=2048,
        show_tqdm=True,
        streaming=False,
        text_lengths=None,
        sampling_params: TTSSamplingParams = TTSSamplingParams(),
    ):
        temperature = torch.tensor(
            [sampling_params.temperature] * self.config.num_vq,
            dtype=torch.float,
            device=self.device,
        )
        temperature = (temperature.unsqueeze(0).expand(inputs_embeds.shape[0], -1).contiguous().view(-1, 1)).to(
            inputs_embeds.device
        )

        logits_warpers, logits_processors = gen_logits(
            num_code=self.config.num_audio_tokens,
            repetition_penalty=sampling_params.repetition_penalty,
            top_p=sampling_params.top_p,
            top_k=sampling_params.top_k,
        )

        # We only support batch size `1` for now
        assert inputs_embeds.shape[0] == 1
        eos_token = eos_token.to(inputs_embeds.device)
        finish = torch.zeros(inputs_embeds.shape[0], device=inputs_embeds.device).bool()

        condition_length = inputs_embeds.shape[1]
        pbar: Optional[tqdm] = None
        if show_tqdm:
            pbar = tqdm(
                total=max_new_token,
                desc="code",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}(max) [{elapsed}, {rate_fmt}{postfix}]",
            )

        if streaming:
            raise NotImplementedError("this kind of streaming is not supported yet")

        new_tokens = torch.zeros(
            inputs_embeds.shape[0],
            max_new_token,
            self.num_vq,
            device=inputs_embeds.device,
            dtype=torch.long,
        )

        past_key_values = None

        for t in range(max_new_token):
            audio_bos = False
            # If this is the first audio token, the case is special
            if t == 0:
                audio_bos = True
                inputs_embeds = inputs_embeds
                position_ids = torch.tensor(
                    list(range(0, condition_length)),
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)

                if streaming:
                    raise NotImplementedError("this kind of streaming is not supported yet")
                else:
                    causal_mask_4d = None

            else:
                code_emb = []
                for q in range(self.num_vq):
                    x = self.emb_code[q](new_tokens[:, t - 1 : t, q])
                    code_emb.append(x)

                inputs_embeds = torch.stack(code_emb, 3).sum(3)

                position_ids = torch.tensor([condition_length + t - 1], dtype=torch.long, device=self.device).unsqueeze(
                    0
                )

                if streaming:
                    raise NotImplementedError("this kind of streaming is not supported yet")
                else:
                    causal_mask_4d = None

            if self.config.backbone_model == "llama":
                outputs: BaseModelOutputWithPast = self.model(
                    position_ids=position_ids,
                    cache_position=position_ids,
                    cache=past_key_values,
                    inputs_embeds=inputs_embeds,
                    attention_mask=causal_mask_4d,
                    use_cache=True,
                    output_attentions=False,
                )
            else:
                raise ValueError(f"Unsupported backbone model: {self.config.backbone_model}")

            del position_ids
            del inputs_embeds

            hidden_states = outputs.last_hidden_state
            past_key_values = outputs.cache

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

            logits /= temperature

            if not audio_bos:
                input_ids_sliced = new_tokens[:, 0:t].permute(0, 2, 1)  # get previous t new tokens
                logits_token = input_ids_sliced.reshape(
                    input_ids_sliced.size(0) * input_ids_sliced.size(1),
                    -1,
                ).to(self.device)

                del input_ids_sliced

                for logitsProcessors in logits_processors:
                    logits = logitsProcessors(logits_token, logits)

                for logitsWarpers in logits_warpers:
                    logits = logitsWarpers(logits_token, logits)

                del logits_token

            if t < min_new_token:
                logits[:, eos_token] = -torch.inf

            if force_no_stop:
                logits[:, eos_token] = -torch.inf

            scores = F.softmax(logits, dim=-1)

            del logits

            idx_next = torch.multinomial(scores, num_samples=1).to(finish.device)

            del scores

            idx_next = idx_next.view(-1, self.num_vq)

            finish_or = idx_next.eq(eos_token).any(1)
            finish.logical_or_(finish_or)

            del finish_or
            new_tokens[:, t] = idx_next

            if t == 0 and finish.any():
                break

            del idx_next

            if finish.all():
                break

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        if not finish.all():
            logger.warning(f"incomplete result. hit max_new_token: {max_new_token}")

        # `t` is the index of the last written slot. When generation stopped on EOS,
        # new_tokens[:, t] holds the EOS token and must be excluded -> [0:t]. When the
        # loop instead hit max_new_token without EOS, new_tokens[:, t] is a real audio
        # token and must be kept -> [0:t+1] (otherwise the last token is dropped, and
        # with max_new_token=1 the result would be empty).
        end_idx = t if finish.all() else t + 1
        genrated_input_ids = new_tokens[:, 0:end_idx, :]

        return MiniCPMTTSGenerationOutput(
            new_ids=genrated_input_ids,
            audio_input_ids=None,  # for update purpose
            past_key_values=None,  # for update purpose
            past_input_ids=None,  # for update purpose
            finished=finish.all(),
        )

    # non-streaming, interleave
    @torch.inference_mode()
    def generate_chunk(
        self,
        inputs_embeds: torch.Tensor,
        temperature: torch.Tensor,
        repetition_penalty: float,
        eos_token: Union[int, torch.Tensor],
        force_no_stop=False,
        max_new_token=500,
        min_new_tokens=0,
        past_key_values=None,
        logits_processors=None,
        text_start_pos=None,
    ):
        """For inputs_embeds, it should be like [bs=1, seq_len, hidden_dim], its content is like:
        |Text BOS|Spk embeds|Text-Hidden states Interleave (if applicable)|Audio BOS|
        where the last position is the audio BOS token.
        So, the first iteration in generation directly forward the model with inputs_embeds, and
        the last hidden states of the last position (Audio BOS) will be decoded to get the first audio token.
        """
        tts_runner = getattr(self, "_tts_runner", None)
        if tts_runner is not None:
            return tts_runner.generate_chunk(
                self,
                inputs_embeds=inputs_embeds,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                eos_token=eos_token,
                force_no_stop=force_no_stop,
                max_new_token=max_new_token,
                min_new_tokens=min_new_tokens,
                past_key_values=past_key_values,
                logits_processors=logits_processors,
                text_start_pos=text_start_pos,
            )

        logits_warpers, logits_processors = gen_logits(
            num_code=self.config.num_audio_tokens, repetition_penalty=repetition_penalty
        )

        # We only support batch size `1` for now
        assert inputs_embeds.shape[0] == 1
        eos_token = eos_token.to(inputs_embeds.device)
        finish = torch.zeros(inputs_embeds.shape[0], device=inputs_embeds.device).bool()

        temperature = (temperature.unsqueeze(0).expand(inputs_embeds.shape[0], -1).contiguous().view(-1, 1)).to(
            inputs_embeds.device
        )

        condition_length = inputs_embeds.shape[1]

        new_tokens = torch.zeros(
            inputs_embeds.shape[0],
            max_new_token,
            self.num_vq,
            device=inputs_embeds.device,
            dtype=torch.long,
        )

        for t in range(max_new_token):
            audio_bos = False

            # If this is the first audio token, the case is special
            if t == 0:
                audio_bos = True
                inputs_embeds_ = inputs_embeds
                position_ids = torch.tensor(
                    list(range(text_start_pos, text_start_pos + condition_length)),
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)
            else:
                # Generate the following audio tokens, it is applicable to all other cases, including second and the following calling of `generate`
                inputs_embeds_ = self.emb_code[0](new_tokens[:, t - 1 : t, 0])

                position_ids = torch.tensor(
                    [text_start_pos + condition_length + t - 1],  # prefill the previous token
                    dtype=torch.long,
                    device=self.device,
                ).unsqueeze(0)

            outputs: BaseModelOutputWithPast = self.model(
                position_ids=position_ids,
                cache=past_key_values,
                inputs_embeds=inputs_embeds_,
                use_cache=True,
                output_attentions=False,
            )

            del position_ids
            del inputs_embeds_

            hidden_states = outputs.last_hidden_state
            past_key_values = outputs.cache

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

            logits /= temperature

            if not audio_bos:
                input_ids_sliced = new_tokens[:, 0:t].permute(0, 2, 1)  # get previous t new tokens

                logits_token = input_ids_sliced.reshape(
                    input_ids_sliced.size(0) * input_ids_sliced.size(1),
                    -1,
                ).to(self.device)

                del input_ids_sliced

                for logitsProcessors in logits_processors:
                    logits = logitsProcessors(logits_token, logits)

                del logits_token

            if force_no_stop or t < min_new_tokens:
                logits[:, eos_token] = -torch.inf

            scores = F.softmax(logits, dim=-1)
            del logits

            idx_next = torch.multinomial(scores, num_samples=1).to(finish.device)
            del scores

            idx_next = idx_next.view(-1, self.num_vq)

            finish_or = idx_next.eq(eos_token).any(1)
            finish.logical_or_(finish_or)

            del finish_or
            new_tokens[:, t] = idx_next

            if t == 0 and finish.any():
                break

            del idx_next

            if finish.all():
                break

        # The latest generated token is not in the range returned this time. If it is an eos token, it is not returned. If it is a normal token, it is not returned.
        genrated_input_ids = new_tokens[:, 0:t, :]

        return genrated_input_ids, past_key_values
