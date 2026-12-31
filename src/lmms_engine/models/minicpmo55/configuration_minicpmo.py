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

import os
from typing import Union

from transformers import AutoConfig, PretrainedConfig, Qwen3_5TextConfig, WhisperConfig
from transformers.models.minicpmv4_7.configuration_minicpmv4_7 import (
    MiniCPMV4_7VisionConfig,
)
from transformers.utils import logging

logger = logging.get_logger(__name__)


class MiniCPMVSliceConfig(PretrainedConfig):
    model_type = "minicpmv"

    def __init__(
        self,
        patch_size=14,
        max_slice_nums=9,
        scale_resolution=448,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.max_slice_nums = max_slice_nums
        self.scale_resolution = scale_resolution

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs) -> "PretrainedConfig":
        cls._set_token_in_kwargs(kwargs)

        config_dict, kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)

        if config_dict.get("model_type") == "minicpmv":
            config_dict = config_dict["slice_config"]

        if "model_type" in config_dict and hasattr(cls, "model_type") and config_dict["model_type"] != cls.model_type:
            logger.warning(
                f"You are using a model of type {config_dict['model_type']} to instantiate a model of type "
                f"{cls.model_type}. This is not supported for all configurations of models and can yield errors."
            )

        return cls.from_dict(config_dict, **kwargs)


class MiniCPMTTSConfig(PretrainedConfig):
    model_type = "minicpmtts"

    def __init__(
        self,
        llm_dim: int = 2560,
        llm_intermediate_size: int = 768,
        llm_down_scale: bool = False,
        llm_dim_model_base: int = 256,
        projector_type: str = "mlp",
        hidden_act: str = "silu",
        aug_loss_weight: bool = False,
        aug_layer_loss_weight: bool = False,
        filter_tts_loss: bool = False,
        tts_filter_loss_fix: bool = False,
        long_weight: float = 0.1,
        short_weight: float = 0.1,
        hidden_size: int = 768,
        intermediate_size: int = 3072,
        num_attention_heads: int = 12,
        num_hidden_layers: int = 20,
        num_key_value_heads: int = 12,
        max_position_embeddings: int = 4096,
        num_audio_tokens: int = 4097,
        num_text_tokens: int = 21178,
        num_mel_bins: int = 100,
        num_vq: int = 1,
        use_llm_hidden_state: bool = False,
        audio_bos_token_id: int = 21132,
        text_eos_token_id: int = 21133,
        use_text: bool = True,
        streaming: bool = False,
        streaming_text_chunk_min: int = 3,
        streaming_text_chunk_max: int = 7,
        streaming_text_reserved_len: int = 300,
        streaming_audio_chunk_size: int = 50,
        attn_implementation: str = "sdpa",
        condition_type: str = "llm_hidden",
        backbone_model: str = "llama",
        audio_tokenizer_type: str = "wavtokenizer",
        audio_tokenizer_sample_rate: int = 24000,
        streaming_sliding_window: bool = False,
        streaming_sliding_window_max_text_len: int = 500,
        streaming_sliding_window_average_speed: int = 5,
        streaming_sliding_window_fast_speed: int = 7,
        streaming_sliding_window_slow_speed: int = 3,
        streaming_sliding_window_audio_frame_rate: int = 50,
        streaming_sliding_window_audio_init_text_length: int = 10,
        streaming_sliding_window_audio_window_size: int = 300,
        normalize_projected_hidden: bool = False,
        normalize_projected_hidden_type: str = "l2_norm",
        normalize_projected_hidden_spk: bool = True,
        num_spk_embs: int = 0,
        disable_spk_emb: bool = True,
        use_llm_tokens: bool = True,
        interleaved: bool = False,
        attention_type: str = "sliding_recompute",
        recomputed_chunks: int = 1,
        window_size: int = 2,
        top_p: float = 0.7,
        top_k: int = 20,
        repetition_penalty: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # TTS sampling defaults (transformers >=5 no longer provides these on PretrainedConfig)
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty

        self.llm_dim = llm_dim
        self.llm_hidden_size = llm_dim
        self.llm_intermediate_size = llm_intermediate_size
        self.llm_down_scale = llm_down_scale
        self.llm_dim_model_base = llm_dim_model_base
        self.projector_type = projector_type
        self.aug_loss_weight = aug_loss_weight
        self.aug_layer_loss_weight = aug_layer_loss_weight
        self.tts_filter_loss_fix = tts_filter_loss_fix
        self.filter_tts_loss = filter_tts_loss
        self.long_weight = long_weight
        self.short_weight = short_weight
        self.hidden_act = hidden_act

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.num_audio_tokens = num_audio_tokens
        self.num_text_tokens = num_text_tokens
        self.num_mel_bins = num_mel_bins
        self.num_vq = num_vq
        self.use_llm_hidden_state = use_llm_hidden_state
        self.audio_bos_token_id = audio_bos_token_id
        self.text_eos_token_id = text_eos_token_id
        self.use_text = use_text
        self.streaming = streaming
        self.streaming_text_chunk_min = streaming_text_chunk_min
        self.streaming_text_chunk_max = streaming_text_chunk_max
        self.streaming_text_reserved_len = streaming_text_reserved_len
        self.streaming_audio_chunk_size = streaming_audio_chunk_size
        self.attn_implementation = attn_implementation
        self.condition_type = condition_type
        self.backbone_model = backbone_model
        self.audio_tokenizer_type = audio_tokenizer_type
        self.audio_tokenizer_sample_rate = audio_tokenizer_sample_rate

        self.streaming_sliding_window = streaming_sliding_window
        self.streaming_sliding_window_max_text_len = streaming_sliding_window_max_text_len
        self.streaming_sliding_window_average_speed = streaming_sliding_window_average_speed
        self.streaming_sliding_window_fast_speed = streaming_sliding_window_fast_speed
        self.streaming_sliding_window_slow_speed = streaming_sliding_window_slow_speed
        self.streaming_sliding_window_audio_frame_rate = streaming_sliding_window_audio_frame_rate
        self.streaming_sliding_window_audio_init_text_length = streaming_sliding_window_audio_init_text_length
        self.streaming_sliding_window_audio_window_size = streaming_sliding_window_audio_window_size

        self.normalize_projected_hidden = normalize_projected_hidden
        self.normalize_projected_hidden_type = normalize_projected_hidden_type
        self.normalize_projected_hidden_spk = normalize_projected_hidden_spk
        self.num_spk_embs = num_spk_embs
        self.disable_spk_emb = disable_spk_emb
        self.use_llm_tokens = use_llm_tokens

        self.interleaved = interleaved
        self.attention_type = attention_type
        self.recomputed_chunks = recomputed_chunks
        self.window_size = window_size


class MiniCPMOConfig(Qwen3_5TextConfig):
    # Registered under its own model_type because 4.5 checkpoints already
    # claim "minicpmo" in lmms-engine (see from_dict dispatch in
    # `lmms_engine.models.minicpmo.configuration_minicpmo`).
    model_type = "minicpmo55"
    keys_to_ignore_at_inference = ["past_key_values"]

    default_vision_config = {
        "hidden_size": 1152,
        "image_size": 980,
        "intermediate_size": 4304,
        "model_type": "minicpmv4_7_vision",
        "num_attention_heads": 16,
        "num_hidden_layers": 27,
        "patch_size": 14,
    }

    def __init__(
        self,
        use_cache=True,
        query_num=64,
        image_size=448,
        drop_vision_last_layer=True,
        batch_vision_input=True,
        slice_config=None,
        vision_config=None,
        audio_config=None,
        tts_config=None,
        use_image_id=True,
        vision_batch_size=16,
        audio_pool_step=5,
        audio_chunk_length=1.0,
        stream_input=False,
        listen_speak_type="asr",
        duplex_slot_protocol=False,
        init_vision=True,
        init_audio=True,
        init_tts=False,
        insert_layer_id=6,
        downsample_mode="16x",
        mrope_mode="disabled",
        merge_kernel_size=(2, 2),
        merger_times=1,
        **kwargs,
    ):
        self.use_cache = use_cache
        self.query_num = query_num
        self.image_size = image_size
        self.drop_vision_last_layer = drop_vision_last_layer
        self.batch_vision_input = batch_vision_input
        self.use_image_id = use_image_id
        self.vision_batch_size = vision_batch_size
        self.audio_pool_step = audio_pool_step
        self.audio_chunk_length = audio_chunk_length
        self.stream_input = stream_input
        self.listen_speak_type = listen_speak_type
        # omni-agent slot protocol. A slot-trained directory sets this True so
        # from_pretrained().as_duplex() serves the slot layout; the tokenizer must
        # then contain the SDK slot tokens (248168 entries).
        self.duplex_slot_protocol = duplex_slot_protocol
        self.insert_layer_id = insert_layer_id
        self.downsample_mode = downsample_mode
        self.mrope_mode = mrope_mode
        self.merge_kernel_size = merge_kernel_size
        self.merger_times = merger_times

        self.init_vision = init_vision
        self.init_audio = init_audio
        self.init_tts = init_tts

        if slice_config is None:
            self.slice_config = MiniCPMVSliceConfig(max_slice_nums=1)
        else:
            self.slice_config = MiniCPMVSliceConfig(**slice_config)
        self.slice_mode = True

        if vision_config is None:
            self.vision_config = MiniCPMV4_7VisionConfig(**self.default_vision_config)
            logger.info("vision_config is None, using default vision config")
        elif isinstance(vision_config, dict):
            self.vision_config = MiniCPMV4_7VisionConfig(**vision_config)
        elif isinstance(vision_config, MiniCPMV4_7VisionConfig):
            self.vision_config = vision_config
        self.vision_config.insert_layer_id = int(self.insert_layer_id)

        if audio_config is None:
            self.audio_config = WhisperConfig()
        elif isinstance(audio_config, dict):
            self.audio_config = WhisperConfig(**audio_config)
        elif isinstance(audio_config, WhisperConfig):
            self.audio_config = audio_config

        if tts_config is None:
            self.tts_config = MiniCPMTTSConfig()
        elif isinstance(tts_config, dict):
            self.tts_config = MiniCPMTTSConfig(**tts_config)
        elif isinstance(tts_config, MiniCPMTTSConfig):
            self.tts_config = tts_config

        self.patch_size = self.vision_config.patch_size

        super().__init__(**kwargs)

        # Expose the language backbone through the Transformers composite config API.
        if getattr(self, "text_model_type", None) == "qwen3_5_moe_text":
            defaults = AutoConfig.for_model(self.text_model_type)
            text_kwargs = {
                key: getattr(self, key)
                for key in defaults.to_dict()
                if hasattr(self, key)
                and key not in {"model_type", "architectures", "auto_map", "base_model_tp_plan", "base_model_ep_plan"}
            }
            self.text_config = AutoConfig.for_model(self.text_model_type, **text_kwargs)

        text_tp_plan = (
            getattr(type(self.text_config), "base_model_tp_plan", None)
            if hasattr(self, "text_config")
            else Qwen3_5TextConfig.base_model_tp_plan
        )
        base_tp_plan = {f"llm.model.{k}": v for k, v in (text_tp_plan or {}).items()}
        base_tp_plan["llm.model.embed_tokens"] = "embedding_rowwise"
        base_tp_plan["llm.lm_head"] = "colwise_gather_output"
        if getattr(self, "num_experts", None):
            base_tp_plan.update(
                {
                    "llm.model.layers.*.mlp.experts.gate_up_proj": "packed_colwise",
                    "llm.model.layers.*.mlp.experts.down_proj": "rowwise",
                    "llm.model.layers.*.mlp.experts": "moe_tp_experts",
                }
            )
        self.base_model_tp_plan = base_tp_plan

        # Propagate EP plan from text config so that the outer model knows
        # how to shard MoE experts across devices (mirrors minicpmv4_6).
        if getattr(self, "num_experts", None):
            self.base_model_ep_plan = {
                f"llm.model.{k}": v
                for k, v in {
                    "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
                    "layers.*.mlp.experts.down_proj": "grouped_gemm",
                    "layers.*.mlp.experts": "ep_dispatch_experts",
                }.items()
            }

    @property
    def uses_mrope_canvas(self) -> bool:
        from .mrope_canvas import uses_mrope_canvas

        return uses_mrope_canvas(self.mrope_mode)


def _register_multimodal_auto_class():
    try:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES,
        )
    except ImportError:
        return

    MODEL_FOR_MULTIMODAL_LM_MAPPING_NAMES["minicpmo"] = "MiniCPMO"


_register_multimodal_auto_class()
