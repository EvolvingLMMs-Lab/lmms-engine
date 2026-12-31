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

import hashlib
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import torch

from .fc_protocol import (
    ConstrainedDecodingError,
    FcEmbeddingResizeInfo,
    FcModelPrepareResult,
    build_fc_system_prefill_plan,
    materialize_fc_system_embeddings,
)
from .utils import (
    DuplexTokenTable,
    LSDecisionConfig,
    T2WFlushPolicy,
    build_stream_decoder,
    build_tts_condition,
    encode_audio_chunk,
    encode_audio_streaming,
    ensure_llm_vocab_size,
    ensure_model_processor,
    ensure_token2wav_ready,
    feed_vision_frame_strict_canvas,
    get_env_flag,
    hard_reset_duplex_session,
    init_duplex_t2w_state,
    init_token2wav_cache,
    init_tts_sampling_objects,
    release_token2wav_stream,
    reset_token2wav_turn,
    resolve_forbidden_token_ids,
    resolve_model_device,
    synthesize_tts_unit,
    top_k_top_p_filtering,
    validate_t2w_params,
    warm_token2wav_cache,
)

if TYPE_CHECKING:
    from .fc_protocol import O5SystemAudioSegment, O5SystemContent
    from .modeling_minicpmo import MiniCPMO

logger = logging.getLogger(__name__)


DECODING_POLICIES = ("raise_protocol_error", "constrained_decoding")
TTS_PAD_PROTOCOLS = ("legacy", "revised")
DECODE_MODES = ("greedy", "argmax", "sampling")
LS_DECISION_MODES = ("legacy", "binary")
WHISPER_ENCODER_MODES = ("legacy", "streaming_fix")

_ORDINARY_MASK_CACHE: Dict[tuple, torch.Tensor] = {}


def _validate_decode_mode(mode: str, *, name: str = "decode_mode") -> str:
    if not isinstance(mode, str) or mode not in DECODE_MODES:
        raise ValueError(f"{name} must be one of {DECODE_MODES}, got {mode!r}")
    return mode


def _resolve_ls_decision_mode(
    ls_decision_mode: Optional[str],
    ls_mode: Optional[str],
) -> Optional[str]:
    if ls_decision_mode is not None and ls_mode is not None:
        a = str(ls_decision_mode).strip().lower()
        b = str(ls_mode).strip().lower()
        if a != b:
            raise ValueError(f"ls_decision_mode={ls_decision_mode!r} conflicts with ls_mode={ls_mode!r}")
        resolved = a
    else:
        raw = ls_decision_mode if ls_decision_mode is not None else ls_mode
        resolved = None if raw is None else str(raw).strip().lower()
    if resolved is not None and resolved not in LS_DECISION_MODES:
        raise ValueError(f"ls_decision_mode must be one of {LS_DECISION_MODES}, got {resolved!r}")
    return resolved


def _validate_sampling_and_ls_params(
    *,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    text_repetition_penalty: Optional[float] = None,
    text_repetition_window_size: Optional[int] = None,
    speak_threshold: Optional[float] = None,
    listen_prob_scale: Optional[float] = None,
    listen_top_k: Optional[int] = None,
    force_listen_count: Optional[int] = None,
) -> None:
    if temperature is not None and float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    if top_k is not None and int(top_k) < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k!r}")
    if top_p is not None and not (0.0 <= float(top_p) <= 1.0):
        raise ValueError(f"top_p must be within [0, 1], got {top_p!r}")
    if text_repetition_penalty is not None and float(text_repetition_penalty) <= 0.0:
        raise ValueError(f"text_repetition_penalty must be > 0, got {text_repetition_penalty!r}")
    if text_repetition_window_size is not None and int(text_repetition_window_size) < 0:
        raise ValueError(f"text_repetition_window_size must be >= 0, got {text_repetition_window_size!r}")
    if speak_threshold is not None and not (0.0 < float(speak_threshold) < 1.0):
        raise ValueError(f"speak_threshold must be within (0, 1), got {speak_threshold!r}")
    if listen_prob_scale is not None and float(listen_prob_scale) <= 0.0:
        raise ValueError(f"listen_prob_scale must be > 0, got {listen_prob_scale!r}")
    if listen_top_k is not None and int(listen_top_k) < 1:
        raise ValueError(f"listen_top_k must be >= 1, got {listen_top_k!r}")
    if force_listen_count is not None and int(force_listen_count) < 0:
        raise ValueError(f"force_listen_count must be >= 0, got {force_listen_count!r}")


def _tts_condition_legacy() -> bool:
    return get_env_flag("O5_TTS_CONDITION_LEGACY", False)


def _fc_allow_resize_enabled() -> bool:
    return get_env_flag("MINICPMO_FC_ALLOW_RESIZE", False)


class _ConstrainedDecoding:
    def __init__(self, capability: "FcDuplex", tts_pad_protocol: str) -> None:
        from .fc_protocol import (
            Actor,
            FsmConfig,
            IncrementalSymbolizer,
            O5ProtocolFsm,
            O5ProtocolVocab,
        )

        self._Actor = Actor
        self.vocab = O5ProtocolVocab(capability._sdk_tokenizer, capability._registry)
        self.fsm = O5ProtocolFsm(FsmConfig(tts_pad_protocol=tts_pad_protocol))
        self.symbolizer = IncrementalSymbolizer(self.vocab, self.fsm)
        self.tts_pad_protocol = tts_pad_protocol
        self.disabled_reason: Optional[str] = None
        self.forced_steps = 0
        self.masked_steps = 0
        self._masks: Dict[frozenset, torch.Tensor] = {}

    def _ordinary(self, size: int, device) -> torch.Tensor:
        key = (size, str(device))
        cached = _ORDINARY_MASK_CACHE.get(key)
        if cached is None:
            flags = []
            for token_id in range(size):
                try:
                    flags.append(bool(self.vocab.is_ordinary(token_id)))
                except Exception:
                    flags.append(False)
            cached = torch.tensor(flags, dtype=torch.bool, device=device)
            _ORDINARY_MASK_CACHE[key] = cached
        return cached

    def _mask(self, allowed: frozenset, logits: torch.Tensor) -> torch.Tensor:
        mask = self._masks.get(allowed)
        if mask is None:
            from .fc_protocol import Abstract

            size = int(logits.shape[-1])
            mask = torch.full((size,), float("-inf"), dtype=torch.float32, device=logits.device)
            if Abstract.ORDINARY in allowed:
                mask[self._ordinary(size, logits.device)] = 0.0
            for sym in allowed:
                token_id = self.vocab.key_to_id.get(sym)
                if token_id is not None and token_id < size:
                    mask[token_id] = 0.0
            self._masks[allowed] = mask
        return mask

    def step(self, output_ids: List[int], logits: torch.Tensor):
        if self.disabled_reason is not None:
            return None, logits
        from .fc_protocol import O5ProtocolViolation

        try:
            self.symbolizer.sync(output_ids)
        except O5ProtocolViolation as exc:
            self.disabled_reason = f"{exc.code}: {exc}"
            ctx = self._context(output_ids)
            logger.error(
                "[constrained_decoding] state machine out of sync with the token sequence (framework bug; reported as infra error): %s | %s",
                self.disabled_reason,
                ctx,
            )
            raise ConstrainedDecodingError("desync", self.disabled_reason, context=ctx) from exc
        opts = self.fsm.options()
        forced = opts.forced
        if forced is not None and forced[1] == self._Actor.MODEL:
            self.forced_steps += 1
            return self.vocab.key_to_id[forced[0]], logits
        if not opts.model:
            self.disabled_reason = (
                f"state machine has no model-selectable token at the current decode position: {self.fsm.snapshot()}"
            )
            ctx = self._context(output_ids)
            logger.error("[constrained_decoding] %s | %s", self.disabled_reason, ctx)
            raise ConstrainedDecodingError("no_model_option", self.disabled_reason, context=ctx)
        self.masked_steps += 1
        return None, logits + self._mask(opts.model, logits)

    def _context(self, output_ids: List[int]) -> dict:
        pos = int(getattr(self.symbolizer, "pos", 0))
        tail = [int(t) for t in output_ids[max(0, pos - 48) : pos + 16]]
        pieces = []
        for t in tail:
            try:
                pieces.append(str(self.vocab.symbol_of(t)))
            except Exception:
                pieces.append(None)
        try:
            snap = str(self.fsm.snapshot())
        except Exception as e:
            snap = f"<snapshot failed: {e}>"
        return {
            "fsm_pos": pos,
            "output_len": len(output_ids),
            "fsm_snapshot": snap,
            "tail_token_ids": tail,
            "tail_symbols": pieces,
            "forced_steps": self.forced_steps,
            "masked_steps": self.masked_steps,
            "tts_pad_protocol": self.tts_pad_protocol,
        }

    def report(self) -> dict:
        return {
            "forced_steps": self.forced_steps,
            "masked_steps": self.masked_steps,
            "disabled_reason": self.disabled_reason,
        }


class FcDuplex:
    token2wav_model_dir: Optional[str] = None
    t2w_silence_prefix: int = 3
    t2w_mel_flat_prefix: bool = True
    t2w_mel_flat_frames: int = 2
    t2w_seam_notch_half_ms: float = 30.0
    _token2wav_stream_armed: bool = False
    decode_mode: str = "greedy"
    non_spoken_decode_mode: Optional[str] = None
    temperature: float = 0.7
    top_k: int = 100
    top_p: float = 0.8
    text_repetition_penalty: float = 1.05
    text_repetition_window_size: int = 512
    ls_decision_mode: Optional[str] = None
    speak_threshold: Optional[float] = None
    ls_log_prob: Optional[bool] = None
    listen_prob_scale: float = 1.0
    listen_top_k: Optional[int] = None
    force_listen_count: int = 0
    _spoken_turn_open: bool = False
    _spoken_generate_count: int = 0
    _whisper_encoder_mode: str = "streaming_fix"
    _streaming_mel_configured: bool = False
    SAMPLE_RATE: int = 16000
    CHUNK_MS: int = 1000
    FIRST_CHUNK_MS: int = 1035
    CNN_REDUNDANCY_MS: int = 20

    _default_fc_params = {
        "decode_mode": "greedy",
        "non_spoken_decode_mode": None,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 0.8,
        "text_repetition_penalty": 1.05,
        "text_repetition_window_size": 512,
        "ls_decision_mode": None,
        "speak_threshold": None,
        "ls_log_prob": None,
        "listen_prob_scale": 1.0,
        "listen_top_k": None,
        "force_listen_count": 0,
        "tool_format": "minicpm4_xml",
        "generate_audio": False,
        "tts_temperature": 0.8,
        "tts_repetition_penalty": 1.05,
        "token2wav_model_dir": None,
        "t2w_silence_prefix": 3,
        "t2w_mel_flat_prefix": True,
        "t2w_mel_flat_frames": 2,
        "t2w_seam_notch_half_ms": 30.0,
    }

    @classmethod
    def from_existing_model(
        cls,
        model: "MiniCPMO",
        device: Optional[str] = None,
        forbidden_token_ids=None,
        **kwargs,
    ) -> "FcDuplex":
        """Create the FC runtime from an existing `MiniCPMO` instance (without reloading weights)."""

        allowed_keys = set(cls._default_fc_params) | {"ls_mode"}
        unknown = set(kwargs) - allowed_keys
        if unknown:
            raise TypeError(
                f"FcDuplex does not support these arguments: {sorted(unknown)}; "
                f"available arguments: {sorted(allowed_keys)}"
            )

        ls_decision_mode = _resolve_ls_decision_mode(
            kwargs.get("ls_decision_mode"),
            kwargs.get("ls_mode"),
        )

        def get_param(name):
            return kwargs[name] if name in kwargs else cls._default_fc_params[name]

        decode_mode = _validate_decode_mode(get_param("decode_mode"), name="decode_mode")
        raw_ns_decode_mode = get_param("non_spoken_decode_mode")
        non_spoken_decode_mode = (
            None
            if raw_ns_decode_mode is None
            else _validate_decode_mode(raw_ns_decode_mode, name="non_spoken_decode_mode")
        )
        temperature = float(get_param("temperature"))
        top_k = int(get_param("top_k"))
        top_p = float(get_param("top_p"))
        text_repetition_penalty = float(get_param("text_repetition_penalty"))
        text_repetition_window_size = int(get_param("text_repetition_window_size"))
        raw_speak_threshold = get_param("speak_threshold")
        speak_threshold = None if raw_speak_threshold is None else float(raw_speak_threshold)
        raw_ls_log_prob = get_param("ls_log_prob")
        ls_log_prob = None if raw_ls_log_prob is None else bool(raw_ls_log_prob)
        listen_prob_scale = float(get_param("listen_prob_scale"))
        raw_listen_top_k = get_param("listen_top_k")
        listen_top_k = None if raw_listen_top_k is None else int(raw_listen_top_k)
        force_listen_count = int(get_param("force_listen_count"))
        _validate_sampling_and_ls_params(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            text_repetition_penalty=text_repetition_penalty,
            text_repetition_window_size=text_repetition_window_size,
            speak_threshold=speak_threshold,
            listen_prob_scale=listen_prob_scale,
            listen_top_k=listen_top_k,
            force_listen_count=force_listen_count,
        )

        instance = cls.__new__(cls)

        instance.model = model
        instance.name_or_path = getattr(model.config, "_name_or_path", "")

        instance.device = resolve_model_device(model, device)

        instance.token2wav_model_dir = get_param("token2wav_model_dir")
        instance.t2w_silence_prefix = int(get_param("t2w_silence_prefix"))
        instance.t2w_mel_flat_prefix = bool(get_param("t2w_mel_flat_prefix"))
        instance.t2w_mel_flat_frames = int(get_param("t2w_mel_flat_frames"))
        instance.t2w_seam_notch_half_ms = float(get_param("t2w_seam_notch_half_ms"))
        validate_t2w_params(instance._t2w_policy())

        instance.decode_mode = decode_mode
        instance.non_spoken_decode_mode = non_spoken_decode_mode
        instance.temperature = temperature
        instance.top_k = top_k
        instance.top_p = top_p
        instance.text_repetition_penalty = text_repetition_penalty
        instance.text_repetition_window_size = text_repetition_window_size
        instance.ls_decision_mode = ls_decision_mode
        instance.speak_threshold = speak_threshold
        instance.ls_log_prob = ls_log_prob
        instance.listen_prob_scale = listen_prob_scale
        instance.listen_top_k = listen_top_k
        instance.force_listen_count = force_listen_count
        instance.tool_format = get_param("tool_format")
        instance.generate_audio = bool(get_param("generate_audio"))
        instance._default_generate_audio = instance.generate_audio
        instance.tts_repetition_penalty = get_param("tts_repetition_penalty")
        instance.tts_temperature = torch.tensor(
            [get_param("tts_temperature")], dtype=torch.float, device=instance.device
        )
        instance.tts_prompt_audio_path: Optional[str] = None

        instance.processor, instance.tokenizer = ensure_model_processor(model)
        instance.newline_token_id = DuplexTokenTable.from_tokenizer(instance.tokenizer).newline

        if forbidden_token_ids is None:
            forbidden_token_ids = resolve_forbidden_token_ids(instance.tokenizer, allow_tts_pad=False)
        instance.decoder = build_stream_decoder(
            model,
            instance.tokenizer,
            forbidden_token_ids=forbidden_token_ids,
        )

        instance._sdk_tokenizer = None
        instance._registry = None
        instance._serializer = None
        instance._normalize_tool_response_content = None
        instance.K = None
        instance.ids = {}
        instance.id2name = {}
        instance.max_special_id = 0

        instance.tts_logits_processors, instance.tts_eos_token = init_tts_sampling_objects(
            model,
            repetition_penalty=instance.tts_repetition_penalty,
            device=instance.device,
        )

        init_duplex_t2w_state(instance, reset_cache=True)
        instance._prepare_sequence = 0
        instance._reset_streaming_state()
        logger.info("[FcDuplex] initialized on %s", instance.device)
        return instance

    @property
    def protocol(self) -> "FcDuplex":
        self._ensure_protocol()
        return self

    def _ensure_protocol(self) -> None:
        if self._registry is not None:
            return
        from .fc_protocol import (
            O5OrdinaryTokenizer,
            O5SpecialTokenKey,
            O5SpecialTokenRegistry,
            get_o5_tool_serializer,
            normalize_tool_response_content,
        )

        self.K = O5SpecialTokenKey
        self._normalize_tool_response_content = normalize_tool_response_content
        self._sdk_tokenizer = O5OrdinaryTokenizer(self.tokenizer)
        self._registry = O5SpecialTokenRegistry.from_tokenizer(self._sdk_tokenizer)
        self._serializer = get_o5_tool_serializer(self.tool_format)
        for key in self.K:
            try:
                resolved = self._registry.get(key)
            except Exception:
                continue
            self.ids[key.value] = resolved.token_id
            self.id2name[resolved.token_id] = resolved.display_name
        self.max_special_id = max(self.id2name) if self.id2name else 0
        hf_tokenizer = getattr(self, "tokenizer", None)
        if hf_tokenizer is not None and hasattr(hf_tokenizer, "convert_tokens_to_ids"):
            DuplexTokenTable.from_tokenizer(hf_tokenizer).verify_sdk_alignment(
                self._registry,
                self.K,
                allow_missing=_fc_allow_resize_enabled(),
            )
        logger.info(
            "[FcDuplex] O5 protocol ready: %d special tokens, max_id=%d",
            len(self.id2name),
            self.max_special_id,
        )

    def sid(self, key) -> int:
        self._ensure_protocol()
        return self._registry.get(key).token_id

    def is_special(self, tid: int) -> bool:
        self._ensure_protocol()
        return tid in self.id2name

    def encode_text(self, text: str) -> list:
        self._ensure_protocol()
        if not text:
            return []
        return [t.token_id for t in self._sdk_tokenizer.encode_ordinary_with_offsets(text)]

    def decode_text(self, ids: list) -> str:
        self._ensure_protocol()
        return self._sdk_tokenizer.decode_ordinary(ids) if ids else ""

    def _flush(self, ids: list) -> str:
        try:
            return self.decode_text(ids)
        except Exception:
            parts = []
            for tid in ids:
                try:
                    parts.append(self.decode_text([tid]))
                except Exception:
                    parts.append(f"<id:{tid}>")
            return "".join(parts)

    def render_token_stream(self, ids: list) -> str:
        out, ordinary = [], []
        for tid in ids:
            if self.is_special(tid):
                if ordinary:
                    out.append(self._flush(ordinary))
                    ordinary = []
                out.append(self.id2name[tid])
            else:
                ordinary.append(tid)
        if ordinary:
            out.append(self._flush(ordinary))
        return "".join(out)

    def _normalize_tools(self, tools):
        if not tools:
            return None
        tools = list(tools) if isinstance(tools, (list, tuple)) else [tools]
        if all(not isinstance(tool, dict) for tool in tools):
            return tools
        try:
            from .fc_protocol import OpenAIToolDefinition

            return [OpenAIToolDefinition.model_validate(tool) if isinstance(tool, dict) else tool for tool in tools]
        except Exception:
            return tools

    def _event_ids(self, events) -> list:
        if not events:
            return []
        ids = [self.sid(self.K.INPUT_EVENT_SLOT_START)]
        for item in events:
            if isinstance(item, dict) and item.get("type") == "standalone_event":
                ids.append(self.sid(self.K.STANDALONE_EVENT_START))
                ids.extend(self.encode_text(str(item["content"])))
                ids.append(self.sid(self.K.STANDALONE_EVENT_END))
                continue
            if isinstance(item, dict):
                call_id = item.get("call_id") or item.get("id") or item.get("tool_call_id")
                event_type = item.get("type") or item.get("event") or "tool_response"
                raw = item.get("content") if "content" in item else item.get("response")
            else:
                call_id, raw = item
                event_type = "tool_response"
            if not call_id:
                raise ValueError("tool event missing call_id/tool_call_id")
            ids.extend([self.sid(self.K.TOOL_RESPONSE_EVENT_START), self.sid(self.K.TOOL_CALL_ID_START)])
            ids.extend(self.encode_text(str(call_id)))
            ids.append(self.sid(self.K.TOOL_CALL_ID_END))
            if event_type in ("tool_started", "started"):
                ids.extend([self.sid(self.K.TOOL_STARTED), self.sid(self.K.TOOL_RESPONSE_EVENT_END)])
                continue
            ids.append(self.sid(self.K.TOOL_RESPONSE_START))
            ids.extend(self.encode_text(self._normalize_tool_response_content(raw)))
            ids.extend([self.sid(self.K.TOOL_RESPONSE_END), self.sid(self.K.TOOL_RESPONSE_EVENT_END)])
        ids.append(self.sid(self.K.INPUT_EVENT_SLOT_END))
        return ids

    def _safe_deserialize_tool_call(self, wire: str, tool_definitions=None) -> dict:
        definitions = self._normalize_tools(tool_definitions or self._tools)
        result = {"wire": wire, "name": None, "arguments": None, "error": None}
        if not definitions:
            result["error"] = "no tool definition available to deserialize"
            return result
        match = re.search(r'name="([^"]+)"', wire) or re.search(r'"name"\s*:\s*"([^"]+)"', wire)
        if match:
            target = match.group(1)
            definition = next(
                (item for item in definitions if getattr(getattr(item, "function", None), "name", None) == target),
                None,
            )
            if definition is None:
                available = [getattr(getattr(item, "function", None), "name", None) for item in definitions]
                result["name"] = target
                result["error"] = (
                    f"tool {target!r} is not in the provided tool definitions "
                    f"{sorted(name for name in available if name)}"
                )
                return result
        else:
            if len(definitions) > 1:
                result["error"] = (
                    "tool call wire has no parsable name and multiple tool definitions "
                    "are available; cannot disambiguate"
                )
                return result
            definition = definitions[0]
        try:
            call = self._serializer.deserialize_tool_call(wire, definition=definition)
            result["name"] = call.function.name
            result["arguments"] = call.function.arguments
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    def _resize_embeddings(self) -> FcEmbeddingResizeInfo:
        self._ensure_protocol()
        return ensure_llm_vocab_size(
            self.model,
            self.max_special_id + 1,
            allow_resize=_fc_allow_resize_enabled(),
        )

    def _feed_ids(self, ids: list, want_logits=False):
        if not ids:
            return None
        self.output_ids.extend(ids)
        out = self.decoder.feed(self.decoder.embed_tokens(ids), return_logits=want_logits)
        return out[0] if want_logits else None

    def _ensure_streaming_mel_config(self) -> None:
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
        self._streaming_mel_configured = True

    def _feed_audio_streaming(self, waveform) -> int:
        if not self._streaming_mel_configured:
            self._ensure_streaming_mel_config()
        res = encode_audio_streaming(self, np.asarray(waveform, dtype=np.float32))
        if not res.success or res.embeds is None or len(res.embeds) == 0:
            return 0
        if self._current_unit_info is not None:
            self._current_unit_info["cost_apm"] = res.cost_process + res.cost_embed
        if res.n_tokens != 10:
            logger.warning(
                "[fc_duplex][streaming_fix] unit audio tokens=%d (expected 10), chunk_idx=%d",
                res.n_tokens,
                self.audio_chunk_idx,
            )
        self.output_ids.extend([self.sid(self.K.AUDIO_PLACEHOLDER)] * res.n_tokens)
        self.decoder.feed(res.embeds)
        self.audio_buffer = self.audio_buffer[res.consumed_samples :]
        self.audio_chunk_idx += 1
        return res.n_tokens

    def _feed_audio(self, waveform) -> int:
        if waveform is None or len(waveform) == 0:
            return 0
        if self._whisper_encoder_mode == "streaming_fix":
            return self._feed_audio_streaming(waveform)
        res = encode_audio_chunk(self.processor, self.model, waveform)
        if res.embeds is None:
            return 0
        if self._current_unit_info is not None:
            self._current_unit_info["cost_apm"] = res.cost_process + res.cost_embed
        self.output_ids.extend([self.sid(self.K.AUDIO_PLACEHOLDER)] * res.n_tokens)
        self.decoder.feed(res.embeds)
        return res.n_tokens

    def _feed_video_frame(self, frame, max_slice_nums: int = 1) -> int:
        tokenizer = getattr(self, "tokenizer", None) or getattr(self.processor, "tokenizer", None)
        res = feed_vision_frame_strict_canvas(
            processor=self.processor,
            model=self.model,
            decoder=self.decoder,
            frame=frame,
            device=self.device,
            max_slice_nums=max_slice_nums,
            image_start_id=self.sid(self.K.IMAGE_START),
            image_end_id=self.sid(self.K.IMAGE_END),
            image_placeholder_id=self.sid(self.K.IMAGE_PLACEHOLDER),
            video_slot_start_id=self.sid(self.K.USER_VIDEO_SLOT_START),
            video_slot_end_id=self.sid(self.K.USER_VIDEO_SLOT_END),
            tokenizer=tokenizer,
            newline_token_id=getattr(self, "newline_token_id", None),
            expected_geometry=self._video_frame_geometry,
            feed_ids_fn=self._feed_ids,
            output_ids=self.output_ids,
        )
        self._video_frame_geometry = res.geometry
        return res.n_tokens

    def _embed_system_audio(self, segment: "O5SystemAudioSegment") -> torch.Tensor:
        waveform = segment.audio.get_tensor().detach().cpu().numpy()
        res = encode_audio_chunk(self.processor, self.model, waveform)
        if res.embeds is None:
            raise ValueError("system audio produced no model embeddings")
        return res.embeds

    def _constrained_for(self, decoding_policy: str) -> Optional[_ConstrainedDecoding]:
        if decoding_policy not in DECODING_POLICIES:
            raise ValueError(f"decoding_policy must be one of {DECODING_POLICIES}, got {decoding_policy!r}")
        if decoding_policy != "constrained_decoding":
            return None
        target_proto = getattr(self, "_tts_pad_protocol", "legacy")
        if getattr(self, "_constrained", None) is None:
            self._ensure_protocol()
            self._constrained = _ConstrainedDecoding(self, target_proto)
        elif self._constrained.tts_pad_protocol != target_proto:
            raise ValueError(
                f"cannot switch tts_pad_protocol mid-session under constrained_decoding: "
                f"{self._constrained.tts_pad_protocol!r} -> {target_proto!r}"
            )
        return self._constrained

    def _sample(
        self,
        logits: torch.Tensor,
        mode: str,
        *,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        text_repetition_penalty: Optional[float] = None,
        text_repetition_window_size: Optional[int] = None,
        generated_tokens: Optional[List[int]] = None,
    ) -> int:
        _validate_decode_mode(mode, name="decode_mode")
        if mode in ("greedy", "argmax"):
            row = logits[0] if logits.ndim > 1 else logits
            return int(torch.argmax(row).item())
        eff_temp = float(self.temperature if temperature is None else temperature)
        eff_top_k = int(self.top_k if top_k is None else top_k)
        eff_top_p = float(self.top_p if top_p is None else top_p)
        eff_rep_pen = float(
            self.text_repetition_penalty if text_repetition_penalty is None else text_repetition_penalty
        )
        eff_rep_win = int(
            self.text_repetition_window_size if text_repetition_window_size is None else text_repetition_window_size
        )
        _validate_sampling_and_ls_params(
            temperature=eff_temp,
            top_k=eff_top_k,
            top_p=eff_top_p,
            text_repetition_penalty=eff_rep_pen,
            text_repetition_window_size=eff_rep_win,
        )
        scores = logits.detach().float().clone()
        if scores.ndim == 1:
            scores = scores.unsqueeze(0)
        if eff_rep_pen != 1.0 and generated_tokens and eff_rep_win > 0:
            recent = set(generated_tokens[-eff_rep_win:])
            vocab = scores.size(-1)
            for token_id in recent:
                if 0 <= token_id < vocab:
                    val = scores[0, token_id]
                    if torch.isfinite(val):
                        scores[0, token_id] = val / eff_rep_pen if val > 0 else val * eff_rep_pen
        scores = scores / max(eff_temp, 1e-5)
        if eff_top_k > 0 or (0.0 < eff_top_p < 1.0):
            scores = top_k_top_p_filtering(
                scores,
                top_k=eff_top_k,
                top_p=eff_top_p if eff_top_p < 1.0 else 0.0,
            )
        probs = torch.softmax(scores[0], dim=-1)
        return int(torch.multinomial(probs, 1).item())

    def set_ls_decision_config(self, config: LSDecisionConfig) -> LSDecisionConfig:
        self.ls_decision_config = config
        self.ls_decision_mode = config.mode
        self.speak_threshold = config.speak_threshold
        self.ls_log_prob = config.log_prob
        return config

    def _log_decision_logits(self, *, track: str, logits: torch.Tensor) -> None:
        if os.environ.get("FC_DUPLEX_TOKEN_PROBE", "0") != "1":
            return
        candidate_keys = (
            [self.K.LISTEN, self.K.SPEAK, self.K.SPOKEN_SLOT_EOS]
            if track == "spoken"
            else [
                self.K.NO_ACTION,
                self.K.THINK_START,
                self.K.TOOL_CALL_START,
                self.K.NON_SPOKEN_EOS,
            ]
        )
        scores = logits[0].detach().float()
        scores_cpu = scores.cpu()
        logits_sha256 = hashlib.sha256(scores_cpu.numpy().tobytes()).hexdigest()
        top_values, top_ids = torch.topk(scores, k=min(10, int(scores.shape[0])))
        top = [
            {
                "id": int(token_id),
                "token": self.id2name.get(int(token_id), f"<ordinary:{int(token_id)}>"),
                "logit": round(float(value), 6),
            }
            for token_id, value in zip(top_ids.tolist(), top_values.tolist())
        ]
        candidates = {
            key.value: {
                "id": self.sid(key),
                "logit": round(float(scores[self.sid(key)]), 6),
            }
            for key in candidate_keys
        }
        logger.info(
            "fc_decision_logits prepare=%s unit=%s track=%s sha256=%s top=%s candidates=%s",
            self._prepare_sequence,
            self._current_unit_idx,
            track,
            logits_sha256,
            top,
            candidates,
        )
        dump_dir = os.environ.get("FC_DUPLEX_LOGITS_DUMP_DIR")
        max_dump_units = int(os.environ.get("FC_DUPLEX_LOGITS_DUMP_MAX_UNITS", "0"))
        if dump_dir and self._current_unit_idx < max_dump_units:
            output_dir = Path(dump_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = f"prepare_{self._prepare_sequence:04d}_" f"unit_{self._current_unit_idx:04d}_{track}"
            torch.save(scores_cpu, output_dir / f"{stem}.pt")
            (output_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "prepare_sequence": self._prepare_sequence,
                        "unit_index": self._current_unit_idx,
                        "track": track,
                        "sha256": logits_sha256,
                        "top": top,
                        "candidates": candidates,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def _reset_streaming_state(self) -> None:
        self.decoder.reset()
        self.output_ids = []
        self.units_info = []
        self._tools = None
        self._current_unit_idx = 0
        self._current_unit_open = False
        self._current_unit_info = None
        self._spoken_slot_open = False
        self._non_spoken_slot_open = False
        self._spoken_logits = None
        self._non_spoken_logits = None
        self._non_spoken_mode = None
        self._think_buf, self._tool_call_buf = [], []
        self._spoken_turn_open = False
        self._spoken_generate_count = 0
        self._spoken_generated_tokens: List[int] = []
        self.ls_decision_config = LSDecisionConfig.from_env()
        self._constrained: Optional[_ConstrainedDecoding] = None
        self._tts_pad_protocol = "legacy"
        self._input_mode = "audio"
        self._whisper_encoder_mode = "streaming_fix"
        self._streaming_mel_configured = False
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self.audio_chunk_idx = 0
        model = getattr(self, "model", None)
        if model is not None and hasattr(model, "audio_past_key_values"):
            model.audio_past_key_values = None
        processor = getattr(self, "processor", None)
        if processor is not None and hasattr(processor, "reset_streaming"):
            processor.reset_streaming()
        self._video_frame_geometry: Optional[tuple[Any, ...]] = None
        if not hasattr(self, "newline_token_id"):
            try:
                newline_ids = self.tokenizer.encode("\n", add_special_tokens=False)
                self.newline_token_id = newline_ids[0] if newline_ids else None
            except Exception:
                self.newline_token_id = None
        init_duplex_t2w_state(self, reset_cache=False)

    def _t2w_policy(self) -> T2WFlushPolicy:
        return T2WFlushPolicy(
            silence_prefix=int(self.t2w_silence_prefix),
            mel_flat_prefix=bool(self.t2w_mel_flat_prefix),
            mel_flat_frames=int(self.t2w_mel_flat_frames),
            seam_notch_half_ms=float(self.t2w_seam_notch_half_ms),
            first_flush_min=None,
            short_turn_pad_to=0,
            left_pad_non_final_to_1s=False,
            flush_empty_final_chunk=False,
            arm_mel_floor_mode="on_reset",
        )

    def _release_token2wav_stream(self) -> None:
        self._token2wav_stream_armed = False
        release_token2wav_stream(self.model)

    def _init_token2wav_cache(self, prompt_wav_path: str) -> None:
        init_token2wav_cache(
            self,
            prompt_wav_path,
            self._t2w_policy(),
            lazy_init_tts=True,
            model_dir=self.token2wav_model_dir,
            canonicalize_path=True,
        )

    def _reset_token2wav(self) -> None:
        reset_token2wav_turn(self, self._t2w_policy())

    def warm_token2wav(self, *, prompt_wav_path: str) -> None:
        warm_token2wav_cache(
            self,
            prompt_wav_path,
            self._t2w_policy(),
            lazy_init_tts=True,
            model_dir=self.token2wav_model_dir,
            canonicalize_path=True,
        )

    def _tts_condition(self, results, end_of_turn: bool = False):
        return build_tts_condition(
            self.model,
            results,
            end_of_turn=end_of_turn,
            append_text_eos=not _tts_condition_legacy(),
        )

    def _spoken_audio(self, results, end_of_turn: bool) -> dict:
        empty = {
            "audio_waveform": None,
            "audio_sample_rate": None,
            "n_tts_tokens": 0,
            "cost_tts_prep": 0.0,
            "cost_tts": 0.0,
            "cost_token2wav": 0.0,
        }
        if not self.generate_audio or (not results and not end_of_turn):
            return empty
        if not self.tts_prompt_audio_path:
            raise ValueError("tts_prompt_audio_path is required when generate_audio=True")
        prompt_path = ensure_token2wav_ready(
            self,
            self.tts_prompt_audio_path,
            self._t2w_policy(),
            lazy_init_tts=True,
            model_dir=self.token2wav_model_dir,
            canonicalize_path=True,
            warm_fn=lambda p: self.warm_token2wav(prompt_wav_path=p),
        )
        return synthesize_tts_unit(
            self,
            results,
            prompt_path,
            self._t2w_policy(),
            end_of_turn=end_of_turn,
            append_text_eos=not _tts_condition_legacy(),
            max_new_token=26,
            condition_fn=self._tts_condition,
            reset_fn=self._reset_token2wav,
        )

    def prepare(
        self,
        system_content: "O5SystemContent",
        tts_prompt_audio_path: Optional[str] = None,
        generate_audio: Optional[bool] = None,
        input_mode: str = "audio",
    ) -> FcModelPrepareResult:
        if input_mode not in ("audio", "omni"):
            raise ValueError(f"input_mode must be audio or omni, got {input_mode!r}")
        if input_mode == "omni" and not self.decoder.canvas_enabled:
            raise ValueError(
                "FC Omni requires model.llm.config.mrope_mode='canvas'; " "load a canvas-configured checkpoint."
            )
        self._prepare_sequence += 1
        resize_info = self._resize_embeddings()
        self._reset_streaming_state()
        self.model.audio_past_key_values = None
        self._input_mode = input_mode
        self._tools = list(system_content.tools)
        if generate_audio is None:
            if hasattr(self, "_default_generate_audio"):
                self.generate_audio = self._default_generate_audio
        else:
            self.generate_audio = bool(generate_audio)
        self.tts_prompt_audio_path = tts_prompt_audio_path
        self.model.init_streaming_processor()
        if self.generate_audio:
            if not self.tts_prompt_audio_path:
                raise ValueError("tts_prompt_audio_path is required when generate_audio=True")
            self.warm_token2wav(prompt_wav_path=self.tts_prompt_audio_path)
        plan = build_fc_system_prefill_plan(
            system=system_content,
            tokenizer=self._sdk_tokenizer,
            registry=self._registry,
            tool_serializer=self._serializer,
        )
        system_embeddings = materialize_fc_system_embeddings(
            plan=plan,
            embed_token_ids=self.decoder.embed_tokens,
            embed_audio=self._embed_system_audio,
        )
        self.output_ids.extend(plan.audit_token_ids)
        self.decoder.feed(system_embeddings)
        return {
            "prefill_ids": plan.audit_token_ids,
            "resize_info": resize_info,
            "output_render": self.render_token_stream(plan.audit_token_ids),
            "generate_audio": self.generate_audio,
            "tts_prompt_audio_path": self.tts_prompt_audio_path,
            "has_system_audio": plan.audio_segment_count > 0,
            "input_mode": self._input_mode,
        }

    def streaming_prefill(
        self,
        audio_waveform=None,
        frame_list=None,
        tool_responses=None,
        sample_rate=16000,
        max_slice_nums=1,
        whisper_encoder_mode: str = "streaming_fix",
    ) -> dict:
        if whisper_encoder_mode not in WHISPER_ENCODER_MODES:
            raise ValueError(
                f"whisper_encoder_mode must be one of {WHISPER_ENCODER_MODES}, got {whisper_encoder_mode!r}"
            )
        self._whisper_encoder_mode = whisper_encoder_mode
        if audio_waveform is not None and len(audio_waveform) and int(sample_rate) != 16000:
            raise ValueError(f"FcDuplex.streaming_prefill requires 16000 Hz audio, got sample_rate={sample_rate}")
        frames = list(frame_list or [])
        if self._input_mode == "audio" and frames:
            raise ValueError("sessions in audio mode do not accept video frames; use omni mode to send video")
        if self._input_mode == "omni" and len(frames) != 1:
            raise ValueError(f"omni mode requires exactly 1 video frame per Unit, got {len(frames)}")
        if self._current_unit_open:
            self.finalize_unit()
        info = {
            "unit": self._current_unit_idx,
            "n_audio": 0,
            "has_event": bool(tool_responses),
            "is_listen": None,
            "is_speaking": False,
            "spoken_ids": [],
            "non_spoken_ids": [],
            "non_spoken_terminator": None,
            "closed_spans": [],
        }
        self._current_unit_info = info
        prefill_start = time.time()
        self._feed_ids([self.sid(self.K.UNIT_START)])
        self._current_unit_open = True
        if frames:
            video_start = time.time()
            info["n_video_tokens"] = self._feed_video_frame(frames[0], max_slice_nums=max_slice_nums)
            info["cost_video"] = time.time() - video_start
        if audio_waveform is not None and len(audio_waveform):
            self._feed_ids([self.sid(self.K.USER_AUDIO_SLOT_START)])
            audio_start = time.time()
            info["n_audio"] = self._feed_audio(audio_waveform)
            info["cost_audio"] = time.time() - audio_start
            self._feed_ids([self.sid(self.K.USER_AUDIO_SLOT_END)])
        if tool_responses:
            self._feed_ids(self._event_ids(tool_responses))
        self._spoken_logits = self._feed_ids([self.sid(self.K.AI_SPOKEN_SLOT_START)], True)
        self._spoken_slot_open = True
        info["cost_prefill"] = time.time() - prefill_start
        return dict(info)

    def streaming_spoken_generate(
        self,
        max_tokens=24,
        decode_mode=None,
        tts_pad_protocol="legacy",
        decoding_policy="raise_protocol_error",
        temperature=None,
        top_k=None,
        top_p=None,
        text_repetition_penalty=None,
        text_repetition_window_size=None,
        listen_prob_scale=None,
        listen_top_k=None,
        ls_decision_mode=None,
        speak_threshold=None,
        ls_log_prob=None,
        ls_mode=None,
    ) -> dict:
        if not self._spoken_slot_open:
            raise RuntimeError("spoken slot is not open; call streaming_prefill() first")
        if tts_pad_protocol not in TTS_PAD_PROTOCOLS:
            raise ValueError(f"tts_pad_protocol must be one of {TTS_PAD_PROTOCOLS}, got {tts_pad_protocol!r}")
        effective_decode_mode = _validate_decode_mode(
            self.decode_mode if decode_mode is None else decode_mode,
            name="decode_mode",
        )
        ls_config = getattr(self, "ls_decision_config", None) or LSDecisionConfig.from_env()
        override_ls_mode = _resolve_ls_decision_mode(ls_decision_mode, ls_mode)
        effective_ls_mode = (
            override_ls_mode
            if override_ls_mode is not None
            else (self.ls_decision_mode if self.ls_decision_mode is not None else ls_config.mode)
        )
        effective_threshold = float(
            speak_threshold
            if speak_threshold is not None
            else (self.speak_threshold if self.speak_threshold is not None else ls_config.speak_threshold)
        )
        effective_log_prob = bool(
            ls_log_prob
            if ls_log_prob is not None
            else (self.ls_log_prob if self.ls_log_prob is not None else ls_config.log_prob)
        )
        effective_listen_prob_scale = float(self.listen_prob_scale if listen_prob_scale is None else listen_prob_scale)
        effective_listen_top_k = self.listen_top_k if listen_top_k is None else int(listen_top_k)
        effective_force_listen_count = int(getattr(self, "force_listen_count", 0))
        _validate_sampling_and_ls_params(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            text_repetition_penalty=text_repetition_penalty,
            text_repetition_window_size=text_repetition_window_size,
            speak_threshold=effective_threshold,
            listen_prob_scale=effective_listen_prob_scale,
            listen_top_k=effective_listen_top_k,
            force_listen_count=effective_force_listen_count,
        )
        self._tts_pad_protocol = tts_pad_protocol
        constrained = self._constrained_for(decoding_policy)
        turn_open_at_start = bool(getattr(self, "_spoken_turn_open", False))
        call_idx = int(getattr(self, "_spoken_generate_count", 0))
        force_listen = call_idx < effective_force_listen_count
        self._spoken_generate_count = call_idx + 1
        spoken_generated_tokens = getattr(self, "_spoken_generated_tokens", None)
        if spoken_generated_tokens is None:
            spoken_generated_tokens = []
            self._spoken_generated_tokens = spoken_generated_tokens

        start, logits = time.time(), self._spoken_logits
        ids, text_ids, tts_results = [], [], []
        is_listen = is_speaking = turn_eos = terminated = is_pad = False
        reason = term_id = None
        p_speak = None
        ls_decision = None
        listen_id = self.sid(self.K.LISTEN)
        speak_id = self.sid(self.K.SPEAK)
        tts_pad_id = self.sid(self.K.TTS_PAD)
        spoken_turn_eos_id = self.sid(self.K.SPOKEN_TURN_EOS)
        terms = {
            self.sid(self.K.SPOKEN_SLOT_EOS): "spoken_slot_eos",
            spoken_turn_eos_id: "spoken_turn_eos",
            listen_id: "listen",
        }
        if tts_pad_protocol == "legacy":
            terms[tts_pad_id] = "tts_pad"
        for step_index in range(max_tokens):
            if step_index == 0:
                self._log_decision_logits(track="spoken", logits=logits)
                if effective_log_prob or effective_ls_mode == "binary":
                    pair = torch.stack([logits[0, listen_id], logits[0, speak_id]]).float()
                    p_speak = float(torch.softmax(pair, dim=-1)[1].item())
            forced = None
            if constrained is not None:
                forced, logits = constrained.step(self.output_ids, logits)
            if step_index == 0:
                if force_listen and not turn_open_at_start:
                    tid = listen_id
                    ls_decision = "forced_listen"
                elif effective_ls_mode == "binary":
                    if turn_open_at_start:
                        if tts_pad_protocol == "legacy":
                            if float(logits[0, speak_id]) >= float(logits[0, tts_pad_id]):
                                tid, ls_decision = speak_id, "binary_locked_speak"
                            else:
                                tid, ls_decision = tts_pad_id, "binary_tts_pad"
                        else:
                            tid, ls_decision = speak_id, "binary_locked_speak"
                    else:
                        speak = p_speak > effective_threshold
                        tid = speak_id if speak else listen_id
                        ls_decision = "binary_speak" if speak else "binary_listen"
                else:
                    if forced is not None:
                        tid = forced
                        ls_decision = "forced_speak" if tid == speak_id else "forced_other"
                    else:
                        step_logits = logits
                        if effective_listen_prob_scale != 1.0 and not turn_open_at_start:
                            step_logits = logits.clone()
                            step_logits[0, listen_id] = step_logits[0, listen_id] + math.log(
                                effective_listen_prob_scale
                            )
                        if (
                            effective_listen_top_k is not None
                            and not turn_open_at_start
                            and int((step_logits[0] > step_logits[0, listen_id]).sum().item()) < effective_listen_top_k
                        ):
                            tid = listen_id
                        else:
                            tid = self._sample(
                                step_logits,
                                effective_decode_mode,
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                text_repetition_penalty=1.0,
                            )
                        if tid == listen_id:
                            ls_decision = "sampled_listen"
                        elif tid == speak_id:
                            ls_decision = "sampled_speak"
                        elif tid == tts_pad_id:
                            ls_decision = "sampled_tts_pad"
                        else:
                            ls_decision = "sampled_other"
            else:
                tid = (
                    forced
                    if forced is not None
                    else self._sample(
                        logits,
                        effective_decode_mode,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        text_repetition_penalty=text_repetition_penalty,
                        text_repetition_window_size=text_repetition_window_size,
                        generated_tokens=spoken_generated_tokens,
                    )
                )
            if tid == self.sid(self.K.AI_SPOKEN_SLOT_END):
                terminated, reason, term_id = True, "ai_spoken_slot_end", tid
                break
            ids.append(tid)
            self.output_ids.append(tid)
            if tid == speak_id:
                self._spoken_turn_open = True
            elif tid == spoken_turn_eos_id:
                self._spoken_turn_open = False
            is_listen |= tid == listen_id
            is_speaking |= tid == speak_id
            turn_eos |= tid == spoken_turn_eos_id
            is_pad |= tid == tts_pad_id
            if not self.is_special(tid):
                text_ids.append(tid)
                spoken_generated_tokens.append(tid)
            logits, hidden = self.decoder.feed(self.decoder.embed_token(tid), return_logits=True)
            if (
                (is_speaking and not self.is_special(tid))
                or tid == tts_pad_id
                or (tid == spoken_turn_eos_id and not _tts_condition_legacy())
            ):
                tts_results.append((tid, hidden, turn_eos))
            if tid in terms:
                terminated, reason, term_id = True, terms[tid], tid
                break
        reached_max = len(ids) >= max_tokens and not terminated
        if reached_max:
            logger.warning(
                "[spoken] hit max_tokens=%d without a terminator; runtime appends <|spoken_slot_eos|> and closes the slot; "
                "generated text=%r",
                max_tokens,
                self._flush(list(text_ids)) if text_ids else "",
            )
        self._close_spoken_slot(append_spoken_slot_eos=turn_eos or reached_max)
        audio = self._spoken_audio(tts_results, turn_eos)
        self._current_unit_info.update(
            is_listen=bool(is_listen),
            is_speaking=bool(is_speaking),
            is_tts_pad=bool(is_pad),
            p_speak=p_speak,
            ls_decision=ls_decision,
            spoken_ids=ids,
            spoken_slot_terminated=terminated,
            spoken_termination_reason=reason,
            spoken_termination_token_id=term_id,
            spoken_slot_unterminated=not terminated,
            spoken_generation_reached_max_tokens=reached_max,
            spoken_slot_eos_appended_by_runtime=reached_max,
            constrained_decoding=constrained.report() if constrained is not None else None,
        )
        text = self._flush(text_ids) if text_ids else ""
        return {
            "is_listen": bool(is_listen),
            "is_speaking": bool(is_speaking),
            "p_speak": p_speak,
            "ls_decision": ls_decision,
            "spoken_ids": ids,
            "spoken_text": text,
            "text": text,
            "spoken_turn_eos": bool(turn_eos),
            "end_of_turn": bool(turn_eos),
            "spoken_slot_terminated": terminated,
            "spoken_slot_unterminated": not terminated,
            "spoken_generation_reached_max_tokens": reached_max,
            "spoken_termination_reason": reason,
            "spoken_termination_token_id": term_id,
            "cost_llm": time.time() - start,
            **audio,
        }

    def _close_spoken_slot(self, *, append_spoken_slot_eos: bool = False) -> None:
        close_ids = []
        if append_spoken_slot_eos:
            close_ids.append(self.sid(self.K.SPOKEN_SLOT_EOS))
        close_ids.append(self.sid(self.K.AI_SPOKEN_SLOT_END))
        self._feed_ids(close_ids)
        self._spoken_slot_open = False

    def _open_non_spoken(self) -> None:
        if not self._non_spoken_slot_open:
            self._non_spoken_logits = self._feed_ids([self.sid(self.K.AI_NON_SPOKEN_SLOT_START)], True)
            self._non_spoken_slot_open = True

    def streaming_non_spoken_generate(
        self,
        decode_mode=None,
        max_tokens=1,
        close_reason=None,
        decoding_policy="raise_protocol_error",
        temperature=None,
        top_k=None,
        top_p=None,
        text_repetition_penalty=None,
        text_repetition_window_size=None,
    ) -> dict:
        non_spoken_start = time.time()
        self._open_non_spoken()
        constrained = self._constrained_for(decoding_policy) if close_reason is None else None
        close_map = {
            "eos": self.K.NON_SPOKEN_EOS,
            "no_action": self.K.NO_ACTION,
            "budget_reached": self.K.NON_SPOKEN_BUDGET_REACHED,
            "hold": self.K.NON_SPOKEN_HOLD,
            "abort": self.K.NON_SPOKEN_ABORT,
        }
        if close_reason is not None:
            if close_reason not in close_map:
                raise ValueError(f"unsupported non-spoken close reason: {close_reason}")
            tids = [self.sid(close_map[close_reason])]
            self.output_ids.extend(tids)
            self._current_unit_info["non_spoken_ids"].extend(tids)
            self.decoder.feed(self.decoder.embed_token(tids[0]))
            terminated, reason, spans = True, close_reason, []
        else:
            raw_decode_mode = (
                decode_mode
                if decode_mode is not None
                else (self.non_spoken_decode_mode if self.non_spoken_decode_mode is not None else self.decode_mode)
            )
            effective_decode_mode = _validate_decode_mode(raw_decode_mode, name="decode_mode")
            _validate_sampling_and_ls_params(
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                text_repetition_penalty=text_repetition_penalty,
                text_repetition_window_size=text_repetition_window_size,
            )
            tids, spans, terminated, reason = [], [], False, None
            natural = {
                self.sid(self.K.NON_SPOKEN_EOS): "eos",
                self.sid(self.K.NO_ACTION): "no_action",
                self.sid(self.K.NON_SPOKEN_ABORT): "abort",
            }
            for _ in range(max_tokens):
                if not self._current_unit_info["non_spoken_ids"]:
                    self._log_decision_logits(
                        track="non_spoken",
                        logits=self._non_spoken_logits,
                    )
                forced, ns_logits = None, self._non_spoken_logits
                if constrained is not None:
                    forced, ns_logits = constrained.step(self.output_ids, ns_logits)
                if forced is not None:
                    tid = forced
                else:
                    in_think = self._non_spoken_mode == "think"
                    tid = self._sample(
                        ns_logits,
                        effective_decode_mode,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        text_repetition_penalty=(text_repetition_penalty if in_think else 1.0),
                        text_repetition_window_size=text_repetition_window_size,
                        generated_tokens=self._think_buf if in_think else None,
                    )
                if tid == self.sid(self.K.AI_NON_SPOKEN_SLOT_END):
                    terminated, reason = True, "eos"
                    break
                tids.append(tid)
                self.output_ids.append(tid)
                self._current_unit_info["non_spoken_ids"].append(tid)
                if self._non_spoken_mode is None and tid in (
                    self.sid(self.K.THINK_START),
                    self.sid(self.K.TOOL_CALL_START),
                ):
                    self._non_spoken_mode = "think" if tid == self.sid(self.K.THINK_START) else "tool_call"
                    self._think_buf, self._tool_call_buf = [], []
                elif self._non_spoken_mode == "think":
                    if tid == self.sid(self.K.THINK_END):
                        spans.append({"type": "think", "text": self._flush(self._think_buf)})
                        self._non_spoken_mode = None
                    elif not self.is_special(tid):
                        self._think_buf.append(tid)
                elif self._non_spoken_mode == "tool_call":
                    if tid == self.sid(self.K.TOOL_CALL_END):
                        wire = self._flush(self._tool_call_buf)
                        spans.append(
                            {
                                "type": "tool_call",
                                "wire": wire,
                                "tool_call": self._safe_deserialize_tool_call(wire),
                            }
                        )
                        self._non_spoken_mode = None
                    elif not self.is_special(tid):
                        self._tool_call_buf.append(tid)
                self._non_spoken_logits = self.decoder.feed(self.decoder.embed_token(tid), return_logits=True)[0]
                if tid in natural:
                    terminated, reason = True, natural[tid]
                    break
        if terminated:
            self._feed_ids([self.sid(self.K.AI_NON_SPOKEN_SLOT_END)])
            self._non_spoken_slot_open = False
            self._current_unit_info["non_spoken_terminator"] = reason
        self._current_unit_info["closed_spans"].extend(spans)
        ordinary = [tid for tid in tids if not self.is_special(tid)]
        return {
            "token_ids": tids,
            "terminated": terminated,
            "close_reason": reason,
            "closed_spans": spans,
            "text": self._flush(ordinary) if ordinary else "",
            "cost_llm": time.time() - non_spoken_start,
        }

    def finalize_unit(self) -> dict:
        if not self._current_unit_open:
            return {}
        finalize_start = time.time()
        if self._non_spoken_slot_open:
            self.streaming_non_spoken_generate(close_reason="budget_reached")
        if self._spoken_slot_open:
            self._close_spoken_slot()
        self._feed_ids([self.sid(self.K.UNIT_END)])
        info = dict(self._current_unit_info)
        info["cost_finalize"] = time.time() - finalize_start
        self.units_info.append(info)
        self._current_unit_idx += 1
        self._current_unit_info = None
        self._current_unit_open = False
        return info

    def decode_output_ids(self, output_ids=None, tools=None) -> dict:
        self._ensure_protocol()
        ids = list(self.output_ids if output_ids is None else output_ids)
        K = self.K
        unit_start = self.sid(K.UNIT_START)
        unit_end = self.sid(K.UNIT_END)
        spoken_start = self.sid(K.AI_SPOKEN_SLOT_START)
        spoken_end = self.sid(K.AI_SPOKEN_SLOT_END)
        non_spoken_start = self.sid(K.AI_NON_SPOKEN_SLOT_START)
        non_spoken_end = self.sid(K.AI_NON_SPOKEN_SLOT_END)
        listen = self.sid(K.LISTEN)
        speak = self.sid(K.SPEAK)
        spoken_terminators = {
            self.sid(K.SPOKEN_SLOT_EOS),
            self.sid(K.SPOKEN_TURN_EOS),
        }
        if getattr(self, "_tts_pad_protocol", "legacy") == "legacy":
            spoken_terminators.add(self.sid(K.TTS_PAD))
        spoken_non_text = spoken_terminators | {self.sid(K.TTS_PAD)}
        think_start = self.sid(K.THINK_START)
        think_end = self.sid(K.THINK_END)
        tool_call_start = self.sid(K.TOOL_CALL_START)
        tool_call_end = self.sid(K.TOOL_CALL_END)
        no_action = self.sid(K.NO_ACTION)
        non_spoken_terminators = {
            self.sid(K.NON_SPOKEN_EOS): "eos",
            self.sid(K.NON_SPOKEN_BUDGET_REACHED): "budget_reached",
            self.sid(K.NON_SPOKEN_HOLD): "hold",
            self.sid(K.NON_SPOKEN_ABORT): "abort",
        }

        units = []
        current = None
        slot = None
        spoken_buffer = []
        non_spoken_mode = None
        think_buffer = []
        tool_call_buffer = []
        completed_thoughts = []
        tool_calls = []

        def new_unit():
            return {
                "is_listen": None,
                "spoken_text": "",
                "non_spoken_terminator": None,
                "raw_non_spoken": "",
            }

        for tid in ids:
            if tid == unit_start:
                current = new_unit()
                slot = None
                continue
            if tid == unit_end:
                if current is not None:
                    if spoken_buffer:
                        current["spoken_text"] += self._flush(spoken_buffer)
                    units.append(current)
                current = None
                slot = None
                spoken_buffer = []
                continue
            if current is None:
                continue
            if tid == spoken_start:
                slot = "spoken"
                spoken_buffer = []
                if current["is_listen"] is None:
                    current["is_listen"] = False
                continue
            if tid == spoken_end:
                current["spoken_text"] += self._flush(spoken_buffer) if spoken_buffer else ""
                spoken_buffer = []
                slot = None
                continue
            if tid == non_spoken_start:
                slot = "non_spoken"
                continue
            if tid == non_spoken_end:
                slot = None
                continue
            if slot == "spoken":
                if tid == listen:
                    current["is_listen"] = True
                elif tid == speak:
                    current["is_listen"] = False
                elif tid in spoken_non_text:
                    pass
                elif not self.is_special(tid):
                    spoken_buffer.append(tid)
                continue
            if slot == "non_spoken":
                current["raw_non_spoken"] += self.id2name[tid] if self.is_special(tid) else self._flush([tid])
                if non_spoken_mode is None:
                    if tid == think_start:
                        non_spoken_mode = "think"
                        think_buffer = []
                    elif tid == tool_call_start:
                        non_spoken_mode = "tool_call"
                        tool_call_buffer = []
                    elif tid == no_action:
                        current["non_spoken_terminator"] = "no_action"
                    elif tid in non_spoken_terminators:
                        current["non_spoken_terminator"] = non_spoken_terminators[tid]
                elif non_spoken_mode == "think":
                    if tid == think_end:
                        completed_thoughts.append(self._flush(think_buffer) if think_buffer else "")
                        non_spoken_mode = None
                    elif tid in non_spoken_terminators:
                        current["non_spoken_terminator"] = non_spoken_terminators[tid]
                    elif not self.is_special(tid):
                        think_buffer.append(tid)
                elif non_spoken_mode == "tool_call":
                    if tid == tool_call_end:
                        wire = self._flush(tool_call_buffer)
                        tool_calls.append(self._safe_deserialize_tool_call(wire, tools or self._tools))
                        non_spoken_mode = None
                    elif tid in non_spoken_terminators:
                        current["non_spoken_terminator"] = non_spoken_terminators[tid]
                    elif not self.is_special(tid):
                        tool_call_buffer.append(tid)

        if non_spoken_mode == "think" and think_buffer:
            completed_thoughts.append(self._flush(think_buffer))
        elif non_spoken_mode == "tool_call" and tool_call_buffer:
            tool_calls.append(
                self._safe_deserialize_tool_call(
                    self._flush(tool_call_buffer),
                    tools or self._tools,
                )
            )

        return {
            "units": units,
            "spoken_text": "".join(unit["spoken_text"] for unit in units),
            "think_text": "".join(completed_thoughts),
            "tool_calls": tool_calls,
            "output_ids": ids,
            "output_render": self.render_token_stream(ids),
        }

    def trace_snapshot(
        self,
        *,
        session_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._ensure_protocol()
        return {
            "trace_supported": True,
            "session_id": session_id,
            "reason": reason,
            "output_ids": list(self.output_ids),
            "output_render": self.render_token_stream(self.output_ids),
            "units_info": list(self.units_info),
            "current_unit_index": int(self._current_unit_idx),
            "current_unit_open": bool(self._current_unit_open),
            "spoken_slot_open": bool(self._spoken_slot_open),
            "non_spoken_slot_open": bool(self._non_spoken_slot_open),
            "non_spoken_mode": self._non_spoken_mode,
            "think_token_ids": list(self._think_buf),
            "tool_call_token_ids": list(self._tool_call_buf),
            "token2wav_initialized": bool(self.token2wav_initialized),
            "token2wav_prompt_wav_path": self._token2wav_prompt_wav_path,
            "prepare_sequence": int(self._prepare_sequence),
            "kv_cache_length": int(self.decoder.get_cache_length()),
        }

    def dump_trace(
        self,
        *,
        path: str | Path,
        session_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot = self.trace_snapshot(session_id=session_id, reason=reason)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        return {
            "trace_supported": True,
            "path": str(output_path),
            "output_token_count": len(snapshot["output_ids"]),
            "unit_count": len(snapshot["units_info"]),
        }

    def cleanup(self) -> None:
        self._reset_streaming_state()

    def as_simplex(self, reset_session: bool = True) -> "MiniCPMO":
        if reset_session:
            self._reset_streaming_state()
            hard_reset_duplex_session(self, reset_token2wav_cache=False, reset_decoder=False)
        return self.model
