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
import os
import threading
import time
from typing import List, Optional, Union

import numpy as np
import torch

from .utils import (
    DuplexTokenTable,
    LSDecisionConfig,
    StreamDecoder,
    T2WFlushPolicy,
    build_stream_decoder,
    build_tts_condition,
    encode_audio_chunk,
    encode_audio_streaming,
    ensure_model_processor,
    ensure_token2wav_ready,
    feed_vision_frames_duplex,
    flush_token2wav_tokens,
    get_env_flag,
    hard_reset_duplex_session,
    init_duplex_t2w_state,
    init_token2wav_cache,
    init_tts_sampling_objects,
    reset_token2wav_turn,
    resolve_forbidden_token_ids,
    resolve_model_device,
    stream_token2wav_chunk,
    synthesize_tts_unit,
    t2w_floor_budget,
    t2w_notch_spec,
    validate_t2w_params,
    warm_token2wav_cache,
)

logger = logging.getLogger(__name__)


class MiniCPMODuplex:
    """MiniCPMODuplex model with full-duplex streaming capabilities.

    This is a wrapper class that provides duplex streaming functionality.
    Use MiniCPMO.as_duplex() to create from an existing model without reloading.
    """

    # Slot-protocol defaults, so the standard protocol keeps working on an instance built
    # by anything other than `from_existing_model` (which overwrites all of these).
    slot_protocol = False
    slot_boundary_token_ids = ()
    user_video_slot_start_token_id = None
    user_video_slot_end_token_id = None
    user_audio_slot_start_token_id = None
    user_audio_slot_end_token_id = None
    ai_spoken_slot_start_token_id = None
    ai_spoken_slot_end_token_id = None

    # token2wav turn-start policy (doc/duplex-t2w-turn-start.md). Same defaults as
    # _default_duplex_params; from_existing_model overwrites them.
    T2W_SILENCE_TOKEN = 4218  # s3tokenizer silence, 0.04 s per token
    t2w_silence_prefix = 3
    t2w_first_flush_min = 10
    t2w_short_turn_pad_to = 8
    t2w_mel_flat_prefix = True
    t2w_mel_flat_frames = 2
    t2w_seam_notch_half_ms = 30.0
    # Mel frames still to flatten in this turn; set by _reset_token2wav_for_new_turn.
    _t2w_prefix_floor_left = 0

    # Default duplex parameters
    _default_duplex_params = {
        "generate_audio": True,
        "ls_mode": "explicit",
        "max_new_speak_tokens_per_chunk": 20,
        "text_repetition_penalty": 1.05,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 0.8,
        "text_repetition_window_size": 512,
        "listen_prob_scale": 1.0,
        "force_listen_count": 0,
        "tts_temperature": 0.8,
        "tts_repetition_penalty": 1.05,
        # token2wav turn-start policy (doc/duplex-t2w-turn-start.md):
        # - t2w_silence_prefix: N x 4218 at the head of token2wav_buffer every turn. Without it a
        #   turn whose first unit yields <= 2 Talker tokens stays silent until its 3rd unit
        #   (2 + 25 < 25 + 3 lookahead); with 3 the 2nd unit always reaches the 28-token flush.
        # - t2w_first_flush_min: buffered tokens (prefix included) for the forced first flush.
        # - t2w_short_turn_pad_to: a turn that ends before any flush is padded with 4218 to this
        #   many tokens (0 = off).
        # - t2w_mel_flat_prefix / t2w_mel_flat_frames: flatten the first N mel frames of each
        #   turn into a flat silence mel. N = t2w_mel_flat_frames, or the whole prefix when it is
        #   0. Only a guard against an unexpected transient at the very start of the turn; it does
        #   not remove the junction click (flattening the whole prefix leaves the click and wipes
        #   out 34 dB of a turn that starts voiced).
        # - t2w_seam_notch_half_ms: the vocoder emits a ~14 ms transient where the silence prefix
        #   meets the turn's first real token. The waveform is multiplied by a raised-cosine dip
        #   centred on that junction, 0 at the centre and 1 again this many ms either side.
        #   0 disables it. 30 ms is the measured optimum: it leaves 80 of 1247 junctions above
        #   1% of speech level (20 ms leaves 150, 40 ms leaves 68) while costing a turn that
        #   starts voiced a median 5.3 dB on its first 20 ms and 0.01 dB over its first 100 ms.
        # Set t2w_silence_prefix=0, t2w_short_turn_pad_to=0, t2w_mel_flat_prefix=False,
        # t2w_seam_notch_half_ms=0 for the previous no-prefix behaviour.
        "t2w_silence_prefix": 3,
        "t2w_first_flush_min": 10,
        "t2w_short_turn_pad_to": 8,
        "t2w_mel_flat_prefix": True,
        "t2w_mel_flat_frames": 2,
        "t2w_seam_notch_half_ms": 30.0,
        "enable_float16": False,
        "n_timesteps": 10,
        "chunk_ms": 1000,
        "first_chunk_ms": 1035,
        "cnn_redundancy_ms": 20,
        "sample_rate": 16000,
        # None: fall back to MINICPMO_ALLOW_TTS_PAD (default 0, i.e. keep masking <|tts_pad|>)
        "allow_tts_pad": None,
    }

    @classmethod
    def from_existing_model(
        cls,
        model: "MiniCPMO",
        device: Optional[str] = None,
        **kwargs,
    ) -> "MiniCPMODuplex":
        """Create MiniCPMODuplex from an existing MiniCPMO instance."""
        instance = cls.__new__(cls)

        instance.name_or_path = getattr(model.config, "_name_or_path", "")

        # Get default params helper
        def get_param(name):
            if name in kwargs:
                return kwargs[name]
            return cls._default_duplex_params.get(name)

        instance.generate_audio = get_param("generate_audio")
        instance.ls_mode = get_param("ls_mode")

        instance.device = resolve_model_device(model, device)

        # Reuse the existing model - THIS IS THE KEY: no reloading!
        instance.model = model
        instance.processor, instance.tokenizer = ensure_model_processor(model)

        instance._enable_float16 = bool(get_param("enable_float16"))
        raw_n_timesteps = get_param("n_timesteps")
        instance._n_timesteps = None if raw_n_timesteps is None else int(raw_n_timesteps)
        if instance.generate_audio:
            init_kwargs = {"enable_float16": instance._enable_float16}
            if instance._n_timesteps is not None:
                init_kwargs["n_timesteps"] = instance._n_timesteps
            instance.model.init_tts(**init_kwargs)

        instance.break_event = threading.Event()
        instance.session_stop_event = threading.Event()

        # LLM generation config
        instance.max_new_speak_tokens_per_chunk = get_param("max_new_speak_tokens_per_chunk")
        instance.text_repetition_penalty = get_param("text_repetition_penalty")
        instance.temperature = get_param("temperature")
        instance.top_k = get_param("top_k")
        instance.top_p = get_param("top_p")
        instance.text_repetition_window_size = get_param("text_repetition_window_size")
        instance.listen_prob_scale = get_param("listen_prob_scale")
        instance.force_listen_count = get_param("force_listen_count")

        # TTS generation config
        tts_temp_value = get_param("tts_temperature")
        instance.tts_temperature = torch.tensor([tts_temp_value], dtype=torch.float, device=instance.device)
        instance.tts_repetition_penalty = get_param("tts_repetition_penalty")
        instance.t2w_silence_prefix = int(get_param("t2w_silence_prefix"))
        instance.t2w_first_flush_min = int(get_param("t2w_first_flush_min"))
        instance.t2w_short_turn_pad_to = int(get_param("t2w_short_turn_pad_to"))
        instance.t2w_mel_flat_prefix = bool(get_param("t2w_mel_flat_prefix"))
        instance.t2w_mel_flat_frames = int(get_param("t2w_mel_flat_frames"))
        instance.t2w_seam_notch_half_ms = float(get_param("t2w_seam_notch_half_ms"))
        validate_t2w_params(instance._t2w_policy())

        # Stream config
        instance.CHUNK_MS = get_param("chunk_ms")
        instance.FIRST_CHUNK_MS = get_param("first_chunk_ms")
        instance.CNN_REDUNDANCY_MS = get_param("cnn_redundancy_ms")
        instance.SAMPLE_RATE = get_param("sample_rate")

        instance.model.CHUNK_MS = instance.CHUNK_MS
        instance.model.FIRST_CHUNK_MS = instance.FIRST_CHUNK_MS
        instance.model.CNN_REDUNDANCY_MS = instance.CNN_REDUNDANCY_MS
        instance.model.SAMPLE_RATE = instance.SAMPLE_RATE

        instance.slot_protocol = get_env_flag(
            "DUPLEX_SLOT_PROTOCOL", bool(getattr(model.config, "duplex_slot_protocol", False))
        )
        tokens = DuplexTokenTable.from_tokenizer(instance.tokenizer, slot_protocol=instance.slot_protocol)
        instance.tokens = tokens
        instance.unit_token_id = tokens.unit_start
        instance.image_start_token_id = tokens.image_start
        instance.image_end_token_id = tokens.image_end
        instance.slice_start_token_id = tokens.slice_start
        instance.slice_end_token_id = tokens.slice_end
        instance.newline_token_id = tokens.newline

        instance.listen_token_id = tokens.listen
        instance.speak_token_id = tokens.speak
        instance.tts_bos_token_id = tokens.tts_bos
        instance.tts_eos_token_id = tokens.tts_eos

        instance.chunk_eos_token_id = tokens.chunk_eos
        instance.chunk_tts_eos_token_id = tokens.chunk_tts_eos
        instance.turn_eos_token_id = tokens.turn_eos

        instance.chunk_terminator_token_ids = [
            instance.listen_token_id,
            instance.chunk_eos_token_id,
            instance.chunk_tts_eos_token_id,
        ]
        instance.turn_terminator_token_ids = [instance.turn_eos_token_id]
        instance.chunk_speak_token_ids = [instance.speak_token_id]

        instance.user_video_slot_start_token_id = tokens.user_video_slot_start
        instance.user_video_slot_end_token_id = tokens.user_video_slot_end
        instance.user_audio_slot_start_token_id = tokens.user_audio_slot_start
        instance.user_audio_slot_end_token_id = tokens.user_audio_slot_end
        instance.ai_spoken_slot_start_token_id = tokens.ai_spoken_slot_start
        instance.ai_spoken_slot_end_token_id = tokens.ai_spoken_slot_end
        instance.slot_boundary_token_ids = tokens.slot_boundary_token_ids

        instance.tts_pad_id = tokens.tts_pad
        allow_tts_pad = get_param("allow_tts_pad")
        if allow_tts_pad is None:
            allow_tts_pad = get_env_flag("MINICPMO_ALLOW_TTS_PAD", False)
        instance.allow_tts_pad = bool(allow_tts_pad)
        instance.forbidden_token_ids = resolve_forbidden_token_ids(
            instance.tokenizer,
            allow_tts_pad=instance.allow_tts_pad,
        )

        # Duplex control tokens are emitted by the model but are not spoken text. Under
        # MINICPMO_LS_FIX=1 the decoder keeps them out of `StreamDecoder.generated_tokens`,
        # otherwise the text repetition penalty hits <|listen|>/<|speak|>/<|turn_eos|> and
        # biases the listen/speak decision. Exposed here for callers that want the list.
        instance.duplex_control_token_ids = sorted(
            {
                tid
                for tid in (
                    instance.tokenizer.convert_tokens_to_ids(tok) for tok in StreamDecoder.DUPLEX_CONTROL_TOKENS
                )
                if tid is not None and tid != getattr(instance.tokenizer, "unk_token_id", None)
            }
        )

        instance.decoder = build_stream_decoder(
            instance.model,
            instance.tokenizer,
            forbidden_token_ids=instance.forbidden_token_ids,
        )

        instance.tts_logits_processors = None
        instance.tts_eos_token = None
        if instance.generate_audio:
            instance.tts_logits_processors, instance.tts_eos_token = init_tts_sampling_objects(
                instance.model,
                repetition_penalty=instance.tts_repetition_penalty,
                device=instance.device,
            )

        init_duplex_t2w_state(instance, reset_cache=True)
        instance._reset_streaming_state(reset_token2wav_cache=True)

        return instance

    def set_break_event(self):
        self.break_event.set()

    def clear_break_event(self):
        self.break_event.clear()

    def set_session_stop(self):
        self.session_stop_event.set()
        self.break_event.set()

    def clear_session_stop(self):
        self.session_stop_event.clear()

    def is_break_set(self) -> bool:
        return self.break_event.is_set()

    def is_session_stop_set(self) -> bool:
        return self.session_stop_event.is_set()

    def _t2w_policy(self) -> T2WFlushPolicy:
        return T2WFlushPolicy(
            silence_prefix=int(self.t2w_silence_prefix),
            mel_flat_prefix=bool(self.t2w_mel_flat_prefix),
            mel_flat_frames=int(self.t2w_mel_flat_frames),
            seam_notch_half_ms=float(self.t2w_seam_notch_half_ms),
            first_flush_min=int(self.t2w_first_flush_min),
            short_turn_pad_to=int(self.t2w_short_turn_pad_to),
            left_pad_non_final_to_1s=True,
            flush_empty_final_chunk=True,
            arm_mel_floor_mode="per_stream_call",
        )

    def _init_token2wav_cache(self, prompt_wav_path: str):
        init_token2wav_cache(
            self,
            prompt_wav_path,
            self._t2w_policy(),
            lazy_init_tts=True,
            enable_float16=bool(getattr(self, "_enable_float16", False)),
            n_timesteps=getattr(self, "_n_timesteps", None),
            canonicalize_path=True,
        )

    def _t2w_floor_budget(self):
        return t2w_floor_budget(
            self.t2w_silence_prefix,
            self.t2w_mel_flat_prefix,
            self.t2w_mel_flat_frames,
        )

    def _t2w_notch_spec(self):
        return t2w_notch_spec(self.t2w_silence_prefix, self.t2w_seam_notch_half_ms)

    def _check_t2w_turn_start_params(self):
        validate_t2w_params(self._t2w_policy(), pre_lookahead=getattr(self, "pre_lookahead", None))

    def _reset_token2wav_for_new_turn(self):
        reset_token2wav_turn(self, self._t2w_policy())

    def _reset_streaming_state(self, *, reset_token2wav_cache: bool = False):
        self.audio_chunk_idx = 0
        self.current_turn_ended = True
        self.speak_count = 0
        self.res_ids = []
        self.total_ids = []
        self.total_hidden = []

        self.tts_current_turn_start_time = None
        init_duplex_t2w_state(self, reset_cache=reset_token2wav_cache)

        # Audio prefill state
        self.audio_buffer = np.array([], dtype=np.float32)
        self.pending_logits: Optional[torch.Tensor] = None
        self.current_mode: Optional[str] = None

        # Force listen state
        self._streaming_generate_count = 0

        # listen/speak decision policy, re-read from the environment for every session
        self.ls_decision_config = LSDecisionConfig.from_env()
        _decoder = getattr(self, "decoder", None)
        if self.ls_decision_config.mode == "binary" and not getattr(_decoder, "ls_decision_available", False):
            logger.warning("Tokenizer lacks <|listen|>/<|speak|>; forcing MINICPMO_LS_DECISION_MODE=legacy")
            self.ls_decision_config.mode = "legacy"
        self.set_ls_decision_config(self.ls_decision_config)

        # Schema tracking: record the complete prefill + generate token sequence
        # prefill_schema_tokens: each element is a list of prefill tokens for a unit
        # format: [[unit0_prefill_tokens], [unit1_prefill_tokens], ...]
        self.prefill_schema_tokens = []
        self._current_unit_prefill_tokens = []

    def set_ls_decision_config(self, config: "LSDecisionConfig") -> "LSDecisionConfig":
        """Install a listen/speak decision policy, propagating the master switch downwards.

        `LSDecisionConfig.fix_enabled` has to reach `StreamDecoder`, which resolves it at
        construction time; calling this lets one process sweep legacy and fixed settings
        without reloading ~70 GB of weights. Returns the config that was installed.
        """
        self.ls_decision_config = config
        decoder = getattr(self, "decoder", None)
        if decoder is not None and hasattr(decoder, "set_fix_enabled"):
            decoder.set_fix_enabled(config.fix_enabled)
        return config

    def prepare(
        self,
        prefix_system_prompt: Optional[str] = None,
        ref_audio: Optional[np.ndarray] = None,
        prompt_wav_path: Optional[str] = None,
        **kwargs,
    ):
        prefix_system_prompt = prefix_system_prompt or "Streaming Omni Conversation."

        prefix_system_prompt = "<|im_start|>system\n" + prefix_system_prompt
        suffix_system_prompt = "<|im_end|>"
        if isinstance(ref_audio, np.ndarray):
            prefix_system_prompt += "\n<|audio_start|>"
            suffix_system_prompt = "<|audio_end|>" + suffix_system_prompt

        self.clear_break_event()
        self.clear_session_stop()

        self._reset_streaming_state(reset_token2wav_cache=not (prompt_wav_path and self.generate_audio))
        self.decoder.reset()
        self.model.audio_past_key_values = None

        self.model.init_streaming_processor()

        if prompt_wav_path is not None and prompt_wav_path and self.generate_audio:
            warm_token2wav_cache(
                self,
                prompt_wav_path,
                self._t2w_policy(),
                lazy_init_tts=True,
                enable_float16=bool(getattr(self, "_enable_float16", False)),
                n_timesteps=getattr(self, "_n_timesteps", None),
                canonicalize_path=True,
            )

        # Prefill system prompt prefix
        if prefix_system_prompt:
            tokens = self.tokenizer.encode(prefix_system_prompt, add_special_tokens=False)
            if tokens:
                # one-shot feed of the initial system context (chunked-prefill cache
                # patch guarantees this matches token-by-token feeding); much faster.
                self.decoder.feed(self.decoder.embed_tokens(tokens))

        if ref_audio is not None:
            ref_res = encode_audio_chunk(self.processor, self.model, ref_audio)
            if ref_res.embeds is not None:
                self.decoder.feed(ref_res.embeds)

        if suffix_system_prompt:
            tokens = self.tokenizer.encode(suffix_system_prompt, add_special_tokens=False)
            if tokens:
                self.decoder.feed(self.decoder.embed_tokens(tokens))

        if prefix_system_prompt or suffix_system_prompt:
            if ref_audio is not None:
                full_prompt = (prefix_system_prompt or "") + "[audio embedding]" + (suffix_system_prompt or "")
            else:
                full_prompt = (prefix_system_prompt or "") + (suffix_system_prompt or "")

            return full_prompt

        return ""

    @torch.no_grad()
    def streaming_prefill(
        self,
        audio_waveform: Optional[np.ndarray] = None,
        frame_list: Optional[list] = None,
        text_list: Optional[list] = None,
        max_slice_nums: Union[int, List[int]] = 1,
        batch_vision_feed: bool = False,
    ):
        """Streaming prefill - called once per second, processing audio/video data

        Args:
            audio_waveform: audio waveform data
            frame_list: image frame list
            text_list: text
            max_slice_nums: maximum number of slices for HD image encoding (default 1, no slicing)
                           Can be an int (same for all images) or a list matching frame_list length
            batch_vision_feed: if True, batch all vision embeddings into a single feed call for better performance.
                              if False (default), feed each embedding individually (original behavior).

        Process:
            0. determine mode based on input: AUDIO / VISION / OMNI
            1. feed <unit> token
            2. get and feed image embed (if frame_list) - return pending logits in VISION MODE
            3. get and feed audio embed (if audio_waveform) - return pending logits in AUDIO/OMNI MODE

        Returns:
            dict with keys:
                - success: bool
                - cost_vision_process: float (image processing time)
                - cost_vision_embed: float (vision embedding time)
                - cost_vision_feed: float (vision feed time)
                - cost_audio_process: float (audio processing time)
                - cost_audio_embed: float (audio embedding time)
                - cost_audio_feed: float (audio feed time)
                - cost_all: float (total time)
        """
        start_time = time.time()
        cost_vision_process = 0.0
        cost_vision_embed = 0.0
        cost_vision_feed = 0.0
        cost_audio_process = 0.0
        cost_audio_embed = 0.0
        cost_audio_feed = 0.0

        def _make_result(success, reasons=""):
            reason = reasons
            if isinstance(reasons, list):
                reason = "; ".join(reasons)

            return {
                "success": success,
                "reason": reason,
                "cost_vision_process": cost_vision_process,
                "cost_vision_embed": cost_vision_embed,
                "cost_vision_feed": cost_vision_feed,
                "cost_audio_process": cost_audio_process,
                "cost_audio_embed": cost_audio_embed,
                "cost_audio_feed": cost_audio_feed,
                "cost_all": time.time() - start_time,
            }

        if self.is_session_stop_set() or self.is_break_set():
            return _make_result(False)

        has_frames = frame_list is not None and len(frame_list) > 0
        has_audio = audio_waveform is not None and len(audio_waveform) > 0
        has_text = text_list is not None and len(text_list) > 0

        if has_frames and has_audio:
            mode = "OMNI"
        elif has_frames:
            mode = "VISION"
        elif has_audio:
            mode = "AUDIO"
        elif has_text:
            mode = "TEXT"
        else:
            return _make_result(False)

        self.pending_logits = None

        # Schema tracking: start new unit, record prefill tokens
        self._current_unit_prefill_tokens = []

        # Step 1: Feed <unit> token
        self.decoder.feed(self.decoder.embed_token(self.unit_token_id))
        self._current_unit_prefill_tokens.append(self.unit_token_id)

        if has_frames:
            vision_res = feed_vision_frames_duplex(
                processor=self.processor,
                model=self.model,
                decoder=self.decoder,
                frame_list=frame_list,
                device=self.device,
                max_slice_nums=max_slice_nums,
                batch_vision_feed=batch_vision_feed,
                mode=mode,
                slot_protocol=self.slot_protocol,
                image_start_token_id=self.image_start_token_id,
                image_end_token_id=self.image_end_token_id,
                slice_start_token_id=self.slice_start_token_id,
                slice_end_token_id=self.slice_end_token_id,
                newline_token_id=self.newline_token_id,
                user_video_slot_start_token_id=self.user_video_slot_start_token_id,
                user_video_slot_end_token_id=self.user_video_slot_end_token_id,
            )
            cost_vision_process = vision_res.cost_process
            cost_vision_embed = vision_res.cost_embed
            cost_vision_feed = vision_res.cost_feed
            self._current_unit_prefill_tokens.extend(vision_res.schema_items)
            if vision_res.logits is not None:
                self.pending_logits = vision_res.logits

        if has_audio:
            audio_res = encode_audio_streaming(self, audio_waveform)
            if not audio_res.success:
                return _make_result(False, audio_res.reason)
            cost_audio_process = audio_res.cost_process
            cost_audio_embed = audio_res.cost_embed
            audio_embeds = audio_res.embeds

            t0 = time.time()
            if self.slot_protocol:
                self.decoder.feed(self.decoder.embed_token(self.user_audio_slot_start_token_id))
                self._current_unit_prefill_tokens.append(self.user_audio_slot_start_token_id)

            self.pending_logits, _ = self.decoder.feed(audio_embeds, return_logits=True)

            embed_dim = audio_embeds.shape[0] if len(audio_embeds.shape) > 1 else 1
            self._current_unit_prefill_tokens.append(("audio", embed_dim))

            if self.slot_protocol:
                self.decoder.feed(self.decoder.embed_token(self.user_audio_slot_end_token_id))
                self._current_unit_prefill_tokens.append(self.user_audio_slot_end_token_id)
            cost_audio_feed = time.time() - t0

            self.audio_buffer = self.audio_buffer[audio_res.consumed_samples :]
            self.audio_chunk_idx += 1

        # Step 4: process text
        if has_text:
            # concatenate all text items
            text_content = "".join(text_list) if isinstance(text_list, list) else str(text_list)

            # tokenize text
            text_token_ids = self.tokenizer.encode(text_content, add_special_tokens=False)

            if len(text_token_ids) > 0:
                # get token embeddings
                text_token_ids_tensor = torch.tensor(text_token_ids, dtype=torch.long, device=self.device)
                text_embeds = self.decoder.embed_token(text_token_ids_tensor)

                # feed to decoder
                if mode == "TEXT":
                    # text-only mode: get logits from the last token
                    self.pending_logits, _ = self.decoder.feed(text_embeds, return_logits=True)
                else:
                    # mixed mode: just feed, let other modality get logits
                    self.decoder.feed(text_embeds)

                # schema tracking: record text token IDs
                for token_id in text_token_ids:
                    self._current_unit_prefill_tokens.append(token_id)

        # Training supervises listen/speak at <ai_spoken_slot>, so the decision logits
        # have to come from this token. This overwrites the logits left by the last
        # modality feed.
        if self.slot_protocol:
            self.pending_logits, _ = self.decoder.feed(
                self.decoder.embed_token(self.ai_spoken_slot_start_token_id),
                return_logits=True,
            )
            self._current_unit_prefill_tokens.append(self.ai_spoken_slot_start_token_id)

        self.current_mode = mode

        if mode in ("VISION", "TEXT"):
            self.audio_chunk_idx += 1

        # schema tracking: save current unit's prefill tokens
        self.prefill_schema_tokens.append(self._current_unit_prefill_tokens)

        return _make_result(True)

    def _unit_end_token_id(self):
        unit_end = getattr(getattr(self, "tokens", None), "unit_end", None)
        if unit_end is not None:
            return unit_end
        return self.tokenizer.convert_tokens_to_ids("</unit>")

    def close_broken_unit(self) -> bool:
        if getattr(self, "pending_logits", None) is None:
            return False
        self.pending_logits = None
        if self.slot_protocol:
            self.decoder.feed(self.decoder.embed_token(self.ai_spoken_slot_end_token_id))
            self.total_ids.append(self.ai_spoken_slot_end_token_id)
        unit_end_id = self._unit_end_token_id()
        self.decoder.feed(self.decoder.embed_token(unit_end_id))
        self.total_ids.append(unit_end_id)
        return True

    @torch.no_grad()
    def streaming_generate(
        self,
        prompt_wav_path=None,
        max_new_speak_tokens_per_chunk=20,
        decode_mode: str = "sampling",
        temperature=0.7,
        top_k=100,
        top_p=0.8,
        listen_prob_scale=1.0,
        listen_top_k=None,
        text_repetition_penalty=1.05,
        text_repetition_window_size=512,
        ls_decision_mode=None,
        speak_threshold=None,
        ls_strict_unit=None,
        ls_log_prob=None,
    ):
        start_time = time.time()

        if self.is_session_stop_set() or self.is_break_set():
            self.close_broken_unit()
            return {
                "is_listen": True,
                "text": "",
                "audio_waveform": self._generate_silence_waveform(),
                "end_of_turn": True,
                "current_time": self.audio_chunk_idx,
                "cost_llm": 0.0,
                "cost_tts_prep": 0.0,
                "cost_tts": 0.0,
                "cost_token2wav": 0.0,
                "cost_all": time.time() - start_time,
                "n_tokens": 0,
                "n_tts_tokens": 0,
                "p_speak": None,
                "ls_decision": "session_stop",
            }

        # check if there are pending logits to process
        if not hasattr(self, "pending_logits") or self.pending_logits is None:
            return {
                "is_listen": True,
                "text": "",
                "audio_waveform": self._generate_silence_waveform(),
                "end_of_turn": False,
                "current_time": self.audio_chunk_idx,
                "cost_llm": 0.0,
                "cost_tts_prep": 0.0,
                "cost_tts": 0.0,
                "cost_token2wav": 0.0,
                "cost_all": time.time() - start_time,
                "n_tokens": 0,
                "n_tts_tokens": 0,
                "p_speak": None,
                "ls_decision": "no_logits",
            }

        # use pending logits generated in streaming_prefill
        logits = self.pending_logits
        self.pending_logits = None

        # Force listen: check if we should force listen for first N calls
        force_listen = self._streaming_generate_count < self.force_listen_count
        self._streaming_generate_count += 1

        total_hidden_in_unit = []
        total_ids_in_unit = []
        current_time = self.audio_chunk_idx
        is_listen = False
        end_of_turn = False

        ls_config = getattr(self, "ls_decision_config", None) or LSDecisionConfig.from_env()
        ls_mode_effective = (ls_decision_mode or ls_config.mode).strip().lower()
        if ls_mode_effective == "binary" and not getattr(self.decoder, "ls_decision_available", False):
            ls_mode_effective = "legacy"
        ls_threshold = ls_config.speak_threshold if speak_threshold is None else float(speak_threshold)
        strict_unit = ls_config.strict_unit if ls_strict_unit is None else bool(ls_strict_unit)
        log_prob = ls_config.log_prob if ls_log_prob is None else bool(ls_log_prob)
        # <|listen|> and <|speak|> only ever appear directly after the last <audio> of a unit in
        # training data, so they are masked everywhere else inside the chunk.
        in_chunk_forbidden = [self.listen_token_id, self.speak_token_id] if strict_unit else None
        # Slot boundaries are force-fed. A sampled boundary would nest a slot inside
        # itself for the rest of the session, so they are masked at every position.
        slot_forbidden = (
            list(self.slot_boundary_token_ids) if self.slot_protocol and self.slot_boundary_token_ids else None
        )
        if slot_forbidden:
            in_chunk_forbidden = list(in_chunk_forbidden or []) + slot_forbidden

        p_speak = None
        ls_decision = None

        llm_start_time = time.time()

        for j in range(max_new_speak_tokens_per_chunk):
            if j == max_new_speak_tokens_per_chunk - 1:
                if self.ls_mode == "explicit":
                    self.decoder.feed(self.decoder.embed_token(self.chunk_eos_token_id))
                    self.total_ids.append(self.chunk_eos_token_id)
                    break

            is_decision_step = j == 0

            if is_decision_step and (log_prob or ls_mode_effective == "binary"):
                if getattr(self.decoder, "ls_decision_available", False):
                    p_speak = self.decoder.speak_probability(logits)

            if force_listen:
                last_id = torch.tensor([self.listen_token_id], dtype=torch.long, device=self.device)
                ls_decision = "forced_listen"
            elif is_decision_step and ls_mode_effective == "binary":
                # Binary decision head: renormalise over {listen, speak} only. Temperature,
                # top-k/top-p, the repetition penalty and the chunk_eos pre-sample all stay out
                # of this position; text sampling below is unchanged.
                if not self.current_turn_ended:
                    speak = True
                    ls_decision = "binary_locked_speak"
                else:
                    speak = p_speak > ls_threshold
                    ls_decision = "binary_speak" if speak else "binary_listen"
                token_id = self.speak_token_id if speak else self.listen_token_id
                last_id = torch.tensor([token_id], dtype=torch.long, device=self.device)
            else:
                last_id = self.decoder.decode(
                    logits=logits,
                    mode=decode_mode,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    listen_top_k=listen_top_k,
                    listen_prob_scale=listen_prob_scale,
                    text_repetition_penalty=text_repetition_penalty,
                    text_repetition_window_size=text_repetition_window_size,
                    extra_forbidden_token_ids=slot_forbidden if is_decision_step else in_chunk_forbidden,
                    # Training never labels the decision position with <|chunk_eos|>; the
                    # un-truncated T=1.0 pre-sample there produced empty "phantom speak" chunks.
                    allow_chunk_eos_presample=not (is_decision_step and strict_unit),
                )

                # if current turn not ended, not allowed to listen (only check when not force_listen)
                if last_id.item() == self.listen_token_id and (not self.current_turn_ended):
                    last_id = torch.tensor([self.tts_bos_token_id], dtype=torch.long, device=self.device)

                if is_decision_step:
                    ls_decision = "sampled_listen" if last_id.item() == self.listen_token_id else "sampled_speak"

            self.total_ids.append(last_id.item())

            is_listen = last_id.item() == self.listen_token_id

            # termination condition detection
            if last_id.item() in self.chunk_terminator_token_ids:
                if self.ls_mode == "explicit":
                    logits, _ = self.decoder.feed(self.decoder.embed_token(last_id.item()), return_logits=True)
                break
            else:
                # normal speak
                self.current_turn_ended = False

                if last_id.item() in self.chunk_speak_token_ids:
                    pass
                else:
                    self.res_ids.append(last_id.item())
                    self.speak_count += 1

                logits, hidden = self.decoder.feed(self.decoder.embed_token(last_id.item()), return_logits=True)

                assert len(hidden.shape) == 3
                assert hidden.shape[0] == 1
                assert hidden.shape[1] == 1

                end_of_turn = last_id.item() in self.turn_terminator_token_ids

                if end_of_turn:
                    self.current_turn_ended = True

                if j != 0:
                    total_hidden_in_unit.append([last_id.item(), hidden, end_of_turn])
                    total_ids_in_unit.append(last_id.item())

        # Close the spoken slot before </unit>, on the listen path as well.
        if self.slot_protocol:
            self.decoder.feed(self.decoder.embed_token(self.ai_spoken_slot_end_token_id))
            self.total_ids.append(self.ai_spoken_slot_end_token_id)

        unit_end_id = self._unit_end_token_id()
        self.decoder.feed(self.decoder.embed_token(unit_end_id))
        self.total_ids.append(unit_end_id)

        generated_text = self.tokenizer.decode(total_ids_in_unit, skip_special_tokens=True) if total_ids_in_unit else ""

        llm_end_time = time.time()

        if is_listen:
            if total_hidden_in_unit:
                # Only reachable with MINICPMO_LS_STRICT_UNIT=0: a <|turn_eos|> mid-chunk
                # re-enabled <|listen|>, and the text generated before it is about to lose its
                # audio. Training never emits <|listen|> after <|turn_eos|> inside one unit.
                logger.warning(
                    "Dropping %d hidden states of unit %s: <|listen|> was emitted mid-chunk "
                    "after <|turn_eos|>. Set MINICPMO_LS_STRICT_UNIT=1 to forbid this.",
                    len(total_hidden_in_unit),
                    current_time,
                )
            self.total_hidden.append([])
            return {
                "is_listen": True,
                "text": "",
                "audio_waveform": self._generate_silence_waveform(),
                # Legacy hardcoded False: with a mid-chunk <|turn_eos|> the caller never saw
                # the turn close and kept it open until its own timeout. Only reported
                # faithfully under the fix flag, since it changes what the caller does next.
                "end_of_turn": end_of_turn if ls_config.fix_enabled else False,
                "current_time": current_time,
                "cost_llm": llm_end_time - llm_start_time,
                "cost_tts_prep": 0.0,
                "cost_tts": 0.0,
                "cost_token2wav": 0.0,
                "cost_all": time.time() - start_time,
                "n_tokens": len(total_ids_in_unit),
                "n_tts_tokens": 0,
                "p_speak": p_speak,
                "ls_decision": ls_decision,
            }

        self.total_hidden.append(total_hidden_in_unit)
        text = generated_text  # reuse already calculated text

        if not self.generate_audio:
            return {
                "is_listen": False,
                "text": text,
                "audio_waveform": None,
                "end_of_turn": end_of_turn,
                "current_time": current_time,
                "cost_llm": llm_end_time - llm_start_time,
                "cost_tts_prep": 0.0,
                "cost_tts": 0.0,
                "cost_token2wav": 0.0,
                "cost_all": time.time() - start_time,
                "n_tokens": len(total_ids_in_unit),
                "n_tts_tokens": 0,
                "p_speak": p_speak,
                "ls_decision": ls_decision,
            }

        if prompt_wav_path:
            prompt_wav_path = ensure_token2wav_ready(
                self,
                prompt_wav_path,
                self._t2w_policy(),
                lazy_init_tts=True,
                enable_float16=bool(getattr(self, "_enable_float16", False)),
                n_timesteps=getattr(self, "_n_timesteps", None),
                canonicalize_path=True,
            )

        if self.tts_text_start_pos == 0:
            self._pending_first_flush = True
        if self.tts_current_turn_start_time is None:
            self.tts_current_turn_start_time = current_time

        force_flush = self._pending_first_flush and (not end_of_turn)
        tts_out = synthesize_tts_unit(
            self,
            total_hidden_in_unit,
            prompt_wav_path,
            self._t2w_policy(),
            end_of_turn=end_of_turn,
            force_flush=force_flush,
            max_new_token=26,
            chunk_terminator_token_ids=self.chunk_terminator_token_ids,
            condition_fn=self._convert_results_to_tts_input,
            flush_fn=self._generate_waveform_from_tokens,
            reset_fn=self._reset_token2wav_for_new_turn,
        )
        audio_waveform = tts_out["audio_waveform"]
        if audio_waveform is not None or end_of_turn:
            self._pending_first_flush = False
        if end_of_turn:
            self.tts_current_turn_start_time = None

        end_time = time.time()

        return {
            "is_listen": False,
            "text": text,
            "audio_waveform": audio_waveform,
            "end_of_turn": end_of_turn,
            "current_time": current_time,
            "cost_llm": llm_end_time - llm_start_time,
            "cost_tts_prep": tts_out["cost_tts_prep"],
            "cost_tts": tts_out["cost_tts"],
            "cost_token2wav": tts_out["cost_token2wav"],
            "cost_all": end_time - start_time,
            "n_tokens": len(total_ids_in_unit),
            "n_tts_tokens": tts_out["n_tts_tokens"],
            "p_speak": p_speak,
            "ls_decision": ls_decision,
        }

    def get_session_schema(self, include_embeddings: bool = True) -> str:
        """get complete schema for current session (includes prefill and generate stages)

        Args:
            include_embeddings: whether to include embedding placeholders (e.g. [img_embed_64], [audio_embed_50])

        Returns:
            complete schema string, each unit format:
            <unit><image>[img_embed_64]</image>[audio_embed_50]<|listen|or|speak|>generated_content</unit>
        """
        return "".join(self.get_unit_schemas(include_embeddings=include_embeddings))

    def get_unit_schemas(self, include_embeddings: bool = True) -> list:
        """get list of schema for each unit

        Returns:
            list of schema strings for each unit
        """
        if not hasattr(self, "prefill_schema_tokens") or not hasattr(self, "total_ids"):
            return []

        unit_end_token_id = self._unit_end_token_id()

        # split generate tokens into each unit
        generate_units = []
        current_unit = []
        for tid in self.total_ids:
            current_unit.append(tid)
            if tid == unit_end_token_id:
                generate_units.append(current_unit)
                current_unit = []

        # build schema for each unit
        unit_schemas = []
        num_units = max(len(self.prefill_schema_tokens), len(generate_units))

        for unit_idx in range(num_units):
            unit_schema = ""

            # prefill part
            if unit_idx < len(self.prefill_schema_tokens):
                prefill_tokens = self.prefill_schema_tokens[unit_idx]
                for item in prefill_tokens:
                    if isinstance(item, tuple):
                        # tuple represents embedding: ("img", dim) or ("audio", dim)
                        embed_type, embed_dim = item
                        if include_embeddings:
                            unit_schema += f"[{embed_type}_embed_{embed_dim}]"
                    else:
                        # normal token ID
                        unit_schema += self.tokenizer.decode([item], skip_special_tokens=False)

            # generate part
            if unit_idx < len(generate_units):
                unit_schema += self.tokenizer.decode(generate_units[unit_idx], skip_special_tokens=False)

            unit_schemas.append(unit_schema)

        return unit_schemas

    def _convert_results_to_tts_input(self, results, text_finished=False):
        return build_tts_condition(
            self.model,
            results,
            end_of_turn=text_finished,
            append_text_eos=True,
        )

    def _t2w_stream(self, tokens, prompt_wav_path, last_chunk=False):
        return stream_token2wav_chunk(
            self,
            tokens,
            prompt_wav_path,
            self._t2w_policy(),
            last_chunk=last_chunk,
        )

    def _generate_waveform_from_tokens(
        self,
        new_tokens: torch.Tensor,
        prompt_wav_path: Optional[str],
        is_last_chunk: bool = False,
        force_flush: bool = False,
    ) -> Optional[np.ndarray]:
        resolved_prompt = (
            os.path.realpath(prompt_wav_path)
            if prompt_wav_path and getattr(self, "_token2wav_prompt_wav_path", None)
            else prompt_wav_path
        )
        return flush_token2wav_tokens(
            self,
            new_tokens,
            resolved_prompt,
            self._t2w_policy(),
            is_last_chunk=is_last_chunk,
            force_flush=force_flush,
            chunk_terminator_token_ids=self.chunk_terminator_token_ids,
            stream_fn=self._t2w_stream,
        )

    @staticmethod
    def _generate_silence_waveform(duration_sec: float = 1.0) -> np.ndarray:
        """generate silence waveform (24kHz)"""
        sample_rate = 24000
        num_samples = int(duration_sec * sample_rate)
        return np.zeros(num_samples, dtype=np.float32)

    def get_generated_text(self) -> str:
        return self.tokenizer.decode(self.res_ids)

    def get_current_time(self) -> int:
        return self.audio_chunk_idx

    def as_simplex(self, reset_session: bool = True, reset_token2wav_cache: bool = False) -> "MiniCPMO":
        """Convert this MiniCPMODuplex instance back to MiniCPMO for simplex mode.

        Args:
            reset_session: If True, reset streaming session state (KV cache, etc.).
                          Recommended when switching from duplex to simplex mode.

        Returns the underlying MiniCPMO model instance without reloading.
        """
        if reset_session:
            self._reset_streaming_state(reset_token2wav_cache=reset_token2wav_cache)
            hard_reset_duplex_session(self, reset_token2wav_cache=reset_token2wav_cache)
        return self.model
