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

import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .mrope_canvas import uses_mrope_canvas
from .utils import (
    TTSSamplingParams,
    TTSStreamingGenerator,
    build_half_duplex_tts_embeds,
    gen_logits,
    normalize_content,
    release_token2wav_stream,
    torch_clone_recursive,
)

logger = logging.getLogger(__name__)


class ChatCapability:
    def __init__(self, model):
        self.model = model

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
        tools = kwargs.pop("tools", None)
        model = self.model
        from PIL import Image

        batched = isinstance(msgs[0], list)
        msgs_list = msgs
        images_list = image

        if not batched:
            images_list, msgs_list = [images_list], [msgs_list]
        else:
            assert images_list is None, "Please integrate image to msgs when using batch inference."
            images_list = [None] * len(msgs_list)
        assert len(images_list) == len(msgs_list), "The batch dim of images_list and msgs_list should be the same."

        model.prepare_processor(processor=processor, tokenizer=tokenizer)

        prompts_lists = []
        input_images_list = []
        input_audios_list = []
        audio_parts_list = []
        audio_roles_list = []
        sample_use_tts_templates = []

        for image, msgs in zip(images_list, msgs_list):
            if isinstance(msgs, str):
                msgs = json.loads(msgs)
            copy_msgs = deepcopy(msgs)

            assert len(msgs) > 0, "msgs is empty"
            assert do_sample or not stream, "if use stream mode, make sure do_sample=True"

            if image is not None and isinstance(copy_msgs[0]["content"], str):
                copy_msgs[0]["content"] = [image, copy_msgs[0]["content"]]

            images = []
            audios = []
            audio_parts = []
            audio_roles = []
            sample_use_tts_template = use_tts_template
            for i, msg in enumerate(copy_msgs):
                role = msg["role"]
                content = msg.get("content")
                assert role in ["system", "user", "assistant", "tool"]
                if i == 0:
                    assert role in ["user", "system"], "The role of first msg should be user"
                if role == "assistant" and isinstance(msg.get("tool_calls"), list):
                    for tc in msg["tool_calls"]:
                        if not isinstance(tc, dict):
                            continue
                        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                        raw_args = fn.get("arguments")
                        if isinstance(raw_args, str):
                            raw_args = raw_args.strip()
                            parsed_args = json.loads(raw_args) if raw_args else {}
                            if not isinstance(parsed_args, dict):
                                raise ValueError("tool_call arguments must decode to a JSON object")
                            fn["arguments"] = parsed_args
                        elif raw_args is None and "arguments" in fn:
                            fn["arguments"] = {}
                if content is None:
                    content = []
                else:
                    content = normalize_content(content)
                cur_msgs = []
                for c in content:
                    if isinstance(c, Image.Image):
                        images.append(c)
                        cur_msgs.append("(<image>./</image>)")
                    elif isinstance(c, np.ndarray):  # audio
                        audios.append(c)
                        audio_parts.append(i)
                        audio_roles.append(role)
                        cur_msgs.append("<audio>./</audio>")
                        sample_use_tts_template = True
                    elif isinstance(c, str):
                        cur_msgs.append(c)

                if omni_mode or stream_input:
                    msg["content"] = "".join(cur_msgs)
                else:
                    msg["content"] = "\n".join(cur_msgs)

            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": False if teacher_forcing else True,
                "use_tts_template": sample_use_tts_template,
                "enable_thinking": enable_thinking,
            }
            if tools:
                template_kwargs["tools"] = tools
            prompts_lists.append(
                model.processor.tokenizer.apply_chat_template(
                    copy_msgs,
                    **template_kwargs,
                )
            )
            input_images_list.append(images)
            input_audios_list.append(audios)
            audio_parts_list.append(audio_parts)
            audio_roles_list.append(audio_roles)
            sample_use_tts_templates.append(sample_use_tts_template)

        if not merge_audio_from_same_content:
            audio_parts_list = None

        inputs = model.processor(
            prompts_lists,
            input_images_list,
            input_audios_list,
            audio_parts_list,
            max_slice_nums=max_slice_nums,
            use_image_id=use_image_id,
            stream_input=stream_input,
            return_tensors="pt",
            max_length=max_inp_length,
        ).to(model.device)

        if stream:
            kwargs["num_beams"] = 1
        generation_config = model.prepare_generation_config(
            do_sample=do_sample, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens, **kwargs
        )
        generation_config.pop("max_new_tokens", None)

        inputs.pop("image_sizes")

        # teacher_forcing = True => generate audio with given text
        with torch.inference_mode():
            res, outputs = model.generate(
                **inputs,
                tokenizer=model.processor.tokenizer,
                max_new_tokens=1 if teacher_forcing else max_new_tokens,
                vision_hidden_states=vision_hidden_states,
                stream=stream,
                **generation_config,
            )

        if stream:
            return res

        # spk bound and tts bound
        tts_bos_token = model.processor.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
        tts_eos_token = model.processor.tokenizer.convert_tokens_to_ids("<|tts_eos|>")

        # Combine input_ids and generated sequences to get complete sequence
        input_ids = inputs["input_ids"][0]
        generated_ids = outputs.sequences[0]
        # Combine by concatenating input_ids with the new tokens from generated sequence
        full_sequence = torch.cat([input_ids, generated_ids])
        # Update the sequences in outputs
        full_sequences = full_sequence.unsqueeze(0)

        outputs["full_sequences"] = full_sequences

        # The spoken-text region ends at the first terminator after <|tts_bos|>.
        region_end_tokens = {tts_eos_token}
        for term in model.terminators:
            tid = model.processor.tokenizer.convert_tokens_to_ids(term)
            if isinstance(tid, int) and tid >= 0:
                region_end_tokens.add(tid)

        seq = full_sequences[0]
        tts_bos_indices = [i + 1 for i, x in enumerate(seq) if x == tts_bos_token]
        tts_bos_idx = tts_bos_indices[-1] if tts_bos_indices else -1

        tts_eos_idx = None
        if tts_bos_idx != -1:
            for i in range(tts_bos_idx, len(seq)):
                if int(seq[i]) in region_end_tokens:
                    if teacher_forcing and i == len(seq) - 1:
                        continue
                    tts_eos_idx = i
                    break

        tts_bound = (tts_bos_idx, tts_eos_idx)

        # Speaker region (the voice-clone reference) between <|spk_bos|> and <|spk_eos|>.
        # Mirrors the processor's spk_bounds: start is the token after <|spk_bos|>, end is
        # the <|spk_eos|> position. Used to feed a speaker embedding into the TTS decoder.
        spk_bos_token = model.processor.tokenizer.convert_tokens_to_ids("<|spk_bos|>")
        spk_eos_token = model.processor.tokenizer.convert_tokens_to_ids("<|spk_eos|>")
        spk_bos_indices = []
        spk_eos_indices = []
        for i, x in enumerate(full_sequences[0]):
            if x == spk_bos_token:
                spk_bos_indices.append(i + 1)
            elif x == spk_eos_token:
                spk_eos_indices.append(i)
        if spk_bos_indices and spk_eos_indices and spk_eos_indices[-1] > spk_bos_indices[-1]:
            spk_bound = (spk_bos_indices[-1], spk_eos_indices[-1])
        else:
            spk_bound = None

        answer = res if batched else res[0]
        if isinstance(answer, list):
            answer = [a.split("<|tts_eos|>")[0] if isinstance(a, str) else a for a in answer]
        elif answer is not None:
            answer = answer.split("<|tts_eos|>")[0]

        if sample_use_tts_templates[0] and generate_audio and output_audio_path:
            import soundfile as sf

            if batched:
                logger.warning(
                    "chat() with batched msgs + generate_audio=True only synthesizes speech for "
                    "the first sample: %d inputs, 1 audio written to %s. Every batch sample "
                    "resolves its TTS/span boundaries from index 0, so the remaining %d get text "
                    "only. Call chat() once per sample to get one audio file each.",
                    len(msgs_list),
                    output_audio_path,
                    len(msgs_list) - 1,
                )

            # Pick the voice-clone reference audio: prefer audio in a system-role message
            # (the conventional location of the reference) so that an ASR-style user
            # question audio is not mistaken for the clone reference. Fall back to the
            # first audio when no system audio is present.
            ref_audio = None
            if len(input_audios_list) > 0 and len(input_audios_list[0]) > 0:
                sample_audios = input_audios_list[0]
                sample_roles = audio_roles_list[0] if audio_roles_list else []
                for a, r in zip(sample_audios, sample_roles):
                    if r == "system":
                        ref_audio = a
                        break
                if ref_audio is None:
                    ref_audio = sample_audios[0]

            try:
                generated_waveform = model._generate_speech_non_streaming(
                    outputs=outputs,
                    tts_bound=tts_bound,
                    spk_bound=spk_bound,
                    tts_proj_layer=tts_proj_layer,
                    audio_prompt=ref_audio,
                    output_tts_inputs_embeds_path=output_tts_inputs_embeds_path,
                    tts_sampling_params=tts_sampling_params,
                )
                if isinstance(generated_waveform, torch.Tensor):
                    sf.write(output_audio_path, generated_waveform.cpu().numpy(), samplerate=24000)
                elif isinstance(generated_waveform, np.ndarray):
                    sf.write(output_audio_path, generated_waveform, samplerate=24000)
                logger.debug(f"audio saved to {output_audio_path}")
            except Exception:
                # Surface TTS failures instead of silently swallowing them: log full
                # traceback and re-raise so shape/dependency problems are not hidden.
                logger.exception("Non-streaming TTS generation failed")
                raise

        if return_prompt:
            return answer, prompts_lists if batched else prompts_lists[0]
        else:
            return answer


@dataclass
class GenerateChunkOutput:
    chunk_token_ids: torch.Tensor
    current_inputs_embeds: torch.Tensor
    input_last_hidden_states: Optional[torch.Tensor]  # for tts use_speaker_embedding
    last_hidden_states: Optional[torch.Tensor]  # for tts input feature (projector_semantic)
    past_key_values: Optional[torch.Tensor]
    finished: bool


class ChunkPrefillChunkGenerate:
    def __init__(self, model, tokenizer, terminators):
        self.tokenizer = tokenizer
        self.model = model
        self.terminators = terminators
        self.terminators_ids = [tokenizer.convert_tokens_to_ids(i) for i in self.terminators]
        self.embedding_layer = self.model.get_input_embeddings()

        self.forbidden_tokens = [
            ":",
            "：",
            "；",
            "#",
            "“",
            "”",
            "‘",
            "’",
            "@",
            "*",
            "【",
            "】",
            "「",
            "」",
            "(",
            ")",
            "（",
            "）",
            "[",
            "]",
            "&",
            "/",
            "$",
        ]

        self.forbidden_token_ids = [tokenizer.convert_tokens_to_ids(i) for i in self.forbidden_tokens]
        bad_token_ids = getattr(tokenizer, "bad_token_ids", [])
        if bad_token_ids:
            self.forbidden_token_ids.extend(bad_token_ids)

    @staticmethod
    def prepare_generation_config(do_sample, max_new_tokens=50, min_new_tokens=0, **kwargs):
        num_beams = kwargs.get("num_beams", 3)
        generation_config = {
            "num_beams": num_beams,
            "top_p": 0.8,
            "top_k": 100,
            "temperature": 0.7,
            "do_sample": True,
            "repetition_penalty": 1.05,
        }

        if do_sample:
            generation_config.update(
                {
                    "top_p": 0.8,
                    "top_k": 100,
                    "temperature": 0.7,
                    "do_sample": True,
                    "repetition_penalty": 1.05,
                }
            )
        elif num_beams > 1:
            generation_config.update({"num_beams": num_beams, "repetition_penalty": 1.2, "do_sample": False})
        else:
            generation_config.update({"do_sample": False, "repetition_penalty": 1.05})

        generation_config.update((k, kwargs[k]) for k in generation_config.keys() & kwargs.keys())
        generation_config["min_new_tokens"] = min_new_tokens
        generation_config["max_new_tokens"] = max_new_tokens

        return generation_config

    def chunk_generate(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values,
        is_first_generate_chunk: bool,
        chunk_size: int,
        return_hidden_states: bool,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float = 1.05,
        length_penalty: float = 1.0,
        all_input_ids: Optional[torch.Tensor] = None,
        canvas_positions=None,
    ) -> GenerateChunkOutput:
        """
        Args:
            inputs_embeds: [1, seq_len, hidden_dim], Input embeddings of current chunk.
            past_key_values: [num_layers, 2, batch_size, num_heads, seq_len, head_dim], Past key values for llm.
            is_first_generate_chunk: bool, Whether this is the first generate chunk.
            chunk_size: int, The size of the current chunk, default is 10, and it is fixed during training.
            return_hidden_states: bool Whether to return the hidden states, default is True.
            do_sample: bool Whether to sample from the model, default is True.
            temperature: float The temperature for the model, default is 0.7.
            top_p: float The top-p for the model, default is 0.8.
            top_k: int The top-k for the model, default is 100.
            repetition_penalty: float, The repetition penalty for the model, default is 1.05.
            length_penalty: float, The length penalty for the model, default is 1.0. Higher value means more detailed generation.
            all_input_ids: Optional[torch.Tensor], The input ids for the current chunk.
        """

        finished = False
        current_inputs_embeds = inputs_embeds.clone()
        input_last_hidden_states = []
        last_hidden_states = []
        generated_tokens = []

        for token_idx in range(chunk_size):
            step_embeds = (
                current_inputs_embeds
                if is_first_generate_chunk and token_idx == 0
                else current_inputs_embeds[:, -1:, :]
            )
            model_inputs = {
                "inputs_embeds": step_embeds,
                "cache": past_key_values,
                "use_cache": True,
                "output_hidden_states": return_hidden_states,
            }
            if canvas_positions is not None:
                model_inputs["position_ids"] = canvas_positions.text(int(step_embeds.shape[1])).to(step_embeds.device)

            with torch.no_grad():
                outputs = self.model(**model_inputs)

            # last token's logits
            logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=inputs_embeds.device)

            # forbid specific tokens decoding = model.generate@suppress_tokens
            if self.forbidden_token_ids:
                logits[:, self.forbidden_token_ids] = float("-inf")

            past_key_values = outputs.cache

            PENALTY_WINDOW_SIZE = 128

            # apply repetition penalty
            if repetition_penalty != 1.0:
                # get token ids for repetition penalty
                if all_input_ids is not None:
                    # use global input ids (including original input and generated part)
                    if len(generated_tokens) > 0:
                        generated_token_ids = torch.cat(generated_tokens, dim=1)
                        current_sequence = torch.cat(
                            [
                                all_input_ids[:, -PENALTY_WINDOW_SIZE:],
                                generated_token_ids,
                            ],
                            dim=1,
                        )
                    else:
                        current_sequence = all_input_ids[:, -PENALTY_WINDOW_SIZE:]
                    unique_token_ids = torch.unique(current_sequence.squeeze(0))
                elif len(generated_tokens) > 0:
                    # revert to original logic: only use generated tokens
                    generated_token_ids = torch.cat(generated_tokens, dim=1).squeeze(0)
                    unique_token_ids = torch.unique(generated_token_ids)
                else:
                    unique_token_ids = torch.tensor([], dtype=torch.long, device=logits.device)

                # apply repetition penalty
                for token_id in unique_token_ids:
                    if logits[0, token_id] > 0:
                        logits[0, token_id] = logits[0, token_id] / repetition_penalty
                    else:
                        logits[0, token_id] = logits[0, token_id] * repetition_penalty

            # apply length penalty, higher value means more detailed generation
            if length_penalty != 1.0:
                for eos_token_id in self.terminators_ids:
                    if logits[0, eos_token_id] > 0:
                        logits[0, eos_token_id] = logits[0, eos_token_id] / length_penalty
                    else:
                        logits[0, eos_token_id] = logits[0, eos_token_id] * length_penalty

            # apply temperature
            if temperature != 1.0:
                logits = logits / temperature

            if do_sample:
                # Top-k filtering
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits_filtered = torch.full_like(logits, float("-inf"))
                    logits_filtered.scatter_(1, top_k_indices, top_k_logits)
                    logits = logits_filtered

                # Top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    # remove tokens with cumulative probability greater than top_p
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float("-inf")

                # sampling
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            if return_hidden_states:
                if is_first_generate_chunk and token_idx == 0:
                    input_last_hidden_states.append(outputs.hidden_states[-1])
                else:
                    last_hidden_states.append(outputs.hidden_states[-1])

            # if terminator token, stop generating
            if next_token.item() in self.terminators_ids:
                finished = True
                break

            generated_tokens.append(next_token)

            # convert new token to embeddings and concatenate
            next_token_embed = self.embedding_layer(next_token)

            # update inputs_embeds, add one
            current_inputs_embeds = torch.cat([current_inputs_embeds, next_token_embed], dim=1)

        if len(generated_tokens) > 0:
            chunk_token_ids = torch.cat(generated_tokens, dim=1)
        else:
            # special case: if last chunk and first predict is eos token, return last token of previous chunk. return a tensor with shape (1, 0)
            if finished:
                chunk_token_ids = torch.zeros((1, 0), dtype=torch.long, device=current_inputs_embeds.device)
            else:
                raise Exception("this should not happen")

        if len(last_hidden_states) > 0:
            last_hidden_states = torch.cat(last_hidden_states, dim=1)
        else:
            # special case: if last chunk, return last token of previous chunk.
            if finished:
                last_hidden_states = torch.cat(last_hidden_states, dim=1)
            else:
                raise Exception("this should not happen")

        if len(input_last_hidden_states) > 0:
            input_last_hidden_states = torch.cat(input_last_hidden_states, dim=1)
        else:
            input_last_hidden_states = None

        return GenerateChunkOutput(
            chunk_token_ids=chunk_token_ids,
            current_inputs_embeds=current_inputs_embeds,
            input_last_hidden_states=input_last_hidden_states,
            last_hidden_states=last_hidden_states,
            past_key_values=past_key_values,
            finished=finished,
        )


def streaming_token_decoder(token_iterator, tokenizer, skip_special_tokens=False):
    """
    Incrementally decode tokens from an iterator, handling partial multi-byte characters.

    When streaming tokens, multi-byte characters (like Chinese) may be split across multiple
    tokens. Decoding partial tokens results in replacement characters (U+FFFD). This function
    buffers tokens and only yields complete characters.

    Args:
        token_iterator: An iterator yielding (token_ids, is_finished) tuples.
                       token_ids can be torch.Tensor or any iterable of integers.
        tokenizer: The tokenizer to use for decoding.
        skip_special_tokens: Whether to skip special tokens during decoding.

    Yields:
        (decoded_text, is_finished) tuples where decoded_text is the new text since last yield.
    """
    accumulated_token_ids = []
    yielded_text_len = 0

    for token_ids, is_finished in token_iterator:
        # Accumulate token IDs
        if torch.is_tensor(token_ids):
            accumulated_token_ids.extend(token_ids.reshape(-1).tolist())
        else:
            accumulated_token_ids.extend(list(token_ids) if hasattr(token_ids, "__iter__") else [token_ids])

        # Decode all accumulated tokens
        full_decoded = tokenizer.decode(accumulated_token_ids, skip_special_tokens=skip_special_tokens)

        if is_finished:
            # Final chunk - yield all remaining text
            new_text = full_decoded[yielded_text_len:]
            yield new_text, is_finished
        else:
            # Find safe prefix without incomplete multi-byte characters
            # The replacement character '' (U+FFFD) indicates incomplete decoding
            new_text = full_decoded[yielded_text_len:]

            # Hold back text ending with replacement character (incomplete UTF-8 sequence)
            safe_end = len(new_text)
            while safe_end > 0 and new_text[safe_end - 1] == "\ufffd":
                safe_end -= 1

            safe_text = new_text[:safe_end] if safe_end > 0 else ""
            yielded_text_len += len(safe_text)
            yield safe_text, is_finished


class HalfDuplexCapability:
    def __init__(self, model):
        self.model = model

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
        model = self.model
        from PIL import Image

        assert session_id is not None, "session_id cannot be None"
        model.is_first = model.session_id is None or session_id != model.session_id

        model.prepare_processor(processor=processor, tokenizer=tokenizer)

        images = []
        audios = []

        assert len(msgs) == 1
        copy_msgs = deepcopy(msgs)
        msg = copy_msgs[0]

        assert msg["role"] in ["system", "user", "assistant"]
        is_not_system_prefill = msg["role"] != "system"

        content = normalize_content(msg["content"])
        cur_msgs = []
        for j, c in enumerate(content):
            if isinstance(c, Image.Image):
                images.append(c)
                cur_msgs.append("(<image>./</image>)")
            elif isinstance(c, np.ndarray):
                audios.append(c)
                cur_msgs.append("<audio>./</audio>")
            elif isinstance(c, str):
                cur_msgs.append(c)
            else:
                logger.error(f"Invalid content type: {c}, ignore it.")

        cur_contents = "".join(cur_msgs) if omni_mode else "\n".join(cur_msgs)

        if msg["role"] in ["system", "assistant"]:
            model.new_user_msg = True
            model.audio_past_key_values = None

        if model.is_first:
            model.reset_session(reset_token2wav_cache=False)
            model.session_id = session_id

            model.init_streaming_processor()

            if msg["role"] == "user":
                # no system prefill, the first segment of the first user turn
                # do not use apply_chat_template, manually build prompt to avoid automatic addition of <|im_end|>
                prompt = "<|im_start|>user\n" + cur_contents
                model.new_user_msg = False  # mark subsequent segments do not need to add user prefix anymore
            elif msg["role"] == "system":
                prompt = f"<|im_start|>system\n{cur_contents.strip()}<|im_end|>\n"
            else:
                body = cur_contents.strip()
                if "</think>" in body:
                    prompt = f"<|im_start|>assistant\n{body}<|im_end|>\n"
                else:
                    prompt = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{body}<|im_end|>\n"
            add_special_tokens = True  # add bos
        else:
            # non-first prefill
            if model.new_user_msg and msg["role"] == "user":
                # the first segment of the new user turn
                if model.llm_generated:
                    if model.llm_generate_completed:
                        prompt = "<|im_end|>\n<|im_start|>user\n" + cur_contents
                    else:
                        prompt = "<|tts_eos|><|im_end|>\n<|im_start|>user\n" + cur_contents
                else:
                    prompt = "<|im_start|>user\n" + cur_contents
                model.new_user_msg = False
            else:
                # subsequent segments of the same turn, directly use content
                prompt = cur_contents
            add_special_tokens = False

        # when first user audio prefill, ensure audio length satisfies FIRST_CHUNK_MS requirements
        if is_not_system_prefill and len(audios) > 0 and model.audio_chunk_idx == 0:
            assert len(audios) == 1, f"streaming mode only supports single audio, currently {len(audios)}"
            first_chunk_samples = int(model.FIRST_CHUNK_MS * model.SAMPLE_RATE / 1000)
            if len(audios[0]) < first_chunk_samples:
                pad_len = first_chunk_samples - len(audios[0])
                audios[0] = np.concatenate([np.zeros(pad_len, dtype=audios[0].dtype), audios[0]])

        model_inputs = model.processor(
            [prompt],
            [images],
            [audios],
            max_slice_nums=1 if max_slice_nums is None else max_slice_nums,
            use_image_id=False,
            chunk_input=True,
            return_tensors="pt",
            max_length=None,
            sampling_rate=16000,
            add_special_tokens=add_special_tokens,
            online_streaming=is_not_system_prefill,
            audio_chunk_idx=model.audio_chunk_idx,
            is_last_chunk=is_last_chunk,
        ).to(model.device)

        if len(audios) > 0 and is_not_system_prefill:
            model.audio_chunk_idx += 1

        # 1. prepare input embeddings
        model_inputs["inputs_embeds"], _ = model.get_vllm_embedding(model_inputs)
        # get audio embedding with audio_past_key_values
        inputs_embeds = model.get_omni_embedding(
            model_inputs, input_embeddings=model_inputs["inputs_embeds"], stream_input=is_not_system_prefill
        )

        if model.is_first:
            model.audio_past_key_values = None

        cache_length = model._get_kv_cache_length()

        attention_mask = torch.ones((1, cache_length + inputs_embeds.shape[1]), dtype=torch.bool, device=model.device)

        # 2. compute position IDs: canvas (4,B,S) = [text, T, H, W] or None
        position_ids = None
        mrope_mode = getattr(getattr(model, "config", None), "mrope_mode", None)
        if uses_mrope_canvas(mrope_mode):
            canvas_pos = model._ensure_hd_canvas_positions()
            pos_base = int(canvas_pos.pos)
            text_base = int(canvas_pos.text_pos)
            seq_len = int(inputs_embeds.shape[1])
            input_ids = model_inputs["input_ids"]
            image_bound = model_inputs.get("image_bound")
            tgt_sizes = model_inputs.get("tgt_sizes")
            has_images = (isinstance(image_bound, torch.Tensor) and image_bound.numel() > 0) or (
                isinstance(image_bound, list)
                and any(
                    (isinstance(x, torch.Tensor) and x.numel() > 0)
                    or (not isinstance(x, torch.Tensor) and hasattr(x, "__len__") and len(x) > 0)
                    for x in image_bound
                )
            )
            if has_images:
                position_ids, _ = model._compute_canvas_position_ids(
                    input_ids,
                    None,
                    image_bound,
                    tgt_sizes,
                    start_pos=pos_base,
                    tokenizer=tokenizer,
                )
                if text_base:
                    position_ids[0] = position_ids[0] + text_base
                canvas_pos.pos = int(position_ids[1:].max().item()) + 1 if seq_len > 0 else pos_base
                canvas_pos.text_pos = text_base + seq_len
            else:
                position_ids = canvas_pos.text(seq_len).to(model.device)

        # 3. do prefill
        outputs = model.llm(
            cache=model.llm_past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )

        model.llm_past_key_values = outputs["cache"]

        return prompt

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
        model = self.model

        # reset buf
        model.new_user_msg = True
        model.llm_generated = True
        model.llm_generate_completed = False
        model.audio_past_key_values = None

        model.prepare_processor(processor=processor, tokenizer=tokenizer)

        # reset current turn generated token IDs
        if hasattr(model, "_streaming_generated_token_ids"):
            del model._streaming_generated_token_ids
        # reset full generated text
        if hasattr(model, "_last_streaming_text"):
            del model._last_streaming_text

        ## in single-turn streaming, each call to streaming_generate needs to reinitialize the streaming_processor, enter the next turn
        model.init_streaming_processor()

        # 1) llm generate token and hidden states per chunk=10, 2) tts generate audio token chunk per chunk=25, 3) yield 1 chunk audio token
        def audio_chunk_generator(
            bos_input,
            tokenizer,
            generate_audio,
            tts_sampling_params,
            max_new_tokens,
            do_sample,
            teacher_forcing=False,
            teacher_forcing_text="",
            **kwargs,
        ):
            generate_chunk_size = 10

            if bos_input is None:
                bos_input = "".join(
                    [
                        "<|im_end|>\n<|im_start|>assistant\n",
                        "" if enable_thinking else model.think_str.replace("\\n", "\n"),
                        "<|tts_bos|>" if use_tts_template else "",
                    ]
                )

            bos_input_ids = tokenizer.encode(bos_input)
            bos_input_ids = torch.tensor(bos_input_ids, dtype=torch.long, device=model.device).unsqueeze(0)

            bos_input_embeds = model.llm.get_input_embeddings()(bos_input_ids)

            generation_inputs_embeds = bos_input_embeds
            generated_ids = torch.empty((1, 0), dtype=torch.long, device=model.device)

            num_chunks_decode = (max_new_tokens + generate_chunk_size - 1) // generate_chunk_size

            conditions = []

            # generate chunk by chunk, each chunk has 10 tokens, each chunk takes last hidden states, and pass tokens to tts
            llm_streaming_generator = ChunkPrefillChunkGenerate(
                model=model.llm,
                tokenizer=tokenizer,
                terminators=["<|tts_eos|>", "<|im_end|>", "</s>"],
            )

            if generate_audio:
                logits_warpers, logits_processors = gen_logits(
                    num_code=model.tts.config.num_audio_tokens,
                    repetition_penalty=tts_sampling_params.repetition_penalty,
                    top_p=tts_sampling_params.top_p,
                    top_k=tts_sampling_params.top_k,
                )

                tts_streaming_generator = TTSStreamingGenerator(
                    model=model.tts,
                    temperature=tts_sampling_params.temperature,
                    eos_token=torch.tensor(
                        [model.tts.config.num_audio_tokens - 1],
                        dtype=torch.long,
                        device=model.tts.device,
                    ),
                    chunk_size=audio_token_chunk_size,  # s3tokenizer 1s = 25token
                    # Include the FM's three real lookahead tokens in the first batch.
                    first_chunk_extra=3,
                    tts_last_turn_tokens=model.tts_last_turn_tokens,
                    logits_processors=logits_processors,
                    logits_warpers=logits_warpers,
                )

            # Teacher forcing branch
            # This branch does not rely on ChunkPrefillChunkGenerate's sampling logic, instead:
            # 1) First prefill bos_input (assistant + tts_bos) into llm_past_key_values
            # 2) Tokenize teacher_forcing_text into token ids
            # 3) Feed tokens one by one into the LLM (teacher forcing), obtaining the last_hidden_states for each token
            # 4) Use (token_ids, hidden_states) to construct tts condition, then feed it to TTSStreamingGenerator
            canvas_pos = (
                model._ensure_hd_canvas_positions()
                if uses_mrope_canvas(getattr(getattr(model, "config", None), "mrope_mode", None))
                else None
            )
            if teacher_forcing:
                # --- 1) prefill bos_input, continuing the streaming_prefill KV cache ---
                bos_pos_ids = (
                    canvas_pos.text(int(generation_inputs_embeds.shape[1])).to(model.device)
                    if canvas_pos is not None
                    else None
                )
                bos_outputs = model.llm(
                    inputs_embeds=generation_inputs_embeds,
                    cache=model.llm_past_key_values,
                    position_ids=bos_pos_ids,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )
                model.llm_past_key_values = bos_outputs.cache

                if generate_audio:
                    # Give a length-0 tensor as speaker embedding (no speaker embedding)
                    spk_emb = torch.empty(
                        (bos_input_embeds.shape[0], 0, bos_input_embeds.shape[2]),
                        dtype=bos_input_embeds.dtype,
                        device=bos_input_embeds.device,
                    )
                    tts_streaming_generator.spk_emb = spk_emb

                # --- 2) tokenize teacher_forcing_text ---
                tf_text = teacher_forcing_text or ""
                try:
                    forced_input_ids = tokenizer(tf_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
                except Exception:
                    # Compatible with rare tokenizer return object attributes
                    forced_input_ids = tokenizer(tf_text, add_special_tokens=False, return_tensors="pt").input_ids
                forced_input_ids = forced_input_ids.to(model.device)

                total_len = int(forced_input_ids.shape[1])
                ptr = 0

                # Special case: empty text should also let TTS finish (text_finished=True will automatically concatenate text_eos_embed)
                if total_len == 0:
                    model.llm_generate_completed = True
                    if not generate_audio:
                        model._streaming_generated_token_ids = []
                        model._last_streaming_text = ""
                        yield forced_input_ids, True
                        return
                    empty_tts_embeds = torch.empty(
                        (1, 0, model.tts.config.hidden_size),
                        dtype=bos_input_embeds.dtype,
                        device=model.device,
                    )
                    if not hasattr(model, "_streaming_generated_token_ids"):
                        model._streaming_generated_token_ids = []
                    tts_generator = tts_streaming_generator.generate_with_buffer(
                        condition=empty_tts_embeds,
                        text_finished=True,
                    )
                    for audio_token_chunk, is_last_audio_chunk in tts_generator:
                        yield audio_token_chunk, is_last_audio_chunk
                    model.tts_last_turn_tokens = tts_streaming_generator.tts_last_turn_tokens
                    model._last_streaming_text = ""
                    yield None, None
                    return

                # --- 3) chunk-by-chunk teacher forcing ---
                while ptr < total_len:
                    end = min(ptr + generate_chunk_size, total_len)
                    chunk_ids = forced_input_ids[:, ptr:end]  # [1, chunk_len]
                    chunk_hidden_list = []

                    for j in range(chunk_ids.shape[1]):
                        tok = chunk_ids[:, j : j + 1]  # [1, 1]
                        tok_emb = model.llm.get_input_embeddings()(tok)
                        tok_pos_ids = canvas_pos.text(1).to(model.device) if canvas_pos is not None else None
                        out = model.llm(
                            inputs_embeds=tok_emb,
                            cache=model.llm_past_key_values,
                            position_ids=tok_pos_ids,
                            use_cache=True,
                            output_hidden_states=True,
                            return_dict=True,
                        )
                        model.llm_past_key_values = out.cache
                        chunk_hidden_list.append(out.hidden_states[-1])  # [1, 1, hidden]

                    chunk_hidden = torch.cat(chunk_hidden_list, dim=1)  # [1, chunk_len, hidden]
                    text_finished = end >= total_len

                    # Save token IDs cache (external eval script will use _last_streaming_text to write generated_text)
                    if not hasattr(model, "_streaming_generated_token_ids"):
                        model._streaming_generated_token_ids = []
                    model._streaming_generated_token_ids.extend(chunk_ids[0].tolist())

                    if not generate_audio:
                        yield chunk_ids, text_finished
                    else:
                        tts_embeds = build_half_duplex_tts_embeds(model, chunk_ids, chunk_hidden)

                        tts_generator = tts_streaming_generator.generate_with_buffer(
                            condition=tts_embeds,
                            text_finished=text_finished,
                        )
                        for audio_token_chunk, is_last_audio_chunk in tts_generator:
                            yield audio_token_chunk, is_last_audio_chunk

                    ptr = end
                    if text_finished:
                        model.llm_generate_completed = True
                        if generate_audio:
                            model.tts_last_turn_tokens = tts_streaming_generator.tts_last_turn_tokens
                        break

                # Finish: decode this round of text
                if hasattr(model, "_streaming_generated_token_ids"):
                    try:
                        model._last_streaming_text = tokenizer.decode(model._streaming_generated_token_ids)
                    except Exception:
                        model._last_streaming_text = None
                else:
                    model._last_streaming_text = None

                # Finally send the end signal
                if generate_audio:
                    yield None, None
                else:
                    return
                return

            # LLM chunk generate outer loop
            for chunk_idx in range(num_chunks_decode):
                is_first_generate_chunk = chunk_idx == 0

                output = llm_streaming_generator.chunk_generate(
                    inputs_embeds=generation_inputs_embeds,
                    past_key_values=model.llm_past_key_values,
                    is_first_generate_chunk=is_first_generate_chunk,
                    return_hidden_states=True,
                    chunk_size=generate_chunk_size + 1 * is_first_generate_chunk,
                    do_sample=do_sample,
                    temperature=kwargs.get("temperature", 0.7),
                    top_p=kwargs.get("top_p", 0.8),
                    top_k=kwargs.get("top_k", 100),
                    repetition_penalty=kwargs.get("repetition_penalty", 1.02),
                    length_penalty=kwargs.get("length_penalty", 1.0),
                    all_input_ids=generated_ids,
                    canvas_positions=canvas_pos,
                )

                if output.chunk_token_ids is None:
                    break

                if is_first_generate_chunk:
                    if generate_audio:
                        spk_emb = torch.empty(
                            (bos_input_embeds.shape[0], 0, bos_input_embeds.shape[2]),
                            dtype=bos_input_embeds.dtype,
                            device=bos_input_embeds.device,
                        )
                        tts_streaming_generator.spk_emb = spk_emb

                    if output.finished:
                        yield_chunk_token_ids = output.chunk_token_ids
                    else:
                        # the first chunk generated chunk_size + 1 tokens, we only take the first chunk_size tokens,
                        # the last token is not prefilled, and last hidden states is not obtained
                        yield_chunk_token_ids = output.chunk_token_ids[:, :-1]

                elif output.finished:
                    yield_chunk_token_ids = torch.cat([generated_ids[:, -1:], output.chunk_token_ids], dim=1)
                else:
                    # in the chunk that is not the first chunk, we need to add the token at the end of the previous chunk,
                    # it is not prefilled into the model to get last hidden states
                    # similarly, the last generated token of subsequent chunks is not prefilled, and last hidden states is not obtained,
                    # so it is not passed out
                    yield_chunk_token_ids = torch.cat([generated_ids[:, -1:], output.chunk_token_ids[:, :-1]], dim=1)

                if not generate_audio:
                    if not hasattr(model, "_streaming_generated_token_ids"):
                        model._streaming_generated_token_ids = []
                    model._streaming_generated_token_ids.extend(yield_chunk_token_ids[0].tolist())
                    yield yield_chunk_token_ids, output.finished
                else:
                    tts_embeds = build_half_duplex_tts_embeds(model, yield_chunk_token_ids, output.last_hidden_states)
                    conditions.append(tts_embeds)

                    # Store token IDs instead of decoded text to avoid UTF-8 multi-byte character truncation
                    if not hasattr(model, "_streaming_generated_token_ids"):
                        model._streaming_generated_token_ids = []
                    model._streaming_generated_token_ids.extend(yield_chunk_token_ids[0].tolist())

                    # there is buffer generated, each time exactly returns 25 audio tokens,
                    # the last audio chunk returns audio tokens of variable length, length [0, 25]
                    tts_generator = tts_streaming_generator.generate_with_buffer(
                        condition=tts_embeds, text_finished=output.finished
                    )

                    for audio_token_chunk, is_last_audio_chunk in tts_generator:
                        yield audio_token_chunk, is_last_audio_chunk

                generated_ids = torch.cat([generated_ids, output.chunk_token_ids], dim=1)
                generation_inputs_embeds = output.current_inputs_embeds
                model.llm_past_key_values = output.past_key_values

                if output.finished:
                    model.llm_generate_completed = True
                    if generate_audio:
                        model.tts_last_turn_tokens = tts_streaming_generator.tts_last_turn_tokens
                    break

            # IMPORTANT: Flush remaining TTS buffer when LLM generation ends
            # This handles BOTH cases:
            # 1. LLM finished with terminator (output.finished=True) - buffer may still have tokens
            # 2. LLM hit max chunks limit (output.finished=False) - buffer definitely has tokens
            if generate_audio:
                if len(tts_streaming_generator._token_buffer) > 0:
                    batch = torch.cat(tts_streaming_generator._token_buffer, dim=1)
                    yield batch, True
                    tts_streaming_generator._token_buffer = []

            if hasattr(model, "_streaming_generated_token_ids"):
                try:
                    model._last_streaming_text = tokenizer.decode(model._streaming_generated_token_ids)
                except Exception:
                    model._last_streaming_text = None
            else:
                model._last_streaming_text = None

            if generate_audio:
                yield None, None
            else:
                return

        # iter for generating text chunk and audio chunk
        audio_chunk_generator_iter = audio_chunk_generator(
            bos_input=bos_input,
            tokenizer=model.processor.tokenizer,
            generate_audio=generate_audio,
            tts_sampling_params=tts_sampling_params,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            teacher_forcing=teacher_forcing,
            teacher_forcing_text=teacher_forcing_text,
            **kwargs,
        )

        if generate_audio:
            if model.tts.config.audio_tokenizer_type == "s3tokenizer_step_audio":
                release_token2wav_stream(model)
                model.tts.audio_tokenizer.stream_cache = torch_clone_recursive(model.token2wav_cache["flow_cache_base"])
                model.tts.audio_tokenizer.hift_cache_dict = torch_clone_recursive(
                    model.token2wav_cache["hift_cache_base"]
                )

                buffer = []
                pre_lookahead = 3
                CHUNK_SIZE = 25
                prev_text_len = 0  # track text position for streaming text output
                for audio_token_chunk, is_last_audio_chunk in audio_chunk_generator_iter:
                    if audio_token_chunk is None:
                        break

                    buffer += audio_token_chunk.reshape(-1).tolist()
                    if is_last_audio_chunk:
                        # Resume the producer to commit KV/text/turn state before final flush.
                        continue

                    if len(buffer) >= CHUNK_SIZE + pre_lookahead:
                        waveform_chunk = model.tts.audio_tokenizer.stream(
                            buffer[: CHUNK_SIZE + pre_lookahead],
                            prompt_wav=None,
                            last_chunk=False,
                            return_waveform=True,
                        )

                        waveform_chunk = torch.from_numpy(waveform_chunk)

                        # get new text chunk corresponding to this waveform
                        # Decode from accumulated token IDs to avoid UTF-8 multi-byte truncation
                        new_text = ""
                        if hasattr(model, "_streaming_generated_token_ids"):
                            current_text = model.processor.tokenizer.decode(model._streaming_generated_token_ids)
                            # Filter out trailing replacement characters (incomplete UTF-8 sequences)
                            safe_end = len(current_text)
                            while safe_end > 0 and current_text[safe_end - 1] == "\ufffd":
                                safe_end -= 1
                            safe_text = current_text[:safe_end]
                            new_text = safe_text[prev_text_len:]
                            prev_text_len = len(safe_text)

                        yield waveform_chunk, new_text

                        buffer = buffer[CHUNK_SIZE:]

                # flush rest
                if len(buffer) > 0:
                    waveform_chunk = model.tts.audio_tokenizer.stream(
                        buffer,
                        prompt_wav=None,
                        last_chunk=True,
                        return_waveform=True,
                    )

                    waveform_chunk = torch.from_numpy(waveform_chunk)

                    # get remaining new text for the final chunk
                    # Final chunk: decode all remaining text without filtering
                    new_text = ""
                    if hasattr(model, "_streaming_generated_token_ids"):
                        current_text = model.processor.tokenizer.decode(model._streaming_generated_token_ids)
                        new_text = current_text[prev_text_len:]
                        prev_text_len = len(current_text)

                    yield waveform_chunk, new_text
                elif hasattr(model, "_streaming_generated_token_ids"):
                    current_text = model.processor.tokenizer.decode(model._streaming_generated_token_ids)
                    new_text = current_text[prev_text_len:]
                    if new_text:
                        prev_text_len = len(current_text)
                        yield None, new_text
            else:
                raise NotImplementedError(f"not supported audio tokenizer: {model.tts.config.audio_tokenizer_type}")
        else:
            # For text-only generation, decode tokens and handle partial multi-byte characters
            yield from streaming_token_decoder(
                audio_chunk_generator_iter,
                model.processor.tokenizer,
                skip_special_tokens=False,
            )
