# coding=utf-8
# Copyright 2025 LMMs-Lab team. All rights reserved.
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

"""Hugging Face ``Trainer``-compatible wrapper for MiniCPM-o 5.5.

``MiniCPMO.forward`` consumes a single ``data`` dict, while the trainers call
``model(**batch)``.  This wrapper unpacks a standard keyword batch into the
dict layout and adds the training-only pieces of the 5.5 model:

- sparse TTS teacher forcing (``speech_turns``) on top of the causal-LM loss,
- gradient checkpointing across the language backbone (and the audio encoder /
  TTS decoder when they are trainable),
- a forward hook that keeps the in-place multimodal embedding scatter safe
  under activation checkpointing.

Cross-entropy / MoE routing losses come from the inner Qwen3.5-MoE model
unchanged.
"""

from functools import partial
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .modeling_minicpmo import MiniCPMO

# Speech-code special tokens of the 5.5 tokenizer (25 Hz codec, vocab 6561 + EOS).
AUDIO_EOS = 6561
AUDIO_BOS = 248100
TEXT_EOS = 248101
SPEECH_LOSS_WEIGHT = 0.2


def _teacher_inputs(tts, ids: torch.Tensor, hidden: torch.Tensor, turns: List[dict]):
    """Interleave text embeddings, projected hidden states and speech codes.

    Each turn carries ``positions`` (the supervised token positions inside the
    speak slot), ``sizes``/``times`` (chunk splits within the turn), ``first``
    and ``codes`` (25 Hz codec ids with the trailing EOS).
    """
    positions = [t["positions"] for t in turns]
    words = tts.emb_text(pad_sequence([ids[p] for p in positions], batch_first=True))
    projected = tts.projector_semantic(pad_sequence([hidden[p] for p in positions], batch_first=True))
    merged = words + F.normalize(projected, dim=-1)
    bos, end = tts.emb_text(ids.new_tensor([AUDIO_BOS, TEXT_EOS])).split(1)

    sequences, targets = [], []
    for i, turn in enumerate(turns):
        if turn["first"]:
            sequences.append([])
            targets.append([])
        codes = turn["codes"]
        audio = tts.emb_code[0](codes)
        a = b = 0
        for j, (size, ratio) in enumerate(zip(turn["sizes"], turn["times"], strict=True)):
            final = j + 1 == len(turn["sizes"])
            stop = len(codes) if final else int(ratio * len(codes))
            parts = [merged[i, a : a + size]]
            if final:
                parts.append(end)
            parts.extend([bos, audio[b:stop]])
            sequences[-1].extend(parts)
            mask = ids.new_full((size + int(final) + 1,), -100)
            if targets[-1]:
                # Predict the next chunk boundary even within a continued turn.
                mask[0] = AUDIO_EOS
            targets[-1].extend([mask, codes[b:stop]])
            a += size
            b = stop

    embeds = pad_sequence([torch.cat(parts) for parts in sequences], batch_first=True)
    labels = pad_sequence([torch.cat(parts) for parts in targets], batch_first=True, padding_value=-100)
    return embeds, labels


def tts_teacher_loss(tts, ids: torch.Tensor, hidden: torch.Tensor, turns: List[dict]):
    """Mean speech-code CE over valid positions, plus the turn count / valid count."""
    embeds, labels = _teacher_inputs(tts, ids, hidden, turns)
    outputs = tts.model(inputs_embeds=embeds, use_cache=False)
    logits = tts.head_code[0](outputs.last_hidden_state)[:, :-1].float().contiguous()
    targets = labels[:, 1:].contiguous()
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.flatten(), reduction="none")
    valid = (targets != -100).sum()
    mean = loss.view_as(targets).sum(dim=1).sum() / valid.clamp(min=1)
    return mean, labels.shape[0], valid


class MiniCPMO55ForTraining(MiniCPMO):
    """``MiniCPMO`` (5.5) with a ``model(**batch)`` training forward."""

    # Sensible default for FSDP2 wrapping when the user does not configure
    # ``fsdp_config.transformer_layer_cls_to_wrap`` explicitly.
    _no_split_modules = ["Qwen3_5MoeDecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        # MiniCPMO writes image / audio features into the token embeddings in
        # place.  With activation checkpointing (or PEFT) that output can be a
        # leaf tensor requiring grad; hand out a clone instead.
        self._install_writable_embedding_hook()
        # Canvas M-RoPE needs the tokenizer's special token ids.  The config
        # remembers the checkpoint path, so resolve them once at init.
        if self._cached_special_token_ids is None and getattr(config, "_name_or_path", None):
            try:
                from .tokenization_minicpmo_fast import MiniCPMOTokenizerFast

                self._get_special_token_ids(MiniCPMOTokenizerFast.from_pretrained(config._name_or_path))
            except Exception:
                pass

    def _install_writable_embedding_hook(self):
        """Keep the clone hook last so it sees the require-grads state.

        ``enable_input_require_grads`` registers its own forward hook on the
        embedding module; hooks run in registration order, so re-installing
        after it lets ``_writable_embeddings`` see the leaf output that now
        requires grad.
        """
        handle = getattr(self, "_writable_embedding_handle", None)
        if handle is not None:
            handle.remove()
        self._writable_embedding_handle = self.get_input_embeddings().register_forward_hook(self._writable_embeddings)

    @staticmethod
    def _writable_embeddings(module, args, output):
        return output.clone() if output.is_leaf and output.requires_grad else None

    def _audio_tracks_grad(self, inputs) -> bool:
        if not torch.is_grad_enabled():
            return False
        return any(p.requires_grad for p in self.apm.parameters()) or any(
            torch.is_tensor(x) and x.requires_grad for x in inputs
        )

    def get_audio_embedding(self, data, chunk_length=-1, dummy=True):
        """``MiniCPMO.get_audio_embedding`` with gradients for the audio tower.

        The upstream helper is decorated with ``torch.no_grad()`` (fine for
        inference, but it blocks audio encoder / projection training).  This is
        the same computation: the audio encoder runs under the ambient grad
        mode whenever it has trainable parameters, and the projection / pooling
        always do.
        """
        wavforms = data.get("audio_features", [])
        audio_feature_lens_raw = data.get("audio_feature_lens", [])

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

            seq_range = (
                torch.arange(0, max_seq_len, dtype=audio_feature_lens.dtype, device=audio_feature_lens.device)
                .unsqueeze(0)
                .expand(batch_size, max_seq_len)
            )
            lengths_expand = audio_feature_lens.unsqueeze(1).expand(batch_size, max_seq_len)
            padding_mask = seq_range >= lengths_expand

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
            with torch.set_grad_enabled(self._audio_tracks_grad((wavforms,))):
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
            with torch.set_grad_enabled(self._audio_tracks_grad(())):
                audio_states = self.apm(dummy_wavs, output_hidden_states=True).hidden_states[self.audio_encoder_layer]
            audio_embeds = self.audio_projection_layer(audio_states)

            audio_embeds = audio_embeds.transpose(1, 2)
            audio_embeds = self.audio_avg_pooler(audio_embeds)
            audio_embeds = audio_embeds.transpose(1, 2)
            return [audio_embeds]
        else:
            return []

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[List] = None,
        tgt_sizes: Optional[List] = None,
        image_bound: Optional[List] = None,
        audio_features: Optional[torch.Tensor] = None,
        audio_feature_lens: Optional[List] = None,
        audio_bounds: Optional[List] = None,
        speech_turns: Optional[List[List[dict]]] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ):
        batch_size = input_ids.shape[0]
        if pixel_values is None:
            pixel_values = [[] for _ in range(batch_size)]
        if tgt_sizes is None:
            tgt_sizes = [torch.zeros(0, 2, dtype=torch.long) for _ in range(batch_size)]
        if image_bound is None:
            image_bound = [torch.zeros(0, 2, dtype=torch.long) for _ in range(batch_size)]
        data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "tgt_sizes": tgt_sizes,
            "image_bound": image_bound,
        }
        has_audio = audio_features is not None and (
            (torch.is_tensor(audio_features) and audio_features.numel() > 0)
            or (isinstance(audio_features, (list, tuple)) and len(audio_features) > 0)
        )
        if has_audio:
            data["audio_features"] = audio_features
            data["audio_feature_lens"] = audio_feature_lens
            data["audio_bounds"] = audio_bounds

        vllm_embedding, _ = self.get_vllm_embedding(data)
        vllm_embedding = self.get_omni_embedding(
            data,
            input_embeddings=vllm_embedding,
            chunk_length=self.config.audio_chunk_length,
        )
        position_ids = self._compute_position_ids(data)

        # ---- optional TTS teacher forcing ---------------------------------
        use_speech = (
            self.training
            and hasattr(self, "tts")
            and labels is not None
            and any(p.requires_grad for p in self.tts.parameters())
        )
        turns_per_sample = None
        captured = None
        hook = None
        if use_speech:
            turns_per_sample = speech_turns
            if turns_per_sample is None:
                turns_per_sample = [[]] * input_ids.shape[0]
            captured = []
            hook = self.llm.model.norm.register_forward_hook(lambda mod, args, out: captured.append(out))

        try:
            llm_kwargs = {}
            if output_attentions is not None:
                llm_kwargs["output_attentions"] = output_attentions
            if output_hidden_states is not None:
                llm_kwargs["output_hidden_states"] = output_hidden_states
            if return_dict is not None:
                llm_kwargs["return_dict"] = return_dict
            outputs = self.llm(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inputs_embeds=vllm_embedding,
                labels=labels,
                use_cache=use_cache,
                **llm_kwargs,
                **kwargs,
            )
        finally:
            if hook is not None:
                hook.remove()

        if use_speech and labels is not None:
            hidden = captured[-1]
            local = None
            count = 0
            valid = 0
            for b, turns in enumerate(turns_per_sample):
                if turns:
                    hidden_b = hidden[b] if hidden.dim() == 3 else hidden
                    ids_b = input_ids[b] if input_ids.dim() > 1 else input_ids
                    loss_b, n_b, valid_b = tts_teacher_loss(self.tts, ids_b, hidden_b, turns)
                    local = loss_b * n_b if local is None else local + loss_b * n_b
                    count += n_b
                    valid += int(valid_b)
            if local is None:
                # No speech targets on this rank / step: keep every trainable
                # TTS parameter in the DDP reduction with a zero gradient.
                local = sum(p.flatten()[0] * 0 for p in self.tts.parameters() if p.requires_grad)
                local = local * 0.0 if torch.is_tensor(local) else torch.zeros((), device=input_ids.device)
            if count > 0:
                local = local / count
            counts = local.new_tensor(float(count), dtype=torch.float32)
            world = 1
            if torch.distributed.is_initialized():
                world = torch.distributed.get_world_size()
                torch.distributed.all_reduce(counts)
            scaled = local * (count / (counts + 1e-5)) * world
            outputs.loss = outputs.loss + SPEECH_LOSS_WEIGHT * scaled

        return outputs

    # ------------------------------------------------------------------
    # Activation checkpointing
    # ------------------------------------------------------------------

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs):
        """Enable activation checkpointing on the language backbone.

        The composite 5.5 module needs to be checkpointed per sub-module: the
        language model always, the audio encoder and TTS decoder whenever they
        are trainable.  Mirrors the reference recipe.
        """
        gc_kwargs = dict(gradient_checkpointing_kwargs or {})
        gc_kwargs.setdefault("use_reentrant", False)
        gc_func = partial(torch.utils.checkpoint.checkpoint, **gc_kwargs)

        self.llm._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=gc_func)
        self.llm.enable_input_require_grads()
        # ``enable_input_require_grads`` installs its own hook on the embedding
        # module; re-install ours afterwards so it runs last (see above).
        self._install_writable_embedding_hook()
        if getattr(self.config, "init_audio", False) and any(p.requires_grad for p in self.apm.parameters()):
            self.apm._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=gc_func)
        if hasattr(self, "tts") and any(p.requires_grad for p in self.tts.parameters()):
            self.tts.model._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=gc_func)
        self._gradient_checkpointing_enabled = True

    def gradient_checkpointing_disable(self, **kwargs):
        self.llm._set_gradient_checkpointing(enable=False)
        if getattr(self.config, "init_audio", False):
            self.apm._set_gradient_checkpointing(enable=False)
        if hasattr(self, "tts"):
            self.tts.model._set_gradient_checkpointing(enable=False)
        self._gradient_checkpointing_enabled = False
