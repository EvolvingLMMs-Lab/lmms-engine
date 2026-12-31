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

"""Collator for MiniCPM-o 5.5 training batches.

Pads ``input_ids`` / ``labels`` and groups the nested modality structures
expected by the 5.5 model:

- ``pixel_values``: list (batch) of lists of per-image ``[3, ps, np]`` tensors.
- ``tgt_sizes``: list (batch) of ``[n_slices, 2]`` tensors.
- ``image_bound``: list (batch) of ``[n, 2]`` tensors.
- ``audio_features``: ``(n_total_chunks, 80, max_total_frames)`` or ``None``;
  per-sample chunk tensors are piled into one batch rows (the Whisper encoder
  treats every row as an independent audio window).
- ``audio_feature_lens``: list (batch) of 1-D chunk-length tensors.
- ``audio_bounds``: list (batch) of ``[n, 2]`` bound tensors.
- ``speech_turns``: list (batch) of per-sample speech-code turn lists (or []).
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass
class MiniCPMO55Collator:
    processor: object

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if isinstance(instances[0], list):
            instances = [inst for instance in instances for inst in instance]

        batch_size = len(instances)

        # ---- input_ids / labels / attention_mask ----
        pad_id = self.processor.pad_token_id
        input_ids_list = [inst["input_ids"] for inst in instances]
        batched_inputs: Dict = {}
        batched_inputs["input_ids"] = pad_sequence(input_ids_list, batch_first=True, padding_value=pad_id)
        if all("labels" in inst and inst["labels"] is not None for inst in instances):
            batched_inputs["labels"] = pad_sequence(
                [inst["labels"] for inst in instances], batch_first=True, padding_value=-100
            )
        batched_inputs["attention_mask"] = batched_inputs["input_ids"].ne(pad_id).long()

        # ---- nested modality structures ----
        batched_inputs["pixel_values"] = [inst.get("pixel_values") or [] for inst in instances]
        batched_inputs["tgt_sizes"] = [
            torch.as_tensor(inst["tgt_sizes"], dtype=torch.long).reshape(-1, 2)
            if inst.get("tgt_sizes") is not None
            else torch.zeros(0, 2, dtype=torch.long)
            for inst in instances
        ]
        batched_inputs["image_bound"] = [
            torch.as_tensor(inst["image_bound"], dtype=torch.long).reshape(-1, 2)
            if inst.get("image_bound") is not None
            else torch.zeros(0, 2, dtype=torch.long)
            for inst in instances
        ]

        audio_feats: List = []
        audio_lens: List[torch.Tensor] = []
        audio_bounds: List[torch.Tensor] = []
        has_audio = False
        for inst in instances:
            feats = inst.get("audio_features")
            if feats is not None and torch.is_tensor(feats) and feats.numel() > 0:
                has_audio = True
                audio_feats.append(feats)
                audio_lens.append(torch.as_tensor(inst["audio_feature_lens"], dtype=torch.long).reshape(-1))
                audio_bounds.append(
                    torch.as_tensor(inst["audio_bounds"], dtype=torch.long).reshape(-1, 2)
                    if inst.get("audio_bounds") is not None
                    else torch.zeros(0, 2, dtype=torch.long)
                )
            else:
                audio_feats.append(None)
                audio_lens.append(torch.zeros(0, dtype=torch.long))
                audio_bounds.append(torch.zeros(0, 2, dtype=torch.long))

        batched_inputs["audio_feature_lens"] = audio_lens
        batched_inputs["audio_bounds"] = audio_bounds
        if has_audio:
            max_t = max(feats.shape[-1] for feats in audio_feats if feats is not None)
            rows = []
            for feats in audio_feats:
                if feats is None:
                    continue
                pad = torch.zeros((feats.shape[0], feats.shape[1], max_t - feats.shape[-1]), dtype=feats.dtype)
                rows.append(torch.cat([feats, pad], dim=-1))
            batched_inputs["audio_features"] = torch.cat(rows, dim=0)
        else:
            batched_inputs["audio_features"] = None

        # ---- TTS teacher-forcing targets ----
        if any("speech_turns" in inst for inst in instances):
            batched_inputs["speech_turns"] = [inst.get("speech_turns") or [] for inst in instances]

        return batched_inputs
