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

"""MiniCPM-o 5.5 data processor (simplex SFT).

Wraps the vendored 5.5 ``MiniCPMOProcessor`` and produces the per-sample
dictionary consumed by :class:`MiniCPMO55ForTraining`:

``input_ids`` / ``labels`` plus the modality fields the model's
``get_vllm_embedding`` / ``get_omni_embedding`` expect
(``pixel_values``, ``tgt_sizes``, ``image_bound``, ``audio_features``,
``audio_feature_lens``, ``audio_bounds``).

Labels follow the official chat template: only the assistant answer span and
its ``<|im_end|>`` are supervised; everything before
``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`` is masked.

Duplex / agent timeline records are compiled by
:mod:`lmms_engine.datasets.processor.minicpmo55_timeline`.
"""

import json
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL.Image import Image

from lmms_engine.datasets.processor.config import ProcessorConfig
from lmms_engine.mapping_func import register_processor
from lmms_engine.models.minicpmo55.processing_minicpmo import (
    MiniCPMAAudioProcessor,
    MiniCPMOProcessor,
    MiniCPMVImageProcessor,
)
from lmms_engine.models.minicpmo55.tokenization_minicpmo_fast import (
    MiniCPMOTokenizerFast,
)

SIMPLEX_SYSTEM_MESSAGE = "You are a helpful assistant."

# Markers as the 5.5 chat template renders them for media input parts.
IMAGE_MARKER = "(<image>./</image>)"
AUDIO_MARKER = "<audio>./</audio>"
# Start of a supervised assistant answer inside the non-thinking template.
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@register_processor("minicpmo55")
class MiniCPMO55DataProcessor:
    """Data processor for MiniCPM-o 5.5 simplex SFT."""

    def __init__(self, config: ProcessorConfig) -> None:
        self.config = config
        extra = config.extra_kwargs or {}
        # Maximum slice count for high-resolution images (5.5 default is 9).
        self.max_slice_nums = extra.get("max_slice_nums", 9)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self):
        name = self.config.processor_name
        image_processor = MiniCPMVImageProcessor.from_pretrained(name)
        audio_processor = MiniCPMAAudioProcessor.from_pretrained(name)
        tokenizer = MiniCPMOTokenizerFast.from_pretrained(name)
        self.processor = MiniCPMOProcessor(
            image_processor=image_processor,
            audio_processor=audio_processor,
            tokenizer=tokenizer,
        )

    def save_pretrained(self, save_directory: str):
        if not hasattr(self, "processor"):
            raise ValueError("Processor has not been built yet. Call build() first.")
        self.processor.save_pretrained(save_directory)

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def sampling_rate(self):
        return self.processor.audio_processor.sampling_rate

    @property
    def pad_token_id(self):
        pad_id = self.tokenizer.pad_token_id
        return pad_id if pad_id is not None else self.tokenizer.eos_token_id

    # ------------------------------------------------------------------
    # Simplex processing
    # ------------------------------------------------------------------

    def process(
        self,
        images: Optional[List[Image]] = None,
        hf_messages: Optional[List[Dict]] = None,
        audios: Optional[List[np.ndarray]] = None,
        sampling_rate: Optional[int] = None,
        system_message: str = SIMPLEX_SYSTEM_MESSAGE,
        add_system_prompt: bool = True,
        video: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Build the training inputs for one turn-based conversation.

        Args:
            images: list of PIL images, ordered by appearance in the text.
            hf_messages: HF-format messages (``convert_open_to_hf`` output).
            audios: list of 16 kHz mono waveforms, ordered by appearance.
            video: whether the sample contains video frames (single-slice
                images, no image-id prefix).
        """
        messages: List[Dict] = []
        if add_system_prompt and hf_messages and hf_messages[0]["role"] != "system":
            messages.append({"role": "system", "content": system_message})

        for message in hf_messages or []:
            content = message.get("content", [])
            if isinstance(content, str):
                text = content
            else:
                parts = []
                for item in content:
                    item_type = item.get("type")
                    if item_type == "image":
                        parts.append(IMAGE_MARKER)
                    elif item_type == "audio":
                        parts.append(AUDIO_MARKER)
                    elif item_type == "text":
                        parts.append(item.get("text", ""))
                text = "".join(parts)
            messages.append({"role": message["role"], "content": text.strip()})

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            use_tts_template=False,
        )

        batch = self.processor(
            text=text,
            images=images or None,
            audios=audios or None,
            max_slice_nums=1 if video else self.max_slice_nums,
            use_image_id=not video,
            downsample_mode="16x",
            sampling_rate=sampling_rate or self.sampling_rate,
            return_tensors="pt",
        )
        ids = batch["input_ids"][0].long()
        labels = self._assistant_labels(ids, messages)

        audio_feature_lens = torch.zeros(0, dtype=torch.long)
        if audios:
            lens = batch["audio_feature_lens"][0]
            audio_feature_lens = torch.as_tensor(lens, dtype=torch.long)

        result = {
            "input_ids": ids,
            "labels": labels,
            "pixel_values": batch["pixel_values"][0],
            "tgt_sizes": torch.as_tensor(batch["tgt_sizes"][0], dtype=torch.long).reshape(-1, 2),
            "image_bound": torch.as_tensor(batch["image_bound"][0], dtype=torch.long).reshape(-1, 2),
            "audio_features": batch["audio_features"] if audios else None,
            "audio_feature_lens": audio_feature_lens,
            "audio_bounds": torch.as_tensor(batch["audio_bounds"][0], dtype=torch.long).reshape(-1, 2),
        }
        return result

    def _assistant_labels(self, ids: torch.Tensor, messages: List[Dict]) -> torch.Tensor:
        """Supervise the assistant contents (and their EOS) only."""
        prefix = self.tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
        starts = (ids == prefix[0]).nonzero(as_tuple=True)[0].tolist()
        if len(starts) != len(messages):
            raise ValueError(
                f"chat template role boundaries changed: {len(starts)} message starts for {len(messages)} messages"
            )
        labels = torch.full_like(ids, -100)
        for i, (pos, message) in enumerate(zip(starts, messages)):
            if message["role"] != "assistant":
                continue
            start = pos + len(prefix)
            answer = self.tokenizer.encode(message["content"], add_special_tokens=False) + [self.tokenizer.eos_token_id]
            end = start + len(answer)
            if end > len(ids) or ids[pos:start].tolist() != prefix:
                raise ValueError("assistant prompt does not match the rendered template")
            labels[start:end] = ids[start:end]
        return labels
