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

"""MiniCPM-o 5.5 duplex / agent timeline iterable dataset.

One JSONL row describes a whole session (see
:mod:`lmms_engine.datasets.processor.minicpmo55_timeline`).  The compiler
expands it into the O5 slot protocol: listen / speak decisions, tool calls and
returns, interruptions, reference audio and optional TTS teacher-forcing
targets (``speech`` for audio rows, ``video_speech`` for rows with frames).

Rows carry free-form nested JSON (tool schemas, call arguments), so they are
kept as JSON strings in the index and decoded per sample instead of going
through HF ``datasets`` struct inference.
"""

import json
import os
import random
from pathlib import Path
from typing import Dict

import torch
from datasets import Dataset as HFDataset

from lmms_engine.datasets.iterable.multimodal_iterable_dataset import (
    MultiModalIterableDataset,
)
from lmms_engine.mapping_func import register_dataset
from lmms_engine.utils import DataUtilities


@register_dataset("minicpmo55_timeline_iterable")
class MiniCPMO55TimelineIterableDataset(MultiModalIterableDataset):
    """Duplex / agent timeline dataset for MiniCPM-o 5.5."""

    def _build_from_config(self):
        if self.config.dataset_format == "yaml":
            entries = self.config.datasets or []
        elif self.config.dataset_format in ("json", "jsonl"):
            entries = [
                {
                    "path": self.config.dataset_path,
                    "data_type": self.config.dataset_format,
                    "data_folder": None,
                }
            ]
        else:
            raise NotImplementedError(f"Unsupported dataset format: {self.config.dataset_format}")

        rows, folders = [], []
        for entry in entries:
            path = entry.get("path")
            data_type = entry.get("data_type", "jsonl")
            loader = DataUtilities.load_json if data_type == "json" else DataUtilities.load_jsonlines
            loaded = loader(path)
            rows.extend(loaded)
            folders.extend([entry.get("data_folder")] * len(loaded))

        self.data_list = HFDataset.from_dict({"row": [json.dumps(row) for row in rows]})
        self.data_folder = folders
        if self.config.shuffle:
            data_index = list(range(len(rows)))
            random.seed(self.config.data_seed)
            random.shuffle(data_index)
            self.data_list = self.data_list.select(data_index)
            self.data_folder = [folders[i] for i in data_index]

        extra = self.config.extra_kwargs or {}
        self.speech = bool(extra.get("speech", False))
        self.video_speech = bool(extra.get("video_speech", False))
        self.max_length = int(extra.get("max_length", 8192))
        self.compiler = None

    def build(self):
        super().build()
        from lmms_engine.datasets.processor.minicpmo55_timeline import TimelineCompiler

        self.compiler = TimelineCompiler(self.processor.processor)

    def load_from_json(self, data, data_folder=None) -> Dict[str, torch.Tensor]:
        if data_folder is None:
            dataset_dir = os.path.dirname(os.path.abspath(self.config.dataset_path or ""))
            data_folder = dataset_dir or None
        root = Path(data_folder) if data_folder else Path(".")
        if isinstance(data, dict) and set(data) == {"row"}:
            data = json.loads(data["row"])

        record = self.compiler.compile(
            data,
            root,
            speech=self.speech,
            video_speech=self.video_speech,
            max_length=self.max_length,
        )
        sample = {
            "input_ids": record["input_ids"],
            "labels": record["labels"],
            "pixel_values": record["pixel_values"],
            "tgt_sizes": record["tgt_sizes"],
            "image_bound": record["image_bounds"],
            "audio_features": record["audio_features"],
            "audio_feature_lens": record["audio_feature_lens"],
            "audio_bounds": record["audio_bounds"],
        }
        if "speech_turns" in record:
            sample["speech_turns"] = record["speech_turns"]
        return sample

    def get_collator(self):
        from lmms_engine.datasets.collator.minicpmo55_collator import MiniCPMO55Collator

        return MiniCPMO55Collator(self.processor)
