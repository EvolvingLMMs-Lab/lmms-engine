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

"""MiniCPM-o 5.5 simplex (turn-based) iterable dataset.

Samples are OpenAI-style messages (same layout as the 4.5 integration):

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "img.jpg"}},
    {"type": "audio_url", "audio_url": {"url": "speech.wav"}},
    {"type": "video_url", "video_url": {"url": "clip.mp4",
                                        "video_start": 0, "video_end": 30,
                                        "video_audio": true}},
    {"type": "text", "text": "Describe what you see and hear."}]},
  {"role": "assistant", "content": [{"type": "text", "text": "It shows ..."}]}]}
```

A video is expanded into single-slice frames (one ``<image>`` marker each);
with ``video_audio: true`` each frame also carries its aligned audio segment
(omni audio+video joint training).
"""

import json
import os
from typing import Dict, List, Optional

import av
import librosa
import numpy as np
import torch
from datasets import Dataset as HFDataset
from PIL import Image

from lmms_engine.datasets.iterable.multimodal_iterable_dataset import (
    MultiModalIterableDataset,
)
from lmms_engine.mapping_func import register_dataset


@register_dataset("minicpmo55_iterable")
class MiniCPMO55IterableDataset(MultiModalIterableDataset):
    """Simplex (turn-based) dataset for MiniCPM-o 5.5."""

    def _build_from_config(self):
        super()._build_from_config()
        if not isinstance(self.data_list, HFDataset):
            self.data_list = HFDataset.from_list(self.data_list)
            if not hasattr(self, "data_folder") or self.data_folder is None:
                self.data_folder = [None] * len(self.data_list)

    def load_from_json(self, data, data_folder=None) -> Dict[str, torch.Tensor]:
        if data_folder is None:
            dataset_dir = os.path.dirname(os.path.abspath(self.config.dataset_path or ""))
            data_folder = dataset_dir or None

        messages = data["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)

        images: List[Image.Image] = []
        audios: List[np.ndarray] = []
        has_video = False
        hf_messages: List[Dict] = []

        for message in messages:
            parts = []
            for content in message.get("content", []):
                content_type = content.get("type")
                if content_type == "image_url":
                    images.append(self.load_image(content["image_url"]["url"], data_folder=data_folder))
                    parts.append({"type": "image"})
                elif content_type == "audio_url":
                    audios.append(
                        self.load_audio(
                            content["audio_url"]["url"],
                            sr=self.processor.sampling_rate,
                            data_folder=data_folder,
                        )
                    )
                    parts.append({"type": "audio"})
                elif content_type == "video_url":
                    video = content["video_url"]
                    video_url = video["url"]
                    video_path = os.path.join(data_folder, video_url) if data_folder else video_url
                    with_audio = bool(video.get("video_audio", data.get("video_audio", False)))
                    frames, segments = self._load_video_with_audio(
                        video_path,
                        fps=self.config.fps,
                        use_audio=with_audio,
                        video_start=video.get("video_start"),
                        video_end=video.get("video_end"),
                    )
                    has_video = True
                    for i, frame in enumerate(frames):
                        images.append(frame)
                        parts.append({"type": "image"})
                        if segments is not None:
                            audios.append(segments[i])
                            parts.append({"type": "audio"})
                elif content_type == "text":
                    parts.append({"type": "text", "text": content.get("text", "")})
            hf_messages.append({"role": message["role"], "content": parts})

        return self.processor.process(
            images=images or None,
            hf_messages=hf_messages,
            audios=audios or None,
            sampling_rate=self.processor.sampling_rate,
            video=has_video,
        )

    # ------------------------------------------------------------------
    # Video decoding
    # ------------------------------------------------------------------

    def _load_video_with_audio(
        self,
        video_path: str,
        fps: Optional[float] = None,
        use_audio: bool = True,
        video_start: Optional[float] = None,
        video_end: Optional[float] = None,
    ):
        """Decode a video into uniformly-sampled frames plus aligned audio segments."""
        with av.open(video_path) as container:
            video_stream = container.streams.video[0]
            native_fps = float(video_stream.average_rate)
            target_fps = min(fps or native_fps, 10.0)
            start = float(video_start or 0.0)
            end = float(video_end) if video_end is not None else float("inf")

            frames = []
            frame_period = 1.0 / target_fps
            next_t = start
            for frame in container.decode(video_stream):
                t = float(frame.pts * frame.time_base)
                if t < start:
                    continue
                if t > end:
                    break
                if t + 1e-6 >= next_t:
                    frames.append(frame.to_image())
                    next_t += frame_period

            audio = (
                self._extract_audio(container, start=start, end=None if end == float("inf") else end)
                if use_audio
                else None
            )

        if not frames:
            return [], None

        segments = None
        if audio is not None and len(audio) > 0:
            # Align one audio segment per sampled frame (the omni per-unit layout).
            n = len(frames)
            edges = [int(round(i * len(audio) / n)) for i in range(n + 1)]
            segments = [audio[edges[i] : edges[i + 1]] for i in range(n)]
        return frames, segments

    @staticmethod
    def _extract_audio(container, start: float = 0.0, end: Optional[float] = None) -> Optional[np.ndarray]:
        if not container.streams.audio:
            return None
        chunks = []
        for frame in container.decode(container.streams.audio[0]):
            t = float(frame.pts * frame.time_base)
            if t < start:
                continue
            if end is not None and t > end:
                break
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            chunks.append(arr)
        if not chunks:
            return None
        audio = np.concatenate(chunks).astype(np.float32)
        if np.abs(audio).max() > 1.0:
            audio = audio / 32768.0
        sr = int(container.streams.audio[0].rate)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        return audio

    def get_collator(self):
        from lmms_engine.datasets.collator.minicpmo55_collator import MiniCPMO55Collator

        return MiniCPMO55Collator(self.processor)
