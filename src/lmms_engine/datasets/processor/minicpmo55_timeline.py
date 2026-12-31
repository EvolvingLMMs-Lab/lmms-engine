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

"""Compile MiniCPM-o 5.5 duplex / agent timelines into expanded records.

A timeline row describes a full-duplex session in whole one-second units::

    {"id": "example", "system": "...", "tools": [...],
     "audio": "user.wav", "reference_audio": "ref.wav",
     "frames": ["f0.jpg", ...],
     "events": [
        {"time": 0, "type": "listen"},
        {"time": 1, "type": "tool_call", "name": "clock", "call_id": "c1", "arguments": {}},
        {"time": 2, "type": "tool_return", "call_id": "c1", "text": {"hour": 3}},
        {"time": 2, "type": "listen"},
        {"time": 3, "type": "speak", "text": "...", "codes": [..]},
        {"time": 4, "type": "interrupt"}, {"time": 4, "type": "listen"}]}

``events`` covers the four supervision modes of the 5.5 slot protocol:

- ``listen`` / ``speak`` (with optional ``codes`` for TTS teacher forcing),
- ``tool_call`` / ``tool_return`` (agent tool use),
- ``interrupt`` + ``reference_audio`` (external interruption / voice reference),
- ``no_action`` as the default slot when nothing else is requested.

The compiler builds the expanded ``input_ids`` / ``labels`` and modality spans
of the O5 slot protocol; the vocabulary ids are those of the 5.5 tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

### Audio EOS id appended to 25 Hz codec targets (vocabulary is 0..6560).
AUDIO_EOS = 6561

# Special control tokens of the 5.5 tokenizer used by the slot protocol.
UNIT_OPEN = 248094
UNIT_CLOSE = 248095
IMAGE_OPEN = 248078
IMAGE_CLOSE = 248079
IMAGE_TOKEN = 248077
SLICE_OPEN = 248144
SLICE_CLOSE = 248145
AUDIO_OPEN = 248146
AUDIO_CLOSE = 248147
REF_AUDIO_OPEN = 248070
REF_AUDIO_CLOSE = 248071
AUDIO_TOKEN = 248096
EVENT_OPEN = 248148
EVENT_CLOSE = 248149
TOOL_CALL_OPEN = 248058
TOOL_CALL_CLOSE = 248059
TOOL_CALL_END = 248164
TOOL_RESP_OPEN = 248150
TOOL_RESP_CLOSE = 248151
TOOL_RESP_ID_OPEN = 248152
TOOL_RESP_ID_CLOSE = 248153
TOOL_RESP_TAG = 248154
TOOL_RESP_BODY_OPEN = 248066
TOOL_RESP_BODY_CLOSE = 248067
INTERRUPT_OPEN = 248157
INTERRUPT_CLOSE = 248158
SLOT_OPEN = 248159
SLOT_MID = 248160
SLOT_SEP = 248161
SLOT_CLOSE = 248162
LISTEN = 248102
SPEAK = 248103
SPEAK_SEP = 248143
SPEAK_END = 248114
NO_ACTION = 248163
IM_START = 248045
IM_END = 248046


class TimelineError(ValueError):
    """The timeline can not be compiled without changing the supervision."""


def schedule(events: List[dict], count: int) -> List[Dict[str, list]]:
    """Assign timeline events to whole one-second units."""
    if not isinstance(events, list):
        raise TimelineError("events must be a list")
    units: List[Dict[str, list]] = [
        dict(listen=[], speak=[], tool_call=[], tool_return=[], interrupt=[], no_action=[]) for _ in range(count)
    ]
    previous = -1
    fields = {
        "listen": set(),
        "speak": {"text", "codes"},
        "interrupt": set(),
        "no_action": set(),
        "tool_call": {"name", "arguments", "call_id"},
        "tool_return": {"text", "call_id"},
    }
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            raise TimelineError("invalid timeline event")
        kind = event["type"]
        time = event.get("time")
        if kind not in fields or set(event) - fields[kind] - {"time", "type"}:
            raise TimelineError(f"unknown timeline event kind/field: {kind}")
        if type(time) not in (float, int) or not 0 <= time < count or time != int(time) or time < previous:
            raise TimelineError("event times must be ordered whole seconds inside the user audio")
        units[int(time)][kind].append(event)
        previous = time
    for i, unit in enumerate(units):
        if len(unit["listen"]) + len(unit["speak"]) != 1:
            raise TimelineError(f"unit {i} needs exactly one listen or speak")
        if len(unit["tool_call"]) + len(unit["no_action"]) > 1 or len(unit["interrupt"]) > 1:
            raise TimelineError(f"unit {i} has conflicting events")
        if unit["interrupt"] and not unit["listen"]:
            raise TimelineError("interrupt requires a listen decision")
    return units


def _read_audio(path: Path) -> np.ndarray:
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if rate != 16000:
        import librosa

        samples = librosa.resample(samples, orig_sr=rate, target_sr=16000)
    return samples


class TimelineCompiler:
    """Compile a raw timeline row into the expanded 5.5 training record."""

    def __init__(self, processor):
        from lmms_engine.models.minicpmo55 import fc_protocol

        self.processor = processor
        self.fc = fc_protocol
        self.tokenizer = fc_protocol.O5OrdinaryTokenizer(processor.tokenizer)
        self.serializer = fc_protocol.get_o5_tool_serializer("minicpm4_xml")

    # ------------------------------------------------------------------
    # Media loading
    # ------------------------------------------------------------------

    def _load(self, row: Dict, root: Path):
        frames: List[Image.Image] = []
        if "video" in row:
            if "audio" in row or "frames" in row:
                raise TimelineError("use video with its audio, or audio plus optional frames")
            frames, pieces = self._decode_video(root / row["video"])
        else:
            wave = _read_audio((root / row["audio"]).resolve())
            pieces = [wave[i : i + 16000] for i in range(0, len(wave), 16000)]
            if any(len(p) != 16000 for p in pieces):
                raise TimelineError("trim or pad user audio to whole one-second units before conversion")
            for file in row.get("frames", []):
                with Image.open((root / file).resolve()) as image:
                    frames.append(image.convert("RGB"))
        if not len(pieces) or (len(frames) and len(frames) != len(pieces)):
            raise TimelineError("expected one frame per audio unit")

        ref = row.get("reference_audio")
        waves = ([_read_audio((root / ref).resolve())] if ref is not None else []) + list(pieces)
        mels = [
            self.processor.audio_processor(
                [np.asarray(w, dtype=np.float32)], sampling_rate=16000, padding="longest", return_tensors="pt"
            )["input_features"][0]
            for w in waves
        ]
        pixels, sizes = [], torch.empty(0, 2, dtype=torch.long)
        if len(frames):
            vision = self.processor.image_processor(frames, max_slice_nums=1, return_tensors="pt")
            pixels, sizes = vision["pixel_values"][0], torch.tensor(vision["tgt_sizes"][0], dtype=torch.long)
            if len(pixels) != len(frames):
                raise TimelineError("this format supports single-slice frames")
        return mels, pixels, sizes, len(pieces)

    @staticmethod
    def _decode_video(path: Path):
        import av
        import librosa

        container = av.open(str(path))
        try:
            video_stream = container.streams.video[0]
            frames = [frame.to_image() for frame in container.decode(video_stream)]
            audio = None
            if container.streams.audio:
                chunks = []
                for frame in container.decode(container.streams.audio[0]):
                    arr = frame.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr.mean(axis=0)
                    chunks.append(arr)
                if chunks:
                    audio = np.concatenate(chunks).astype(np.float32)
                    if np.abs(audio).max() > 1.0:
                        audio = audio / 32768.0
                    sr = int(container.streams.audio[0].rate)
                    if sr != 16000:
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        finally:
            container.close()
        if audio is None:
            audio = np.zeros(len(frames) * 16000, dtype=np.float32)
        pieces = [audio[i * 16000 : (i + 1) * 16000] for i in range(len(frames))]
        if any(len(p) != 16000 for p in pieces):
            raise TimelineError("video audio must cover whole one-second units")
        return frames, pieces

    # ------------------------------------------------------------------
    # Compile
    # ------------------------------------------------------------------

    def compile(
        self,
        row: Dict,
        root: Optional[Path] = None,
        *,
        speech: bool = False,
        video_speech: bool = False,
        max_length: int = 8192,
    ) -> Dict:
        root = Path(root or ".")
        if set(row) - {"id", "system", "tools", "events", "audio", "reference_audio", "frames", "video"}:
            raise TimelineError("unknown timeline field")
        mels, pixels, sizes, count = self._load(row, root)
        units = schedule(row.get("events", []), count)
        enable_speech = video_speech if len(pixels) else speech
        lengths = torch.tensor([m.shape[-1] for m in mels])
        ids: List[int] = []
        labels: List[int] = []
        events: List[dict] = []
        ab: List[List[int]] = []
        ib: List[List[int]] = []
        turns: List[dict] = []
        pending: Dict[str, str] = {}
        called = set()
        handshake: List[str] = []
        text = self.tokenizer.encode_ordinary

        def add(tokens, train=False, kind=None, **extra):
            start = len(ids)
            ids.extend(tokens)
            labels.extend(tokens if train else [-100] * len(tokens))
            if kind:
                events.append(dict(type=kind, start=start, end=len(ids), **extra))
            return start

        def audio(ref=False):
            width = (int(lengths[len(ab)]) + 1) // 10
            add([REF_AUDIO_OPEN if ref else AUDIO_OPEN])
            start = add([AUDIO_TOKEN] * width, kind="reference_audio" if ref else None)
            ab.append([start, len(ids)])
            add([REF_AUDIO_CLOSE if ref else AUDIO_CLOSE])

        add([IM_START, *text("system\n"), *text(row.get("system", ""))])
        if row.get("reference_audio") is not None:
            audio(True)
        tools = self.fc.parse_and_validate_tools(row.get("tools", []))
        definitions = {tool.function.name: tool for tool in tools}
        if len(definitions) != len(tools):
            raise TimelineError("tool names must be unique")
        if tools:
            block = self.serializer.render_tool_system_block(tools)
            for part in (block.preamble, block.definitions, block.guidelines):
                add(text(part))
        add([IM_END])

        for n, unit in enumerate(units):
            add([UNIT_OPEN])
            if len(pixels):
                add([SLICE_OPEN, IMAGE_OPEN])
                start = add([IMAGE_TOKEN] * (int(sizes[n].prod()) // 16))
                ib.append([start, len(ids)])
                add([IMAGE_CLOSE, SLICE_CLOSE])
            audio()
            if handshake or unit["tool_return"] or unit["interrupt"]:
                add([EVENT_OPEN])
                for ident in handshake:
                    add(
                        [
                            TOOL_RESP_OPEN,
                            TOOL_RESP_ID_OPEN,
                            *text(ident),
                            TOOL_RESP_ID_CLOSE,
                            TOOL_RESP_TAG,
                            TOOL_RESP_CLOSE,
                        ]
                    )
                handshake.clear()
                for result in unit["tool_return"]:
                    ident = result["call_id"]
                    if ident not in pending:
                        raise TimelineError("a tool return needs an earlier unresolved call")
                    payload = self.fc.normalize_tool_response_content(result["text"])
                    add(
                        [
                            TOOL_RESP_OPEN,
                            TOOL_RESP_ID_OPEN,
                            *text(ident),
                            TOOL_RESP_ID_CLOSE,
                            TOOL_RESP_BODY_OPEN,
                            *text(payload),
                            TOOL_RESP_BODY_CLOSE,
                            TOOL_RESP_CLOSE,
                        ],
                        kind="tool_return",
                        name=pending.pop(ident),
                    )
                if unit["interrupt"]:
                    add([INTERRUPT_OPEN, *text("interrupt"), INTERRUPT_CLOSE], kind="interrupt")
                add([EVENT_CLOSE])
            add([SLOT_OPEN])
            if unit["listen"]:
                add([LISTEN], True, "listen")
            else:
                event = unit["speak"][0]
                words = text(event["text"])
                if not words:
                    raise TimelineError("empty spoken text")
                pos = add([SPEAK, *words, SPEAK_SEP, SPEAK_END], True, "speak")
                if enable_speech:
                    turns.append(self._speech(event, pos + 1, len(words) + 1))
            add([SLOT_MID, SLOT_SEP])
            if unit["tool_call"]:
                call = unit["tool_call"][0]
                ident, name = call["call_id"], call["name"]
                if not isinstance(ident, str) or not ident or ident in called or name not in definitions:
                    raise TimelineError("expected a unique call_id and a declared tool")
                request = self.fc.OpenAIToolCall(id=ident, function={"name": name, "arguments": call["arguments"]})
                payload = self.serializer.serialize_tool_call(request, definition=definitions[name])
                add([TOOL_CALL_OPEN, *text(payload), TOOL_CALL_CLOSE, TOOL_CALL_END], True, "tool_call", name=name)
                called.add(ident)
                pending[ident] = name
                handshake.append(ident)
            else:
                add([NO_ACTION], True, "no_action")
            add([SLOT_CLOSE, UNIT_CLOSE])

        if pending:
            raise TimelineError("all tool calls need a later return in this format")
        if len(ids) > max_length:
            raise TimelineError(f"expanded length {len(ids)} exceeds max_length {max_length}")

        labels_t = torch.tensor(labels, dtype=torch.long)
        record = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": labels_t,
            "pixel_values": list(pixels),
            "tgt_sizes": sizes,
            "audio_bounds": torch.tensor(ab, dtype=torch.long).reshape(-1, 2),
            "image_bounds": torch.tensor(ib, dtype=torch.long).reshape(-1, 2),
            "events": events,
            "audio_features": pad_sequence([m.T for m in mels], batch_first=True).transpose(1, 2),
            "audio_feature_lens": lengths,
        }
        if enable_speech:
            record["speech_turns"] = turns
        return record

    @staticmethod
    def _speech(event: dict, start: int, size: int) -> dict:
        if "waves" in event or "waveform" in event:
            raise TimelineError("this pipeline expects precomputed 25 Hz codec codes (no s3tokenizer)")
        if "codes" not in event:
            raise TimelineError("speech supervision needs `codes` for every speak event")
        codes = event["codes"]
        if (
            not isinstance(codes, list)
            or not 1 <= len(codes) <= 25
            or any(type(c) is not int or not 0 <= c < AUDIO_EOS for c in codes)
        ):
            raise TimelineError("provide 1 to 25 speech codes without EOS")
        pos = torch.arange(start, start + size)
        return {
            "positions": pos,
            "sizes": [size],
            "times": [1.0],
            "first": True,
            "codes": torch.tensor([*codes, AUDIO_EOS], dtype=torch.long),
        }
