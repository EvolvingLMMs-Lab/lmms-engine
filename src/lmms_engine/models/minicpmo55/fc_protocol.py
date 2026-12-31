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
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Iterable,
    Literal,
    Optional,
    Protocol,
    TypeAlias,
    TypedDict,
    Union,
)

from pydantic import BaseModel, ConfigDict, Field, field_serializer

if TYPE_CHECKING:
    import torch

O5_AUDIO_SAMPLE_RATE = 16_000


class O5SpecialTokenKey(str, Enum):
    """Semantic key of a duplex protocol special token."""

    IM_START = "im_start"
    IM_END = "im_end"
    AUDIO_START = "audio_start"
    AUDIO_END = "audio_end"
    UNIT_START = "unit_start"
    UNIT_END = "unit_end"
    USER_VIDEO_SLOT_START = "user_video_slot_start"
    USER_VIDEO_SLOT_END = "user_video_slot_end"
    IMAGE_START = "image_start"
    IMAGE_PLACEHOLDER = "image_placeholder"
    IMAGE_END = "image_end"
    SLICE_START = "slice_start"
    SLICE_END = "slice_end"
    USER_AUDIO_SLOT_START = "user_audio_slot_start"
    AUDIO_PLACEHOLDER = "audio_placeholder"
    USER_AUDIO_SLOT_END = "user_audio_slot_end"
    INPUT_EVENT_SLOT_START = "input_event_slot_start"
    INPUT_EVENT_SLOT_END = "input_event_slot_end"
    TOOL_RESPONSE_START = "tool_response_start"
    TOOL_RESPONSE_END = "tool_response_end"
    TOOL_RESPONSE_EVENT_START = "tool_response_event_start"
    TOOL_RESPONSE_EVENT_END = "tool_response_event_end"
    STANDALONE_EVENT_START = "standalone_event_start"
    STANDALONE_EVENT_END = "standalone_event_end"
    TOOL_CALL_ID_START = "tool_call_id_start"
    TOOL_CALL_ID_END = "tool_call_id_end"
    TOOL_STARTED = "tool_started"
    EVENT_BUDGET_REACHED = "event_budget_reached"
    TOOL_RESPONSE_STREAMING = "tool_response_streaming"
    AI_SPOKEN_SLOT_START = "ai_spoken_slot_start"
    AI_SPOKEN_SLOT_END = "ai_spoken_slot_end"
    LISTEN = "listen"
    SPEAK = "speak"
    SPOKEN_SLOT_EOS = "spoken_slot_eos"
    SPOKEN_TURN_EOS = "spoken_turn_eos"
    TTS_PAD = "tts_pad"
    AI_NON_SPOKEN_SLOT_START = "ai_non_spoken_slot_start"
    AI_NON_SPOKEN_SLOT_END = "ai_non_spoken_slot_end"
    NO_ACTION = "no_action"
    THINK_START = "think_start"
    THINK_END = "think_end"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_END = "tool_call_end"
    NON_SPOKEN_EOS = "non_spoken_eos"
    NON_SPOKEN_BUDGET_REACHED = "non_spoken_budget_reached"
    NON_SPOKEN_HOLD = "non_spoken_hold"
    NON_SPOKEN_ABORT = "non_spoken_abort"


# Protocol display names that differ from the tokenizer's raw added-token content.
_CONTROL_DISPLAY_RENAMES: dict[int, str] = {
    248077: "<|image_placeholder|>",
    248096: "<|audio_placeholder|>",
    248114: "<|spoken_slot_eos|>",
    248143: "<|spoken_turn_eos|>",
}


def _control_display_by_id(hf_tokenizer: Any) -> dict[int, str]:
    """Build the 124-id control-token display table from the HF tokenizer added vocab."""
    raw = getattr(hf_tokenizer, "get_added_vocab", None)
    added_vocab = raw() if callable(raw) else {}
    display_by_id = {int(token_id): name for name, token_id in added_vocab.items()}
    display_by_id.update(_CONTROL_DISPLAY_RENAMES)
    return display_by_id


def _special_token_entry(
    key: str, display_by_id: dict[int, str], id_by_display: dict[str, int]
) -> tuple[int, str] | None:
    """Resolve one semantic key to (token_id, display_name) by naming convention."""
    if key.endswith("_start"):
        stem = key[: -len("_start")]
        candidates = (f"<|{stem}|>", f"<{stem}>", f"<|{key}|>")
    elif key.endswith("_end"):
        stem = key[: -len("_end")]
        candidates = (f"</{stem}>", f"<|{stem}|>", f"<|{key}|>")
    else:
        candidates = (f"<|{key}|>", f"<{key}>")
    for display in candidates:
        token_id = id_by_display.get(display)
        if token_id is not None and display_by_id.get(token_id) == display:
            return token_id, display
    return None


class O5TokenInfo(BaseModel):
    """Per-token protocol card for the O5 tokenizer target."""

    model_config = ConfigDict(extra="forbid")

    target: str
    token_id: int
    token_text: str
    semantic_key: str | None = None


class O5ResolvedSpecialToken(BaseModel):
    """A special token bound to its fixed id and display name."""

    key: O5SpecialTokenKey
    token_id: int
    display_name: str


class O5SpecialTokenRegistry:
    """Fixed-id special token registry for the O5 duplex protocol."""

    def __init__(
        self,
        tokens: dict[O5SpecialTokenKey, O5ResolvedSpecialToken],
        target: str = "o5",
    ) -> None:
        self.target = target
        self.tokens = tokens

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "O5SpecialTokenRegistry":
        target = tokenizer.target
        tokens: dict[O5SpecialTokenKey, O5ResolvedSpecialToken] = {}
        missing: list[str] = []
        for key in O5SpecialTokenKey:
            entry = tokenizer.special_token_entry(key)
            if entry is None:
                missing.append(key.value)
                continue
            token_id, display_name = entry
            tokens[key] = O5ResolvedSpecialToken(key=key, token_id=token_id, display_name=display_name)
        if missing:
            raise NotImplementedError(
                f"tokenizer target={target} is missing required duplex special tokens: " + ", ".join(missing)
            )
        return cls(tokens, target=target)

    def get(self, key: O5SpecialTokenKey) -> O5ResolvedSpecialToken:
        if key not in self.tokens:
            raise KeyError(f"special token registry does not contain key: {key.value}")
        return self.tokens[key]


class PayloadSpecialTokenLiteralError(ValueError):
    """Payload text contains a registered special token literal that cannot be ordinary-encoded."""


class TokenizerToken(BaseModel):
    """One ordinary payload token with its character offsets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token_id: int
    start_char: int
    end_char: int


def _strip_protocol_added_tokens(hf_tokenizer: Any) -> Any:
    """Return ``hf_tokenizer`` with only the ``<|endoftext|>`` added token kept."""
    backend = getattr(hf_tokenizer, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return hf_tokenizer
    try:
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast
    except Exception:
        return hf_tokenizer
    raw = json.loads(backend.to_str())
    added = raw.get("added_tokens") or []
    kept = [t for t in added if t.get("content") == "<|endoftext|>"]
    if len(kept) == len(added):
        return hf_tokenizer
    raw["added_tokens"] = kept
    try:
        backend = Tokenizer.from_str(json.dumps(raw, ensure_ascii=False))
        fast = PreTrainedTokenizerFast(tokenizer_object=backend)
        if "<|endoftext|>" in fast.get_added_vocab():
            return fast
    except Exception:
        return hf_tokenizer
    return hf_tokenizer


class O5OrdinaryTokenizer:
    """Ordinary-text tokenizer facade over the model's HF tokenizer.

    Ordinary encoding must never emit a protocol control token id: payload text that
    hits such a literal is rejected instead of being injected as a special token.
    """

    def __init__(self, hf_tokenizer: Any) -> None:
        self.target = "o5"
        self.name_or_path = getattr(hf_tokenizer, "name_or_path", "o5")
        self._control_display_by_id = _control_display_by_id(hf_tokenizer)
        self._hf = _strip_protocol_added_tokens(hf_tokenizer)
        added = getattr(self._hf, "get_added_vocab", None)
        added_vocab = added() if callable(added) else {}
        self._added_ids = {int(v) for v in added_vocab.values()}
        self._control_id_by_display = {display: token_id for token_id, display in self._control_display_by_id.items()}
        self._special_tokens: dict[str, tuple[int, str]] = {}
        for key in O5SpecialTokenKey:
            entry = _special_token_entry(key.value, self._control_display_by_id, self._control_id_by_display)
            if entry is not None:
                self._special_tokens[key.value] = entry
        self._special_key_by_display = {display: key for key, (_, display) in self._special_tokens.items()}

    def special_token_entry(self, key: O5SpecialTokenKey) -> tuple[int, str] | None:
        return self._special_tokens.get(key.value)

    def convert_tokens_to_ids(self, token_text: str) -> int | None:
        return self._hf.convert_tokens_to_ids(token_text)

    def convert_token_to_id(self, token_text: str) -> int:
        if token_text in self._control_id_by_display:
            return self._control_id_by_display[token_text]
        raise KeyError(f"O5 tokenizer bundle manifest is missing control token: {token_text}")

    def convert_ids_to_tokens(self, input_ids: list[int]) -> list[str]:
        token_texts: list[str] = []
        for token_id in input_ids:
            if token_id in self._control_display_by_id:
                token_texts.append(self._control_display_by_id[token_id])
                continue
            token_texts.extend(self._hf.convert_ids_to_tokens([token_id]))
        return token_texts

    def token_info(self, token: Any) -> O5TokenInfo:
        if isinstance(token, O5SpecialTokenKey):
            token_id, display_name = self._special_tokens[token.value]
            return self._token_info_from_id(token_id, display_name)
        if isinstance(token, str):
            if token in self._control_id_by_display:
                token_id = self._control_id_by_display[token]
            else:
                token_id = self._hf.convert_tokens_to_ids(token)
                if not isinstance(token_id, int):
                    raise KeyError(f"tokenizer target={self.target} is missing token: {token!r}")
            return self._token_info_from_id(token_id, token)
        if isinstance(token, int) and not isinstance(token, bool):
            return self._token_info_from_id(token, self.convert_ids_to_tokens([token])[0])
        raise TypeError(f"unsupported token lookup type: {type(token).__name__}")

    def _token_info_from_id(self, token_id: int, token_text: str) -> O5TokenInfo:
        semantic_key = self._special_key_by_display.get(token_text)
        return O5TokenInfo(
            target=self.target,
            token_id=token_id,
            token_text=token_text,
            semantic_key=semantic_key,
        )

    def encode_ordinary_with_offsets(self, text: str) -> list[TokenizerToken]:
        encoded = self._hf(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids = [int(token_id) for token_id in encoded["input_ids"]]
        for token_id in input_ids:
            if token_id in self._control_display_by_id:
                raise PayloadSpecialTokenLiteralError(
                    "payload ordinary encode hit a registered token literal: "
                    f"{self._control_display_by_id[token_id]}"
                )
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
        if len(input_ids) != len(offsets):
            raise ValueError(
                "tokenizer returned mismatched input_ids and offsets lengths: "
                f"input_ids={len(input_ids)}, offsets={len(offsets)}"
            )
        tokens = [
            TokenizerToken(token_id=token_id, start_char=start, end_char=end)
            for token_id, (start, end) in zip(input_ids, offsets)
        ]
        self._reject_atomic_added_token_literals(text, tokens)
        return tokens

    def encode_ordinary(self, text: str) -> list[int]:
        return [token.token_id for token in self.encode_ordinary_with_offsets(text)]

    def decode_ordinary(self, input_ids: list[int]) -> str:
        for token_id in input_ids:
            self._validate_ordinary_token_id(token_id)
        return self._hf.decode(input_ids, skip_special_tokens=False)

    def is_ordinary_token_id(self, token_id: int) -> bool:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError(f"token_id must be int, got {type(token_id).__name__}")
        try:
            self._validate_ordinary_token_id(token_id)
        except (KeyError, ValueError):
            return False
        return True

    def _validate_ordinary_token_id(self, token_id: int) -> None:
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError(f"token_id must be int, got {type(token_id).__name__}")
        if token_id < 0:
            raise KeyError(f"tokenizer target={self.target} is missing token id: {token_id}")
        if token_id in self._control_display_by_id:
            display = self._control_display_by_id[token_id]
            raise ValueError(
                f"ordinary text decode input hit control token id={token_id} "
                f"({display}); callers should handle protocol structure before decoding."
            )
        if token_id in self._added_ids:
            raise ValueError(
                f"ordinary text decode input hit base runtime added token id={token_id}; "
                "ordinary content must not contain that id."
            )
        if self._hf.convert_ids_to_tokens(token_id) is None:
            raise KeyError(f"tokenizer target={self.target} is missing token id: {token_id}")

    def _reject_atomic_added_token_literals(self, text: str, tokens: list[TokenizerToken]) -> None:
        for token in tokens:
            raw_piece = text[token.start_char : token.end_char]
            if not raw_piece:
                continue
            token_text = self._hf.convert_ids_to_tokens([token.token_id])[0]
            if token_text == raw_piece and token.token_id in self._added_ids:
                raise PayloadSpecialTokenLiteralError(
                    f"payload ordinary encode hit a registered token literal: {raw_piece}"
                )


class O5LazyAudio:
    """Lazily loaded mono 16 kHz float32 audio asset."""

    def __init__(
        self,
        duration_sec: float,
        get_tensor_fn: Callable[[], Any],
        file_path: str | None = None,
    ) -> None:
        if duration_sec <= 0:
            raise ValueError(f"duration_sec must be positive: {duration_sec}")
        self.duration_sec = duration_sec
        self._get_tensor_fn = get_tensor_fn
        self.file_path = file_path

    def get_tensor(self) -> Any:
        import torch

        audio = self._get_tensor_fn()
        expected_num_samples = round(self.duration_sec * O5_AUDIO_SAMPLE_RATE)
        if not isinstance(audio, torch.Tensor):
            raise TypeError(f"audio must be a torch.Tensor, got type={type(audio).__name__}")
        if audio.ndim != 1:
            raise ValueError(f"audio must be a 1-D tensor, got ndim={audio.ndim}")
        if audio.dtype != torch.float32:
            raise ValueError(f"audio dtype must be torch.float32, got dtype={audio.dtype}")
        if audio.numel() != expected_num_samples:
            raise ValueError(
                "audio length must match duration_sec: " f"actual={audio.numel()}, expected={expected_num_samples}"
            )
        return audio

    def __repr__(self) -> str:
        expected_num_samples = round(self.duration_sec * O5_AUDIO_SAMPLE_RATE)
        return f"LazyAudio[shape=({expected_num_samples},), duration_sec={self.duration_sec}]"


def _dump_lazy_audio_structure(audio: O5LazyAudio) -> dict[str, Any]:
    expected_num_samples = round(audio.duration_sec * O5_AUDIO_SAMPLE_RATE)
    result: dict[str, Any] = {
        "__class__": "O5LazyAudio",
        "duration_sec": audio.duration_sec,
        "shape": [expected_num_samples],
    }
    if audio.file_path is not None:
        result["file_path"] = audio.file_path
    return result


class O5SystemTextSegment(BaseModel):
    """A text segment inside the system prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["text"] = Field(default="text")
    text: str


class O5SystemAudioSegment(BaseModel):
    """An audio segment inside the system prompt."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    kind: Literal["audio"] = Field(default="audio")
    audio: O5LazyAudio

    @field_serializer("audio")
    def serialize_audio(self, audio: O5LazyAudio) -> dict[str, Any]:
        return _dump_lazy_audio_structure(audio)


# ---- tool serializer ----


class O5ToolValidationError(ValueError):
    """Structured tool input is invalid at the serialization entry."""


class O5ToolDeserializeError(ValueError):
    """Content text cannot be deserialized into an OpenAI tool structure."""


class OpenAIFunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    strict: bool | None = None


class OpenAIToolDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["function"] = "function"
    function: OpenAIFunctionDefinition


class OpenAIFunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class OpenAIToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    type: Literal["function"] = "function"
    function: OpenAIFunctionCall


class O5SystemContent(BaseModel):
    """System prompt input: text/audio segments plus OpenAI tool definitions."""

    model_config = ConfigDict(extra="forbid", frozen=False)

    segments: list[O5SystemTextSegment | O5SystemAudioSegment] = Field(default_factory=list)
    tools: list[OpenAIToolDefinition] = Field(default_factory=list)


def ensure_json_serializable(value: Any, what: str) -> None:
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise O5ToolValidationError(f"{what} is not JSON-serializable: {exc}") from exc


def validate_parameters_schema(parameters: dict[str, Any], tool_name: str) -> None:
    import jsonschema

    try:
        jsonschema.Draft202012Validator.check_schema(parameters)
    except jsonschema.exceptions.SchemaError as exc:
        raise O5ToolValidationError(
            f"parameters of tool '{tool_name}' is not a valid JSON Schema: {exc.message}"
        ) from exc


def _decode_json_pointer_part(part: str) -> str:
    return part.replace("~1", "/").replace("~0", "~")


def _resolve_local_schema_ref(
    root_schema: dict[str, Any],
    ref: str,
    path: str,
    *,
    error_cls: type[ValueError],
) -> dict[str, Any]:
    if not isinstance(ref, str):
        raise error_cls(f"$ref at '{path or '/'}' must be a string, got {type(ref).__name__}")
    if not ref.startswith("#/"):
        raise error_cls(f"$ref at '{path or '/'}' only supports local JSON Pointer, got {ref!r}")

    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = _decode_json_pointer_part(raw_part)
        if not isinstance(node, dict) or part not in node:
            raise error_cls(f"cannot resolve $ref {ref!r} at '{path or '/'}'")
        node = node[part]

    if not isinstance(node, dict):
        raise error_cls(f"$ref {ref!r} at '{path or '/'}' does not point to a schema object")
    return node


def _walk_check_type(
    node: dict[str, Any],
    root_schema: dict[str, Any],
    tool_name: str,
    path: str,
    seen_refs: tuple[str, ...],
) -> None:
    if not isinstance(node, dict):
        raise O5ToolValidationError(
            f"schema node '{path or '/'}' of tool '{tool_name}' is not an object, cannot validate type"
        )

    if "$ref" in node:
        ref = node["$ref"]
        if isinstance(ref, str) and ref in seen_refs:
            chain = " -> ".join((*seen_refs, ref))
            raise O5ToolValidationError(f"schema node '{path or '/'}' of tool '{tool_name}' has circular $ref: {chain}")
        resolved = _resolve_local_schema_ref(root_schema, ref, path, error_cls=O5ToolValidationError)
        next_seen_refs = (*seen_refs, ref) if isinstance(ref, str) else seen_refs
        _walk_check_type(resolved, root_schema, tool_name, path, next_seen_refs)
        return

    has_type = "type" in node
    has_combinator = "anyOf" in node or "oneOf" in node

    if not has_type and not has_combinator:
        raise O5ToolValidationError(
            f"schema node '{path or '/'}' of tool '{tool_name}' is missing a `type` hint"
            f" (and anyOf/oneOf); schema-guided deserialization requires every property to declare type."
        )

    if has_combinator:
        for combinator_key in ("anyOf", "oneOf"):
            if combinator_key in node:
                subs = node[combinator_key]
                if not isinstance(subs, list) or not subs:
                    raise O5ToolValidationError(
                        f"'{path}/{combinator_key}' of tool '{tool_name}' must be a non-empty list"
                    )
                for i, sub in enumerate(subs):
                    _walk_check_type(
                        sub,
                        root_schema,
                        tool_name,
                        f"{path}/{combinator_key}/{i}",
                        seen_refs,
                    )

    if has_type:
        type_field = node["type"]
        types = [type_field] if isinstance(type_field, str) else list(type_field)

        if "object" in types:
            properties = node.get("properties", {})
            if not isinstance(properties, dict):
                raise O5ToolValidationError(f"'{path}/properties' of tool '{tool_name}' must be an object")
            for k, sub in properties.items():
                _walk_check_type(sub, root_schema, tool_name, f"{path}/properties/{k}", seen_refs)

        if "array" in types:
            items = node.get("items")
            if items is not None:
                if isinstance(items, list):
                    for i, sub in enumerate(items):
                        _walk_check_type(sub, root_schema, tool_name, f"{path}/items/{i}", seen_refs)
                else:
                    _walk_check_type(items, root_schema, tool_name, f"{path}/items", seen_refs)


def validate_definition_completeness(parameters: dict[str, Any], tool_name: str) -> None:
    if not parameters:
        return
    _walk_check_type(parameters, parameters, tool_name, path="", seen_refs=())


def validate_arguments(arguments: dict[str, Any], parameters: dict[str, Any], tool_name: str) -> None:
    import jsonschema

    try:
        jsonschema.validate(arguments, parameters)
    except jsonschema.exceptions.ValidationError as exc:
        raise O5ToolValidationError(
            f"arguments of tool '{tool_name}' do not match its parameters: {exc.message}"
        ) from exc
    except jsonschema.exceptions.SchemaError as exc:
        raise O5ToolValidationError(
            f"parameters of tool '{tool_name}' is not a valid JSON Schema: {exc.message}"
        ) from exc


def parse_and_validate_tools(raw: list[dict[str, Any]]) -> list[OpenAIToolDefinition]:
    try:
        tools = [OpenAIToolDefinition.model_validate(item) for item in raw]
    except Exception as exc:
        raise O5ToolValidationError(f"tool definition does not match the OpenAI schema: {exc}") from exc

    for tool in tools:
        ensure_json_serializable(tool.function.parameters, f"parameters of tool '{tool.function.name}'")
        validate_parameters_schema(tool.function.parameters, tool.function.name)
        validate_definition_completeness(tool.function.parameters, tool.function.name)
    return tools


def normalize_tool_response_content(raw: str | dict[str, Any] | list[Any] | None) -> str:
    if raw is None:
        return "null"
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (dict, list)):
        return json.dumps(raw, ensure_ascii=False)
    raise O5ToolValidationError(f"tool response content supports only str/dict/list/None, got {type(raw).__name__}")


def cast_by_schema(
    text: str | None,
    schema: dict[str, Any],
    path: str = "",
    *,
    root_schema: dict[str, Any] | None = None,
    seen_refs: tuple[str, ...] = (),
) -> Any:
    root = root_schema or schema
    last_err: Exception | None = None

    if "$ref" in schema:
        ref = schema["$ref"]
        if isinstance(ref, str) and ref in seen_refs:
            chain = " -> ".join((*seen_refs, ref))
            raise O5ToolDeserializeError(f"circular $ref at '{path or '/'}': {chain}")
        resolved = _resolve_local_schema_ref(root, ref, path, error_cls=O5ToolDeserializeError)
        next_seen_refs = (*seen_refs, ref) if isinstance(ref, str) else seen_refs
        return cast_by_schema(text, resolved, path, root_schema=root, seen_refs=next_seen_refs)

    if "anyOf" in schema or "oneOf" in schema:
        subs_raw = schema.get("anyOf") or schema.get("oneOf") or []
        subs: list[dict[str, Any]] = list(subs_raw)
        for i, sub in enumerate(subs):
            try:
                return cast_by_schema(
                    text,
                    sub,
                    f"{path}/anyOf/{i}",
                    root_schema=root,
                    seen_refs=seen_refs,
                )
            except (O5ToolDeserializeError, ValueError, TypeError) as exc:
                last_err = exc
                continue
        raise O5ToolDeserializeError(
            f"all anyOf/oneOf branches failed to cast at '{path or '/'}'; last error: {last_err}"
        )

    type_field = schema.get("type")
    if type_field is None:
        raise O5ToolDeserializeError(f"missing type at '{path or '/'}', cannot cast")
    types = [type_field] if isinstance(type_field, str) else list(type_field)

    if text is None:
        if "null" in types:
            return None
        if "string" in types:
            return ""
        raise O5ToolDeserializeError(
            f"value at '{path or '/'}' is an empty element, but type={types} allows neither null nor string"
        )

    if text == "null" and "null" in types:
        return None

    for t in types:
        try:
            return _cast_single_type(text, t, schema, path)
        except (O5ToolDeserializeError, ValueError, TypeError) as exc:
            last_err = exc
            continue

    raise O5ToolDeserializeError(
        f"value {text!r} at '{path or '/'}' cannot be cast to any allowed type {types}; last error: {last_err}"
    )


def _cast_single_type(text: str, t: str, schema: dict[str, Any], path: str) -> Any:
    if t == "null":
        if text == "null":
            return None
        raise ValueError(f"'{path}' expected null but got body={text!r}")
    if t == "string":
        return text
    if t == "boolean":
        if text == "true":
            return True
        if text == "false":
            return False
        raise ValueError(f"'{path}' expected boolean; only 'true'/'false' literals are accepted, got {text!r}")
    if t == "integer":
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"'{path}' expected integer, got {text!r}: {exc}") from exc
    if t == "number":
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"'{path}' expected number, got {text!r}: {exc}") from exc
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"'{path}' expected number, got {value!r}")
        return value
    if t == "array":
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"'{path}' expected array, body is not valid JSON: {exc}") from exc
        if not isinstance(value, list):
            raise ValueError(f"'{path}' expected array, got {type(value).__name__}")
        return value
    if t == "object":
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"'{path}' expected object, body is not valid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"'{path}' expected object, got {type(value).__name__}")
        return value
    raise O5ToolDeserializeError(f"invalid JSON Schema type at '{path}': {t!r}")


class ToolSystemBlock(BaseModel):
    """Structured system-prompt tool block: preamble, definitions, guidelines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preamble: str
    definitions: str
    guidelines: str


class JsonDefinitionMixin:
    """Tool definitions encoded as an OpenAI JSON array."""

    def _serialize_tool_definitions(self, tools: list[OpenAIToolDefinition]) -> str:
        return json.dumps(
            [tool.model_dump(exclude_none=True) for tool in tools],
            ensure_ascii=False,
            allow_nan=False,
        )

    def deserialize_tool_definitions(self, content: str) -> list[OpenAIToolDefinition]:
        try:
            raw = json.loads(content)
        except json.JSONDecodeError as exc:
            raise O5ToolDeserializeError(f"tool definitions is not valid JSON: {exc}") from exc
        if not isinstance(raw, list):
            raise O5ToolDeserializeError("tool definitions top level must be a JSON array")
        try:
            return [OpenAIToolDefinition.model_validate(item) for item in raw]
        except Exception as exc:
            raise O5ToolDeserializeError(f"tool definition element does not match schema: {exc}") from exc


class AbstractO5ToolSerializer:
    """OpenAI schema <-> content serializer (one subclass per format)."""

    registry_name: ClassVar[str]

    def serialize_tool_definitions(self, tools: list[OpenAIToolDefinition], validate: bool = True) -> str:
        for tool in tools:
            ensure_json_serializable(tool.function.parameters, f"parameters of tool '{tool.function.name}'")
            if validate:
                validate_parameters_schema(tool.function.parameters, tool.function.name)
                validate_definition_completeness(tool.function.parameters, tool.function.name)
        return self._serialize_tool_definitions(tools)

    def _serialize_tool_definitions(self, tools: list[OpenAIToolDefinition]) -> str:
        raise NotImplementedError

    def render_tool_system_block(self, tools: list[OpenAIToolDefinition], validate: bool = True) -> ToolSystemBlock:
        definitions_content = self.serialize_tool_definitions(tools, validate=validate)
        return self._render_tool_system_block(definitions_content)

    def _render_tool_system_block(self, definitions_content: str) -> ToolSystemBlock:
        raise NotImplementedError

    def deserialize_tool_definitions(self, content: str) -> list[OpenAIToolDefinition]:
        raise NotImplementedError

    def serialize_tool_call(
        self,
        call: OpenAIToolCall,
        definition: OpenAIToolDefinition | None = None,
        validate: bool = True,
    ) -> str:
        ensure_json_serializable(call.function.arguments, f"arguments of tool '{call.function.name}'")
        if validate and definition is not None:
            validate_arguments(call.function.arguments, definition.function.parameters, call.function.name)
        return self._serialize_tool_call(call)

    def _serialize_tool_call(self, call: OpenAIToolCall) -> str:
        raise NotImplementedError

    def deserialize_tool_call(self, content: str, definition: OpenAIToolDefinition) -> OpenAIToolCall:
        raise NotImplementedError


def _has_xml_illegal_char(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if cp in (0x09, 0x0A, 0x0D):
            continue
        if 0x20 <= cp <= 0xD7FF or 0xE000 <= cp <= 0xFFFD or 0x10000 <= cp <= 0x10FFFF:
            continue
        return True
    return False


def _encode_string_body(text: str) -> str:
    from xml.sax.saxutils import escape

    if "\r" in text or "]]>" in text:
        return escape(text).replace("\r", "&#13;")
    if "<" in text or "&" in text or "\n" in text:
        return f"<![CDATA[{text}]]>"
    return text


class O5ToolSerializerMiniCPM4Xml(JsonDefinitionMixin, AbstractO5ToolSerializer):
    """MiniCPM4 XML serializer (schema-guided, definition-required)."""

    _PREAMBLE = "You are provided with function signatures within <tools></tools> XML tags:\n"
    _DEFINITIONS_WRAP = "<tools>\n{definitions}\n</tools>\n"
    _GUIDELINES = (
        "\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, "
        "just answer normally and do not include any <function ... </function>.\n"
        "- When calling a function, return an XML object within <function ... </function> using:\n"
        '<function name="function-name"><param name="param-name">param-value</param></function>\n'
        "- param-value may be multi-line. If it contains <, & or newline characters, "
        "wrap it in a CDATA block: "
        '<param name="param-name"><![CDATA[...multi-line value...]]></param>'
    )

    def _render_tool_system_block(self, definitions_content: str) -> ToolSystemBlock:
        return ToolSystemBlock(
            preamble=self._PREAMBLE,
            definitions=self._DEFINITIONS_WRAP.format(definitions=definitions_content),
            guidelines=self._GUIDELINES,
        )

    def _serialize_tool_call(self, call: OpenAIToolCall) -> str:
        from xml.sax.saxutils import quoteattr

        name = call.function.name
        if _has_xml_illegal_char(name):
            raise O5ToolValidationError(f"function name contains illegal XML control characters: {name!r}")
        parts = [f"<function name={quoteattr(name)}>"]
        for pname, value in call.function.arguments.items():
            if _has_xml_illegal_char(pname):
                raise O5ToolValidationError(f"param name contains illegal XML control characters: {pname!r}")
            text = self._value_to_text(value)
            if _has_xml_illegal_char(text):
                raise O5ToolValidationError(
                    f"value of param '{pname}' contains illegal XML control characters: {text!r}"
                )
            parts.append(f"<param name={quoteattr(pname)}>{_encode_string_body(text)}</param>")
        parts.append("</function>")
        return "".join(parts)

    @staticmethod
    def _value_to_text(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def deserialize_tool_call(self, content: str, definition: OpenAIToolDefinition) -> OpenAIToolCall:
        try:
            root = ET.fromstring(content)
        except ET.ParseError as exc:
            raise O5ToolDeserializeError(f"tool call is not valid XML: {exc}") from exc
        if root.tag != "function":
            raise O5ToolDeserializeError(f"tool call root tag must be <function>, got <{root.tag}>")
        name = root.get("name")
        if name is None:
            raise O5ToolDeserializeError("<function> is missing the name attribute")
        if name != definition.function.name:
            raise O5ToolDeserializeError(
                f"tool call name {name!r} does not match definition name {definition.function.name!r}"
            )

        parameters = definition.function.parameters
        properties: dict[str, Any] = parameters.get("properties", {}) if parameters else {}

        arguments: dict[str, Any] = {}
        for param in root:
            if param.tag != "param":
                raise O5ToolDeserializeError(f"only <param> is allowed inside <function>, got <{param.tag}>")
            pname = param.get("name")
            if pname is None:
                raise O5ToolDeserializeError("<param> is missing the name attribute")
            if pname not in properties:
                raise O5ToolDeserializeError(
                    f"<param name={pname!r}> is not among the properties of definition '{name}'"
                )
            arguments[pname] = cast_by_schema(
                param.text,
                properties[pname],
                path=f"/properties/{pname}",
                root_schema=parameters,
            )

        if parameters:
            validate_arguments(arguments, parameters, name)

        return OpenAIToolCall(id="", function=OpenAIFunctionCall(name=name, arguments=arguments))


class O5ToolSerializerOpenAIJson(JsonDefinitionMixin, AbstractO5ToolSerializer):
    """OpenAI-style JSON serializer: JSON definitions + JSON call text."""

    _PREAMBLE = "You are provided with function signatures within <tools></tools> XML tags:\n"
    _DEFINITIONS_WRAP = "<tools>\n{definitions}\n</tools>\n"
    _GUIDELINES = (
        "\nTool usage guidelines:\n"
        "- You may call zero or more functions. If no function calls are needed, "
        "just answer normally.\n"
        "- When calling a function, respond with a JSON object containing "
        '"name" and "arguments" fields.'
    )

    def _render_tool_system_block(self, definitions_content: str) -> ToolSystemBlock:
        return ToolSystemBlock(
            preamble=self._PREAMBLE,
            definitions=self._DEFINITIONS_WRAP.format(definitions=definitions_content),
            guidelines=self._GUIDELINES,
        )

    def _serialize_tool_call(self, call: OpenAIToolCall) -> str:
        return call.function.model_dump_json()

    def deserialize_tool_call(self, content: str, definition: OpenAIToolDefinition) -> OpenAIToolCall:
        try:
            raw = json.loads(content)
        except json.JSONDecodeError as exc:
            raise O5ToolDeserializeError(f"tool call is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise O5ToolDeserializeError("tool call top level must be a JSON object")
        try:
            function = OpenAIFunctionCall.model_validate(raw)
        except Exception as exc:
            raise O5ToolDeserializeError(f"tool call does not match schema: {exc}") from exc
        if function.name != definition.function.name:
            raise O5ToolDeserializeError(
                f"tool call name {function.name!r} does not match definition name " f"{definition.function.name!r}"
            )
        if definition.function.parameters:
            validate_arguments(function.arguments, definition.function.parameters, function.name)
        return OpenAIToolCall(id="", function=function)


_TOOL_SERIALIZERS: dict[str, type[AbstractO5ToolSerializer]] = {
    "minicpm4_xml": O5ToolSerializerMiniCPM4Xml,
    "openai_json": O5ToolSerializerOpenAIJson,
}
_TOOL_SERIALIZER_INSTANCES: dict[str, AbstractO5ToolSerializer] = {}


def get_o5_tool_serializer(name: str) -> AbstractO5ToolSerializer:
    if name not in _TOOL_SERIALIZERS:
        available = ", ".join(sorted(_TOOL_SERIALIZERS))
        raise KeyError(f"unregistered tool serializer '{name}'; available: {available}")
    if name not in _TOOL_SERIALIZER_INSTANCES:
        _TOOL_SERIALIZER_INSTANCES[name] = _TOOL_SERIALIZERS[name]()
    return _TOOL_SERIALIZER_INSTANCES[name]


class ConstrainedDecodingError(RuntimeError):
    """The constraint itself has failed under ``decoding_policy=constrained_decoding``."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(f"[constrained_decoding_{kind}] {message}")
        self.kind = kind
        self.detail = message
        self.context = context or {}

    def diagnostic(self) -> Dict[str, Any]:
        return {
            "message": str(self),
            "infra_kind": f"constrained_decoding_{self.kind}",
            "detail": self.detail,
            "context": self.context,
        }


class Abstract(str, Enum):
    """Symbols in the state machine that do not correspond to a single protocol special token."""

    ORDINARY = "ORDINARY"
    SYSTEM_PREFILL = "SYSTEM_PREFILL"
    UNIT_PREFILL = "UNIT_PREFILL"
    SESSION_END = "SESSION_END"


Symbol = Union[O5SpecialTokenKey, Abstract]


class Actor(str, Enum):
    """Who emits a token."""

    MODEL = "model"
    FRAMEWORK = "framework"


class Track(str, Enum):
    """Which segment the current step belongs to. ``frame`` = structural steps written by the framework (unit / slot boundaries, prefill)."""

    FRAME = "frame"
    SPOKEN = "spoken"
    NON_SPOKEN = "non_spoken"


class Phase(str, Enum):
    BEFORE_SYSTEM = "before_system"
    BETWEEN_UNITS = "between_units"
    UNIT_OPEN = "unit_open"
    PREFILLED = "prefilled"
    SPOKEN = "spoken"
    SPOKEN_DONE = "spoken_done"
    SPOKEN_CLOSED = "spoken_closed"
    NON_SPOKEN = "non_spoken"
    NON_SPOKEN_DONE = "non_spoken_done"
    NON_SPOKEN_CLOSED = "non_spoken_closed"
    ENDED = "ended"


class SpokenStep(str, Enum):
    FIRST = "first"
    SPEAK_NO_TEXT = "speak_no_text"
    SPEAK_TEXT = "speak_text"
    AFTER_TURN_EOS = "after_turn_eos"
    AFTER_PAD = "after_pad"


Wrapper = Optional[str]

_OPENERS = {O5SpecialTokenKey.THINK_START: "think", O5SpecialTokenKey.TOOL_CALL_START: "tool_call"}
_CLOSERS = {"think": O5SpecialTokenKey.THINK_END, "tool_call": O5SpecialTokenKey.TOOL_CALL_END}

_FRAME_NEXT = {
    Phase.BEFORE_SYSTEM: Abstract.SYSTEM_PREFILL,
    Phase.BETWEEN_UNITS: O5SpecialTokenKey.UNIT_START,
    Phase.UNIT_OPEN: Abstract.UNIT_PREFILL,
    Phase.PREFILLED: O5SpecialTokenKey.AI_SPOKEN_SLOT_START,
    Phase.SPOKEN_DONE: O5SpecialTokenKey.AI_SPOKEN_SLOT_END,
    Phase.SPOKEN_CLOSED: O5SpecialTokenKey.AI_NON_SPOKEN_SLOT_START,
    Phase.NON_SPOKEN_DONE: O5SpecialTokenKey.AI_NON_SPOKEN_SLOT_END,
    Phase.NON_SPOKEN_CLOSED: O5SpecialTokenKey.UNIT_END,
}


@dataclass(frozen=True)
class FsmConfig:
    allow_multi_wrapper_per_slot: bool = True
    tts_pad_protocol: Literal["revised", "legacy"] = "revised"


@dataclass(frozen=True)
class StepOptions:
    """The set of legal next symbols. ``model`` may contain :attr:`Abstract.ORDINARY` (= the whole ordinary vocabulary)."""

    track: Track
    model: FrozenSet[Symbol]
    framework: FrozenSet[Symbol]

    @property
    def all(self) -> FrozenSet[Symbol]:
        return self.model | self.framework

    @property
    def forced(self) -> Optional[tuple[Symbol, Actor]]:
        if len(self.model) + len(self.framework) != 1:
            return None
        if self.model:
            sym = next(iter(self.model))
            return None if sym == Abstract.ORDINARY else (sym, Actor.MODEL)
        return next(iter(self.framework)), Actor.FRAMEWORK


class O5ProtocolViolation(ValueError):
    """A symbol illegal in the current state was sampled or written."""

    def __init__(self, code: str, message: str, *, symbol: object, options: StepOptions, state: dict):
        super().__init__(message)
        self.code = code
        self.symbol = symbol
        self.options = options
        self.state = state


@dataclass
class _SlotLocal:
    first: bool = True
    cur: Wrapper = None
    closed: int = 0
    n_decode: int = 0


@dataclass
class _State:
    phase: Phase = Phase.BEFORE_SYSTEM
    unit_index: int = -1
    turn_open: bool = False
    wrapper: Wrapper = None
    wrapper_payload: int = 0
    eos_owed: bool = False
    spoken: SpokenStep = SpokenStep.FIRST
    turn_open_at_slot_start: bool = False
    ns: _SlotLocal = field(default_factory=_SlotLocal)


class O5ProtocolFsm:
    """O5 duplex FC protocol state machine. One instance per Session; :meth:`advance` moves one symbol at a time."""

    def __init__(self, config: FsmConfig | None = None) -> None:
        self.config = config or FsmConfig()
        self._s = _State()

    def options(self) -> StepOptions:
        s = self._s
        if s.phase in _FRAME_NEXT:
            return StepOptions(Track.FRAME, frozenset(), frozenset({_FRAME_NEXT[s.phase]}))
        if s.phase == Phase.SPOKEN:
            return StepOptions(Track.SPOKEN, self._spoken_model_options(), frozenset())
        if s.phase == Phase.NON_SPOKEN:
            budget = frozenset({O5SpecialTokenKey.NON_SPOKEN_BUDGET_REACHED}) if s.ns.n_decode >= 1 else frozenset()
            return StepOptions(Track.NON_SPOKEN, self._non_spoken_model_options(), budget)
        return StepOptions(Track.FRAME, frozenset(), frozenset())

    def can_end_session(self) -> bool:
        return self._s.phase == Phase.BETWEEN_UNITS and self._s.wrapper is None and self._s.unit_index >= 0

    def snapshot(self) -> dict:
        s = self._s
        d = {
            "phase": s.phase.value,
            "unit_index": s.unit_index,
            "turn_open": s.turn_open,
            "wrapper": s.wrapper,
            "wrapper_payload": s.wrapper_payload,
            "eos_owed": s.eos_owed,
            "tts_pad_protocol": self.config.tts_pad_protocol,
        }
        if s.phase == Phase.SPOKEN:
            d["turn_open_at_slot_start"] = s.turn_open_at_slot_start
            d["spoken_step"] = s.spoken.value
        if s.phase == Phase.NON_SPOKEN:
            d["slot"] = asdict(s.ns)
        d["label"] = self.state_label()
        return d

    def state_label(self) -> str:
        s = self._s
        if s.phase == Phase.SPOKEN:
            legacy = self.config.tts_pad_protocol == "legacy"
            if s.spoken == SpokenStep.FIRST:
                if s.turn_open:
                    if legacy:
                        return "spoken first step · turn open and unfinished: keep speaking (speak), or no new text in this unit (tts_pad); listen is not allowed"
                    return "spoken first step · turn open and unfinished: only speak is allowed (pad must follow speak); listen is not allowed"
                return "spoken first step · no open turn: choose either listen or speak"
            if s.spoken == SpokenStep.SPEAK_NO_TEXT:
                if not legacy and s.turn_open_at_slot_start:
                    return (
                        "just emitted speak, no text yet: write text / no new text in this unit (tts_pad) / end this turn; "
                        "do not close the slot empty"
                    )
                if not legacy:
                    return (
                        "just emitted speak, no text yet: write text, or end this turn directly; "
                        "**this unit is the first slot of the turn, tts_pad is not allowed** (opening a turn without any speech)"
                    )
                return "just emitted speak, no text yet: write text, or end this turn directly (spoken_turn_eos); do not close the slot empty"
            if s.spoken == SpokenStep.SPEAK_TEXT:
                return "speak body in progress: write more text / end this turn / end only this unit's slot (turn continues in the next unit)"
            if s.spoken == SpokenStep.AFTER_PAD:
                return "just emitted tts_pad: only spoken_slot_eos is allowed (pad and turn_eos never share a slot)"
            return "just emitted spoken_turn_eos: only spoken_slot_eos is allowed"
        if s.phase == Phase.NON_SPOKEN:
            ns = s.ns
            if ns.cur is not None:
                how = "continued from the previous unit" if ns.first and s.wrapper else "open"
                return f"non-spoken · {how} {ns.cur} in progress: write text or close it; no new stream, no no_action / eos"
            if ns.first and s.eos_owed:
                return (
                    "non-spoken first step · previous unit owes an EOS (wrapper closed right before the budget cut it off): emit non_spoken_eos"
                    + (", or open the next wrapper" if self.config.allow_multi_wrapper_per_slot else "")
                )
            if ns.first:
                return "non-spoken first step · no open stream: no_action / open think / open tool_call; plain text is not allowed directly"
            return "non-spoken · wrapper just closed: end this slot (non_spoken_eos)" + (
                ", or open another wrapper" if self.config.allow_multi_wrapper_per_slot else ""
            )
        return {
            Phase.BEFORE_SYSTEM: "Session start: framework prefills system",
            Phase.BETWEEN_UNITS: "between units: framework opens the next unit (or ends the Session)",
            Phase.UNIT_OPEN: "framework prefills this unit's user_video / user_audio / input_event",
            Phase.PREFILLED: "framework opens the spoken slot",
            Phase.SPOKEN_DONE: "framework closes the spoken slot",
            Phase.SPOKEN_CLOSED: "framework opens the non-spoken slot",
            Phase.NON_SPOKEN_DONE: "framework closes the non-spoken slot",
            Phase.NON_SPOKEN_CLOSED: "framework closes the unit",
            Phase.ENDED: "Session ended",
        }[s.phase]

    def advance(self, symbol: object, actor: Actor | None = None) -> None:
        opts = self.options()
        if symbol == Abstract.SESSION_END:
            if not self.can_end_session():
                raise self._violation(
                    "session_end_not_allowed",
                    symbol,
                    opts,
                    "cannot end the Session here (not between units, or a wrapper is still open)",
                )
            self._s.phase = Phase.ENDED
            return
        pool = opts.all if actor is None else (opts.model if actor == Actor.MODEL else opts.framework)
        if symbol not in pool:
            raise self._violation(self._classify(symbol, opts, actor), symbol, opts)
        s = self._s
        if s.phase in _FRAME_NEXT:
            self._advance_frame(symbol)
        elif s.phase == Phase.SPOKEN:
            self._advance_spoken(symbol)
        else:
            self._advance_non_spoken(symbol)

    def feed(self, symbols: Iterable[object]) -> None:
        for sym in symbols:
            self.advance(sym)

    def _spoken_model_options(self) -> FrozenSet[Symbol]:
        s = self._s
        K = O5SpecialTokenKey
        legacy = self.config.tts_pad_protocol == "legacy"
        if s.spoken == SpokenStep.FIRST:
            if legacy:
                return frozenset({K.SPEAK, K.TTS_PAD}) if s.turn_open else frozenset({K.LISTEN, K.SPEAK})
            return frozenset({K.SPEAK} if s.turn_open else {K.LISTEN, K.SPEAK})
        if s.spoken == SpokenStep.SPEAK_NO_TEXT:
            base = {Abstract.ORDINARY, K.SPOKEN_TURN_EOS}
            if not legacy and s.turn_open_at_slot_start:
                base.add(K.TTS_PAD)
            return frozenset(base)
        if s.spoken == SpokenStep.SPEAK_TEXT:
            return frozenset({Abstract.ORDINARY, K.SPOKEN_TURN_EOS, K.SPOKEN_SLOT_EOS})
        return frozenset({K.SPOKEN_SLOT_EOS})

    def _non_spoken_model_options(self) -> FrozenSet[Symbol]:
        s, ns = self._s, self._s.ns
        K = O5SpecialTokenKey
        openers = frozenset(_OPENERS) if self.config.allow_multi_wrapper_per_slot else frozenset()
        if ns.cur is not None:
            if ns.cur == "tool_call" and s.wrapper_payload == 0:
                return frozenset({Abstract.ORDINARY})
            return frozenset({Abstract.ORDINARY, _CLOSERS[ns.cur]})
        if ns.first:
            if s.eos_owed:
                return frozenset({K.NON_SPOKEN_EOS}) | openers
            return frozenset({K.NO_ACTION, K.THINK_START, K.TOOL_CALL_START})
        return frozenset({K.NON_SPOKEN_EOS}) | openers

    def _advance_frame(self, symbol: object) -> None:
        s = self._s
        K = O5SpecialTokenKey
        if symbol == Abstract.SYSTEM_PREFILL:
            s.phase = Phase.BETWEEN_UNITS
        elif symbol == K.UNIT_START:
            s.unit_index += 1
            s.phase = Phase.UNIT_OPEN
        elif symbol == Abstract.UNIT_PREFILL:
            s.phase = Phase.PREFILLED
        elif symbol == K.AI_SPOKEN_SLOT_START:
            s.spoken = SpokenStep.FIRST
            s.turn_open_at_slot_start = s.turn_open
            s.phase = Phase.SPOKEN
        elif symbol == K.AI_SPOKEN_SLOT_END:
            s.phase = Phase.SPOKEN_CLOSED
        elif symbol == K.AI_NON_SPOKEN_SLOT_START:
            s.ns = _SlotLocal(cur=s.wrapper)
            s.phase = Phase.NON_SPOKEN
        elif symbol == K.AI_NON_SPOKEN_SLOT_END:
            s.phase = Phase.NON_SPOKEN_CLOSED
        elif symbol == K.UNIT_END:
            s.phase = Phase.BETWEEN_UNITS

    def _advance_spoken(self, symbol: object) -> None:
        s = self._s
        K = O5SpecialTokenKey
        if symbol == K.TTS_PAD and self.config.tts_pad_protocol != "legacy":
            s.spoken = SpokenStep.AFTER_PAD
        elif symbol in (K.LISTEN, K.TTS_PAD, K.SPOKEN_SLOT_EOS):
            s.phase = Phase.SPOKEN_DONE
        elif symbol == K.SPEAK:
            s.turn_open = True
            s.spoken = SpokenStep.SPEAK_NO_TEXT
        elif symbol == Abstract.ORDINARY:
            s.spoken = SpokenStep.SPEAK_TEXT
        elif symbol == K.SPOKEN_TURN_EOS:
            s.turn_open = False
            s.spoken = SpokenStep.AFTER_TURN_EOS

    def _advance_non_spoken(self, symbol: object) -> None:
        s, ns = self._s, self._s.ns
        K = O5SpecialTokenKey
        if symbol == K.NON_SPOKEN_BUDGET_REACHED:
            s.wrapper = ns.cur
            s.eos_owed = ns.cur is None
            if ns.cur is None:
                s.wrapper_payload = 0
            s.phase = Phase.NON_SPOKEN_DONE
            return
        ns.first = False
        ns.n_decode += 1
        if symbol in (K.NO_ACTION, K.NON_SPOKEN_EOS):
            s.wrapper, s.wrapper_payload, s.eos_owed = None, 0, False
            s.phase = Phase.NON_SPOKEN_DONE
        elif symbol in _OPENERS:
            ns.cur = _OPENERS[symbol]
            s.wrapper_payload = 0
            s.eos_owed = False
        elif symbol in (K.THINK_END, K.TOOL_CALL_END):
            ns.cur = None
            ns.closed += 1
            s.wrapper, s.wrapper_payload, s.eos_owed = None, 0, False
        elif symbol == Abstract.ORDINARY:
            s.wrapper_payload += 1

    def _classify(self, symbol: object, opts: StepOptions, actor: Actor | None) -> str:
        s = self._s
        K = O5SpecialTokenKey
        if actor == Actor.MODEL and symbol in opts.framework:
            return "framework_token_by_model"
        if actor == Actor.FRAMEWORK and symbol in opts.model:
            return "model_token_by_framework"
        if not isinstance(symbol, (K, Abstract)):
            return "special_without_semantic_key"
        if s.phase == Phase.SPOKEN:
            if symbol == K.LISTEN and s.turn_open:
                return "listen_during_open_turn"
            if symbol == K.TTS_PAD:
                if self.config.tts_pad_protocol == "legacy":
                    if not s.turn_open:
                        return "tts_pad_without_open_turn"
                else:
                    if s.spoken == SpokenStep.FIRST:
                        return "tts_pad_without_speak"
                    if not s.turn_open_at_slot_start:
                        return "tts_pad_at_turn_start"
        if s.phase == Phase.NON_SPOKEN:
            ns = s.ns
            if symbol == Abstract.ORDINARY and ns.cur is None:
                return "ordinary_before_opener"
            if symbol in _OPENERS and ns.cur is not None:
                return "stream_opened_before_close"
            if symbol in _OPENERS and ns.closed and not self.config.allow_multi_wrapper_per_slot:
                return "aggregate_kind_changed"
            if symbol in (K.THINK_END, K.TOOL_CALL_END) and (ns.cur is None or symbol != _CLOSERS[ns.cur]):
                return "end_without_stream"
        return "not_allowed"

    def _violation(self, code: str, symbol: object, opts: StepOptions, message: str | None = None):
        name = getattr(symbol, "name", repr(symbol))
        allowed = sorted(getattr(x, "name", str(x)) for x in opts.all)
        msg = message or f"{code}: {self.state_label()} -- got {name}, allowed: {allowed}"
        return O5ProtocolViolation(code, msg, symbol=symbol, options=opts, state=self.snapshot())


class UnknownToken:
    """A control token outside the duplex protocol (e.g. ``<|endoftext|>``); always illegal in the state machine."""

    def __init__(self, token_id: int) -> None:
        self.token_id = token_id
        self.name = f"UNKNOWN_CONTROL({token_id})"

    def __repr__(self) -> str:
        return self.name


class O5ProtocolVocab:
    def __init__(self, tokenizer, registry: O5SpecialTokenRegistry | None = None) -> None:
        self.tokenizer = tokenizer
        self.registry = registry or O5SpecialTokenRegistry.from_tokenizer(tokenizer)
        self.key_to_id: dict[O5SpecialTokenKey, int] = {k: t.token_id for k, t in self.registry.tokens.items()}
        self.id_to_key: dict[int, O5SpecialTokenKey] = {v: k for k, v in self.key_to_id.items()}

    def is_ordinary(self, token_id: int) -> bool:
        return bool(self.tokenizer.is_ordinary_token_id(int(token_id)))

    def symbol_of(self, token_id: int) -> Symbol | UnknownToken:
        token_id = int(token_id)
        if token_id in self.id_to_key:
            return self.id_to_key[token_id]
        if self.is_ordinary(token_id):
            return Abstract.ORDINARY
        return UnknownToken(token_id)


class IncrementalSymbolizer:
    """Incrementally translates a growing token id sequence into state machine symbols and advances the state machine."""

    def __init__(self, vocab: O5ProtocolVocab, fsm) -> None:
        self.vocab = vocab
        self.fsm = fsm
        self.pos = 0
        self._unit_start = vocab.key_to_id[O5SpecialTokenKey.UNIT_START]
        self._spoken_start = vocab.key_to_id[O5SpecialTokenKey.AI_SPOKEN_SLOT_START]
        self._system_done = False
        self._in_unit_prefill = False

    def sync(self, output_ids: list[int]) -> None:
        n = len(output_ids)
        while self.pos < n:
            t = int(output_ids[self.pos])
            if not self._system_done:
                if t != self._unit_start:
                    self.pos += 1
                    continue
                self.fsm.advance(Abstract.SYSTEM_PREFILL)
                self._system_done = True
            if self._in_unit_prefill:
                if t != self._spoken_start:
                    self.pos += 1
                    continue
                self.fsm.advance(Abstract.UNIT_PREFILL)
                self._in_unit_prefill = False
            self.fsm.advance(self.vocab.symbol_of(t))
            self.pos += 1
            if t == self._unit_start:
                self._in_unit_prefill = True


@dataclass(frozen=True)
class FcTokenIdsPrefillPart:
    """A contiguous run of token ids that the language model embedding table can materialize directly."""

    token_ids: list[int]


@dataclass(frozen=True)
class FcAudioPrefillPart:
    """A system audio segment that must be materialized through the MiniCPM-o audio encoder."""

    segment: O5SystemAudioSegment


FcSystemPrefillPart: TypeAlias = FcTokenIdsPrefillPart | FcAudioPrefillPart
"""A token or audio part ordered as model input in FC system prefill."""


@dataclass(frozen=True)
class FcSystemPrefillPlan:
    """An auditable, lazily materializable FC system prefill plan."""

    parts: list[FcSystemPrefillPart]
    audit_token_ids: list[int]
    audio_segment_count: int


class FcEmbeddingResizeInfo(TypedDict):
    """The frozen result of the embedding table resize during FC prepare."""

    old_vocab: int
    new_vocab: int
    resized: bool
    need: int


class FcModelPrepareResult(TypedDict):
    """The frozen prepare result returned by the modeling capability to the shared View."""

    prefill_ids: list[int]
    resize_info: FcEmbeddingResizeInfo
    output_render: str
    generate_audio: bool
    tts_prompt_audio_path: str | None
    has_system_audio: bool
    input_mode: str


def _encode_ordinary(
    tokenizer: O5OrdinaryTokenizer,
    text: str,
) -> list[int]:
    """Encode text with the ordinary tokenizer without implicitly inserting control tokens."""

    if not text:
        return []
    return [token.token_id for token in tokenizer.encode_ordinary_with_offsets(text)]


def build_fc_system_prefill_plan(
    system: O5SystemContent,
    tokenizer: O5OrdinaryTokenizer,
    registry: O5SpecialTokenRegistry,
    tool_serializer: AbstractO5ToolSerializer,
) -> FcSystemPrefillPlan:
    """Build the local inference plan in the original O5 system order.

    Args:
        system: System text/audio segments and tool definitions.
        tokenizer: ordinary tokenizer adapter for the current model target.
        registry: special-token registry for the current tokenizer target.
        tool_serializer: tool serializer.

    Returns:
        A plan with ordered token/audio parts, a token-only audit sequence, and the audio segment count.
    """
    parts: list[FcSystemPrefillPart] = []
    audit_token_ids: list[int] = []

    def append_token_ids(token_ids: list[int]) -> None:
        """Append tokens and merge adjacent token parts into one contiguous run."""

        if not token_ids:
            return
        audit_token_ids.extend(token_ids)
        if parts and isinstance(parts[-1], FcTokenIdsPrefillPart):
            previous = parts[-1]
            parts[-1] = FcTokenIdsPrefillPart(token_ids=[*previous.token_ids, *token_ids])
            return
        parts.append(FcTokenIdsPrefillPart(token_ids=list(token_ids)))

    append_token_ids(
        [
            registry.get(O5SpecialTokenKey.IM_START).token_id,
            *_encode_ordinary(tokenizer, "system\n"),
        ]
    )

    audio_segment_count = 0
    for segment in system.segments:
        if isinstance(segment, O5SystemTextSegment) or (
            not isinstance(segment, O5SystemAudioSegment)
            and getattr(segment, "kind", None) == "text"
            and isinstance(getattr(segment, "text", None), str)
        ):
            append_token_ids(_encode_ordinary(tokenizer, segment.text))
            continue
        if isinstance(segment, O5SystemAudioSegment) or (
            getattr(segment, "kind", None) == "audio" and hasattr(getattr(segment, "audio", None), "get_tensor")
        ):
            append_token_ids([registry.get(O5SpecialTokenKey.AUDIO_START).token_id])
            parts.append(FcAudioPrefillPart(segment=segment))
            append_token_ids([registry.get(O5SpecialTokenKey.AUDIO_END).token_id])
            audio_segment_count += 1
            continue
        raise TypeError(
            "system.segments only supports O5SystemTextSegment/O5SystemAudioSegment, " f"got {type(segment).__name__}"
        )

    if system.tools:
        tool_block = tool_serializer.render_tool_system_block(system.tools)
        append_token_ids(_encode_ordinary(tokenizer, tool_block.preamble))
        append_token_ids(_encode_ordinary(tokenizer, tool_block.definitions))
        append_token_ids(_encode_ordinary(tokenizer, tool_block.guidelines))

    append_token_ids([registry.get(O5SpecialTokenKey.IM_END).token_id])
    return FcSystemPrefillPlan(
        parts=parts,
        audit_token_ids=audit_token_ids,
        audio_segment_count=audio_segment_count,
    )


def materialize_fc_system_embeddings(
    plan: FcSystemPrefillPlan,
    embed_token_ids: Callable[[list[int]], torch.Tensor],
    embed_audio: Callable[[O5SystemAudioSegment], torch.Tensor],
) -> torch.Tensor:
    """Materialize all parts in plan order and concatenate them exactly once.

    Args:
        plan: The ordered plan produced by `build_fc_system_prefill_plan`.
        embed_token_ids: Callback turning a contiguous token ids run into a `[length, hidden]` tensor.
        embed_audio: Callback turning one system audio segment into a tensor of the same layout.

    Returns:
        The full 2-D embedding tensor, ready to pass to `StreamDecoder.feed` in one call.
    """
    import torch

    embedding_parts: list[torch.Tensor] = []
    for part in plan.parts:
        if isinstance(part, FcTokenIdsPrefillPart):
            embedding_parts.append(embed_token_ids(part.token_ids))
        else:
            embedding_parts.append(embed_audio(part.segment))
    if not embedding_parts:
        raise ValueError("FC system prefill plan must not be empty")
    return torch.cat(embedding_parts, dim=0)
