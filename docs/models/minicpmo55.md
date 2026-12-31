# MiniCPM-o 5.5 Training

## Overview

MiniCPM-o 5.5 is a 35B-A3B MoE end-to-end omni-modal model (Qwen3.5-MoE text
backbone + MiniCPM-V 4.7 vision tower + Whisper audio encoder + MiniCPM TTS
decoder) from OpenBMB.  It supports vision, speech, full-duplex streaming and
agentic tool use.

The lmms-engine integration vendors the upstream model code under
`src/lmms_engine/models/minicpmo55/` and registers it as `minicpmo55`.  The
official 5.5 checkpoint (`"model_type": "minicpmo"`, `"version": "5.0"`) is
dispatched through the 4.5 config's `from_dict` to `MiniCPMO55Config`, so the
checkpoint loads without `trust_remote_code`.

Three data pipelines are supported through a single set of registered
components:

| Component | Name |
|-----------|------|
| Model | `minicpmo55` |
| Processor | `minicpmo55` |
| Simplex dataset (turn-based image / audio / video / omni SFT) | `minicpmo55_iterable` |
| Timeline dataset (duplex / agent slot protocol) | `minicpmo55_timeline_iterable` |
| Collator | `MiniCPMO55Collator` |

## Supported Features

| Feature | Support |
|---------|---------|
| **Single-node DDP (`hf_trainer`)** | ✅ |
| **LoRA (language / audio encoder / speech decoder Q, V)** | ✅ |
| **Audio projection full fine-tune (fp32)** | ✅ |
| **TTS teacher forcing** | ✅ |
| **Gradient checkpointing** | ✅ |
| **Resume / checkpointing** | ✅ |
| **Adapter export / reload** | ✅ |
| **FSDP2** | ❌ |
| **USP** | ❌ |
| **Muon Optimizer** | ❌ |
| **Liger Kernel** | ❌ |
| **Packing** | ❌ |
| **NSA** | ❌ |
| **Expert Parallelism** | ❌ |

**Highlights**: omni-modal understanding (image, multi-image, multi-turn, audio,
video, audio+video), duplex listen/speak decisions, agent tool calls and
returns, external interruptions, reference audio, TTS speech supervision and
per-module LoRA control.

### Requirements

MiniCPM-o 5.5 needs `transformers >= 5.20.2` (for the MiniCPM-V 4.7 vision
modules used by the checkpoint).  `transformers 5.20.2` is the last release
supporting Python 3.10 (Python 3.11+ images can use newer 5.x releases).

## Quick Start

See the example configurations and run script:

- **Simplex**: [examples/minicpmo55/example_config.yaml](../../examples/minicpmo55/example_config.yaml)
- **Timeline (duplex / agent)**: [examples/minicpmo55/timeline_config.yaml](../../examples/minicpmo55/timeline_config.yaml)
- **Run Script**: [examples/minicpmo55/run.sh](../../examples/minicpmo55/run.sh)

```bash
bash examples/minicpmo55/run.sh
```

Both example configurations train Q/V LoRA adapters on the language model
(rank 4, alpha 8, as in the reference recipe) with single-node DDP: the model
is 35B parameters, so plain full fine-tuning under DDP does not fit on 80 GB
GPUs.  The datasets are iterable (no length), so `trainer_args.max_steps` must
be a positive value under `hf_trainer`.

## Key Configuration

```yaml
trainer_type: hf_trainer            # single-node DDP

dataset_config:
  dataset_type: minicpmo55_iterable # or minicpmo55_timeline_iterable
  processor_config:
    processor_type: minicpmo55
    extra_kwargs:
      max_slice_nums: 9
  video_backend: decord
  fps: 1.0

model_config:
  load_from_pretrained_path: openbmb/MiniCPM-o-5_5
  attn_implementation: sdpa

trainer_args:
  gradient_checkpointing: true
  fsdp2: false
  ddp_find_unused_parameters: true  # mixed-modality batches
  lora_config:
    r: 4
    lora_alpha: 8
    lora_dropout: 0.0
    target_modules: 'llm\.model\.layers\.\d+\.self_attn\.[qv]_proj'
```

### LoRA and audio / speech tuning modes

`trainer_args.lora_config` accepts any `peft.LoraConfig` keyword plus one
lmms-engine extension: `fp32_modules` lists modules cast to float32 before the
adapters are installed (so fully fine-tuned projections keep fp32 master
weights).  The 5.5 training modes map onto `lora_config` as follows:

| Mode | `lora_config` |
|------|---------------|
| Language Q/V LoRA (default) | `target_modules: 'llm\.model\.layers\.\d+\.self_attn\.[qv]_proj'` |
| Audio encoder LoRA (`apm`) | `target_modules: '(llm\.model|apm)\.layers\.\d+\.self_attn\.[qv]_proj'` |
| Audio projection fine-tune | add `modules_to_save: [audio_projection_layer]` and `fp32_modules: [audio_projection_layer]` |
| Audio encoder + projection | combine both of the above (`apm` in the regex, projection in `modules_to_save`) |
| Speech decoder LoRA | add `tts\.model` to the target regex: `'(llm\.model|tts\.model)\.layers\.\d+\.self_attn\.[qv]_proj'` |

Speech supervision is enabled on the timeline dataset:

```yaml
dataset_config:
  extra_kwargs:
    speech: true        # speech targets (`codes`) for audio-only sessions
    video_speech: true  # speech targets for sessions with frames / video
```

With `speech`/`video_speech` enabled each `speak` event must carry `codes`
(1-25 25 Hz codec ids from the matching speech tokenizer; the compiler appends
the speech EOS `6561`).  The TTS decoder is then trained with teacher forcing:
the LM loss is the usual causal-LM loss over the language labels and a speech
loss (`0.2 * mean code CE`, weighted across ranks by the number of active
speech sequences) is added on the interleaved text/speech teacher-forcing
sequence.

### Reloading adapters

PEFT adapters are written to the output directory (`adapter_config.json`,
`adapter_model.safetensors`).  When the adapter contains a fully fine-tuned
`audio_projection_layer` (saved in fp32 via `fp32_modules`), reload it
without a bf16 storage round trip:

```python
from peft import PeftConfig, get_peft_model, set_peft_model_state_dict
from peft.tuners.tuners_utils import cast_adapter_dtype
from safetensors.torch import load_file

config = PeftConfig.from_pretrained(adapter_dir)
config.inference_mode = True
if "audio_projection_layer" in (config.modules_to_save or []):
    model.audio_projection_layer.float()          # fp32 storage before PEFT clones it
model = get_peft_model(model, config, adapter_name="reload")
cast_adapter_dtype(model, "reload")               # fp32 adapter storage for the LoRA tensors
set_peft_model_state_dict(model, load_file(f"{adapter_dir}/adapter_model.safetensors"), adapter_name="reload")
model.set_adapter("reload")
```

When `lora_config` is used the base model is frozen by PEFT (no
`freeze_modules` needed).  `freeze_modules` still works for full fine-tuning
configurations and resolves dotted paths through the PEFT wrapper.

## Data Formats

### Simplex (`minicpmo55_iterable`)

OpenAI-style chat messages.  Content items are consumed in order:

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "img.jpg"}},
    {"type": "audio_url", "audio_url": {"url": "speech.wav"}},
    {"type": "video_url", "video_url": {"url": "clip.mp4", "video_audio": true}},
    {"type": "text", "text": "Describe what you see and hear."}]},
  {"role": "assistant", "content": [{"type": "text", "text": "It shows ..."}]}]}
```

- Single / multi image, multi-turn dialogues and mixed-modality turns are all
  supported by the same format.
- `video_url` decodes uniformly sampled frames (at `dataset_config.fps`, capped
  at 10 fps) into single-slice images; with `"video_audio": true` each frame
  also carries its aligned 1-second audio segment (omni audio+video training).
- Only assistant message content (and its `<|im_end|>`) is supervised.

### Timeline / duplex / agent (`minicpmo55_timeline_iterable`)

One JSONL row per session; every integer second of the session audio (or video)
is one unit with exactly one `listen` or `speak` decision.  The compiler builds
the O5 slot protocol (`<unit> ... <slot> listen/speak <slot_mid> tool_call /
no_action <slot_close> </unit>`):

```json
{"id": "example", "system": "Use the clock.",
 "tools": [{"type": "function", "function": {"name": "clock", "description": "Get the current hour",
            "parameters": {"type": "object", "properties": {}}}}],
 "audio": "user.wav", "reference_audio": "ref.wav",
 "events": [
   {"time": 0, "type": "listen"},
   {"time": 1, "type": "listen"},
   {"time": 1, "type": "tool_call", "name": "clock", "call_id": "c1", "arguments": {}},
   {"time": 2, "type": "tool_return", "call_id": "c1", "text": {"hour": 3}},
   {"time": 2, "type": "listen"},
   {"time": 3, "type": "speak", "text": "three o'clock", "codes": [10, 20, 30]},
   {"time": 4, "type": "interrupt"},
   {"time": 4, "type": "listen"}]}
```

- `listen` / `speak` (with `text` and, for speech supervision, `codes`) are
  supervised; `tool_call` / `tool_return` / `no_action` / `speak` text are
  supervised in their slot.
- `interrupt` is an external event paired with a `listen` decision in the same
  unit; the interrupt event itself is masked.
- `reference_audio` is an optional 0.09-30 s clip rendered in the system
  message as reference audio (masked).
- Video sessions use `"frames": [f0.png, ...]` plus whole-second `audio` (one
  frame per second), or a single `"video": "clip.mp4"` with one frame per
  second of its audio track.  Frames are placed before the per-second audio in
  each unit.
- `tool_call` needs a declared tool and a unique `call_id`; every call needs a
  later `tool_return` in a following unit.
- Audio must be mono 16 kHz trimmed/padded to whole one-second units.

## Freezing Modules

For full fine-tuning configurations, `trainer_args.freeze_modules` lists dotted
attribute paths from the model root that stay frozen (`["tts"]`, `["apm"]`,
`["apm", "audio_projection_layer"]`, `["tts", "vpm", "resampler"]`, ...).
With `lora_config` the base model is frozen automatically by PEFT.
