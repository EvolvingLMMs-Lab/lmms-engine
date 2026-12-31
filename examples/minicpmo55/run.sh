#!/bin/bash
# ####################################################################################
# # MiniCPM-o 5.5 Training Launch Script
# #
# # Supports simplex (turn-based image / audio / video / omni SFT), duplex /
# # agent timeline sessions, PEFT LoRA on the language / audio / speech modules
# # and TTS teacher forcing.  See docs/models/minicpmo55.md.
# ####################################################################################

NGPUS=8

# ----- Paths (edit these) -----
MODEL_PATH="openbmb/MiniCPM-o-5_5"      # or a local checkpoint path
DATA_PATH="/path/to/train.json"          # json / jsonl / parquet
DATA_FOLDER="/path/to/media/root"

# ----- Mode: "simplex" or "timeline" -----
MODE="simplex"

if [ "$MODE" = "timeline" ]; then
    CONFIG_NAME="timeline_config"
else
    CONFIG_NAME="example_config"
fi

CONFIG_DIR="$(cd "$(dirname "$0")" && pwd)"

torchrun --nproc_per_node=${NGPUS} --nnodes=1 --node_rank=0 \
    --master_addr=127.0.0.1 --master_port=12355 \
    -m lmms_engine.launch.cli \
    --config-path "${CONFIG_DIR}" \
    --config-name "${CONFIG_NAME}" \
    model_config.load_from_pretrained_path="${MODEL_PATH}" \
    dataset_config.processor_config.processor_name="${MODEL_PATH}" \
    dataset_config.datasets.0.path="${DATA_PATH}" \
    dataset_config.datasets.0.data_folder="${DATA_FOLDER}"

# EXAMPLES:
#   Quick debug run:
#     trainer_args.max_steps=5 trainer_args.print_batch_input_steps=1
#   LoRA runs (add a `lora_config` block under trainer_args, see
#   docs/models/minicpmo55.md for the audio / speech target regexes):
#     audio encoder LoRA   -> target_modules matches `(llm\.model|apm)\.layers\.\d+\.self_attn\.[qv]_proj`
#     audio projection     -> modules_to_save: [audio_projection_layer], fp32_modules: [audio_projection_layer]
#     speech decoder LoRA  -> target_modules also matches `tts\.model\.layers\.\d+\.self_attn\.[qv]_proj`
#   TTS teacher forcing:
#     dataset_config.extra_kwargs.speech=true (audio rows) / video_speech=true (rows with frames)
#   Multi-node (2 nodes, 8 GPUs each), on node 0 / node 1 respectively:
#     torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
#         --master_addr=<node0-ip> --master_port=12355 ...
