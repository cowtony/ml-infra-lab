#!/bin/zsh

root_dir="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
model="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"

exec "$HOME/.local/bin/mlx_vlm.chat" \
  --model "$model"
