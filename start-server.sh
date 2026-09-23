#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "$0")" && pwd)"
api_key_file="$root_dir/config/api-key"

if [[ ! -r "$api_key_file" ]]; then
  echo "无法读取 API Key: $api_key_file" >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
api_key="$(tr -d '\r\n' < "$api_key_file")"
model="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"
host="${LLM_HOST:-0.0.0.0}"
port="${LLM_PORT:-8080}"
max_num_seqs="${LLM_MAX_NUM_SEQS:-2}"

echo "模型: $model"
echo "API 将监听: http://$host:$port"
echo "本机访问地址: http://127.0.0.1:$port"
echo "局域网访问地址: http://Mus-MacBook-Pro.local:$port"
echo "按 Ctrl+C 停止服务并释放模型内存。"

exec "$HOME/.local/bin/mlx_vlm.server" \
  --host "$host" \
  --port "$port" \
  --api-key "$api_key" \
  --model "$model" \
  --max-num-seqs "$max_num_seqs"
