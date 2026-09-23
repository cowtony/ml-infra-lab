#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "$0")" && pwd)"
api_key="$(tr -d '\r\n' < "$root_dir/config/api-key")"
port="${LLM_PORT:-8080}"
api_base="${LLM_API_BASE:-http://127.0.0.1:$port}"
model="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"
prompt="${1:-请用三句话解释什么是 ML Infra。}"

payload="$(PROMPT="$prompt" MODEL="$model" python3 - <<'PY'
import json
import os

print(json.dumps({
    "model": os.environ["MODEL"],
    "messages": [{"role": "user", "content": os.environ["PROMPT"]}],
    "temperature": 0.2,
    "max_tokens": 512,
}, ensure_ascii=False))
PY
)"

curl --fail-with-body --silent --show-error \
  "$api_base/v1/chat/completions" \
  -H "Authorization: Bearer $api_key" \
  -H "Content-Type: application/json" \
  --data "$payload"

echo
