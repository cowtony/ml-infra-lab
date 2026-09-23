#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "用法: $0 <图片路径> [问题]"
  echo "示例: $0 ~/Desktop/test.png '请识别图片中的文字并总结内容。'"
  exit 1
fi

root_dir="$(cd "$(dirname "$0")" && pwd)"
image_path="$1"
prompt="${2:-请详细描述这张图片，并识别其中的文字、物体和重要信息。}"
api_key="$(tr -d '\r\n' < "$root_dir/config/api-key")"
port="${LLM_PORT:-8080}"
api_base="${LLM_API_BASE:-http://127.0.0.1:$port}"
model="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"

if [[ ! -f "$image_path" ]]; then
  echo "找不到图片: $image_path" >&2
  exit 1
fi

IMAGE_PATH="$image_path" PROMPT="$prompt" MODEL="$model" python3 - <<'PY' | \
  curl --fail-with-body --silent --show-error \
    "$api_base/v1/chat/completions" \
    -H "Authorization: Bearer $api_key" \
    -H "Content-Type: application/json" \
    --data-binary @-
import base64
import json
import mimetypes
import os

path = os.environ["IMAGE_PATH"]
mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
with open(path, "rb") as image_file:
    encoded = base64.b64encode(image_file.read()).decode("ascii")

print(json.dumps({
    "model": os.environ["MODEL"],
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            {"type": "text", "text": os.environ["PROMPT"]},
        ],
    }],
    "max_tokens": 1024,
}, ensure_ascii=False))
PY

echo
