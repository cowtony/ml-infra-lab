#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${LLM_IMAGE_PATH:-}" && ! -f "$LLM_IMAGE_PATH" ]]; then
  printf 'Image not found: %s\n' "$LLM_IMAGE_PATH" >&2
  exit 1
fi
if [[ -n "${LLM_API_KEY:-}" ]]; then
  api_key="$LLM_API_KEY"
elif [[ -r "$root_dir/config/api-key" ]]; then
  api_key="$(tr -d '\r\n' < "$root_dir/config/api-key")"
else
  echo "Set LLM_API_KEY or provide config/api-key." >&2
  exit 1
fi
if [[ -z "$api_key" ]]; then
  echo "API key is empty." >&2
  exit 1
fi
port="${LLM_PORT:-8080}"
api_base="${LLM_API_BASE:-http://127.0.0.1:$port}"
api_base="${api_base%/}"
[[ "$api_base" == */v1 ]] || api_base="$api_base/v1"
model="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"
prompt="${1:-请用三句话解释什么是 ML Infra。}"
max_tokens="${LLM_MAX_TOKENS:-512}"
if [[ ! "$max_tokens" =~ ^[1-9][0-9]*$ ]]; then
  echo "LLM_MAX_TOKENS must be a positive integer." >&2
  exit 2
fi

payload="$(PROMPT="$prompt" MODEL="$model" MAX_TOKENS="$max_tokens" python3 - <<'PY'
import json
import os
import base64
import mimetypes

content = os.environ["PROMPT"]
image_path = os.environ.get("LLM_IMAGE_PATH")
if image_path:
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    mime = mimetypes.guess_type(image_path)[0] or "application/octet-stream"
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        {"type": "text", "text": content},
    ]
print(json.dumps({
    "model": os.environ["MODEL"],
    "messages": [{"role": "user", "content": content}],
    "temperature": 0.2,
    "max_tokens": int(os.environ["MAX_TOKENS"]),
}, ensure_ascii=False))
PY
)"

# Send JSON through stdin so large base64 images do not exceed shell argument limits.
printf '%s' "$payload" | curl --fail-with-body --silent --show-error \
  --connect-timeout 10 --max-time "${LLM_REQUEST_TIMEOUT:-600}" \
  "$api_base/chat/completions" \
  -H "Authorization: Bearer $api_key" \
  -H "Content-Type: application/json" \
  --data-binary @-

echo
