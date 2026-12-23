#!/usr/bin/env bash
# Load once and serve HTTP until Ctrl+C. Usage: ./start-server.sh [qwen38|qwen35]
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-runtime.sh"
[[ $# -le 1 ]] || { echo 'Usage: ./start-server.sh [MODEL]' >&2; exit 2; }
prepare_model "${1:-qwen38}" server 256
host="${LLM_HOST:-127.0.0.1}"
port="${LLM_PORT:-8080}"
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo 'LLM_PORT must be an integer between 1 and 65535.' >&2
  exit 2
fi
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $port is occupied. No additional model was loaded." >&2
  exit 1
fi
if [[ -n "${LLM_API_KEY:-}" ]]; then
  api_key="$LLM_API_KEY"
elif [[ -r "$root_dir/config/api-key" ]]; then
  api_key="$(tr -d '\r\n' < "$root_dir/config/api-key")"
else
  echo 'API key not found: provide config/api-key or LLM_API_KEY.' >&2
  exit 1
fi
[[ -n "$api_key" ]] || { echo 'API key is empty.' >&2; exit 1; }
export MLX_VLM_SERVER_API_KEY="$api_key"
printf 'API: http://%s:%s/v1 · model stays loaded until the server stops.\n' "$host" "$port"
exec /usr/bin/caffeinate -i "$tool" --model "$snapshot" \
  --host "$host" --port "$port" --max-num-seqs 1 \
  --max-tokens "$max_tokens" --prefill-step-size "$prefill_step_size"
