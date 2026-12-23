#!/usr/bin/env bash
# Terminal chat; keeps weights loaded until /exit. Usage: ./chat-qwen.sh [qwen38|qwen35]
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-runtime.sh"
[[ $# -le 1 ]] || { echo 'Usage: ./chat-qwen.sh [MODEL]' >&2; exit 2; }
prepare_model "${1:-qwen38}" chat 256
exec /usr/bin/caffeinate -i "$tool" --model "$snapshot" \
  --max-tokens "$max_tokens" --temperature 0.7 --thinking-mode disabled \
  --prefill-step-size "$prefill_step_size"
