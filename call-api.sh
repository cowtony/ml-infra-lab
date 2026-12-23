#!/usr/bin/env bash
# HTTP only; never loads weights. Usage: ./call-api.sh [qwen38|qwen35] "question"
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-config.sh"
model="qwen38"
if [[ $# -gt 0 ]] && is_model_alias "$1"; then
  model="$1"
  shift # Remove the optional model argument; the remaining argument is the prompt.
fi
[[ $# -le 1 ]] || { echo 'Usage: ./call-api.sh [MODEL] ["question"]' >&2; exit 2; }
select_model "$model"
export LLM_MODEL="${LLM_MODEL:-$snapshot}"
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-256}"
unset LLM_IMAGE_PATH
exec bash "$root_dir/scripts/http-request.sh" "${1:-你好}"
