#!/usr/bin/env bash
# Image understanding via HTTP, not video/image generation.
# Usage: ./analyze-image.sh [qwen38|qwen35] picture.png ["question"]
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-config.sh"
model="qwen38"
if [[ $# -gt 0 ]] && is_model_alias "$1"; then
  model="$1"
  shift
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: ./analyze-image.sh [qwen38|qwen35] IMAGE [QUESTION]' >&2
  exit 2
fi
select_model "$model"
export LLM_MODEL="${LLM_MODEL:-$snapshot}"
export LLM_IMAGE_PATH="$1"
export LLM_MAX_TOKENS="${LLM_MAX_TOKENS:-1024}"
exec bash "$root_dir/scripts/http-request.sh" "${2:-请描述这张图片。}"
