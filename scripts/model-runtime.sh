#!/usr/bin/env bash
# Shared preparation only. Root scripts own the commands they execute.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/model-config.sh"

check_snapshot() {
  python3 "$root_dir/scripts/check-model.py" "$snapshot"
}

prepare_model() {
  select_model "$1"
  check_snapshot
  if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo 'Inference requires an Apple Silicon Mac. Run this on M5Max.' >&2
    exit 1
  fi
  max_tokens="${LLM_MAX_TOKENS:-$3}"
  prefill_step_size="${LLM_PREFILL_STEP_SIZE:-128}"
  if [[ ! "$max_tokens" =~ ^[1-9][0-9]*$ || ! "$prefill_step_size" =~ ^[1-9][0-9]*$ ]]; then
    echo 'LLM_MAX_TOKENS and LLM_PREFILL_STEP_SIZE must be positive integers.' >&2
    exit 2
  fi
  tool="${MLX_VLM_BIN_DIR:-$HOME/.local/bin}/mlx_vlm.$2"
  if [[ ! -x "$tool" ]]; then
    printf 'MLX tool not found: %s. See README.md; no installation started.\n' "$tool" >&2
    exit 1
  fi
  if pgrep -f '[m]lx_vlm[./](server|chat|generate)|[m]lx_video[./]models[./]wan_2[./]generate' >/dev/null 2>&1; then
    echo 'A model is already running. Use model.sh call instead. No additional model was loaded.' >&2
    exit 1
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  printf 'Model: %s\nSnapshot: %s\n' "$repository" "$snapshot"
  echo 'Offline only. Keep the lid open and connect power; Ctrl+C stops inference.'
  if [[ "$1" == qwen38 ]]; then
    echo 'Warning: 103.9 GiB of weights leaves little headroom on a 128 GiB Mac.'
  fi
}
