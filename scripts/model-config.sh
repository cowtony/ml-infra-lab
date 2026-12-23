#!/usr/bin/env bash
# Shared model names and pinned versions; sourcing this file does not load weights.
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
model_aliases=(qwen38 qwen35 qwen38-27b)

select_model() {
  case "$1" in
    qwen38)
      repository="mlx-community/Qwen3.8-Flash-Next-4bit"
      revision="07b5dc6c54600a359b87f1e53e7adf6351c72a2c"
      ;;
    qwen35)
      repository="mlx-community/Qwen3.5-122B-A10B-4bit"
      revision="e9c67b08899964be5fdd069bb1b4bc8907fe68f5"
      ;;
    qwen38-27b)
      repository="mlx-community/Qwen3.8-27B-8bit"
      revision="815b83c0df8ffd1d1b5244cf75fd6ef14fca9ef9"
      ;;
    *)
      printf 'Unknown model: %s. Choose %s.\n' "$1" "${model_aliases[*]}" >&2
      return 2
      ;;
  esac
  snapshot="$HF_HUB_CACHE/models--${repository//\//--}/snapshots/$revision"
}

is_model_alias() {
  (select_model "$1") >/dev/null 2>&1
}
