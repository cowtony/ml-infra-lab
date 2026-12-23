#!/usr/bin/env bash
# Save files to disk only. Usage: ./download-model.sh OWNER/MODEL [--revision COMMIT]
# Example: ./download-model.sh mlx-community/Qwen3.8-27B-8bit
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -eq 0 || "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: ./download-model.sh REPO_ID [files...] [--revision COMMIT]" >&2
  if [[ $# -eq 0 ]]; then exit 2; else exit 0; fi
fi
# Change HF_HOME to reuse another disk/cache; repeating a download reuses cached files.
export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" # HTTP fallback for the CAS errors.
# hf is the Hugging Face Python CLI in the installed MLX tool environment.
hf="${HF_CLI:-$HOME/.local/share/uv/tools/mlx-vlm/bin/hf}"
if [[ ! -x "$hf" ]]; then
  echo "Hugging Face CLI not found: $hf. Run on M5Max or set HF_CLI." >&2
  exit 1
fi
exec /usr/bin/caffeinate -i "$hf" download "$@" \
  --cache-dir "$HF_HUB_CACHE" --max-workers "${HF_DOWNLOAD_WORKERS:-1}"
