#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

usage() {
  printf '%s\n' \
    "Usage: ./model.sh list" \
    "       ./model.sh {test|chat|serve|call|path} {qwen38|qwen35} [prompt]" \
    "" \
    "qwen38  Qwen3.8-Flash-Next-4bit (111.5 GB; experimental on 128 GB)" \
    "qwen35  Qwen3.5-122B-A10B-4bit  (69.6 GB; existing baseline)" \
    "" \
    "Run inference on M5Max_local. This script never downloads weights." \
    "See MODELS.md for the quick start."
}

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
    *)
      printf 'Unknown model: %s. Choose qwen38 or qwen35.\n' "$1" >&2
      exit 2
      ;;
  esac
  snapshot="$HF_HUB_CACHE/models--${repository//\//--}/snapshots/$revision"
}

check_snapshot() {
  # Resolve a pinned local snapshot, not an HF id that might trigger a download.
  python3 - "$snapshot" <<'PY'
import json
import struct
import sys
from pathlib import Path

snapshot = Path(sys.argv[1])
try:
    for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "model.safetensors.index.json",
    ):
        if not (snapshot / name).is_file():
            raise ValueError("missing " + name)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    weights = sorted(set(index["weight_map"].values()))
    if not weights:
        raise ValueError("empty weight index")
    tensor_bytes = 0
    for name in weights:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe weight path in index")
        path = snapshot / name
        if not path.is_file():
            raise ValueError("missing " + name)
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            if header_size > 32 * 1024 * 1024:
                raise ValueError("invalid header in " + name)
            header = json.loads(stream.read(header_size))
        data_end = max(
            (value["data_offsets"][1] for key, value in header.items()
             if key != "__metadata__"),
            default=0,
        )
        if path.stat().st_size != 8 + header_size + data_end:
            raise ValueError("incomplete or invalid " + name)
        tensor_bytes += data_end
    if tensor_bytes != index["metadata"]["total_size"]:
        raise ValueError("weight sizes do not match the index")
except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
    print("Local model cache is unavailable or incomplete: " + str(error), file=sys.stderr)
    print("Snapshot: " + str(snapshot), file=sys.stderr)
    print("Run on M5Max_local or set HF_HOME to an existing cache. No download started.",
          file=sys.stderr)
    sys.exit(1)
PY
}

action="${1:-help}"
case "$action" in
  help|-h|--help)
    usage
    exit 0
    ;;
  list)
    if [[ $# -ne 1 ]]; then
      usage >&2
      exit 2
    fi
    for alias in qwen38 qwen35; do
      select_model "$alias"
      if check_snapshot >/dev/null 2>&1; then
        state="cached (headers/sizes checked)"
      else
        state="not cached or incomplete"
      fi
      printf '%-7s %-52s %s\n' "$alias" "$repository" "$state"
    done
    printf '\nCache: %s\n' "$HF_HUB_CACHE"
    exit 0
    ;;
  test|chat|serve|call|path)
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage >&2
  exit 2
fi
if [[ $# -eq 3 && "$action" != test && "$action" != call ]]; then
  printf 'Only test and call accept a prompt argument.\n' >&2
  exit 2
fi
select_model "$2"
check_snapshot

if [[ "$action" == path ]]; then
  printf '%s\n' "$snapshot"
  exit 0
fi

export LLM_MODEL="$snapshot"
if [[ "$action" == call ]]; then
  exec bash "$root_dir/call-api.sh" "${3:-Answer briefly in Chinese: what is 2 + 2?}"
fi

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  printf 'Inference requires an Apple Silicon Mac. Run this on M5Max_local.\n' >&2
  exit 1
fi

prefill_step_size="${LLM_PREFILL_STEP_SIZE:-128}"
if [[ "$action" == test ]]; then
  max_tokens="${LLM_MAX_TOKENS:-64}"
else
  max_tokens="${LLM_MAX_TOKENS:-256}"
fi
if [[ ! "$prefill_step_size" =~ ^[1-9][0-9]*$ || ! "$max_tokens" =~ ^[1-9][0-9]*$ ]]; then
  printf 'LLM_MAX_TOKENS and LLM_PREFILL_STEP_SIZE must be positive integers.\n' >&2
  exit 2
fi

bin_dir="${MLX_VLM_BIN_DIR:-$HOME/.local/bin}"
case "$action" in
  test) tool="$bin_dir/mlx_vlm.generate" ;;
  chat) tool="$bin_dir/mlx_vlm.chat" ;;
  serve) tool="$bin_dir/mlx_vlm.server" ;;
esac
if [[ ! -x "$tool" ]]; then
  printf 'MLX tool not found: %s. See MODELS.md; no installation started.\n' "$tool" >&2
  exit 1
fi

printf 'Model: %s\nSnapshot: %s\n' "$repository" "$snapshot"
printf 'Offline only. Keep the lid open and connect power; Ctrl+C stops inference.\n'
if [[ "$2" == qwen38 ]]; then
  printf 'Warning: 103.9 GiB of weights leaves little headroom on a 128 GiB Mac.\n'
fi

case "$action" in
  test)
    exec /usr/bin/caffeinate -i /usr/bin/time -l "$tool" \
      --model "$snapshot" \
      --prompt "${3:-Answer briefly in Chinese: what is 2 + 2?}" \
      --max-tokens "$max_tokens" \
      --temperature 0.0 \
      --thinking-mode disabled \
      --prefill-step-size "$prefill_step_size" \
      --skip-special-tokens \
      --verbose
    ;;
  chat)
    exec /usr/bin/caffeinate -i "$tool" \
      --model "$snapshot" \
      --max-tokens "$max_tokens" \
      --temperature 0.7 \
      --thinking-mode disabled \
      --prefill-step-size "$prefill_step_size"
    ;;
  serve)
    api_key_file="$root_dir/config/api-key"
    if [[ ! -r "$api_key_file" ]]; then
      printf 'API key not found: %s. Existing keys are not copied automatically.\n' \
        "$api_key_file" >&2
      exit 1
    fi
    api_key="$(tr -d '\r\n' < "$api_key_file")"
    if [[ -z "$api_key" ]]; then
      printf 'API key is empty: %s\n' "$api_key_file" >&2
      exit 1
    fi
    host="${LLM_HOST:-127.0.0.1}"
    port="${LLM_PORT:-8080}"
    printf 'API: http://%s:%s (one decoding sequence at a time)\n' "$host" "$port"
    exec /usr/bin/caffeinate -i "$tool" \
      --model "$snapshot" \
      --host "$host" \
      --port "$port" \
      --api-key "$api_key" \
      --max-num-seqs 1 \
      --max-tokens "$max_tokens" \
      --prefill-step-size "$prefill_step_size"
    ;;
esac
