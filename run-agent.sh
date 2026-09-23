#!/usr/bin/env bash

set -euo pipefail

root_dir="$(cd "$(dirname "$0")" && pwd)"
export LLM_API_BASE="${LLM_API_BASE:-http://127.0.0.1:8080}"
export LLM_MODEL="${LLM_MODEL:-mlx-community/Qwen3.5-122B-A10B-4bit}"
export AGENT_WORKSPACE="${AGENT_WORKSPACE:-$root_dir/agent-workspace}"

exec python3 "$root_dir/agent/agent.py" "$@"
