#!/usr/bin/env bash
# File tools + HTTP calls, not another model. Usage: ./run-agent.sh [qwen38|qwen35] ["task"]
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-config.sh"
model="qwen38"
if [[ $# -gt 0 ]] && is_model_alias "$1"; then
  model="$1"
  shift
fi
select_model "$model"
export LLM_MODEL="${LLM_MODEL:-$snapshot}"
export LLM_API_BASE="${LLM_API_BASE:-http://127.0.0.1:${LLM_PORT:-8080}}"
# The agent may write only inside this workspace; weights belong to the HTTP server.
export AGENT_WORKSPACE="${AGENT_WORKSPACE:-$root_dir/agent-workspace}"
exec python3 "$root_dir/agent/agent.py" "$@"
