#!/usr/bin/env bash
# Utilities and legacy entry: ./model.sh list | path qwen38 | test qwen38 "question"
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
source "$root_dir/scripts/model-runtime.sh"
usage() {
  echo 'Usage: ./model.sh list | path MODEL | test MODEL ["question"]'
  echo 'Legacy: ./model.sh {serve|chat|call} MODEL ["question"]'
  echo 'This script never downloads weights. See README.md.'
}
action="${1:-help}"
case "$action" in
  help|-h|--help) usage; exit 0 ;;
  list)
    [[ $# -eq 1 ]] || { usage >&2; exit 2; }
    for alias in "${model_aliases[@]}"; do
      select_model "$alias"
      if check_snapshot >/dev/null 2>&1; then
        state="cached (headers/sizes checked)"
      else
        state="not cached or incomplete"
      fi
      printf '%-7s %-52s %s\n' "$alias" "$repository" "$state"
    done
    printf '\nCache: %s\n' "$HF_HUB_CACHE"
    exit 0 ;;
  path|test|serve|chat|call) ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -ge 2 && $# -le 3 ]] || { usage >&2; exit 2; }
if [[ $# -eq 3 && "$action" != test && "$action" != call ]]; then
  echo 'Only test and call accept a prompt argument.' >&2
  exit 2
fi
select_model "$2"
case "$action" in
  serve) exec bash "$root_dir/start-server.sh" "$2" ;;
  chat) exec bash "$root_dir/chat-qwen.sh" "$2" ;;
  call) exec bash "$root_dir/call-api.sh" "$2" "${3:-你好}" ;;
  path) check_snapshot; printf '%s\n' "$snapshot"; exit 0 ;;
esac
prepare_model "$2" generate 64
exec /usr/bin/caffeinate -i /usr/bin/time -l "$tool" --model "$snapshot" \
  --prompt "${3:-Answer briefly in Chinese: what is 2 + 2?}" \
  --max-tokens "$max_tokens" --temperature 0.0 --thinking-mode disabled \
  --prefill-step-size "$prefill_step_size" --skip-special-tokens --verbose
