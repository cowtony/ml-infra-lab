#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd "$(dirname "$0")/.." && pwd)"
manifest="${1:?Pass a download manifest.json}"
queue="${2:?Choose text or video}"
[[ "$queue" == text || "$queue" == video ]] || exit 2
state="$(dirname "$manifest")/$queue"
mkdir -p "$state"
printf 'running\n' > "$state/queue.status"
failed=0

records="$(python3 - "$manifest" "$queue" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
for item in data["models"] + data.get("dependencies", []):
    if item["queue"] == sys.argv[2]:
        print("\t".join((item["status_prefix"], item["repo_id"],
                         item["revision"], " ".join(item.get("files", [])))))
PY
)"
[[ -n "$records" ]] || { echo "No models in queue: $queue" >&2; exit 1; }

while IFS=$'\t' read -r name model revision files; do
  args=("$model")
  if [[ -n "$files" ]]; then
    read -r -a selected <<< "$files"
    args+=("${selected[@]}")
  fi
  printf 'queued\n' > "$state/$name.status"
  for attempt in 1 2 3; do
    printf 'downloading\n' > "$state/$name.status"
    printf '\nRestart attempt %s (HTTP, Xet disabled): %s\n' "$attempt" "$model" \
      >> "$state/$name.log"
    if HF_HUB_DISABLE_XET=1 HF_DOWNLOAD_WORKERS=1 \
      bash "$root_dir/download-model.sh" "${args[@]}" \
      --revision "$revision" >> "$state/$name.log" 2>&1; then
      status=0
      break
    else
      status=$?
      if [[ "$attempt" != 3 ]]; then sleep 30; fi
    fi
  done
  printf '%s\n' "$status" > "$state/$name.exit_code"
  if [[ "$status" == 0 ]]; then
    printf 'complete\n' > "$state/$name.status"
  else
    printf 'failed\n' > "$state/$name.status"
    failed=1
  fi
done <<< "$records"

if [[ "$failed" == 0 ]]; then
  printf 'complete\n' > "$state/queue.status"
else
  printf 'failed\n' > "$state/queue.status"
fi
exit "$failed"
