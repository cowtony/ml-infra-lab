#!/usr/bin/env bash
# Wan2.2 5B text-to-video; not an HTTP service. Usage: ./generate-video.sh ["prompt"] [out.mp4]
set -euo pipefail
root_dir="$(cd "$(dirname "$0")" && pwd)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: ./generate-video.sh ["prompt"] [output.mp4]'
  echo 'Settings: VIDEO_WIDTH=512 VIDEO_HEIGHT=320 VIDEO_FRAMES=49 VIDEO_STEPS=20 VIDEO_SEED=42'
  exit 0
fi
export HF_HOME="${HF_HOME:-$root_dir/models/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python="${VIDEO_PYTHON:-$root_dir/models/venvs/mlx-video/bin/python}"
model="$HF_HUB_CACHE/models--Anes1032--Wan2.2-TI2V-5B-mlx-q8/snapshots/9624723c94ddf509832555c45e223a035baa7d1c"
if [[ ! -x "$python" || ! -r "$model/model.safetensors" || ! -r "$model/t5_encoder.safetensors" || ! -r "$model/vae.safetensors" ]]; then
  echo 'Video environment or cached weights missing. Run on M5Max; no download started.' >&2
  exit 1
fi
if pgrep -f '[m]lx_vlm[./]server|[m]lx_video[./]models[./]wan_2[./]generate' >/dev/null 2>&1; then
  echo 'Another model is running. Stop it before starting this video job.' >&2
  exit 1
fi
output="${2:-$root_dir/models/outputs/wan22-demo.mp4}"
mkdir -p "$(dirname "$output")"
# Width/height must be multiples of 32; frame count must be 4n+1.
exec /usr/bin/caffeinate -i /usr/bin/time -l "$python" -m mlx_video.models.wan_2.generate \
  --model-dir "$model" --prompt "${1:-A curious orange tabby cat sitting on a wooden windowsill, slowly turning its head and blinking, warm afternoon sunlight, realistic fur, locked camera, cinematic close-up.}" \
  --width "${VIDEO_WIDTH:-512}" --height "${VIDEO_HEIGHT:-320}" \
  --num-frames "${VIDEO_FRAMES:-49}" --steps "${VIDEO_STEPS:-20}" \
  --seed "${VIDEO_SEED:-42}" --output-path "$output"
