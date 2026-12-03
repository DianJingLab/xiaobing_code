#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/test_pipe_selector.sh [live_pose.py options]
Desktop eight-class selector. Default model directory: ../8-model-ply.
Override with PIPE_MODEL_DIR or --pipe-model-dir; set initial class with --class-id (0–7).
Requires the Spark desktop, Gemini camera and the existing FoundationPose runtime.
HELP
  exit 0
fi
if [[ -z ${DISPLAY:-} ]]; then
  echo 'Run from the Spark desktop (DISPLAY is not set).' >&2
  exit 2
fi
exec bash scripts/run_330s.sh --pipe-model-dir "${PIPE_MODEL_DIR:-../8-model-ply}" \
  --orientation-mode raw "$@"
