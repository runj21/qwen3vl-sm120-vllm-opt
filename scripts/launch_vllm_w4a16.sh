#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ "${1:-}" == --help || $# == 0 ]]; then
  echo 'Usage: bash scripts/launch_vllm_w4a16.sh MODEL_DIR [PORT]'
  exit 0
fi
exec bash "$here/launch_vllm.sh" w4a16 "$@"
