#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo 'Usage: bash launch_vllm.sh {fp8-eager|fp8-graph|w4a16|nvfp4|lmhead-fp8} MODEL_DIR [PORT]'
  echo 'Optional environment: VLLM_BIN, GPU_MEMORY_UTILIZATION, VLLM_COMPACT_JSON=1, PROFILE_DIR'
}
if [[ "${1:-}" == --help || $# == 0 ]]; then usage; exit 0; fi
if (( $# < 2 || $# > 3 )); then usage >&2; exit 2; fi
arm="$1" model="$2" port="${3:-18082}"
[[ "$port" =~ ^[0-9]{4,5}$ ]] && (( 10#$port >= 1024 && 10#$port <= 65535 && 10#$port != 8000 )) || {
  echo 'Choose an isolated benchmark port other than 8000.' >&2; exit 2;
}
[[ -s "$model/config.json" ]] || { echo 'Model directory is missing config.json.' >&2; exit 2; }
command -v ss >/dev/null
command -v "${VLLM_BIN:-vllm}" >/dev/null
production="$(ss -H -ltn 'sport = :8000')"
isolated="$(ss -H -ltn "sport = :$port")"
[[ -z "$production" && -z "$isolated" ]] || { echo 'Refusing to stack with an existing listener.' >&2; exit 3; }
memory="${GPU_MEMORY_UTILIZATION:-0.60}"
vram="$(nvidia-smi -i 0 --query-gpu=memory.total,memory.free --format=csv,noheader,nounits)"
awk -F, -v use="$memory" 'NF==2 && use>0 && use<=1 && $2 >= use*$1+512 {ok=1} END{exit !ok}' <<< "$vram" || {
  echo "Insufficient free memory for this allocation: $vram MiB" >&2; exit 3;
}
export CUDA_VISIBLE_DEVICES=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VLLM_DISABLED_KERNELS
kernels='FlashInferCuteDslNvFp4LinearKernel,FlashInferCutlassNvFp4LinearKernel,FlashInferB12xNvFp4LinearKernel'
args=(serve "$model" --host 127.0.0.1 --port "$port" --dtype bfloat16
      --disable-flashinfer-autotune --max-model-len 8192 --max-num-seqs 1
      --limit-mm-per-prompt.video 0 --gpu-memory-utilization "$memory"
      --enable-auto-tool-choice --tool-call-parser hermes)
graph=(--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}')
case "$arm" in
  fp8-eager) args+=(--enforce-eager);;
  fp8-graph|w4a16) args+=("${graph[@]}");;
  nvfp4) args+=("${graph[@]}"); export VLLM_DISABLED_KERNELS="$kernels";;
  lmhead-fp8) args+=("${graph[@]}"); export VLLM_DISABLED_KERNELS="$kernels,HummingFP8ScaledMMLinearKernel";;
  *) usage >&2; exit 2;;
esac
case "${VLLM_COMPACT_JSON:-0}" in
  0) args+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":false}');;
  1) args+=(--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}');;
  *) echo 'VLLM_COMPACT_JSON must be 0 or 1.' >&2; exit 2;;
esac
if [[ -n "${PROFILE_DIR:-}" ]]; then
  mkdir -p -- "$PROFILE_DIR"
  profile="$(python3 -c 'import json,sys,os; print(json.dumps(dict(profiler="torch",torch_profiler_dir=os.path.abspath(sys.argv[1]),torch_profiler_activities=["CPU","CUDA"],torch_profiler_with_stack=True,torch_profiler_use_gzip=True)))' "$PROFILE_DIR")"
  args+=(--profiler-config "$profile")
fi
exec "${VLLM_BIN:-vllm}" "${args[@]}"
