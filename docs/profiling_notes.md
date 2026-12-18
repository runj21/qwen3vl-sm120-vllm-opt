# Profiling and reproduction notes

## Why PyTorch Profiler

In the tested WSL2/SM120 environment, Nsight Systems 2024.6.2 produced reports but no usable CUDA kernel events from the CUDA 13.0 workload. That is an observation for this toolchain, not a claim about all CUDA 13 or newer Nsight combinations. Missing events do not imply GPU inactivity. The successful route used the vLLM 0.33.0 worker PyTorch Profiler with CPU/CUDA activity and stack traces. Do not profile the requests used to compare normal latencies.

Run on Linux or WSL2 in an environment with vLLM installed; benchmark dependencies are requests, jsonschema, numpy, and opencv-python-headless. Each foreground launcher refuses to start if port 8000 or its chosen port is in use; it never stops other services.

    PROFILE_DIR=local-runs/traces bash scripts/launch_vllm_lmhead_fp8.sh /path/to/local-model 18082

In another shell, use the exact model ID from GET /v1/models:

    python3 scripts/bench_fixed64.py --model /path/to/local-model --images data/images --manifest data/manifest.json --output local-runs/profile-smoke --limit 1 --capture
    python3 scripts/profile_vllm_torch.py --traces local-runs/traces --out local-runs/trace-summary.json

Without --capture, this is a latency run; omit --limit to evaluate the whole manifest. For natural output, use bench_natural_audit.py: it warms the original XGrammar schema before measurement. Fixed64 omits the response format, disables early EOS, and verifies 64 completion tokens. Keep the endpoint otherwise idle. Only trust isolated /metrics increments with zero multimodal cache hits; inspect valid_cold_frames. IoU matching maximizes match count then total IoU; box-only and category-correct grille results are recorded separately. The archived tables are original experiment snapshots, not results of the repository packaging checks.

## Humming isolation and FP8 head attribution

In the first mixed launch, default Humming FP8 selection failed during NVRTC compilation (exit code 1). The mixed launcher excludes HummingFP8ScaledMMLinearKernel. Both NVFP4 arms exclude the tested competing FlashInfer kernels. Confirm CutlassNvFp4LinearKernel in the backbone startup log; for the head, correlate the GPU kernel back to its CUDA launch and enclosing logits_processor._apply_head scope. The archived worker summary shows 64 marlin::Marlin calls. Check the actual backend on other installations. For W4A16, check the startup log for Marlin rather than assuming the kernel from the name.

Build a separate checkpoint, never edit the source checkpoint:

    python3 scripts/quantize_lmhead_fp8.py --source models/original-nvfp4 --output models/mixed

The CPU-only builder expects the experiment's single-file checkpoint layout. It preserves non-head tensor bytes, separates the tied embedding, and writes FP8 E4M3 weights plus FP32 per-output-channel scales. It uses the tested vLLM compressed-tensors API. The published config is not a checkpoint. Upstream model assets and their terms are separate; weights are not distributed here.

Compact JSON is off by default and only enabled with VLLM_COMPACT_JSON=1. The launchers do not enable speculative decoding. Passing the schema is not evidence of detection quality, and this repository does not validate autonomous obstacle avoidance.

Re-score a saved natural run without contacting vLLM:

    python3 scripts/audit_iou.py --input local-runs/natural/source_baseline.json

## Scope of the archived results

The 20-image set is camera output from the wall-robot simulator, not a real-building validation set. “Cold” refers to multimodal cache state. The original README and numeric artifacts are reproduced without edits. The numbers are small-sample measurements for these settings, not a guarantee for other scenes or hardware.
