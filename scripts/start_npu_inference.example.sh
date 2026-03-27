#!/usr/bin/env bash
# Example launcher for Ascend NPU multi-process inference.
# Set device IDs and process count to match your server, then:
#   chmod +x scripts/start_npu_inference.example.sh
#   ./scripts/start_npu_inference.example.sh

set -euo pipefail

# Visible NPUs (comma-separated indices). Example: 0,1,2,3,4,5,6,7
: "${ASCEND_RT_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"

# Optional NPU runtime tuning (same semantics as internal Ascend test scripts)
export ASCEND_RT_VISIBLE_DEVICES
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"

# Attention backend: 0 = fused_attn_score, 1 = ascend_laser_attention (self-attn)
export ALGO="${ALGO:-1}"

NPROC="${NPROC:-8}"
CONFIG="${CONFIG:-ovi/configs/inference/inference_fusion_ascend_8gpu.example.yaml}"

exec torchrun \
  --nnodes 1 \
  --nproc_per_node "${NPROC}" \
  inference.py --config-file "${CONFIG}"
