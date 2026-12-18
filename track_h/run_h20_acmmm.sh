#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Minimal ACM MM 2027 unified H20 closure run (~6-10 min, zero-approx / no-pooling):
#   1) flux-spatial-microbench (zero_approx: SM90 57-layer standalone fused QK+RoPE+KV + parity,
#      Hopper CUDNN_ATTENTION, and 57-layer 1x shared-plan vs 57x per-layer prep)
#   2) flux-spatial-1024 (n=6 stratified pad64: dense, base_k819, fused_qk_k832)
#   3) flux-spatial-1536 (n=3 local pad64 high-res scaling: dense/base_k1843, fused_qk_k1856)
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

export SPARSEEDIT_H12_COHORT_PROFILE="${SPARSEEDIT_H12_COHORT_PROFILE:-acmmm_minimal}"
export SPARSEEDIT_H12_LAYOUTS="${SPARSEEDIT_H12_LAYOUTS:-pad64}"
export SPARSEEDIT_H12_CASES="${SPARSEEDIT_H12_CASES:-6}"
export SPARSEEDIT_H12_1536_CASES="${SPARSEEDIT_H12_1536_CASES:-3}"
export SPARSEEDIT_H12_INCLUDE_POOLED_BG="${SPARSEEDIT_H12_INCLUDE_POOLED_BG:-0}"
export SPARSEEDIT_H12_MICROBENCH_MODE="${SPARSEEDIT_H12_MICROBENCH_MODE:-zero_approx}"

has_shards=0
has_mode=0
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-1536-dense)
            export SPARSEEDIT_H12_1536_INCLUDE_DENSE=0
            ;;
        --include-pooled-bg)
            export SPARSEEDIT_H12_INCLUDE_POOLED_BG=1
            ;;
        --full-microbench)
            export SPARSEEDIT_H12_MICROBENCH_MODE=full
            ;;
        --shards)
            has_shards=1
            args+=("$1")
            ;;
        --formal|--cal3|--run-mode)
            has_mode=1
            args+=("$1")
            ;;
        *)
            args+=("$1")
            ;;
    esac
    shift
done

cmd=(bash "$here/run_h20_spatial.sh")
if [[ $has_mode -eq 0 ]]; then
    cmd+=(--formal)
fi
if [[ $has_shards -eq 0 ]]; then
    cmd+=(--shards flux-spatial-microbench flux-spatial-1024 flux-spatial-1536)
fi
exec "${cmd[@]}" "${args[@]}"
