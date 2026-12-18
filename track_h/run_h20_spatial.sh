#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage H12: FLUX Spatial Kernels + Structural-to-System Coupling on H20 SM90.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

has_shards=0
include_ncu=0
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --formal)
            args+=(--run-mode formal)
            ;;
        --cal3)
            args+=(--run-mode cal3)
            ;;
        --shards)
            has_shards=1
            args+=("$1")
            ;;
        --ncu)
            include_ncu=1
            ;;
        --no-ncu)
            include_ncu=0
            ;;
        *)
            args+=("$1")
            ;;
    esac
    shift
done

cmd=(bash "$here/run_h20.sh" --stages H12)
if [[ $has_shards -eq 0 ]]; then
    cmd+=(--shards flux-spatial-microbench flux-spatial-768 flux-spatial-1024 flux-spatial-1536)
fi
if [[ $include_ncu -eq 1 ]]; then
    cmd+=(--ncu)
fi
exec "${cmd[@]}" "${args[@]}"
