#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Four H9 follow-ups, thirteen H10 shards, two H11 shards and optional H5 counters.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
bash "$here/run_h20.sh" --stages H9 H10 H11 --shards \
    qwen-traj-masked-768 qwen-traj-masked-1024 selector-late-768 longcat-warm-1024 \
    fixed48-flux-768 fixed48-flux-1024 fixed48-qwen-768 fixed48-qwen-1024 fixed48-longcat-1024 \
    perlayer-768 controller-route-768 controller-step-768 \
    regret-grid-flux-768 regret-grid-flux-1024 regret-grid-qwen-768 regret-grid-qwen-1024 regret-grid-longcat-1024 \
    qwen-attention-768 qwen-attention-1024 --ncu "$@"
