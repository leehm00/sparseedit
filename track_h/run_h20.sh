#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -n "${SPARSEEDIT_H20_PYTHON:-}" ]]; then
    python_bin=$SPARSEEDIT_H20_PYTHON
elif [[ -x /home/hongmin/miniconda3/envs/oracle/bin/python ]]; then
    python_bin=/home/hongmin/miniconda3/envs/oracle/bin/python
else
    python_bin=python3
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" -u "$here/run_track_h.py" "$@"
