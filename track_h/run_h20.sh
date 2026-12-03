#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

track_h_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
oracle_python="${SPARSEEDIT_H20_PYTHON:-/home/hongmin/miniconda3/envs/oracle/bin/python}"
if [[ ! -x "$oracle_python" ]]; then
  printf 'H20 Oracle Python is missing or not executable at %s\n' "$oracle_python" >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
exec "$oracle_python" -u "$track_h_dir/run_track_h.py" --h20 "$@"
