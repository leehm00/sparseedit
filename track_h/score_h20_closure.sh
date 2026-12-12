#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Generate offline summaries from explicit historical and new run directories.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: bash track_h/score_h20_closure.sh RUN_NEW [--quality]" >&2
    exit 2
fi
new=$1
shift
if [[ ! -d "$new" || $# -gt 1 || ( $# -gt 0 && $1 != --quality ) ]]; then
    echo "Expected an existing run directory and optional --quality" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python_bin=${SPARSEEDIT_H20_PYTHON:-/home/hongmin/miniconda3/envs/oracle/bin/python}
if [[ -z "${SPARSEEDIT_H20_PYTHON:-}" && ! -x "$python_bin" ]]; then
    python_bin=python3
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/track_h:$root/source:$root/scripts${PYTHONPATH:+:$PYTHONPATH}"
runs=()
summary=()
quality=(--track-h-run "$new" --selection all)
for ref in "${RUN_MAIN:-}" "${RUN_H8:-}" "${RUN_H9A:-}"; do
    [[ -n "$ref" ]] || continue
    if [[ ! -d "$ref" ]]; then
        echo "Missing reference run $ref" >&2
        exit 2
    fi
    runs+=("$ref")
done
if [[ -n "${RUN_MAIN:-}" ]]; then
    summary+=(--ref-run "$RUN_MAIN")
    quality+=(--track-h-ref-run "$RUN_MAIN")
else
    echo "Using local run only for Dense pairing. Set RUN_MAIN to include H1/H2/H3." >&2
fi
if [[ -n "${RUN_H8:-}" ]]; then
    summary+=(--extra-ref-run "$RUN_H8")
fi
"$python_bin" "$root/scripts/score_h20_unified_tables.py" --run-dirs "${runs[@]}" "$new" --output "$new/unified_tables"
"$python_bin" "$root/scripts/summarize_h20_run.py" "$new" "${summary[@]}" --json-out "$new/paper_summary.json"
if [[ ${1:-} == --quality ]]; then
    "$python_bin" "$root/scripts/score_table1_clip_h20.py" "${quality[@]}" --compute-lpips --stratify-tasks \
        --output-dir "$new/clip_lpips_report"
    if [[ -n "${VLM_MODEL:-}" ]]; then
        quality+=(--vlm-model "$VLM_MODEL")
    fi
    "$python_bin" "$root/scripts/score_viescore_h20.py" "${quality[@]}" --per-task --output-dir "$new/viescore_report"
fi
