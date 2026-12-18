# H20 paper experiments

Use the existing offline Python environment, local checkpoints and GEdit-Bench
snapshot. Each shard holds one physical H20 UUID. The GPU pool schedules
independent shards, so two resolutions can run on different cards. Keep the
raw request records, traces and PNGs on the server for scoring.

## Run the remaining experiments

```bash
cd "$HOME/sparseedit-track-h-v5"
git checkout track-h-v5
git pull --ff-only origin track-h-v5
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
bash track_h/run_h20_closure.sh --gpus "$CUDA_VISIBLE_DEVICES" --dry-run --check-inputs
bash track_h/run_h20_closure.sh --gpus "$CUDA_VISIBLE_DEVICES" --run-mode formal
```

The launcher creates a new run directory and prints its path. Change the GPU
list to the allocated physical indices. The preflight checks 165 input files
from 57 sources and plans 20 jobs. It runs on CPU. The GPU jobs check CUDA
and load the models. The run plan records the Git revision when available.
Generated files in the checkout do not block execution.

| Jobs | Coverage |
|---|---|
| H9 × 4 | Qwen masked trajectory checks at 768 and 1024, FLUX late random control at 768 and LongCat warm sessions at 1024 |
| H10 × 5 | Fixed 20% attribution for FLUX and Qwen at 768 and 1024, LongCat at 1024, 48 held-out sources per model and resolution |
| H10 × 3 | FLUX 768 layer-shared and per-layer selection, request routing and step controllers |
| H10 × 5 | Per-device calibration on three sources followed by evaluation on six other sources at 10%, 20% and 35% |
| H11 × 2 | Qwen attention comparisons at 768 and 1024, including 48 paired online requests per arm and resolution |
| H5 × 1 | Step 10 hardware counters where available. The PyTorch profiler fallback reports kernel timing. DRAM bytes and SM utilization require hardware counters. |

For an isolated short test or a targeted rerun, select the required stages
and shards. The formal command below covers the four Qwen comparisons only.
Each invocation gets its own output directory.

```bash
bash track_h/run_h20.sh --gpus 0,1 --stages H11 --run-mode cal3
bash track_h/run_h20.sh --gpus 0,1 --stages H10 H11 --run-mode formal \
  --shards fixed48-qwen-768 fixed48-qwen-1024 qwen-attention-768 qwen-attention-1024
```

## Interpret Qwen results

* H10 fixed48 replays identical indices and actions at all 28 steps. Both joint
  paths use the same graph pool policy and the same frozen text computation.
  The two paths alternate order by source. Compare direct with ready for PNG
  byte equality. Compare varlen with masked for latency and numerical drift.
* H11 uses one prompt, one source image and two true CFG branches per request,
  seed 110, CFG 4.0, guidance 1.0 and a single-space negative prompt. The
  fixed calibration compares packed ATen FlashAttention with default masked
  SDPA and forced cuDNN and Efficient Attention when supported. The backend
  override applies only to the compact forward, including graph capture.
  Unsupported forced paths are identified in the summary.
* H11 online runs Dense, varlen and default masked on each held-out source,
  alternating the joint paths and rotating Dense through all positions.
  The controller is free to select different actions and indices. Compare
  the fraction of identical traces and the paired quality metrics before
  changing the deployed route. Forced backend results cover calibration only.
* Separate requests trace step 10 on the first calibration image after timing.
  Inspect `H11/shards/qwen-attention-*/kernel_profiles.json` for the observed
  kernel names, mask strides and query lengths. A layout label alone cannot
  identify the dispatched kernel. Profiled wall times are excluded.
* Paired changes use 100 × (candidate mean / varlen mean − 1). Negative
  values favor the candidate. The 95% intervals use 5,000 paired source
  resamples with seed 110. Treat the three-source results as diagnostic.
  Report both resolutions and retain a tie if the online interval crosses zero.

## Score offline

Set the three reference paths to existing run directories when available.
The summary also works on a standalone H11 directory without these variables.

```bash
export RUN_MAIN=/path/to/H1-H7
export RUN_H8=/path/to/H8
export RUN_H9A=/path/to/first-H9
RUN_NEW=/path/to/new-run
bash track_h/score_h20_closure.sh "$RUN_NEW"
# Run on an available GPU with the local frozen scorers
CUDA_VISIBLE_DEVICES=0 bash track_h/score_h20_closure.sh "$RUN_NEW" --quality
```

Use `SPARSEEDIT_H20_PYTHON` to override the interpreter and `VLM_MODEL` to
specify an existing local VIEScore checkpoint. The quality option reuses
saved PNGs. It scores all new configurations. To score just the online Qwen
rows, both individual quality scripts accept
`--stage-filter H11 --split-filter online_heldout`.

| Output inside the new run | Use |
|---|---|
| `unified_tables/h20_unified_tables.md` and `.json` | Paired online main table, fixed attribution, Qwen changes, step fits, prediction and selection |
| `paper_summary.md` and `paper_summary.json` | Workload status, H5 counters or fallback, H9–H11 diagnostics |
| `clip_lpips_report/table1_clip_summary.md` | CLIP, LPIPS and paired image metrics |
| `viescore_report/viescore_report.md` | VIEScore and task breakdown |
| `report.json` | Workload failures or incomplete runs |

The primary online speedup divides mean Dense wall time by mean method wall
time for the same 48 sources on the same GPU. Use H2 for FLUX, H3 for LongCat
and H11 for Qwen. The detailed stage summary also reports the median of
individual speedups. Fixed-trace comparisons to historical Dense may span
physical H20 cards. Use them as diagnostics.

## Recommended ACM MM 2027 Minimal Unified-H20 Run (~6–10 min)

Since the 3-model `N=48` Table 1 quality & baseline evaluations (`H1–H9`) are already complete, the remaining H20 evaluation only needs the zero-approximation Stage `H12` closure run (`SPARSEEDIT_H12_INCLUDE_POOLED_BG=0`, `SPARSEEDIT_H12_MICROBENCH_MODE=zero_approx`: `flux-spatial-microbench` with standalone 57-layer `fused_qk` + parity + `CUDNN_ATTENTION` + 57-layer `1x` shared-plan vs `57x` per-layer prep, `flux-spatial-1024` `n=6` `pad64`, and `flux-spatial-1536` `n=3` local `pad64`):

```bash
# 1. Dry-run verification on CPU
bash track_h/run_h20_acmmm.sh --dry-run --check-inputs

# 2. Run the minimal ACM MM H20 workload (multi-GPU or single --gpu 0)
bash track_h/run_h20_acmmm.sh --gpus "$CUDA_VISIBLE_DEVICES"
# Optional: skip duplicate dense baseline at 1536px if already measured in H2
bash track_h/run_h20_acmmm.sh --gpus "$CUDA_VISIBLE_DEVICES" --skip-1536-dense

# 3. Offline scoring & compact summary
bash track_h/score_h20_spatial.sh "$RUN_NEW" --quality
python3 scripts/summarize_h20_run.py "$RUN_NEW"
```

## Stage H12: FLUX Spatial Kernels + Structural-to-System Coupling (Full / Custom)

Stage `H12` evaluates Triton fused QK RMSNorm/RoPE/KV-scatter (`fused_qk`),
tile-aligned `K` (`tile_align_k`), and optional concentration-gated in-place 2x2
background KV pooling (`two_stage_pooled_bg`, disabled when `SPARSEEDIT_H12_INCLUDE_POOLED_BG=0`) across four shards:

| Shard | Coverage |
|---|---|
| `flux-spatial-microbench` | H20 SM90 57-layer Joint-CFG (`B=2, H=24, D=128, BF16`, CUDA Graph) microbenchmark (`fused_qk` standalone + `verify_numerical_parity`, `FLASH_ATTENTION` vs Hopper `CUDNN_ATTENTION`, 57-layer `1x` shared-plan vs `57x` per-layer prep, and in `"full"` mode optional `_CacheArena` VRAM/parity verifier across 6 morphologies) |
| `flux-spatial-768` | Real `FLUX.1-Kontext-dev` 768px (`N=48` formal / `cal3` non-formal): `dense`, `base_k460`, `fused_qk_k448` (plus optional `two_stage_pooled_bg_*`) |
| `flux-spatial-1024` | Real `FLUX.1-Kontext-dev` 1024px (`N=48` formal / `SPARSEEDIT_H12_COHORT_PROFILE=acmmm_minimal` `n=6` / `cal3` non-formal): `dense`, `pad64` (`K=819->832`) and optional `pack` (`SPARSEEDIT_H12_LAYOUTS=pad64` to run `pad64` only) |
| `flux-spatial-1536` | Real `FLUX.1-Kontext-dev` 1536px (`pad64`, balanced `n=12` or `acmmm_minimal` `n=3` local edits / `SPARSEEDIT_H12_1536_CASES`, `SPARSEEDIT_H12_1536_INCLUDE_DENSE=0` to omit `dense`): `dense`, `base_k1843`, `fused_qk_k1856` (plus optional `two_stage_pooled_bg_k1856`) |

```bash
# Dry-run plan check (CPU)
bash track_h/run_h20_spatial.sh --dry-run --check-inputs

# Full H20 formal run (single or multi-GPU pool; H5 NCU is off by default unless --ncu is passed)
bash track_h/run_h20_spatial.sh --gpus "$CUDA_VISIBLE_DEVICES" --formal

# Single-GPU local/H20 debug or subset run
bash track_h/run_h20_spatial.sh --gpu 0 --shards flux-spatial-768 --cal3
SPARSEEDIT_H12_CASES=4 SPARSEEDIT_H12_1536_CASES=4 bash track_h/run_h20_spatial.sh --gpu 0 --formal

# Offline scoring
bash track_h/score_h20_spatial.sh "$RUN_NEW"
CUDA_VISIBLE_DEVICES=0 bash track_h/score_h20_spatial.sh "$RUN_NEW" --quality
```

H4 predicts request time conditional on observed actions using same-stage,
same-UUID calibration. D3 uses its own disjoint calibration to select the
lowest estimated session cost at each horizon. The estimate adds median
paired cold-minus-hot cost divided by the horizon to median hot time.
Horizons 1, 2, 3, 6 and 12 are amortized estimates from the measured pairs.
The evaluation oracle compares the same candidates on six other sources.
Compare output quality separately. For step fits, use the intercept α and
slope β of the calibrated sparse step time α + βr. The crossover is α/β and
the fixed share at 20% is α/(α + 0.2β). The request residual is outside
measured forwards and reuse. Missing calibration or pairings are flagged.
