# SparseEdit Track H v5

Track H runs one model at a time on one 96 GB NVIDIA H20. The launcher holds the
physical GPU UUID lock while each BF16 transformer, VAE and text encoder stays
resident for its stage.

## H20 ACM MM 2027 Minimal Unified-H20 Run (~6–10 min, Recommended)

For an intranet server with existing `H1–H9` Table 1 runs already completed, run only the zero-approximation Stage `H12` closure workload (`flux-spatial-microbench` in `zero_approx` mode: standalone 57-layer `fused_qk` + parity, Hopper `CUDNN_ATTENTION`, and 57-layer `1x` shared-plan vs `57x` per-layer prep; plus `1024px n=6 pad64` and `1536px n=3 local pad64` without pooling):

```bash
bash track_h/run_h20_acmmm.sh --gpus 0,1,2 --dry-run --check-inputs
bash track_h/run_h20_acmmm.sh --gpus 0,1,2 --skip-1536-dense
bash track_h/score_h20_spatial.sh "$RUN_NEW" --quality
python3 scripts/summarize_h20_run.py "$RUN_NEW"
```

See [H20 experiment and scoring guide](track_h/H20_EXPERIMENTS.md) for `--skip-1536-dense`, full `run_h20_spatial.sh` controls, and legacy `run_h20_closure.sh` options.

## H20 paper experiments (Legacy / Full Closure)

For a checkout with H1–H8 and the first H9 run already available, follow the
[H20 experiment and scoring guide](track_h/H20_EXPERIMENTS.md). The command
below schedules four H9 follow-ups, all thirteen H10 shards, two paired Qwen
H11 comparisons and the H5 profiling job. The original default stages remain
available through `run_h20.sh`.

```bash
git pull --ff-only origin track-h-v5
bash track_h/run_h20_closure.sh --gpus 0,1,2,3,4,5 --dry-run --check-inputs
bash track_h/run_h20_closure.sh --gpus 0,1,2,3,4,5 --run-mode formal
```

## Run on h20-server

```bash
git clone --depth 1 --branch track-h-v5 https://github.com/leehm00/sparseedit.git "$HOME/sparseedit-track-h-v5"
cd "$HOME/sparseedit-track-h-v5"
bash track_h/run_h20.sh --dry-run --check-inputs
bash track_h/run_h20.sh
```

The dry run checks the checkout and verifies the frozen input hashes on CPU.
The launcher rebuilds the inputs from the local Arrow snapshot at
`/data7/homie/datasets/GEdit-Bench`. Use `--dataset /path/to/GEdit-Bench` for
another copy of the snapshot. The checkout contains the case manifests and
replay traces. All model and dataset access after cloning is offline.

The launcher selects one idle full H20 from the current GPU allocation, or runs
a dynamic idle-GPU task pool across multiple cards with `--gpus`.
Use `nvidia-smi -L` to inspect physical indices (`--gpu` / `--gpus`) or UUIDs
(`--gpu-uuid`).

### Multi-GPU Task Pool (`--gpus`)

```bash
# Update an existing clone or clone fresh
git -C "$HOME/sparseedit-track-h-v5" pull --ff-only

# Verify checkout and frozen inputs on CPU
bash track_h/run_h20.sh --gpus 0,1,2,3,4,5,6,7 --dry-run --check-inputs

# Formal single-command full-evidence run (12 GPU shards across H1/H2/H3/H6/H7 + H4 CPU scoring)
bash track_h/run_h20.sh --gpus 0,1,2,3,4,5,6,7

# Short cal3 validation across all stages (add --ncu for optional H5)
bash track_h/run_h20.sh --gpus 0,1,2,3,4,5,6,7 --run-mode cal3 --stages H1 H2 H3 H6 H7
```

In `--gpus` mode, idle GPUs in the specified list automatically pull the next
pending comparison group or named shard (`H2-1024`, `H1-1024`, `H6-flux-1024`,
`H2-1536`, `H2-768`, `H1-768`, `H6-flux-768`, `H7-routing-768`,
`H7-teacache-toca-768`, `H7-ras-regione-768`, `H3-1024`, `H6-qwen-768`, plus
optional `H5` with `--ncu`). Every shard's
calibration, baseline, and held-out requests stay bound to one physical GPU UUID
under an exclusive lock, and `H4` verifies per-group UUIDs before sealing one
combined receipt archive. Use `--gpu-wait-seconds` (default `300`) to configure
how long the pool waits for busy GPUs before marking pending jobs `BLOCKED`.

For a single-card short GPU test, run
`bash track_h/run_h20.sh --run-mode cal3 --stages H1 H2 H3`.

The historical interpreter is `/home/hongmin/miniconda3/envs/oracle/bin/python`.
Set `SPARSEEDIT_H20_PYTHON` to override it. The environment needs PyArrow and
Pillow for input preparation (`datasets` is optional), and vLLM, Diffusers 0.38.0,
Transformers 5.5.3, and CUDA PyTorch with
`aten._flash_attention_forward` for inference. The launcher uses
`TORCH_SDPA` and runs a CUDA preflight before loading a model.

| Stage | Workload |
|---|---|
| H1 | Qwen 768/1024px: 10/20/35% `cal3` + `fixed_indep6` (6 sources, 1 rep) across the six fixed arms (plus cal3 `masked_joint_cfg_b2` and 10%/35% `direct`), full 48-source `online_heldout` (1 rep) on `online_kb` and `online_serial`, and cold/hot session verification. |
| H2 | FLUX 768/1024/1536px: `cal3` + `fixed_indep6` (6 sources, 1 rep; 1536px at 20% only) across the fixed ladder (plus cal3 `dense_graph` and 10%/35% `direct`), plus full 48-source `online_heldout` (1 rep), cold/hot sessions, and idle prewarm at 768/1024px. |
| H3 | LongCat 1024px: `cal3` (10/20/35%) + `fixed_speed6` (6 sources, 1 rep) across the fixed ladder, plus 48-source `online_heldout` (1 rep) with `online_kb`. |
| H4 | Hopper-calibrated transfer with separate FLUX pack, FLUX pad64 and Qwen cal3 fits at 768/1024px. Scores 48 held-out online sources (1 rep) per route against the 5% MAPE threshold. |
| H5 | Optional `--ncu` measurement of DRAM read/write and Tensor Core/SM utilization for Qwen direct and varlen at the same steady sparse step. The stage records skipped status when hardware counters are unavailable. |
| H6 | Named shards (`qwen-768`, `flux-768`, `flux-1024`): Qwen C1 trajectory consistency diagnostics, FLUX 7-step cumulative breakdown, same-graph 2x2 (`raw/ready` x `per-layer/shared`), role boundary & refresh ablations, 12-request 3-budget alternating session policies, and isolated `paper_selector` + `SpecializedExecutionPlan` microbenchmark. |
| H7 | Named shards (`teacache-toca-768`, `ras-regione-768`, `routing-768`): matched FLUX 768px external baselines (TeaCache, ToCa, true-CFG RAS, true-CFG RegionE) and K-only vs Joint K+B routing controls (`cal3`-calibrated `k_mid` and deterministic assignment) over the 9-source cohort (`cal3` + `independent`, 1 rep). |
| H12 | Named shards (`flux-spatial-microbench`, `flux-spatial-768`, `flux-spatial-1024`, `flux-spatial-1536`): FLUX SM90 57-layer Joint-CFG spatial microbenchmark and end-to-end `fused_qk`, `tile_align_k`, and concentration-gated `two_stage_pooled_bg` runs. Launch with `bash track_h/run_h20_spatial.sh --formal` (H5 NCU off by default unless `--ncu` is passed) and score offline with `bash track_h/score_h20_spatial.sh <run_dir>`. |

The default model directories under `/data7/homie/models` are `Qwen-Image-Edit`,
`FLUX.1-Kontext-dev`, and `LongCat-Image-Edit`. Use `--qwen-model`, `--flux-model`,
or `--longcat-model` to override them. Use `--stages H1 H2 H4` for transfer alone,
or `--run-mode cal3` for calibration. Each run writes to a new directory under
`/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h/`.
The launcher prints the paths of the `*_receipts.tar.gz` archive and
its `.sha256` sidecar. Return both files for scoring.

If the local Arrow snapshot produces different PNG hashes, pass
`--assets /path/to/unpacked-v5/assets` with the original v5 archive's
extracted assets directory. The launcher verifies those same hashes.

After validating and extracting the returned receipt archive, score it with
this delivery tree.

```bash
python3 scripts/score_h20_v5.py /path/to/extracted-run --output /path/to/scores.json
```

### Compact Intranet Summary (`summarize_h20_run.py`)

When running on an air-gapped server where files cannot be exported directly, run:

```bash
python3 scripts/summarize_h20_run.py /path/to/run_dir
```

It prints one compact Markdown report covering all completed/partial stages
(`H1`–`H7`, sessions, `idle_prewarm`, `H4` transfer + roofline, optional `H5`
NCU metrics, and paired Dense pixel/PSNR differences) and writes
`<run_dir>/paper_summary.md` for easy terminal copy-paste.

The scorer reports synchronized request timing, paired output digests, H4 MAPE
and RMSE with source-clustered confidence intervals, and A40/H20 arithmetic
intensity regimes. To evaluate paired online quality in the frozen metric
environment, pass `--quality-evidence` with the study evidence directory and
`--assets` with the full extracted v5 assets directory. The
acceptance thresholds are LPIPS to true Dense at most 0.0020 and CLIP change from
Dense at least -0.0010. The per-source results include online-to-serial LPIPS at
the exploratory threshold 0.010 and the steps with different actions or indices.
The session receipt reports capture wall time, hot wall time, and Qwen
break-even rounds against same-trajectory eager execution.
