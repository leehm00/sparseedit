# SparseEdit Track H v5

Track H runs one model at a time on one 96 GB NVIDIA H20. The launcher holds the
physical GPU UUID lock while each BF16 transformer, VAE and text encoder stays
resident for its stage.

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

# Formal single-command full-evidence run (14 GPU shards across H1/H2/H3/H6/H7 + H4 CPU scoring)
bash track_h/run_h20.sh --gpus 0,1,2,3,4,5,6,7

# Short cal3 validation across all stages (add --ncu for optional H5)
bash track_h/run_h20.sh --gpus 0,1,2,3,4,5,6,7 --run-mode cal3 --stages H1 H2 H3 H6 H7
```

In `--gpus` mode, idle GPUs in the specified list automatically pull the next
pending comparison group or named shard (`H2-1024`, `H1-1024`, `H7-selector-1024`,
`H6-flux-1024`, `H2-1536`, `H7-selector-768`, `H2-768`, `H1-768`, `H6-flux-768`,
`H7-routing-768`, `H7-teacache-toca-768`, `H7-ras-regione-768`, `H3-1024`,
`H6-qwen-768`, plus optional `H5` with `--ncu`). Every shard's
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
| H1 | Qwen 768/1024px, six fixed arms (plus cal3 masked Joint-CFG B=2 and 10%/35% direct controls), online K+B on varlen Joint-CFG B=2, and a serial online control. Cal3 sessions replay the serial trajectory under eager and graph execution and measure one cold capture plus three hot requests. |
| H2 | FLUX 768/1024/1536px fixed ladder with pack and pad64 (plus cal3 dense CUDA graph and 10%/35% direct controls), plus online pack, online pad64, serial control, cold/hot sessions and idle prewarm at 768/1024px. |
| H3 | LongCat 1024px fixed ladder (plus cal3 10%/35% direct and sparse_graph controls) and online K+B with serial CFG. |
| H4 | Hopper-calibrated transfer with separate FLUX pack, FLUX pad64 and Qwen cal3 fits at 768/1024px. Scores 48 held-out online sources per route against the 5% MAPE threshold. |
| H5 | Optional `--ncu` measurement of DRAM read/write and Tensor Core/SM utilization for Qwen direct and varlen at the same steady sparse step. The stage records skipped status when hardware counters are unavailable. |
| H6 | Named shards (`qwen-768`, `flux-768`, `flux-1024`): Qwen C1 trajectory consistency diagnostics, FLUX 7-step cumulative breakdown, same-graph 2x2 (`raw/ready` x `per-layer/shared`), role boundary & refresh ablations, 12-request 3-budget alternating session policies, and isolated `paper_selector` + `SpecializedExecutionPlan` microbenchmark. |
| H7 | Named shards (`teacache-toca-768`, `ras-regione-768`, `routing-768`, `selector-768`, `selector-1024`): matched FLUX external baselines (TeaCache, ToCa, true-CFG RAS, true-CFG RegionE), K-only vs Joint K+B routing controls (`cal3`-calibrated `k_mid` and deterministic assignment), and closed-loop online selector 4-connected-component curves across 10/20/35% budgets. |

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
