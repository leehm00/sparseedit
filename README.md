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

The launcher selects one idle full H20 from the current GPU allocation.
Use `nvidia-smi -L` to find a physical index for `--gpu` or a UUID for
`--gpu-uuid`. For a short GPU test, run
`bash track_h/run_h20.sh --run-mode cal3 --stages H1 H2 H3`.

The historical interpreter is `/home/hongmin/miniconda3/envs/oracle/bin/python`.
Set `SPARSEEDIT_H20_PYTHON` to override it. The environment needs `datasets`,
PyArrow and Pillow for input preparation, and vLLM, Diffusers 0.38.0,
Transformers 5.5.3, and CUDA PyTorch with
`aten._flash_attention_forward` for inference. The launcher uses
`TORCH_SDPA` and runs a CUDA preflight before loading a model.

| Stage | Workload |
|---|---|
| H1 | Qwen 768/1024px, six fixed arms, online K+B on varlen Joint-CFG B=2, and a serial online control. Cal3 sessions replay the serial trajectory under eager and graph execution and measure one cold capture plus three hot requests. |
| H2 | FLUX 768/1024/1536px fixed ladder with pack and pad64, plus online pack, online pad64, serial control, cold/hot sessions and idle prewarm at 768/1024px. |
| H3 | LongCat 1024px fixed ladder and online K+B with serial CFG. |
| H4 | Hopper-calibrated transfer with separate FLUX pack, FLUX pad64 and Qwen cal3 fits at 768/1024px. Scores 48 held-out online sources per route against the 5% MAPE threshold. |
| H5 | Optional `--ncu` measurement of DRAM read/write and Tensor Core/SM utilization for Qwen direct and varlen at the same steady sparse step. The stage records skipped status when hardware counters are unavailable. |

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
