# SparseEdit H20 内网运行

在 `h20-server` 上选择 `nvidia-smi -L` 显示的空闲物理卡。默认使用历史 Oracle Python
`/home/hongmin/miniconda3/envs/oracle/bin/python`、`/data7/homie/models` 下的权重和
`TORCH_SDPA`。结果写入 `/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h/`
下每次运行的独立目录。

## 克隆与启动

```bash
git clone --branch track-h-warmup-pipeline-v3 https://github.com/leehm00/sparseedit.git "$HOME/sparseedit-track-h-v3"
cd "$HOME/sparseedit-track-h-v3"
bash track_h/run_h20.sh --dry-run --gpus 4,5,6,7 --representative-sources 48
bash track_h/run_h20.sh --gpus 4,5,6,7 --representative-sources 48
```

Git 方式从 `/data7/homie/datasets/GEdit-Bench` 重建冻结素材并逐项校验。
也可以在仓库根目录放入自包含包内的 `track_h_assets_v2.tar.gz` 及其 SHA-256 文件。

## 离线包启动

将 `sparseedit_track_h_v3.tar.gz` 和同名 `.sha256` 放在同一目录，在该目录运行。

```bash
sha256sum -c sparseedit_track_h_v3.tar.gz.sha256
mkdir -p "$HOME/sparseedit-track-h-v3"
tar -xzf sparseedit_track_h_v3.tar.gz -C "$HOME/sparseedit-track-h-v3"
cd "$HOME/sparseedit-track-h-v3"
bash track_h/run_h20.sh --dry-run --gpus 4,5,6,7
bash track_h/run_h20.sh --gpus 4,5,6,7 --representative-sources 48
```

离线包自带冻结素材和运行源码，使用目标机已有的模型权重和 Python 环境。
需要覆盖解释器时，可在命令前设置 `SPARSEEDIT_H20_PYTHON=/path/to/python`。

## 只运行指定阶段

```bash
# 单卡校准与冒烟
bash track_h/run_h20.sh --gpus 4 --run-mode cal3 --stages H1 H2

# 双卡阶段流水线和 FLUX CFG 对照，使用列表的前两张卡
bash track_h/run_h20.sh --gpus 4,5 --stages H5

# 单独采集 INT8 副表
bash track_h/run_h20.sh --gpus 4,5 --run-mode cal3 --stages H2 --include-int8-tradeoff
```

H1–H4 多卡运行按模型和分辨率分配独立比较组。每组的配对方案和来源保持同一 UUID。
H5 分别记录 Qwen 1024px 跨卡阶段流水线、Qwen 1024px 双卡 CFG 和 FLUX 1536px 双卡 CFG。
H2 正式主表包含同轨迹 Full-v4 条件编码器常驻与 Pinned Host 解耦的配对对照。
`encoder_memory_comparison.json` 记录同步去噪 allocated、reserved 峰值差与逐字节 PNG 一致率。
H1 的 `encoder_memory_calibration.json` 记录 Qwen2.5-VL 在首个 DiT 步前解耦的同种子对照。

当前 A40 校准的四个 Semi-Warmup 档位均超过质量门槛，H20 保持标准八步 Warmup。
干跑输出中的 `warmup_full_steps` 表示当前发布的刷新日程。

## 回传

回传终端打印的 `*_receipts.tar.gz` 和同名 `.sha256`。本地在 Track W 实验目录下运行。

```bash
/mnt/sda1/experiments/flux_a40_kontext_28step_20260912/envs/flux/bin/python \
  scripts/score_h20_receipts.py /path/to/run_receipts.tar.gz --output artifacts/h20_scored
```

评分产物含 `review.md`、`table.tex` 和 `completion.json`。
