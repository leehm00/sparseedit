# SparseEdit Track H 内网运行

本入口支持在单张 H20 或 H200 上跑完整 Track H，也支持在指定的多张 H20 上分配独立比较组。每张卡采用 `batch=1` 串行请求，按物理 GPU UUID 校验型号和进程，并在阶段执行期间持有 UUID flock。阶段收据记录同步请求墙钟、源码和素材标识、动作轨迹和输出 PNG。图像配对质量在回传端计算。

## 在 h20-server 启动

```bash
git clone --branch track-h-warmup-pipeline-v3 https://github.com/leehm00/sparseedit.git "$HOME/sparseedit-track-h-v3"
cd "$HOME/sparseedit-track-h-v3"
bash track_h/run_h20.sh
```

启动器使用历史 Oracle 解释器 `/home/hongmin/miniconda3/envs/oracle/bin/python`、`/data7/homie/models` 下的三个模型，以及 `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`。它在 `/data7/homie/data/flux/results/flux-kontext/sparseedit-track-h/` 中为每次运行创建唯一目录。未指定物理卡列表时，整轮使用同一张空闲的完整 H20。启动器按物理 UUID 检查当前分配、MIG 和计算进程，持有 UUID flock 后再次检查，并在模型加载前运行 BF16 SDPA 探针。探针及环境版本写入运行目录。环境中已有的 CUDA UUID 掩码会缩小可选范围。CUDA 数字掩码需有明确的 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 对应关系。

默认从 `/data7/homie/datasets/GEdit-Bench` 的 Hugging Face Arrow 快照重建 54 张冻结 PNG，依赖 Oracle 环境中的 `datasets`、PyArrow 和 Pillow。运行器核对数据行的 key 以及所有 213 个素材文件的原始 SHA-256。Git 分支携带冻结清单、协议和回放轨迹。已有 `track_h_assets_v2.tar.gz` 可放在仓库根目录或 `track_h/` 中，启动器会优先使用该包并核对冻结清单。若目标机的 GEdit 快照或 PNG 编码与冻结输入有差异，使用这个原始素材包重跑。

默认执行正式 H1 → H2 → H3 → H4。整轮涉及数千个串行请求。给同一命令追加 `--dry-run` 可在 CPU 上核验素材、列出路径和环境版本，追加 `--run-mode cal3` 可运行短轮，追加 `--stages H1 H2` 可选择阶段。H2 默认 24 来源一轮，`--representative-sources 48` 切换成 48 来源两轮。正式模式的 H1、H3 按 48 来源两轮计时。

| 模型 | H20 权重目录 | 覆盖参数 |
|---|---|---|
| FLUX.1 Kontext Dev | `/data7/homie/models/FLUX.1-Kontext-dev` | `--flux-model` |
| Qwen-Image-Edit 原版 | `/data7/homie/models/Qwen-Image-Edit` | `--qwen-model` |
| LongCat-Image-Edit | `/data7/homie/models/LongCat-Image-Edit` | `--longcat-model` |

历史 H20 运行环境使用 Torch `2.11.0+cu129` 和 vLLM `0.26.0+cu129`。Qwen 与 LongCat 还需冻结的 Diffusers `0.38.0` 和 Transformers `5.5.3` 接口。各阶段检查所用模型的本地权重哈希。

## 指定多张 H20

```bash
bash track_h/run_h20.sh --gpus 4,5,6,7
```

`-gpus` 是同一参数的别名。列表填写 `nvidia-smi -L` 的物理卡号。用单个卡号可指定完整单卡运行。多卡模式按 FLUX 768、1024、1536px、Qwen 1024px 和 LongCat 1024px 分配至多五个比较组。每个组的配对配置、源图和重复轮次均在同一个 UUID 上执行。FLUX 的 H2 校准、H3 样本外请求和 H4 拟合按分辨率在组内完成。Qwen 的 H1 和 H3 保留同卡复用。不同卡可以同时运行各自的组。

可追加 `--dry-run` 查看分配计划，或用 `--run-mode cal3` 跑短轮。正式启动会核对指定卡号、UUID 和当前可见分配。某张卡忙碌或无法取得锁时，其比较组会生成失败收据，其他卡继续。最终 `report.md` 汇总卡号、UUID、阶段状态和运行时长，并链接到各组的同步请求计时。一次回传整个 `*_receipts.tar.gz` 和对应校验文件。做严格同一物理卡的跨分辨率或跨模型比较时，传入一个卡号。

## 在其他 Hopper 主机指定运行参数

将另行传输的 `track_h_assets_v2.tar.gz` 和同名 `.sha256` 文件放在同一目录，用目标环境的 Python 运行。

```bash
python -u track_h/run_track_h.py \
  --gpu-uuid GPU-REPLACE-WITH-UUID-FROM-NVIDIA-SMI-L \
  --assets /path/to/track_h_assets_v2.tar.gz \
  --output /path/to/sparseedit-track-h-run-01 \
  --flux-model /path/to/FLUX.1-Kontext-dev \
  --qwen-model /path/to/Qwen-Image-Edit \
  --longcat-model /path/to/LongCat-Image-Edit
```

`--output` 使用新目录。可用 `--qwen-python` 为 H1 指定兼容的 Qwen 解释器。H3 使用启动解释器，需同时具备三个模型的依赖。

## 实际运行范围

| 阶段 | 当前入口覆盖 | 收据中的缺项 |
|---|---|---|
| H1 | Qwen 1024px 全常驻 cal3 分段剖析、固定 20% 轨迹 Dense/Direct/Ready/SparseGraph、5 图 × 4 指令 L3 缓存对照 | Qwen 变长正负分支的 B2 Joint-CFG、在线 K+B。L3 缓存视觉塔特征和 VAE latent，语言模型按当前指令运行。 |
| H2 | FLUX 768/1024/1536px 的 Dense、Direct、Standard、Full-v4、Joint-CFG，以及使用晋级日程的 Semi-Warmup + Joint-CFG。cal3 涵盖三档预算。较高预算的 Joint-CFG 显式请求 B2，并核对实际回放。 | 传入 INT8 开关后，副表另计匹配对照和 1536px 容量探针。 |
| H3 | FLUX 768px 的 Dense、Dense Graph、TeaCache、ToCa、RAS、RegionE、三个在线 SparseEdit 路径。FLUX 1024px 的非路由基线。LongCat 两个 Dense 对照。Qwen 全常驻 Dense，以及明示的固定 20% 补充臂。 | CFG4 SpotEdit、FLUX 1024px 在线路由，以及 LongCat、Qwen 缺少同协议移植的基线和在线配置。 |
| H4 | 对同时具备三个冻结校准来源、多预算观测和 48 来源在线数据的同模型、同分辨率、同运行时配置做样本外预测。 | 缺任一数据的配置标为 BLOCKED。仅用 Hopper 的 cal3 数据估计系数，测试请求只提供预算、已执行步数和图捕获试运行次数等工作量特征。 |

这些入口通过了本地 CPU 契约验证。CUDA Graph、模型放置、效果和性能由内网运行的原始收据判断。全链默认可能返回 `PARTIAL`，上表的覆盖缺口会出现在报告中。已有少量请求、OOM、数值失败和启动失败都会保留实际收据。

## 查看和回传

运行中的阶段状态写入 `session_progress.json`，各阶段的原始日志位于 `H1.log` 至 `H4.log`。结束后查看 `report.md` 和总 `completion.json`，以及对应阶段目录下的逐请求收据。结果归档包含报告、日志、收据、动作轨迹与输出 PNG。执行结束时会打印回传文件路径。

回传运行目录旁的 `*_receipts.tar.gz` 和对应的 `*_receipts.tar.gz.sha256`。退出码 0 表示所有所选阶段通过，2 表示部分覆盖或部分结果，1 表示启动或执行错误，130 表示操作员中断。复跑使用新输出目录以便保留每次原始结果。


## v3 可选实验

```bash
bash track_h/run_h20.sh --gpus 4,5,6,7 --representative-sources 48
bash track_h/run_h20.sh --gpus 4,5 --run-mode cal3 --stages H1 H2
bash track_h/run_h20.sh --gpus 4,5 --stages H5
bash track_h/run_h20.sh --gpus 4,5 --run-mode cal3 --stages H2 --include-int8-tradeoff
```

H5 按命令行给出的先后次序使用前两个物理卡号。H5a 比较 Qwen 1024px
阶段切分下的串行执行与下一请求预编码。H5b 比较 FLUX 1536px 和 Qwen 1024px 的
Dense 与 SparseEdit 双卡 CFG。H5 报告单列各实验的执行状态和覆盖范围。
加上 `--dry-run` 可核对 `h5_pair`、普通比较组分配、冻结素材及刷新日程。

H2 主表包含同轨迹 Full-v4 与 Pinned Host 编码器解耦，记录去噪阶段的 allocated、reserved 峰值与逐字节 PNG 一致率。H1 的三来源固定 20% 轨迹校准记录 Qwen2.5-VL 解耦的对应数据。
H2 的 INT8 副表写入 `int8_tradeoff.json`。主表状态取决于主表请求。
Semi-Warmup 读取交付分支中的 `track_h/warmup_promotion.json`，以本地 W1
的晋级日程运行。H1 的逐请求记录包含六段设备账本，正式模式另汇总 L3 视觉
和参考图 VAE 的命中次数、设备耗时及同步请求墙钟。Host 流水线在单个去噪请求运行时预读下一张输入并写出上一张 PNG，收据记录四条指令的完整串行墙钟和输出一致性。
