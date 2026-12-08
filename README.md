# Frozen `openai/clip-vit-base-patch32` (Chunked for Offline H20 Scoring)

This orphan branch stores the frozen OpenAI `openai/clip-vit-base-patch32` weights (OpenAI, MIT License) with `pytorch_model.bin` split into 48 MiB chunks (`pytorch_model.bin.part.00`..`12`) for offline Table 1 CLIP scoring on air-gapped H20 servers.

## Usage on H20

```bash
git clone --depth 1 --single-branch --branch clip-vit-base-patch32 https://github.com/leehm00/sparseedit.git /tmp/clip_b32_src
bash /tmp/clip_b32_src/assemble_clip.sh /data7/homie/models/clip-vit-base-patch32
rm -rf /tmp/clip_b32_src
```

## Optional Cleanup After H20 Pull

```bash
git push origin --delete clip-vit-base-patch32
```
