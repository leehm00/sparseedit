#!/usr/bin/env bash
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST_DIR="${1:-/data7/homie/models/clip-vit-base-patch32}"
mkdir -p "$DEST_DIR"
for f in config.json preprocessor_config.json tokenizer_config.json special_tokens_map.json vocab.json merges.txt tokenizer.json; do
  cp -f "$SRC_DIR/$f" "$DEST_DIR/$f"
done
cat "$SRC_DIR"/pytorch_model.bin.part.* > "$DEST_DIR/pytorch_model.bin"
(cd "$DEST_DIR" && sha256sum -c "$SRC_DIR/SHA256SUMS")
echo "Assembled and verified frozen openai/clip-vit-base-patch32 at: $DEST_DIR"
