#!/bin/bash
# Download Qwen3-0.6B (safetensors + tokenizer) into models/Qwen3-0.6B.
set -euo pipefail
cd "$(dirname "$0")"
DEST="models/Qwen3-0.6B"
BASE="https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main"
mkdir -p "$DEST"
for file in config.json generation_config.json tokenizer.json tokenizer_config.json \
            merges.txt vocab.json model.safetensors; do
    if [ -s "$DEST/$file" ]; then
        echo "have $file"
        continue
    fi
    echo "fetching $file"
    curl -fL --retry 3 -o "$DEST/$file" "$BASE/$file"
done
ls -lh "$DEST"
echo "model ready: $DEST"
