#!/bin/sh
# Download the pinned PaddleOCR (PP-OCRv6, ONNX by RapidOCR) models and verify SHA-256 checksums.
# Usage: scripts/download_models.sh [target_dir] [models.lock]
# The models are Apache-2.0 works by the PaddlePaddle authors, converted by RapidOCR; see MODELS.md.
set -eu
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TARGET_DIR=${1:-"$SCRIPT_DIR/../models"}
mkdir -p "$TARGET_DIR"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

LOCK=${2:-"$SCRIPT_DIR/models.lock"}
grep -v '^#' "$LOCK" | grep -v '^[[:space:]]*$' | while read -r name sha url _license; do
  out="$TARGET_DIR/$name"
  if [ -f "$out" ] && [ "$(sha256_of "$out")" = "$sha" ]; then
    echo "ok       $name"
    continue
  fi
  echo "fetching $name"
  curl -fL --retry 3 -o "$out.part" "$url"
  got=$(sha256_of "$out.part")
  if [ "$got" != "$sha" ]; then
    rm -f "$out.part"
    echo "checksum mismatch for $name: got $got, want $sha" >&2
    exit 1
  fi
  mv "$out.part" "$out"
  echo "ok       $name"
done
