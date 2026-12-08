#!/bin/bash -eu
# Builds every fuzz target and its seed corpus from the checked-out source.
cd "$SRC/rust-compress"
cargo fuzz build -O --fuzz-dir fuzz

TARGET_DIR="fuzz/target/x86_64-unknown-linux-gnu/release"
for target in inflate gzip png jpeg_decode jpeg_coefs webp gif avif av1_obu palette_roundtrip jxl_jpeg jxl_decode; do
  cp "$TARGET_DIR/$target" "$OUT/$target"
done

seed() { # seed <target> <glob...>
  local name=$1; shift
  zip -qj "$OUT/${name}_seed_corpus.zip" "$@"
}
seed inflate     fixtures/*.png
seed gzip        fixtures/*.gz
seed png         fixtures/*.png
seed jpeg_decode fixtures/*.jpg
seed jpeg_coefs  fixtures/*.jpg
seed jxl_jpeg    fixtures/*.jpg
seed jxl_decode  fixtures/*.jxl
seed webp        fixtures/*.webp
seed gif         fixtures/*.gif
seed avif        fixtures/*.avif
seed av1_obu     fixtures/*.obu
