#!/bin/sh
# Needs clang and wasm-ld.
cd "$(dirname "$0")" && clang --target=wasm32 -O3 -msimd128 -mbulk-memory -ffast-math -nostdlib -Wl,--no-entry -Wl,--import-memory \
  -Wl,-z,stack-size=65536 -o site/engine.wasm engine.c && ls -l site/engine.wasm
