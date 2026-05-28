#!/usr/bin/env bash
set -euo pipefail

mkdir -p profiling/out
ncu \
  --set full \
  --csv \
  --target-processes all \
  --kernel-name-base demangled \
  --kernel-name "regex:.*attention_forward.*" \
  -o profiling/out/flashpatch \
  python benchmarks/benchmark.py --warmup 5 --iters 10
