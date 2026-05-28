"""
FlashPatch Phase 1 benchmark runner.

Usage (always run with -m from the project root):
    python -m benchmarks.benchmark                              # full suite
    python -m benchmarks.benchmark --seq-len 4096              # single seq-len
    python -m benchmarks.benchmark --mode memory               # peak memory only
    python -m benchmarks.benchmark --mode both                 # latency + memory
    python -m benchmarks.benchmark --batch 16 --heads 16 --head-dim 128
    python -m benchmarks.benchmark --no-save                   # skip writing files
"""
import argparse
import logging
import math
import os
import sys
import time
from datetime import datetime
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .configs import (
    BATCH_SIZES,
    DEFAULT_ITERS,
    DEFAULT_WARMUP,
    DTYPES,
    HEAD_CONFIGS,
    TOKEN_SIZES,
)
from .utils import format_table, measure_memory_mb, median_ms, maybe_import
from flashpatch import flash_patch_attn


# ---------------------------------------------------------------------------
# Logging setup — writes to both stdout (INFO) and results/benchmark.log (DEBUG)
# ---------------------------------------------------------------------------

def _setup_logging(log_path: Optional[str]) -> logging.Logger:
    log = logging.getLogger("flashpatch.benchmark")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()

    fmt_detail = logging.Formatter("%(asctime)s  %(levelname)-5s  %(message)s",
                                   datefmt="%H:%M:%S")
    fmt_plain  = logging.Formatter("%(message)s")

    # Console: plain, INFO and above
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt_plain)
    log.addHandler(sh)

    # File: timestamped, DEBUG and above (every run, OOM, timing)
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt_detail)
        log.addHandler(fh)

    return log


# ---------------------------------------------------------------------------
# Backend wrappers
# ---------------------------------------------------------------------------

def _bench_sdpa(q, k, v):
    scale = 1.0 / math.sqrt(q.shape[-1])
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=scale
    )


def _bench_flashpatch(q, k, v):
    return flash_patch_attn(q, k, v)


def _make_flash_attn_fn():
    if maybe_import("flash_attn") is None:
        return None
    from flash_attn import flash_attn_func

    def _bench(q, k, v):
        q2 = q.permute(0, 2, 1, 3).contiguous()
        k2 = k.permute(0, 2, 1, 3).contiguous()
        v2 = v.permute(0, 2, 1, 3).contiguous()
        return flash_attn_func(q2, k2, v2, dropout_p=0.0, causal=False).permute(0, 2, 1, 3)

    return _bench


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def run_latency(args, log: logging.Logger) -> Tuple[List, List]:
    backends = [("flashpatch", _bench_flashpatch), ("sdpa", _bench_sdpa)]
    fa_fn = _make_flash_attn_fn()
    if fa_fn is not None:
        backends.append(("flash_attn_v2", fa_fn))
        log.debug("flash_attn_v2 found — included in benchmark")
    else:
        log.debug("flash_attn not installed — skipping flash_attn_v2")

    seq_lens  = [args.seq_len] if args.seq_len else TOKEN_SIZES
    batches   = [args.batch]   if args.batch   else BATCH_SIZES
    head_cfgs = (
        [{"heads": args.heads, "head_dim": args.head_dim}]
        if args.heads and args.head_dim
        else HEAD_CONFIGS
    )

    # Count total runs for the progress counter
    total = len(DTYPES) * len(batches) * len(head_cfgs) * len(seq_lens) * len(backends)
    done  = 0

    rows   = []
    header = ["backend", "dtype", "batch", "heads", "seq", "head_dim", "median_ms"]

    suite_start = time.monotonic()

    for dtype_name in DTYPES:
        dtype = getattr(torch, dtype_name)
        for batch in batches:
            for cfg in head_cfgs:
                for seq in seq_lens:
                    q = torch.randn(batch, cfg["heads"], seq, cfg["head_dim"],
                                    device="cuda", dtype=dtype)
                    k = torch.randn_like(q)
                    v = torch.randn_like(q)

                    for name, fn in backends:
                        done += 1
                        label = (f"{name:<14} {dtype_name:<8} "
                                 f"batch={batch} heads={cfg['heads']:>2} "
                                 f"seq={seq:>6} head_dim={cfg['head_dim']}")

                        log.info(f"[{done:>3}/{total}]  running  {label} ...")

                        t0 = time.monotonic()
                        try:
                            ms = median_ms(fn.__call__
                                           if hasattr(fn, "__call__") else fn,
                                           args.warmup, args.iters,
                                           q=q, k=k, v=v)
                            elapsed = time.monotonic() - t0
                            result  = f"{ms:.3f} ms"
                            rows.append([name, dtype_name, batch, cfg["heads"],
                                         seq, cfg["head_dim"], f"{ms:.3f}"])
                            log.info(f"[{done:>3}/{total}]  done     {label}  =>  {result}  "
                                     f"(wall {elapsed:.1f}s)")
                            log.debug(f"  warmup={args.warmup} iters={args.iters} "
                                      f"vram_alloc={torch.cuda.memory_allocated()//1024**2} MB")
                        except torch.cuda.OutOfMemoryError:
                            elapsed = time.monotonic() - t0
                            rows.append([name, dtype_name, batch, cfg["heads"],
                                         seq, cfg["head_dim"], "OOM"])
                            log.info(f"[{done:>3}/{total}]  OOM      {label}  "
                                     f"(wall {elapsed:.1f}s)")
                            torch.cuda.empty_cache()

    total_wall = time.monotonic() - suite_start
    log.info(f"\nLatency suite done in {total_wall/60:.1f} min")
    return header, rows


# ---------------------------------------------------------------------------
# Memory benchmark
# ---------------------------------------------------------------------------

def run_memory(args, log: logging.Logger) -> Tuple[List, List]:
    seq_lens = [args.seq_len] if args.seq_len else TOKEN_SIZES
    batches  = [args.batch]   if args.batch   else [BATCH_SIZES[-1]]
    head_cfg = (
        {"heads": args.heads, "head_dim": args.head_dim}
        if args.heads and args.head_dim
        else HEAD_CONFIGS[-1]
    )

    backends = [("flashpatch", _bench_flashpatch), ("sdpa", _bench_sdpa)]
    fa_fn = _make_flash_attn_fn()
    if fa_fn is not None:
        backends.append(("flash_attn_v2", fa_fn))

    total = len(batches) * len(seq_lens) * len(backends)
    done  = 0

    header = ["backend", "batch", "seq", "peak_memory_mb"]
    rows   = []
    dtype  = torch.float16

    for batch in batches:
        for seq in seq_lens:
            q = torch.randn(batch, head_cfg["heads"], seq, head_cfg["head_dim"],
                            device="cuda", dtype=dtype)
            k = torch.randn_like(q)
            v = torch.randn_like(q)

            for name, fn in backends:
                done += 1
                label = f"{name:<14} batch={batch} seq={seq:>6}"
                log.info(f"[{done:>3}/{total}]  measuring memory  {label} ...")

                mb = measure_memory_mb(fn, q=q, k=k, v=v)
                if mb is None:
                    rows.append([name, batch, seq, "OOM"])
                    log.info(f"[{done:>3}/{total}]  OOM              {label}")
                else:
                    rows.append([name, batch, seq, f"{mb:.0f}"])
                    log.info(f"[{done:>3}/{total}]  {mb:>7.0f} MB        {label}")

    return header, rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FlashPatch benchmark")
    parser.add_argument("--warmup",   type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--iters",    type=int, default=DEFAULT_ITERS)
    parser.add_argument("--seq-len",  type=int, default=None)
    parser.add_argument("--batch",    type=int, default=None)
    parser.add_argument("--heads",    type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument("--mode",     choices=["latency", "memory", "both"],
                        default="latency")
    parser.add_argument("--no-save",  action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is required for benchmarks")

    os.makedirs("results", exist_ok=True)
    log_path = None if args.no_save else "results/benchmark.log"
    log = _setup_logging(log_path)

    gpu_name = torch.cuda.get_device_name(0)
    header_lines = [
        f"GPU:     {gpu_name}",
        f"CUDA:    {torch.version.cuda}",
        f"PyTorch: {torch.__version__}",
        f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Mode:    {args.mode}  warmup={args.warmup}  iters={args.iters}",
    ]
    for line in header_lines:
        log.info(line)
    log.info("")

    sections = []

    if args.mode in ("latency", "both"):
        log.info("-" * 70)
        log.info("LATENCY BENCHMARK")
        log.info("-" * 70)
        header, rows = run_latency(args, log)
        table_str = format_table(header, rows)
        log.info("\n## Latency (median ms)\n")
        log.info(table_str)
        sections.append(("Latency", table_str))

    if args.mode in ("memory", "both"):
        log.info("\n" + "-" * 70)
        log.info("MEMORY BENCHMARK")
        log.info("-" * 70)
        header, rows = run_memory(args, log)
        table_str = format_table(header, rows)
        log.info("\n## Peak Memory (MB)\n")
        log.info(table_str)
        sections.append(("Memory", table_str))

    if not args.no_save:
        out_path = "results/benchmark_results.md"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# FlashPatch Benchmark Results\n\n")
            for line in header_lines:
                f.write(f"**{line}**  \n")
            f.write("\n")
            for title, table_str in sections:
                f.write(f"## {title}\n\n{table_str}\n\n")
        log.info(f"\nResults => {out_path}")
        if log_path:
            log.info(f"Log     => {log_path}")


if __name__ == "__main__":
    main()
