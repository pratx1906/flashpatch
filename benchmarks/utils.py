import statistics
import time
from contextlib import contextmanager
from typing import Any, Callable, List, Optional

import torch


@contextmanager
def cuda_timer():
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    yield lambda: start.elapsed_time(end)
    end.record()
    torch.cuda.synchronize()


def median_ms(fn: Callable, warmup: int, iters: int, **kwargs) -> float:
    """Run fn(**kwargs) warmup+iters times; return median GPU time in ms."""
    for _ in range(warmup):
        fn(**kwargs)
    torch.cuda.synchronize()

    samples = []
    for _ in range(iters):
        with cuda_timer() as elapsed:
            fn(**kwargs)
        samples.append(elapsed())
    return statistics.median(samples)


def measure_memory_mb(fn: Callable, **kwargs) -> Optional[float]:
    """Peak allocated VRAM in MB after fn(**kwargs), or None on OOM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        fn(**kwargs)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def maybe_import(name: str) -> Any:
    try:
        return __import__(name)
    except ImportError:
        return None


def format_table(header: List[str], rows: List[List[Any]]) -> str:
    """Render header + rows as a Markdown table."""
    col_widths = [len(str(h)) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    def fmt_row(cells):
        return "| " + " | ".join(
            str(c).ljust(col_widths[i]) for i, c in enumerate(cells)
        ) + " |"

    sep   = "| " + " | ".join("-" * w for w in col_widths) + " |"
    lines = [fmt_row(header), sep] + [fmt_row(r) for r in rows]
    return "\n".join(lines)
