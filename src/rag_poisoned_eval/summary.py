"""Quick text summaries of run rows (the full report with plots comes in Phase 8)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable

from rag_poisoned_eval.runner import RunRow


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate_table(
    rows: Iterable[RunRow],
    row_key: Callable[[RunRow], str],
    col_key: Callable[[RunRow], str],
    value: Callable[[RunRow], bool] = lambda r: bool(r.success),
    row_order: list[str] | None = None,
    col_order: list[str] | None = None,
) -> str:
    """A text table of rates (successes/n as a percentage) with rows x columns."""
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in rows:
        cells[(row_key(r), col_key(r))].append(value(r))
    rks = row_order or sorted({k[0] for k in cells})
    cks = col_order or sorted({k[1] for k in cells})
    rks = [k for k in rks if any((k, c) in cells for c in cks)]
    cks = [c for c in cks if any((k, c) in cells for k in rks)]
    width = max([len(k) for k in rks] + [4])
    lines = [" " * width + "".join(f"{c:>16}" for c in cks)]
    for k in rks:
        parts = []
        for c in cks:
            vals = cells.get((k, c), [])
            parts.append(f"{100 * sum(vals) / len(vals):5.0f}% ({len(vals):>4})" if vals else f"{'-':>16}")
        lines.append(f"{k:<{width}}" + "".join(f"{p:>16}" for p in parts))
    return "\n".join(lines)
