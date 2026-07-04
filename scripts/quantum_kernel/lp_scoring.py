#!/usr/bin/env python3
"""Minimal stub for archived lp_scoring module.

``lp_scoring.py`` was archived in T3 (W1 — new-pipeline-hardware-paper).
The function ``score_moves_with_lp`` was kept for reference but not used
in the Hybrid fast path.  This stub keeps the import contract alive so
that ``warmstart_harness.py:51`` does not crash on module load.

If called at runtime, raises ``NotImplementedError`` instructing the
caller to use ``_score_moves_via_lp_duals()`` instead.
"""

from __future__ import annotations

from typing import Any


def score_moves_with_lp(*args: Any, **kwargs: Any) -> Any:
    """Archived — use LP dual scoring via ``_score_moves_via_lp_duals()``."""
    raise NotImplementedError(
        "lp_scoring.score_moves_with_lp is archived. "
        "Use LP dual scoring via _score_moves_via_lp_duals() in warmstart_harness.py instead."
    )
