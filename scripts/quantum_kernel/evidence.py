#!/usr/bin/env python3
"""Route-manifest helpers for quantum-kernel eval workflows.

Convention
----------
Route/evaluation manifests live under ``results/eval/``, organised by day::

    results/eval/
        {day}/
            {workflow_name}.json

This separates route-evaluation artifacts from the historical single-run
artifacts (``kernel_*.json``, ``repair_*.json``, ``eigen_*.json``) that live
directly under ``results/``.

A route manifest records the identity of a single eval run — the workflow
name, the target day, the component versions (selector / solver / stitcher),
a creation timestamp, and a list of output-artifact paths produced by that
run.

Overwrite protection
--------------------
By default, ``write_route_manifest`` will **raise** if a manifest already
exists at the target path.  Pass ``force=True`` to overwrite silently.

Path construction
-----------------
Given ``output_dir``, ``day``, and ``workflow_name``:

    ``{output_dir}/{day}/{workflow_name}.json``

Usage example
-------------
::

    from scripts.quantum_kernel.evidence import write_route_manifest

    path = write_route_manifest(
        workflow_name="qa_dummy",
        day="2026-04-09",
        components={
            "selector": "lp_fractional",
            "solver":   "exact_mwis",
            "stitcher": "contract_min_fill",
        },
        output_dir="results/eval",
        artifact_paths=[
            "results/eval/2026-04-09/qa_dummy__kernel.json",
            "results/eval/2026-04-09/qa_dummy__repair.json",
        ],
    )
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_route_manifest(
    workflow_name: str,
    day: str,
    components: dict[str, str],
    output_dir: str | Path,
    artifact_paths: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Write a route manifest JSON file.

    Parameters
    ----------
    workflow_name:
        Short identifier for the workflow (e.g. ``"qa_dummy"``).
    day:
        ISO-format date string (e.g. ``"2026-04-09"``).
    components:
        Dict mapping role names to component identifiers.
        Expected keys: ``selector``, ``solver``, ``stitcher``.
    output_dir:
        Base directory for route manifests.  The actual file is written to
        ``output_dir / day / f"{workflow_name}.json"``.
    artifact_paths:
        Optional list of relative or absolute output file paths produced by
        this workflow run.
    force:
        If ``False`` (default) and the target path already exists, an
        :class:`OSError` is raised.  If ``True``, existing files are silently
        overwritten.

    Returns
    -------
    Path
        The absolute path of the written manifest.

    Raises
    ------
    OSError
        If the manifest already exists and ``force`` is ``False``.
    """
    target = Path(output_dir).resolve() / day / f"{workflow_name}.json"

    if target.exists() and not force:
        raise OSError(
            f"Route manifest already exists at {target}. "
            f"Use force=True to overwrite, or choose a different "
            f"workflow_name / day."
        )

    manifest: dict[str, Any] = {
        "workflow_name": workflow_name,
        "day": day,
        "components": {
            "selector": components.get("selector", ""),
            "solver": components.get("solver", ""),
            "stitcher": components.get("stitcher", ""),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_paths": artifact_paths if artifact_paths is not None else [],
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def read_route_manifest(path: str | Path) -> dict[str, Any]:
    """Load and return a route manifest from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
