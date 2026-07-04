#!/usr/bin/env python3
"""LP safety guard: snapshot/restore + serialized execution + day-switch detection.

Prevents silent corruption of shared mutable files (prices.csv, initial_state.csv)
when multiple LP processes run concurrently or on the wrong day.

Usage::

    from scripts.quantum_kernel.lp_guard import serialized_lp

    with serialized_lp(day):
        setup_case_for_day(day)
        lp_result = run_lp(...)
"""

from __future__ import annotations

import fcntl
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

# ── Paths (mirrors repair.py constants without importing it) ──────────────
THIS_DIR = Path(__file__).resolve().parent
OUR_WORK = THIS_DIR.parent
ROOT = OUR_WORK.parent
PACKAGE = ROOT / "q100_green_h2_commitment_v1"
DATA_Q192 = PACKAGE / "data" / "q192"
DATA_COMMON = PACKAGE / "data" / "common"
PRICES_DIR = PACKAGE / "april_quantum_handoff" / "prices"

BACKUP_ROOT = Path("/tmp/opencode/lp_guard_backup")
LOCK_PATH = BACKUP_ROOT / ".lp_guard.lock"

# Files that setup_case_for_day() overwrites — shared mutable state.
SHARED_FILES: list[Path] = [
    DATA_Q192 / "prices.csv",
    DATA_COMMON / "initial_state.csv",
]


# ── Snapshot / Restore ───────────────────────────────────────────────────

def _backup_dir() -> Path:
    """Return a new timestamped backup directory."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    d = BACKUP_ROOT / ts
    d.mkdir(parents=True, exist_ok=True)
    return d


def _latest_snapshot() -> Path | None:
    """Return the most recent snapshot directory, or None."""
    if not BACKUP_ROOT.exists():
        return None
    snapshots = sorted(
        p for p in BACKUP_ROOT.iterdir()
        if p.is_dir() and p.name != ".lp_guard.lock" and not p.name.startswith(".")
    )
    return snapshots[-1] if snapshots else None


def snapshot_case() -> Path:
    """Copy shared mutable files to a timestamped backup directory.

    Returns the backup directory path (caller may ignore).
    """
    dest = _backup_dir()
    for fp in SHARED_FILES:
        if fp.is_file():
            shutil.copy2(fp, dest / fp.name)
        else:
            # Write an empty sentinel so restore knows this file was tracked.
            (dest / fp.name).write_bytes(b"")
    return dest


def restore_case() -> None:
    """Restore shared mutable files from the most recent snapshot.

    Idempotent and safe after a crash — picks the latest timestamped backup.
    If no snapshot exists, this is a no-op.
    """
    latest = _latest_snapshot()
    if latest is None:
        return
    for fp in SHARED_FILES:
        backup_file = latest / fp.name
        if backup_file.is_file() and backup_file.stat().st_size > 0:
            shutil.copy2(backup_file, fp)


# ── Day-guard helpers ────────────────────────────────────────────────────

def _prices_csv_matches_day(day: str) -> bool:
    """Return True if prices.csv content is byte-identical to the source
    file for *day* (``prices_n2ex_{day}.csv``)."""
    src = PRICES_DIR / f"prices_n2ex_{day}.csv"
    dst = DATA_Q192 / "prices.csv"
    if not src.is_file() or not dst.is_file():
        return False
    return src.read_bytes() == dst.read_bytes()


# ── Context manager ──────────────────────────────────────────────────────

@contextmanager
def serialized_lp(day: str) -> Iterator[None]:
    """Context manager: exclusive LP execution with snapshot/restore + day guard.

    On enter:
        - Acquires an exclusive file lock (``fcntl.flock``) so no two processes
          run LP concurrently.
        - Snapshots the current shared mutable files.

    On exit:
        - Verifies that ``prices.csv`` still corresponds to *day* (raises
          ``RuntimeError`` with a clear message on mismatch).
        - Restores the original shared files from the snapshot.
        - Releases the file lock.

    Usage::

        with serialized_lp("2026-04-09"):
            setup_case_for_day(day)
            result = lp_repair(...)
    """
    # A quick sanity check that we're in the right CWD.
    if not SHARED_FILES[0].is_file():
        raise FileNotFoundError(
            f"Shared mutable file not found: {SHARED_FILES[0]}. "
            "Run this script from the project root."
        )

    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    lock_fd: int | None = None

    try:
        # ── Acquire exclusive lock ──
        lock_path_str = str(LOCK_PATH)
        lock_fd = open(lock_path_str, "w")  # noqa: SIM115 — fd needed for flock
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        # ── Snapshot originals ──
        snapshot_case()

        # ── Yield to user code (setup_case_for_day + LP solve) ──
        yield

        # ── Day-switch guard ──
        if not _prices_csv_matches_day(day):
            dst = DATA_Q192 / "prices.csv"
            preview = ""
            if dst.is_file():
                preview = dst.read_text()[:300]
            raise RuntimeError(
                f"Day-switch DETECTED: prices.csv no longer corresponds to day "
                f"{day!r}. Expected content matching "
                f"{PRICES_DIR / f'prices_n2ex_{day}.csv'} but got:\n{preview}"
            )

    finally:
        # ── Always restore, always release lock ──
        restore_case()
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
