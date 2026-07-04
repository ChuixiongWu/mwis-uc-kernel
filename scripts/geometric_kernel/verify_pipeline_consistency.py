#!/usr/bin/env python3
"""
Pipeline Consistency Verifier — Task 26 (FALLBACK)
Scans all result JSONs in scripts/geometric_kernel/results/ and key bak/ files.
Asserts pipeline tag consistency: new="move-wmis-geometric", old="king-graph-mwis".

Violations (exit 1): mis-tagged file (wrong pipeline value for its domain),
                     cross-contamination (old file tagged as new or vice-versa).
Warnings  (exit 0): untagged new results, non-canonical old tags, missing bak/ files.

Exit 0 if no violations, exit 1 if violations found.
"""
import json
import os
import sys
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NEW_RESULTS_DIR = Path(__file__).resolve().parent / "results"
NEW_KERNEL_DIR = Path(__file__).resolve().parent  # geometric_kernel/
NEW_PIPELINE_TAG = "move-wmis-geometric"
OLD_PIPELINE_TAG = "king-graph-mwis"

# bak/ JSON files known to MAY carry pipeline tags (from old validation campaign)
BAK_KEY_FILES = [
    REPO_ROOT / "bak" / "king_graph" / "ahs_mwis_results" / "results" / "validation_pipeline_integration.json",
    REPO_ROOT / "bak" / "king_graph" / "ahs_mwis_results" / "results" / "validation_comparison.json",
    REPO_ROOT / "bak" / "king_graph" / "ahs_mwis_results" / "validation_comparison_manifest.json",
]

# Files in new-results/ intentionally not pipeline-tagged (helpers, configs)
EXCLUDE_FROM_TAG_CHECK = {
    "golden_diff_ignore.json",   # diff-ignore path list, not a result artifact
    "test_baseline.txt",          # test output, not JSON
    "consistency_check.txt",      # this script's output
    "EVIDENCE_INDEX.md",          # documentation, not a result
}


def find_json_files(directory: Path) -> list[Path]:
    """Return all .json files under directory (non-recursive)."""
    if not directory.is_dir():
        return []
    return sorted([p for p in directory.iterdir() if p.suffix == ".json"])


def load_json(filepath: Path) -> tuple:
    """Load JSON file. Returns (data, None) on success, (None, error_msg) on failure."""
    try:
        with open(filepath, "r") as f:
            return json.load(f), None
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"
    except FileNotFoundError:
        return None, "file not found"


def check_new_result(filepath: Path) -> tuple:
    """
    Check a new-pipeline result JSON.
    Returns (violations, warnings).
    Violations: mis-tagged (has pipeline key but wrong value).
    Warnings: untagged (no pipeline key).
    """
    violations = []
    warnings = []

    data, error = load_json(filepath)
    if error:
        violations.append(f"[new-result] {filepath.name}: {error}")
        return violations, warnings
    if not isinstance(data, dict):
        return violations, warnings  # array JSONs — skip

    if "pipeline" not in data:
        warnings.append(f"[new-result] {filepath.name}: UNTAGGED — missing 'pipeline' key")
        return violations, warnings

    actual = data["pipeline"]
    if actual != NEW_PIPELINE_TAG:
        violations.append(
            f"[new-result] {filepath.name}: MIS-TAGGED — "
            f"expected {NEW_PIPELINE_TAG!r}, got {actual!r}"
        )
    return violations, warnings


def check_bak_file(filepath: Path) -> tuple:
    """
    Check a bak/ JSON for pipeline tag consistency.
    Violations: cross-contamination (old file tagged as new, or new tag on old).
    Warnings: untagged, non-canonical old tag, file not found.
    """
    violations = []
    warnings = []

    data, error = load_json(filepath)
    if error:
        warnings.append(f"[bak] {filepath.name}: {error}")
        return violations, warnings
    if not isinstance(data, dict):
        return violations, warnings

    if "pipeline" not in data:
        warnings.append(f"[bak] {filepath.name}: UNTAGGED — missing 'pipeline' key")
        return violations, warnings

    actual = data["pipeline"]

    # Cross-contamination: old file tagged with new pipeline tag
    if actual == NEW_PIPELINE_TAG:
        violations.append(
            f"[bak] {filepath.name}: CROSS-CONTAMINATION — "
            f"old file incorrectly tagged as {NEW_PIPELINE_TAG!r}"
        )
        return violations, warnings

    # Non-canonical old tag (warn but don't fail — tag convention may differ)
    if actual != OLD_PIPELINE_TAG:
        warnings.append(
            f"[bak] {filepath.name}: NON-CANONICAL — "
            f"old tag is {actual!r}, canonical old tag is {OLD_PIPELINE_TAG!r}"
        )
    return violations, warnings


def main() -> int:
    all_violations = []
    all_warnings = []

    print("=" * 72)
    print("Pipeline Consistency Verifier — Task 26 (FALLBACK)")
    print(f"  New pipeline tag:  {NEW_PIPELINE_TAG!r}")
    print(f"  Old pipeline tag:  {OLD_PIPELINE_TAG!r}")
    print(f"  Results dir:       {NEW_RESULTS_DIR}")
    print(f"  Kernel dir:        {NEW_KERNEL_DIR}")
    print("=" * 72)

    # ── 1. Scan NEW pipeline JSON results ──────────────────────────────────
    print("\n-- 1. New Pipeline Results")
    json_files = find_json_files(NEW_RESULTS_DIR)
    print(f"     Found {len(json_files)} JSON files in results/")

    new_ok = 0
    for jf in json_files:
        if jf.name in EXCLUDE_FROM_TAG_CHECK:
            print(f"     SKIP  {jf.name:<45} (excluded — not a pipeline result)")
            continue
        v, w = check_new_result(jf)
        if v:
            all_violations.extend(v)
            for msg in v:
                print(f"     FAIL  {msg}")
        elif w:
            all_warnings.extend(w)
            for msg in w:
                print(f"     WARN  {msg}")
        else:
            new_ok += 1
            print(f"     OK    {jf.name:<45} pipeline={NEW_PIPELINE_TAG!r}")

    # Check budget_authoritative.json in geometric_kernel/ (outside results/)
    budget_file = NEW_KERNEL_DIR / "budget_authoritative.json"
    if budget_file.exists():
        v, w = check_new_result(budget_file)
        if v:
            all_violations.extend(v)
            for msg in v:
                print(f"     FAIL  {msg}")
        elif w:
            all_warnings.extend(w)
            for msg in w:
                print(f"     WARN  {msg}")
        else:
            new_ok += 1
            print(f"     OK    {budget_file.name:<45} pipeline={NEW_PIPELINE_TAG!r} (kernel dir)")

    # Non-JSON artifacts in results/
    txt_files = sorted(
        p for p in NEW_RESULTS_DIR.iterdir()
        if p.suffix == ".txt" and p.name not in EXCLUDE_FROM_TAG_CHECK
    )
    for tf in txt_files:
        print(f"     INFO  {tf.name:<45} (non-JSON, tag check skipped)")

    # ── 2. Scan OLD pipeline files in bak/ ─────────────────────────────────
    print("\n-- 2. Archived Pipeline Files (bak/)")
    bak_ok = 0
    for jf in BAK_KEY_FILES:
        v, w = check_bak_file(jf)
        if v:
            all_violations.extend(v)
            for msg in v:
                print(f"     FAIL  {msg}")
        elif w:
            all_warnings.extend(w)
            for msg in w:
                print(f"     WARN  {msg}")
        else:
            bak_ok += 1
            print(f"     OK    {jf.name:<45} pipeline={OLD_PIPELINE_TAG!r}")
    print(f"     Checked {len(BAK_KEY_FILES)} key bak/ files")

    # ── 3. Cross-domain sanity check ───────────────────────────────────────
    print("\n-- 3. Cross-Domain Sanity")
    if OLD_PIPELINE_TAG == NEW_PIPELINE_TAG:
        all_violations.append("[system] Old and new pipeline tags are identical!")
        print("     FAIL  OLD == NEW pipeline tag — TAGS MUST BE DIFFERENT")
    else:
        print(f"     OK    Old ({OLD_PIPELINE_TAG!r}) != New ({NEW_PIPELINE_TAG!r})")

    # ── 4. Report ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 72}")
    print("CONSISTENCY REPORT")
    print(f"{'=' * 72}")

    v_count = len(all_violations)
    w_count = len(all_warnings)

    if v_count > 0:
        print(f"\nFAIL: {v_count} VIOLATION(S) — MIS-TAGGED / CROSS-CONTAMINATION:")
        for i, msg in enumerate(all_violations, 1):
            print(f"  {i}. {msg}")
    else:
        print(f"\nPASS: Zero violations — no mis-tagged or cross-contaminated files")

    if w_count > 0:
        print(f"\nWARN: {w_count} WARNING(S) — untagged / non-canonical / missing:")
        for i, msg in enumerate(all_warnings, 1):
            print(f"  {i}. {msg}")
    else:
        print(f"PASS: Zero warnings")

    # Summary
    tagged_new = new_ok
    tagged_bak = bak_ok
    print(f"\nSummary: {tagged_new} new tag(s) consistent, "
          f"{tagged_bak} bak/ checks ok, "
          f"{v_count} violation(s), {w_count} warning(s)")

    if v_count == 0:
        print(f"\nRESULT: PIPELINE TAGS CONSISTENT — exit 0")
        return 0
    else:
        print(f"\nRESULT: PIPELINE TAGS INCONSISTENT — exit 1")
        return 1


if __name__ == "__main__":
    sys.exit(main())
