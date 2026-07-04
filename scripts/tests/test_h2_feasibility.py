"""
H2 balance + feasibility audit for AHS(sim) and SA runs.
Validates LP optimality, H2 balance, C5-C9 residuals, monthly totals,
delivery bounds, and phantom hydrogen continuity.
"""
import json
import csv
import os
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path("q100_green_h2_commitment_v1")
STABLE = PACKAGE / "april_quantum_handoff" / "stable_proxy_daily"
RESULTS = Path("scripts/results")
EVIDENCE = Path(".omo/evidence")


def load_build_meta(date_str):
    """Load build_meta.json for a given date (2026-04-XX)."""
    bm_path = STABLE / date_str / "build_meta.json"
    if not bm_path.exists():
        return None
    with open(bm_path) as f:
        return json.load(f)


def load_summary():
    """Load summary.json."""
    with open(STABLE / "summary.json") as f:
        return json.load(f)


def audit_run(csv_path, label, residual_tol=1e-6):
    """Audit a result CSV for LP optimality, H2 balance, residuals, delivery."""
    issues = []
    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    n_optimal = 0
    n_h2_ok = 0
    n_residuals_ok = 0
    n_delivery_ok = 0
    total_h2_sold = 0.0
    total_margin = 0.0
    residual_details = {}
    delivery_outliers = []

    for row in rows:
        date = row["date"]
        lp = row.get("lp_status", "")
        h2 = row.get("h2_balance_status", "")

        # --- LP optimality ---
        if lp == "optimal":
            n_optimal += 1
        else:
            issues.append(f"{date}: lp_status={lp}")

        # --- H2 balance ---
        if h2 == "ok":
            n_h2_ok += 1
        elif h2:
            issues.append(f"{date}: h2_balance={h2}")
        else:
            issues.append(f"{date}: h2_balance missing")

        # --- C5-C9 residuals ---
        res_str = row.get("residuals", "")
        if res_str:
            try:
                residuals = json.loads(res_str)
                all_ok = True
                for cname, cval in residuals.items():
                    if abs(cval) >= residual_tol:
                        issues.append(
                            f"{date}: {cname}={cval:.2e} >= {residual_tol:.0e}"
                        )
                        all_ok = False
                    if cname not in residual_details:
                        residual_details[cname] = []
                    residual_details[cname].append(abs(cval))
                if all_ok:
                    n_residuals_ok += 1
            except (json.JSONDecodeError, TypeError):
                issues.append(f"{date}: residuals unparseable: {res_str[:80]}")

        # --- Delivery bounds (per-day build_meta check) ---
        h2_sold_str = row.get("h2_sold_kg", "")
        if h2_sold_str:
            try:
                h2_sold = float(h2_sold_str)
                total_h2_sold += h2_sold
                # Load per-day delivery bounds from build_meta
                bm = load_build_meta(date)
                if bm is not None:
                    dmin = bm.get("delivery_min_kg", 0)
                    dmax = bm.get("delivery_max_kg", 99999)
                    if dmin <= h2_sold <= dmax:
                        n_delivery_ok += 1
                    else:
                        delivery_outliers.append(
                            (date, h2_sold, dmin, dmax)
                        )
                else:
                    # Fallback to static bounds if build_meta unavailable
                    if 3000.0 <= h2_sold <= 6000.0:
                        n_delivery_ok += 1
                    else:
                        delivery_outliers.append((date, h2_sold, 3000, 6000))
            except (ValueError, TypeError):
                pass

        # --- Accumulate margin ---
        margin_str = row.get("dispatch_gross_margin_gbp", "")
        if margin_str and margin_str not in ("nan", "", "None"):
            try:
                total_margin += float(margin_str)
            except (ValueError, TypeError):
                pass

    # Residual summary stats
    residual_summary = {}
    for cname, vals in residual_details.items():
        residual_summary[cname] = {
            "max": float(max(vals)),
            "min": float(min(vals)),
            "mean": float(np.mean(vals)),
        }

    return {
        "label": label,
        "n_days": len(rows),
        "n_optimal": n_optimal,
        "n_h2_ok": n_h2_ok,
        "n_residuals_ok": n_residuals_ok,
        "n_delivery_ok": n_delivery_ok,
        "total_margin": round(total_margin, 2),
        "total_h2_sold": round(total_h2_sold, 4),
        "delivery_outliers": delivery_outliers,
        "residual_summary": residual_summary,
        "issues": issues,
    }


def main():
    os.makedirs(EVIDENCE, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    summary = load_summary()

    # ================================================================
    # 1. AHS(sim) audit
    # ================================================================
    ahs_csv = RESULTS / "rolling_ahs_sim.csv"
    if not ahs_csv.exists():
        print(f"FATAL: {ahs_csv} not found")
        sys.exit(1)
    ahs_audit = audit_run(ahs_csv, "AHS(sim)")
    print(f"[AHS(sim)] optimal={ahs_audit['n_optimal']}/{ahs_audit['n_days']}  "
          f"h2_ok={ahs_audit['n_h2_ok']}/{ahs_audit['n_days']}  "
          f"residuals_ok={ahs_audit['n_residuals_ok']}/{ahs_audit['n_days']}  "
          f"delivery_ok={ahs_audit['n_delivery_ok']}/{ahs_audit['n_days']}")

    # ================================================================
    # 2. SA audit
    # ================================================================
    sa_csv = RESULTS / "rolling_sa.csv"
    if not sa_csv.exists():
        print(f"FATAL: {sa_csv} not found")
        sys.exit(1)
    sa_audit = audit_run(sa_csv, "SA")
    print(f"[SA]       optimal={sa_audit['n_optimal']}/{sa_audit['n_days']}  "
          f"h2_ok={sa_audit['n_h2_ok']}/{sa_audit['n_days']}  "
          f"residuals_ok={sa_audit['n_residuals_ok']}/{sa_audit['n_days']}  "
          f"delivery_ok={sa_audit['n_delivery_ok']}/{sa_audit['n_days']}")

    # ================================================================
    # 3. Summary.json H2 ledger check
    # ================================================================
    total_h2_sold = sum(e["h2_sold_kg"] for e in summary)
    h2_target_ok = abs(total_h2_sold - 135000.0) < 5.0

    next_h2_values = [e["next_h2_kg"] for e in summary]
    next_h2_ok = all(abs(v - 500.0) < 10.0 for v in next_h2_values)
    next_h2_min = min(next_h2_values)
    next_h2_max = max(next_h2_values)

    print(f"[summary]  Σ h2_sold = {total_h2_sold:.2f} kg  "
          f"(target 135000, OK={h2_target_ok})")
    print(f"[summary]  next_h2_kg: min={next_h2_min}, max={next_h2_max}  "
          f"(all ~500, OK={next_h2_ok})")

    # Summary delivery bounds check (within target [3000, 6000])
    summary_delivery_issues = []
    for e in summary:
        h2 = e["h2_sold_kg"]
        if not (3000.0 <= h2 <= 6000.0):
            summary_delivery_issues.append((e["date"], h2))

    # ================================================================
    # 4. Build_meta delivery bounds report (dynamic bounds are expected)
    # ================================================================
    delivery_bounds_report = {}
    for day in range(1, 31):
        date = f"2026-04-{day:02d}"
        bm = load_build_meta(date)
        if bm is not None:
            delivery_bounds_report[date] = {
                "delivery_min_kg": bm.get("delivery_min_kg"),
                "delivery_max_kg": bm.get("delivery_max_kg"),
                "expected": bm.get("delivery_min_kg") == 3000.0
                           and bm.get("delivery_max_kg") == 6000.0,
            }
        else:
            delivery_bounds_report[date] = {"missing": True}

    n_dynamic_min = sum(
        1 for v in delivery_bounds_report.values()
        if not v.get("missing") and v["delivery_min_kg"] != 3000.0
    )
    n_dynamic_max = sum(
        1 for v in delivery_bounds_report.values()
        if not v.get("missing") and v["delivery_max_kg"] != 6000.0
    )
    print(f"[bounds]   {30 - n_dynamic_min}/30 delivery_min=3000 "
          f"({n_dynamic_min} dynamic) | "
          f"{30 - n_dynamic_max}/30 delivery_max=6000 "
          f"({n_dynamic_max} dynamic)")

    # ================================================================
    # 5. Phantom hydrogen guard: day N initial ≈ day N-1 terminal
    # ================================================================
    phantom_issues = []
    prev_terminal_h2 = None
    for day in range(1, 31):
        date = f"2026-04-{day:02d}"
        bm = load_build_meta(date)
        if bm is None:
            phantom_issues.append(f"{date}: build_meta missing")
            continue

        initial_h2 = bm.get("initial_h2_kg")
        day_entry = summary[day - 1]
        terminal_h2 = day_entry.get("next_h2_kg")

        if prev_terminal_h2 is not None and initial_h2 is not None:
            diff = abs(initial_h2 - prev_terminal_h2)
            if diff > 10.0:
                phantom_issues.append(
                    f"{date}: initial_h2={initial_h2}, "
                    f"prev_terminal={prev_terminal_h2}, diff={diff:.1f}"
                )

        prev_terminal_h2 = terminal_h2  # next day's initial should ≈ this day's terminal

    print(f"[phantom]  H2 continuity issues: {len(phantom_issues)}")

    # ================================================================
    # 6. Compile full audit result
    # ================================================================
    audit = {
        "h2_monthly_total_kg": round(total_h2_sold, 4),
        "h2_target_ok": h2_target_ok,
        "next_h2_500_ok": next_h2_ok,
        "next_h2_min": next_h2_min,
        "next_h2_max": next_h2_max,
        "delivery_bounds_dynamic": {
            "n_delivery_min_dynamic": n_dynamic_min,
            "n_delivery_max_dynamic": n_dynamic_max,
            "per_day": delivery_bounds_report,
        },
        "summary_delivery_outside_bounds": summary_delivery_issues,
        "phantom_hydrogen_issues": phantom_issues,
        "ahs_sim": ahs_audit,
        "sa": sa_audit,
        "passed": (
            ahs_audit["n_optimal"] == 30
            and ahs_audit["n_h2_ok"] == 30
            and sa_audit["n_optimal"] == 30
            and sa_audit["n_h2_ok"] == 30
            and h2_target_ok
            and next_h2_ok
            and len(phantom_issues) == 0
        ),
    }

    # Write audit JSON
    with open(RESULTS / "h2_balance_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\nAudit written to {RESULTS / 'h2_balance_audit.json'}")

    # ================================================================
    # 7. Summary verdict
    # ================================================================
    print()
    print("=" * 60)
    print("H2 FEASIBILITY AUDIT SUMMARY")
    print("=" * 60)
    print(f"  AHS(sim):     {ahs_audit['n_optimal']:>2}/30 optimal  "
          f"{ahs_audit['n_h2_ok']:>2}/30 h2 ok  "
          f"{ahs_audit['n_residuals_ok']:>2}/30 residuals ok  "
          f"{ahs_audit['n_delivery_ok']:>2}/30 delivery within bounds")

    if ahs_audit["delivery_outliers"]:
        for d, v, dmin, dmax in ahs_audit["delivery_outliers"]:
            print(f"  AHS delivery outlier: {d} h2_sold={v:.1f} "
                  f"[expected {dmin}-{dmax}]")

    print(f"  SA:           {sa_audit['n_optimal']:>2}/30 optimal  "
          f"{sa_audit['n_h2_ok']:>2}/30 h2 ok  "
          f"{sa_audit['n_residuals_ok']:>2}/30 residuals ok  "
          f"{sa_audit['n_delivery_ok']:>2}/30 delivery within bounds")

    if sa_audit["delivery_outliers"]:
        for d, v, dmin, dmax in sa_audit["delivery_outliers"]:
            print(f"  SA delivery outlier:  {d} h2_sold={v:.1f} "
                  f"[expected {dmin}-{dmax}]")

    print(f"  H2 monthly:   {total_h2_sold:.2f} kg "
          f"(target 135000, ±5: {'PASS' if h2_target_ok else 'FAIL'})")
    print(f"  Next H2 ~500: {'PASS' if next_h2_ok else 'FAIL'}"
          f"  (min={next_h2_min}, max={next_h2_max})")
    if summary_delivery_issues:
        print(f"  Summary delivery outside [3000,6000]: "
              f"{len(summary_delivery_issues)} days")
        for d, v in summary_delivery_issues[:5]:
            print(f"    {d}: h2_sold={v}")
    print(f"  Dynamic bounds: {n_dynamic_min} min, {n_dynamic_max} max "
          f"(expected for rolling harness)")
    print(f"  Phantom H2:   {len(phantom_issues)} issues "
          f"{'PASS' if len(phantom_issues) == 0 else 'FAIL'}")
    print(f"  OVERALL:      {'PASS' if audit['passed'] else 'FAIL'}")

    if ahs_audit["issues"]:
        print(f"\n  AHS(sim) issues ({len(ahs_audit['issues'])}):")
        for iss in ahs_audit["issues"][:10]:
            print(f"    - {iss}")

    if sa_audit["issues"]:
        print(f"\n  SA issues ({len(sa_audit['issues'])}):")
        for iss in sa_audit["issues"][:10]:
            print(f"    - {iss}")

    if phantom_issues:
        print(f"\n  Phantom H2 issues ({len(phantom_issues)}):")
        for iss in phantom_issues:
            print(f"    - {iss}")

    if not audit["passed"]:
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
