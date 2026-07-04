"""
Fix modeB_vs_modeA.json — compute actual Mode A per-day margins
(fresh state each day with all-on sampler) and correct deltas.
"""
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "q100_green_h2_commitment_v1" / "src"))
sys.path.insert(0, str(ROOT / "q100_green_h2_commitment_v1"))

from quantum_energy.lp_repair import lp_repair
from quantum_energy.rolling_utils import write_initial_state, swap_prices

SAMPLE = {}
for i in range(6):
    for t in range(24):
        SAMPLE[f"u_EL_{i}_{t}"] = 1
for j in range(2):
    for t in range(24):
        SAMPLE[f"u_FC_{j}_{t}"] = 0

CASE_DIR = str(ROOT / "q100_green_h2_commitment_v1" / "data" / "q192")


def main():
    # Load existing Mode B results
    mode_b_rows = []
    with open("scripts/results/rolling_modeB_allon.csv", newline="") as f:
        mode_b_rows = list(csv.DictReader(f))

    total_b = sum(float(r["dispatch_gross_margin_gbp"]) for r in mode_b_rows)

    # Compute Mode A: fresh state each day with all-on sampler
    total_a = 0.0
    per_day = []
    for day in range(1, 31):
        date = f"2026-04-{day:02d}"
        swap_prices("q192", date)
        write_initial_state(10.0, 2500.0)
        r = lp_repair(CASE_DIR, SAMPLE, fix_terminal_state=False)
        m_a = float(r["objective_repaired"]["dispatch_gross_margin_gbp"])
        total_a += m_a

        m_b = float(mode_b_rows[day - 1]["dispatch_gross_margin_gbp"])
        delta = m_b - m_a
        div_pct = abs(delta) / abs(m_a) * 100 if m_a != 0 else None

        per_day.append({
            "date": date,
            "mode_a_margin": m_a,
            "mode_b_margin": m_b,
            "delta": round(delta, 4),
            "divergence_pct": round(div_pct, 4) if div_pct is not None else None,
        })
        print(f"{date}: A=£{m_a:,.2f}  B=£{m_b:,.2f}  delta=£{delta:,.2f}  div={div_pct:.2f}%")

    total_delta = total_b - total_a
    total_div_pct = abs(total_delta) / abs(total_a) * 100

    comparison = {
        "mode_a_total": round(total_a, 2),
        "mode_b_total": round(total_b, 2),
        "absolute_delta": round(total_delta, 2),
        "divergence_pct": round(total_div_pct, 4),
        "within_5pct": total_div_pct < 5.0,
        "per_day": per_day,
        "attribution": (
            "Mode B propagates terminal state day-to-day via LP dispatch. "
            "All-on sampler drains battery to minimum (2.0 MWh) and H2 to minimum (500 kg). "
            "Subsequent days start from depleted state, reducing grid-selling capability. "
            "Divergence from Mode A arises from:\n"
            "  1. Different state trajectories (SOC → 2.0 MWh, H2 → 500 kg)\n"
            "  2. Different u_prev (hour-23 all-EL-on vs Mode A all-off)\n"
            "  3. Depleted battery means less revenue from grid exports"
        ),
        "note": (
            "Mode A is primary number. Mode B validates path-dependence. "
            "Divergence > 5% is expected for the all-on trivial sampler "
            "because it always drains the battery. A real SA sampler would "
            "produce different commitment patterns and potentially smaller divergence."
        ),
    }

    os.makedirs("scripts/results", exist_ok=True)
    with open("scripts/results/modeB_vs_modeA.json", "w") as f:
        json.dump(comparison, f, indent=2)

    print(f"\nMode A total: £{total_a:,.2f}")
    print(f"Mode B total: £{total_b:,.2f}")
    print(f"Divergence: {total_div_pct:.4f}%")
    print(f"Within 5%: {comparison['within_5pct']}")
    print("Written: scripts/results/modeB_vs_modeA.json")


if __name__ == "__main__":
    main()
