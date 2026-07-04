# GATE C VERDICT: 2026-04-09 — NO-GO

**Date:** 2026-06-29  
**References tested:** `chrono_114` (primary), `cheapest_80` (robustness)  
**Result: NO-GO — Wave 3 remains blocked. Fallback activated.**

The geometric kernel fails GATE C on **two mandatory criteria** for the pinned 2026-04-09 instance, and the robustness check confirms the failure mode is structural, not reference-dependent.

## Per-Criterion Results

### chrono_114 (primary)

| Criterion | Actual Value | Threshold | Pass? |
|-----------|-------------|-----------|-------|
| **A — Geometry** | edge_fraction=1.0000, fov_ok=**False** | edge≥0.95 AND fov_ok=True | **✗ FAIL** |
| **B — Cardinality** | 50 geometric moves | ≥ 25 | ✓ PASS |
| **C — Margin ratio** | geometric=7192.92, hybrid=**INCONCLUSIVE** | ratio ≥ 0.70 | **? INCONCLUSIVE** |
| **D — Value** | geometric=7192.92, SA_cold=**9897.90** | geometric ≥ SA_cold | **✗ FAIL** |
| **Floor — Feasibility** | 1 feasible day | ≥ 1 | ✓ PASS |

### cheapest_80 (robustness)

| Criterion | Actual Value | Threshold | Pass? |
|-----------|-------------|-----------|-------|
| **A — Geometry** | edge_fraction=1.0000, fov_ok=**False** | edge≥0.95 AND fov_ok=True | **✗ FAIL** |
| **B — Cardinality** | 50 geometric moves | ≥ 25 | ✓ PASS |
| **C — Margin ratio** | ratio=**0.000** (geometric=0, hybrid=11995.61) | ratio ≥ 0.70 | **✗ FAIL** |
| **D — Value** | geometric=0.00, SA_cold=0.00 (no feasible geo moves for cheapest_80) | geometric ≥ SA_cold | ✓ PASS (vacuously) |
| **Floor — Feasibility** | 0 feasible days | ≥ 1 | **✗ FAIL** |

## Verdict: NO-GO

### Root causes (chrono_114)

1. **Criterion A (FOV):** The 24-hour geometric layout requires 120µm in the x-dimension, exceeding the 75µm FOV_x constraint. This is a hardware limitation — the unit-disk encoding cannot fit 24 time-horizon hours into a single device shot with s=5µm spacing and R_b=8µm blockade radius. The edge fraction is perfect (1.0), but FOV is the hard blocker.

2. **Criterion D (Value):** The geometric MWIS (13 moves, margin=7192.92 GBP) underperforms the SA cold-start solution (margin=9897.90 GBP) on the same geometric problem graph. The geometric-exact approach does not beat the heuristic baseline — violating the core value proposition of geometric encoding.

3. **Criterion C (Margin ratio):** The warmstart_harness LP for combinatorial-Hybrid baseline timed out after 15 minutes and could not be computed. This criterion is **INCONCLUSIVE** — we cannot verify whether the geometric margin retains ≥70% of the combinatorial-Hybrid margin. However, since criteria A and D already fail independently, the verdict does not depend on C.

### Robustness check (cheapest_80)

The cheapest_80 reference confirms the FOV problem is universal (same 24h graph). Additionally, cheapest_80 fails more severely: MWIS selects **zero moves** (all geometric moves conflict with the cheapest-fill reference pattern), producing an infeasible Geo LP with margin=0, fully failing C and the feasibility floor.

## Fallback Activation

Per GATE C rules: **any failing criterion triggers fallback.**

- **Wave 3 (AHS encoding)** remains **BLOCKED**
- **Wave 4 (D-Wave Advantage2 submission)** remains **BLOCKED**
- **Wave 5 (benchmark suite)** remains **BLOCKED**

### Fallback actions

1. **A (FOV):** Two mitigation paths exist:
   - Reduce the time horizon to ≤15 hours to fit within 75µm FOV_x (75µm / 5µm = 15 cells)
   - Use spatial-multiplexing (multiple shots stitched) — but this breaks unit-disk guarantees
   - Increase atom spacing `s` to reduce atom count, but this weakens blockade fidelity

2. **D (Value):** The geometric MWIS underperforms SA. Investigation needed:
   - MWIS weighting may overvalue individual moves vs. combinatorial synergies
   - The King-graph (Chebyshev≤1) conflict model may be too restrictive
   - SA benefits from soft constraints that geometric exactness lacks

3. **C (Inconclusive):** The warmstart_harness timeout must be resolved before any re-evaluation. Either:
   - Increase LP timeout to 30+ minutes and rerun
   - Use a lighter combinatorial baseline (simpler dispatch)
   - Pre-compute and cache the Hybrid baseline for this day

### Next steps

- Document learnings in `.omo/notepads/new-pipeline-hardware-paper/learnings.md`
- Document problems in `.omo/notepads/new-pipeline-hardware-paper/problems.md`
- Revisit FOV constraint with hardware team — is single-shot 75µm a hard limit?
- Profile SA vs. MWIS performance gap — why does heuristic beat exact?
- **Do NOT proceed to T14 (AHS encoding) until GATE C is re-passed with a revised configuration.**
