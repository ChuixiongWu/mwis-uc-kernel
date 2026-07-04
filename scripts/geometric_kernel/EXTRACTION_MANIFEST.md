# EXTRACTION MANIFEST — Hybrid ↔ unified_field Dependency Surface

> **Purpose**: Map every `unified_field_*` module → Hybrid dependency → blast radius
> **Generated**: 2026-06-29 by Task 2 (W1 — new-pipeline-hardware-paper)
> **Read-only analysis** — no files moved or edited.

---

## 1. Summary

| Metric | Count |
|--------|-------|
| Total `unified_field_*` source modules | 11 |
| Cat‑A (runtime‑needed‑by‑Hybrid) | 2 |
| Cat‑B (shared data schema) | 5 |
| Cat‑C (pure unified‑field pipeline) | 4 |
| Non‑test importers (blast radius) | 27 |
| Test importers | 15 |
| Hybrid direct symbols | 4 |
| Hybrid transitive modules | 6 (via `_build_metric_unified_field`) |

---

## 2. Hybrid Direct Import Surface

The Hybrid runtime consists of two modules:
- **`warmstart_harness.py`** — single‑day pipeline entry point
- **`mode_b_rolling.py`** — multi‑day rolling wrapper (delegates to warmstart_harness, no direct unified_field imports)

### 2.1 Direct unified_field imports from `warmstart_harness.py:60‑67`

```python
from scripts.quantum_kernel.unified_field_graph import (
    _excitations_conflict,   # conflict detection between two excitations
    _extract_on_hours,       # extract ON-hour set from an excitation
    _DEFAULT_TSP_LATE_HOURS,  # (20, 21, 22, 23)
)
from scripts.quantum_kernel.unified_field_generators import (
    _build_metric_unified_field,  # build UnifiedField metric from reference sample + budgets
)
```

### 2.2 Direct unified_field imports from `move_space_sa.py:576‑578`

```python
from scripts.quantum_kernel.unified_field_graph import (
    _excitations_conflict,  # used in build_conflict_graph_from_excitations()
)
```

### 2.3 Runtime usage locations

| Symbol | warmstart_harness.py line | Purpose |
|--------|---------------------------|---------|
| `_build_metric_unified_field` | 473 | Build metric `UnifiedField` from reference + budgets |
| `_DEFAULT_TSP_LATE_HOURS` | 470 (via `tsp_late_hours` default) | TSP penalty hour set |
| `_excitations_conflict` | (used inside MWIS graph builder) | Conflict graph edge construction |
| `_extract_on_hours` | (used inside MWIS graph builder) | Extract ON slots for TSP overlap |
| `UnifiedField.channel_names()` | 695 | Emit channel names in result artifact |

---

## 3. Module‑by‑Module Dependency Map

### 3.1 Cat‑A: Runtime‑needed‑by‑Hybrid (2 modules)

These modules are **directly imported** by the Hybrid hot path. They MUST be preserved.

#### `unified_field_graph.py` (742 lines)

- **Self‑contained** — zero imports from other unified_field modules
- Hybrid needs: `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS`
- Also exports (NOT needed by Hybrid): `GraphResult`, `ResourceConstraint`, `build_unified_graph`, `build_conflict_graph`, `compute_graph_metrics`, `compute_tsp_overlap`, `solve_constrained_mwis`, `_assess_compatibility`, `_parse_on_hours_from_move_id`

| Importer | Category | What it imports |
|----------|----------|----------------|
| `warmstart_harness.py` | **A** (Hybrid) | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `move_space_sa.py` | **A** (Hybrid) | `_excitations_conflict` |
| `run_step_6_lp_scored_mis.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `run_step_7_mwis_warmstart_sa.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `run_step_10_warmstart_lp.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `run_step_11_warmstart_cheapest80.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `ablation_step_12.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours`, `_DEFAULT_TSP_LATE_HOURS` |
| `track1_diversity_baseline.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours` |
| `run_step_8_isolated_ablation.py` | **A/B** | `_excitations_conflict`, `_extract_on_hours` |
| `rcd_step_10_architecture_ab.py` | **A/B** | `build_unified_graph`, `build_conflict_graph`, `_excitations_conflict`, `_DEFAULT_TSP_LATE_HOURS` |
| `run_step_7_combined_kernel.py` | **A/B** | `build_unified_graph` |
| `run_step_8_cheapest_no_regression.py` | **A/B** | `build_unified_graph` |
| `rcd_step_7_equivalence.py` | **A/B** | `GraphResult`, `build_unified_graph`, `build_conflict_graph` |
| `constrained_mwis.py` | **A/B** | `GraphResult`, `ResourceConstraint` |
| `resource_constraints.py` | **A/B** | `ResourceConstraint` |
| `unified_field_validation.py` | **C** | `build_unified_graph`, `compute_graph_metrics` |
| `rolling/run_unified_field.py` | **C** | `build_unified_graph` |
| `tests/test_move_space_sa.py` | test | `_excitations_conflict` |
| `tests/test_unified_field_graph.py` | test | (all symbols) |
| `tests/test_constrained_mwis.py` | test | `GraphResult`, `ResourceConstraint` |
| `tests/test_resource_constraints.py` | test | `ResourceConstraint` |

#### `unified_field_generators.py` (539 lines)

- Imports from: `unified_field_contract`, `unified_field_weight`, `unified_field_pruning`, `unified_field_tank`, `unified_field_delivery`, `unified_field_battery`, `feasibility_margin`, `resource_response`, `effective_kernel`
- Hybrid needs: `_build_metric_unified_field`
- Also exports (NOT needed by Hybrid): `_build_response_unified_field`, `generate_unified_excitations`, `GeneratorResult`, `_generate_single_shifts`, `_generate_block_shifts`

| Importer | Category | What it imports |
|----------|----------|----------------|
| `warmstart_harness.py` | **A** (Hybrid) | `_build_metric_unified_field` |
| `run_step_6_lp_scored_mis.py` | **A/B** | `_build_metric_unified_field` |
| `run_step_7_mwis_warmstart_sa.py` | **A/B** | `_build_metric_unified_field` |
| `run_step_10_warmstart_lp.py` | **A/B** | `_build_metric_unified_field` |
| `run_step_11_warmstart_cheapest80.py` | **A/B** | `_build_metric_unified_field` |
| `ablation_step_12.py` | **A/B** | `_build_metric_unified_field` |
| `track1_diversity_baseline.py` | **A/B** | `_build_metric_unified_field` |
| `rcd_step_10_architecture_ab.py` | **A/B** | `_build_metric_unified_field` |
| `dispatch_day01_postfix.py` | **A/B** | `_build_metric_unified_field` |
| `run_track1_ab_comparison.py` | **A/B** | `_build_metric_unified_field` (deferred import) |
| `run_step_8_isolated_ablation.py` | **A/B** | `generate_unified_excitations` |
| `run_step_7_combined_kernel.py` | **A/B** | `GeneratorResult`, `generate_unified_excitations` |
| `run_step_8_cheapest_no_regression.py` | **A/B** | `generate_unified_excitations` |
| `rcd_step_7_equivalence.py` | **A/B** | `GeneratorResult`, `generate_unified_excitations` |
| `rcd_step_9_forward_selection.py` | **A/B** | `generate_unified_excitations` |
| `uc_neighborhood_generators.py` | **A/B** | `_build_response_unified_field` |
| `unified_field_validation.py` | **C** | `generate_unified_excitations` |
| `rolling/run_unified_field.py` | **C** | `generate_unified_excitations` |
| `scripts/validate_step4_scoring.py` | **C** | `_build_metric_unified_field`, `_build_response_unified_field` |
| `tests/test_unified_field_generators.py` | test | (all symbols) |
| `tests/test_unified_field_graph.py` | test | `GeneratorResult` |
| `tests/test_unified_field_selector.py` | test | `GeneratorResult` |
| `tests/test_uc_neighborhood_generators.py` | test | `_build_metric_unified_field` |

---

### 3.2 Cat‑B: Shared Data Schema (5 modules)

These are **transitively needed by Hybrid** (via `_build_metric_unified_field`) AND imported by other non‑pipeline files. They contain both schema types and computation logic.

#### `unified_field_contract.py`

- Self‑contained. Core data types: `UnifiedField`, `FieldChannel`, `CHANNEL_UNITS`, `CHANNEL_DIMENSIONS`, `DEFAULT_SIGN_CONVENTION`, `wrap_response_excitation`
- Hybrid needs via generators: `UnifiedField`, `FieldChannel`, `wrap_response_excitation`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive) |
| `unified_field_weight.py` | **A** (transitive) |
| `unified_field_tank.py` | **A** (transitive) |
| `unified_field_delivery.py` | **A** (transitive) |
| `unified_field_battery.py` | **A** (transitive) |
| `unified_field_terminal.py` | **A** (transitive) |
| `resource_response.py` | **A/B** (deferred import for CHANNEL_UNITS/DIMENSIONS) |
| `uc_neighborhood_generators.py` | **A/B** (uses wrap_response_excitation) |
| `unified_field_validation.py` | **C** |
| `scripts/validate_step4_scoring.py` | **C** |

#### `unified_field_weight.py`

- Imports: `unified_field_contract` (UnifiedField)
- Key exports: `DEFAULT_SCALES`, `compute_unified_weight`, `UnifiedWeightResult`, `ZERO_EPS`, `zero_scaling_weight`
- Hybrid needs via generators: `compute_unified_weight`, `UnifiedWeightResult`, `DEFAULT_SCALES`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive) |
| `unified_field_second_order.py` | **C** (only for DEFAULT_SCALES) |
| `unified_field_selector.py` | **C** (for DEFAULT_SCALES) |
| `uc_neighborhood_generators.py` | **A/B** (for UnifiedWeightResult, compute_unified_weight) |
| `unified_field_validation.py` | **C** |
| `scripts/validate_step4_scoring.py` | **C** |
| `feasibility_margin.py` | **A/B** (referenced via unified_field_weight — feasibility_margin is NOT a unified_field module) |
| `tests/test_feasibility_margin.py` | test |

#### `unified_field_pruning.py`

- Self‑contained (mirrors physical constants from effective_kernel)
- Key exports: `PruningConfig`, `PruningResult`, `prune_excitations`
- Hybrid needs via generators: `PruningConfig`, `PruningResult`, `prune_excitations`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive) |
| `run_step_7_combined_kernel.py` | **A/B** |
| `run_step_8_cheapest_no_regression.py` | **A/B** |
| `run_step_8_isolated_ablation.py` | **A/B** |
| `rcd_step_7_equivalence.py` | **A/B** |
| `rcd_step_9_forward_selection.py` | **A/B** |
| `unified_field_validation.py` | **C** |
| `rolling/run_unified_field.py` | **C** |

#### `unified_field_tank.py`

- Imports: `unified_field_contract` (UnifiedField), `effective_kernel` (constants)
- Key exports: `DEFAULT_DELIVERY_SCHEDULE`, `build_tank_field`
- Hybrid needs via generators: `build_tank_field`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive) |
| `unified_field_validation.py` | **C** |
| `resource_response.py` | **A/B** (imports `DEFAULT_DELIVERY_SCHEDULE`) |

#### `unified_field_delivery.py`

- Imports: `unified_field_contract` (FieldChannel, CHANNEL_* constants), `effective_kernel` (constants)
- Key exports: `build_delivery_channel`, `build_delivery_response`
- Hybrid needs via generators: `build_delivery_channel`, `build_delivery_response`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive) |
| `unified_field_validation.py` | **C** |

#### `unified_field_battery.py` (conditional — only if `soc_profile_mwh` in budgets)

- Imports: `unified_field_contract` (FieldChannel, CHANNEL_* constants)
- Key exports: `compute_battery_soc_pressure`, `BatteryChannel`
- Hybrid needs via generators: `compute_battery_soc_pressure` (conditional import, only when `budgets["soc_profile_mwh"]` is set)

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_generators.py` | **A** (transitive, conditional) |

---

### 3.3 Cat‑C: Pure unified‑field Pipeline (4 modules)

These modules are imported **exclusively** by pipeline‑only or dead scripts. They can be **archived entirely** in T9 without breaking Hybrid.

#### `unified_field_selector.py` (757 lines — largest) — ARCHIVE CANDIDATE

- Imports: `unified_field_generators` (GeneratorResult), `unified_field_terminal`, `unified_field_weight` (DEFAULT_SCALES)
- Key exports: `RegularizationConfig`, `SelectorResult`, `_build_excitation_map`, `select_regularized_excitations`, penalty computers

| Non‑test importers | All Cat‑C except: |
|-------------------|-------------------|
| `run_step_7_combined_kernel.py` | **A/B** (uses selector for kernel repair experiment) |
| `run_step_8_cheapest_no_regression.py` | **A/B** (same) |
| `rcd_step_7_equivalence.py` | **A/B** (uses `_build_excitation_map`) |
| `rcd_step_9_forward_selection.py` | **A/B** (uses `_build_excitation_map`) |
| `rcd_step_10_architecture_ab.py` | **A/B** (uses penalty computers) |
| `unified_field_validation.py` | **C** |
| `rolling/run_unified_field.py` | **C** |
| `kernel_repair_late_hour_counter.py` | **A/B** (doc reference only, no import) |

**Verdict**: Module CAN be archived in T9, but `_build_excitation_map` must be extracted (or inlined) for the 5 A/B importers. See §5.

#### `unified_field_second_order.py` (601 lines — DEPRECATED) — ARCHIVE CANDIDATE

- Imports: `unified_field_weight` (DEFAULT_SCALES)
- Key exports: `compute_pair_interactions` (marked DEPRECATED, early‑return), `solve_second_order_sa`, `solve_second_order_qubo`

| Non‑test importers | Category |
|-------------------|----------|
| `unified_field_validation.py` | **C** (for second‑order diagnostic gates) |

**Verdict**: Already DEPRECATED. Archive in T9. Zero A/B importers.

#### `unified_field_validation.py` (2290 lines — largest) — ARCHIVE CANDIDATE

- Imports from: virtually every unified_field_* module
- Key exports: validation gates A‑E, second‑order diagnostics, multiday checks

| Non‑test importers | Category |
|-------------------|----------|
| None (it is a CLI entry point, not imported as a library) | — |

**Verdict**: Archive in T9. Referenced only by `rolling/run_unified_demo.py` (Cat‑C).

#### `rolling/run_unified_field.py` (691 lines) — ARCHIVE CANDIDATE

- Imported by: `rolling/preflight_unified.py`, `rolling/run_unified_demo.py`
- Key exports: `run_dry_run`, `run_full`, `REPRESENTATIVE_DAYS`, `GATE_ARTIFACTS`

**Verdict**: Archive `rolling/` pipeline in T9 (entire `rolling/` directory). Also archive:
- `rolling/preflight_unified.py`
- `rolling/run_unified_demo.py`

---

## 4. Blast Radius Summary (All Non‑Test Importers)

### 4.1 Cat‑A: Hybrid Core (2 modules)

| Importer | `_excitations_conflict` | `_extract_on_hours` | `_DEFAULT_TSP_LATE_HOURS` | `_build_metric_unified_field` |
|----------|:---:|:---:|:---:|:---:|
| `warmstart_harness.py` | ✓ | ✓ | ✓ | ✓ |
| `move_space_sa.py` | ✓ | – | – | – |

### 4.2 Cat‑A/B: Pipeline‑Script Importers (must fix in T9 — 16 modules)

These scripts import the SAME Hybrid symbols. If we extract/relocate these symbols, they must be updated.

| Importer | Uses Hybrid symbols? | Also imports Cat‑C symbols? |
|----------|:---:|:---:|
| `run_step_6_lp_scored_mis.py` | Yes (all 4) | No |
| `run_step_7_mwis_warmstart_sa.py` | Yes (all 4) | No |
| `run_step_10_warmstart_lp.py` | Yes (all 4) | No |
| `run_step_11_warmstart_cheapest80.py` | Yes (all 4) | No |
| `ablation_step_12.py` | Yes (all 4) | No |
| `track1_diversity_baseline.py` | Yes (3 of 4) | No |
| `run_step_8_isolated_ablation.py` | Yes (2 of 4) | No |
| `rcd_step_10_architecture_ab.py` | Yes (2 of 4) | **Yes** (selector penalty computers) |
| `dispatch_day01_postfix.py` | Yes (1 of 4) | No |
| `run_track1_ab_comparison.py` | Yes (1 of 4) | No |
| `run_step_7_combined_kernel.py` | No (uses different symbols) | **Yes** (selector, PruningConfig) |
| `run_step_8_cheapest_no_regression.py` | No (uses different symbols) | **Yes** (selector, PruningConfig) |
| `rcd_step_7_equivalence.py` | No (uses different symbols) | **Yes** (selector, PruningConfig) |
| `rcd_step_9_forward_selection.py` | No (uses different symbols) | **Yes** (selector, PruningConfig) |
| `uc_neighborhood_generators.py` | No (uses `_build_response_unified_field`) | No |
| `resource_response.py` | No (uses `unified_field_tank`) | No |

### 4.3 Cat‑C: Dead Pipeline Importers (safe to break — 8 entries)

| Importer | Safe to break? | Reason |
|----------|:---:|--------|
| `unified_field_validation.py` | ✅ | Pure pipeline — will be archived |
| `rolling/run_unified_field.py` | ✅ | Pure pipeline — will be archived |
| `rolling/preflight_unified.py` | ✅ | Pure pipeline — will be archived |
| `rolling/run_unified_demo.py` | ✅ | Pure pipeline — will be archived |
| `scripts/validate_step4_scoring.py` | ✅ | Standalone validation script (dead) |
| `kernel_repair_late_hour_counter.py` | ✅ | Doc‑reference only, no actual import |
| `unified_field_selector.py` | ✅ | Will be archived in T9 |
| `unified_field_second_order.py` | ✅ | Already DEPRECATED, will be archived |

---

## 5. Minimal Symbol Set for T8 Extraction

From the Hybrid runtime, the absolute minimal symbol closure is:

```
unified_field_graph._excitations_conflict
unified_field_graph._extract_on_hours
unified_field_graph._DEFAULT_TSP_LATE_HOURS
unified_field_graph.ResourceConstraint          ← needed by resource_constraints.py, constrained_mwis.py
unified_field_generators._build_metric_unified_field
  ├── unified_field_contract.UnifiedField
  │     ├── UnifiedField.from_channel_arrays()
  │     ├── UnifiedField.channel_names()
  │     └── unified_field_contract.FieldChannel
  ├── unified_field_contract.wrap_response_excitation
  ├── unified_field_weight.compute_unified_weight
  ├── unified_field_weight.DEFAULT_SCALES
  ├── unified_field_weight.UnifiedWeightResult
  ├── unified_field_pruning.PruningConfig
  ├── unified_field_pruning.prune_excitations
  ├── unified_field_pruning.PruningResult
  ├── unified_field_tank.build_tank_field
  ├── unified_field_delivery.build_delivery_channel
  ├── unified_field_delivery.build_delivery_response
  └── unified_field_battery.compute_battery_soc_pressure  ← conditional (soc_profile)
```

**For T9 archive**, from the selector module we must also extract:
```
unified_field_selector._build_excitation_map   ← used by 3 A/B importers
```

---

## 6. Module Archiving Plan (T9)

### Archive entirely (safe — zero A/B importers):
- `unified_field_second_order.py`
- `unified_field_validation.py`
- `rolling/run_unified_field.py`
- `rolling/preflight_unified.py`
- `rolling/run_unified_demo.py`
- `scripts/validate_step4_scoring.py`

### Archive partially (extract symbols first):
- `unified_field_selector.py` → extract `_build_excitation_map`, archive rest

### Keep (but may need import‑path cleanup):
- `unified_field_graph.py` — Hybrid direct dependency
- `unified_field_generators.py` — Hybrid direct dependency
- `unified_field_contract.py` — shared data schema, widely used
- `unified_field_weight.py` — shared computation, widely used
- `unified_field_pruning.py` — shared, used by both Hybrid‑transitive and A/B scripts
- `unified_field_tank.py` — shared, used by Hybrid‑transitive and resource_response
- `unified_field_delivery.py` — shared, used by Hybrid‑transitive
- `unified_field_battery.py` — conditional Hybrid dependency
- `unified_field_terminal.py` — imported by selector only → remove after selector archive
- `unified_field_grid.py` — source file does NOT exist (grid logic is in resource_response.py)

---

## 7. Transitive Dependency Graph

```
warmstart_harness.py (Hybrid)
├── unified_field_graph.py              [Cat‑A, self‑contained]
│   ├── _excitations_conflict
│   ├── _extract_on_hours
│   └── _DEFAULT_TSP_LATE_HOURS
│
└── unified_field_generators.py         [Cat‑A]
    └── _build_metric_unified_field()
        ├── unified_field_contract.py   [Cat‑B] — UnifiedField, FieldChannel, wrap_response_excitation
        ├── unified_field_weight.py     [Cat‑B] — compute_unified_weight, DEFAULT_SCALES, UnifiedWeightResult
        ├── unified_field_pruning.py    [Cat‑B] — PruningConfig, prune_excitations, PruningResult
        ├── unified_field_tank.py       [Cat‑B] — build_tank_field
        ├── unified_field_delivery.py   [Cat‑B] — build_delivery_channel, build_delivery_response
        ├── unified_field_battery.py    [Cat‑B] — compute_battery_soc_pressure (conditional)
        ├── feasibility_margin.py       [NOT unified_field] — build_feasibility_metric, build_feasibility_response
        └── resource_response.py        [NOT unified_field] — ResponseExcitation, response_fields

move_space_sa.py (Hybrid)
└── unified_field_graph.py              [Cat‑A]
    └── _excitations_conflict
```

### Non‑Hybrid Cat‑C modules (archivable):

```
unified_field_selector.py               [Cat‑C]
├── unified_field_generators (GeneratorResult)
├── unified_field_terminal (TERMINAL_SCALE_H2, TERMINAL_SCALE_BATTERY)
└── unified_field_weight (DEFAULT_SCALES)

unified_field_second_order.py            [Cat‑C, DEPRECATED]
└── unified_field_weight (DEFAULT_SCALES)

unified_field_validation.py              [Cat‑C, CLI entry point]
└── (all unified_field modules)

rolling/run_unified_field.py             [Cat‑C, CLI entry point]
├── unified_field_generators (generate_unified_excitations)
├── unified_field_graph (build_unified_graph)
├── unified_field_pruning (PruningConfig)
└── unified_field_selector (RegularizationConfig, select_regularized_excitations)
```

---

## 8. Files Outside `quantum_kernel/` That Import unified_field

| File | Module imported | Category |
|------|----------------|----------|
| `scripts/rolling/run_unified_field.py` | `unified_field_generators`, `unified_field_graph`, `unified_field_pruning`, `unified_field_selector` | **C** (archive) |
| `scripts/rolling/preflight_unified.py` | (indirect via run_unified_field) | **C** (archive) |
| `scripts/rolling/run_unified_demo.py` | (indirect via run_unified_field) | **C** (archive) |
| `scripts/scripts/validate_step4_scoring.py` | `unified_field_contract`, `unified_field_generators`, `unified_field_weight` | **C** (archive) |
| `scripts/tests/test_*` | various | tests (update import paths) |

All files outside `quantum_kernel/` that import unified_field are Cat‑C dead files.

---

## 9. Action Items

| Task | Description | Priority |
|------|-------------|----------|
| **T8** | Extract minimal symbol set (§5) into `geometric_kernel/unified_field_compat.py` or similar | high |
| **T9** | Archive Cat‑C modules (§6) to `scripts/archive/unified_field_pipeline/` | high |
| **T9** | Update 16 A/B importers (§4.2) to use new extraction path | high |
| **cleanup** | `unified_field_terminal.py` can be archived after selector removal — zero remaining non‑test importers | medium |
| **cleanup** | `unified_field_battery.py` is only needed conditionally — consider making it optional | low |
| **verify** | `unified_field_grid.py` does not exist as a source module (grid logic is in `resource_response.py`) | noted |
