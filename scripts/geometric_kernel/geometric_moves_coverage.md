# Geometric Moves Coverage — Surviving vs Excluded Hybrid Move Types

**Created**: 2026-06-29
**Task**: T10 — geometry-native move vocabulary design
**Source**: 6 Hybrid move types from `scripts/quantum_kernel/uc_neighborhood_generators.py`

## Summary

| # | Hybrid Move Type | Cells Touched | Geometric Survival | Rationale |
|---|-----------------|---------------|-------------------|-----------|
| 1 | `pair_swap` (cross_module_swap) | 2 | **EXCLUDED** | Two distinct (module, hour) cells — cannot be one atom |
| 2 | `dc_ls1` (de-commit 4h window) | 4 | **EXCLUDED** | Four consecutive cells — cannot be one atom |
| 3 | `dc_ls2` (de-commit 1h) | 1 | **SURVIVES** | Single (module, hour) OFF cell — direct geometric primitive |
| 4 | `k_exchange` (k=2 unit exchange) | 4 | **EXCLUDED** | Up to 4 distinct cells — cannot be one atom |
| 5 | `delete_insert` | 1 each | **SURVIVES** | Delete = single OFF cell; Insert = single ON cell |
| 6 | `clustered_integer` (n_t±1) | 1 each | **SURVIVES** | n_t-1 = single OFF; n_t+1 = single ON |

## Core Design Rule

**One move = one atom = one lattice cell (module_id, hour).**

Any Hybrid move that inherently spans multiple distinct cells on the module×hour
grid cannot be represented by a single physical atom and is therefore excluded
from the geometric vocabulary.

## Conflict Rule

Two moves conflict **iff** their (module_id, hour) cells are within Chebyshev
distance ≤ 1 — the King graph neighborhood on the module×hour lattice.

```
King edges:
  (m, h) ↔ (m±1, h)      — same-hour adjacent modules
  (m, h) ↔ (m, h±1)      — same-module adjacent hours
  (m, h) ↔ (m±1, h±1)    — diagonal (coupled module-hour change)
```

This replaces the Hybrid pipeline's arbitrary `touched_slots` set-intersection
conflict rule with a purely geometric, local conflict definition.

---

## 1. `pair_swap` (cross_module_swap) — EXCLUDED

**Source**: `generate_cross_module_swap_moves()`, line 118

**Signature**: `off_slots=(Slot(i, t),)`, `on_slots=(Slot(j, t),)` for i ≠ j

**Cells**: (i, t) and (j, t) — two distinct cells at the same hour.

**Why excluded**: A single atom at position (i, t) cannot simultaneously
represent the OFF action at module i AND the ON action at module j. The move's
net effect spans two module positions.

**Decomposition**: Separate into one `off_m{i}_h{t}` and one `on_m{j}_h{t}`
geometric primitive. These two primitives will conflict via the King rule if
|i−j| ≤ 1, or be independent if |i−j| > 1. Both cases are correct under the
geometric local-conflict model.

**Literature provenance**: Smith et al. 2-opt swap pattern. Useful in
classical local search but geometrically irreducible to a single atom.

---

## 2. `dc_ls1` (de-commit 4h window) — EXCLUDED

**Source**: `generate_dc_ls1_moves()`, line 189

**Signature**: `off_slots=(Slot(i, h), Slot(i, h+1), Slot(i, h+2), Slot(i, h+3))`

**Cells**: (i, h), (i, h+1), (i, h+2), (i, h+3) — four consecutive hours on
the same module.

**Why excluded**: Four distinct lattice cells. A single atom cannot be placed
at four positions simultaneously.

**Decomposition**: Four separate `off_m{i}_h{h+k}` primitives (k=0..3). These
will naturally conflict with each other via King-graph adjacency (adjacent hours,
same module), which is the correct behavior — you cannot de-commit overlapping
4-hour windows simultaneously.

**Literature provenance**: Todosijevic et al. (2016), Algorithm 6.

---

## 3. `dc_ls2` (de-commit 1h) — SURVIVES

**Source**: `generate_dc_ls2_moves()`, line 262

**Signature**: `off_slots=(Slot(module, hour),)`, `on_slots=()`

**Cells**: Exactly one cell: (module, hour).

**Geometric mapping**: Maps directly to a single OFF geometric primitive at
(module, hour). Weight = EL_POWER_MW × price[hour] (avoided electricity cost).

**Conflict behavior**: Conflicts with any move at (module±1, hour),
(module, hour±1), or (module±1, hour±1). Correctly models the constraint that
you cannot simultaneously de-commit a module at hour h AND activate the same
module at hour h±1 (min-downtime adjacency).

**Literature provenance**: Todosijevic et al. (2016), Algorithm 7.

---

## 4. `k_exchange` (k=2 unit exchange) — EXCLUDED

**Source**: `generate_k_exchange_moves()`, line 319

**Signature**: `off_slots=(Slot(m1, t), Slot(m2, t))` + `on_slots=(Slot(m3, t), Slot(m4, t))`

**Cells**: Up to 4 distinct cells: (m1, t), (m2, t), (m3, t), (m4, t).

**Why excluded**: Four distinct lattice cells, all at different modules but
the same hour. A single atom cannot represent this compound action.

**Decomposition**: Four separate geometric primitives: two OFF + two ON at
the respective (module, hour) cells. King-graph conflicts between them depend
on module adjacency — adjacent modules conflict, non-adjacent modules don't.
This matches the geometric model's locality assumption.

**Literature provenance**: PyPSA modular exchange pattern.

---

## 5. `delete_insert` — SURVIVES

**Source**: `generate_delete_insert_moves()`, line 411

**Signature**:
- Delete: `off_slots=(Slot(module, hour),)`, `on_slots=()`
- Insert: `off_slots=()`, `on_slots=(Slot(module, hour),)`

**Cells**: Exactly one cell each — (module, hour).

**Geometric mapping**: Delete → `off_m{module}_h{hour}`; Insert → `on_m{module}_h{hour}`.
These are the canonical geometric primitives.

**Weighting**:
- Delete: weight = +EL_POWER_MW × price[hour] (avoided cost)
- Insert: weight = −EL_POWER_MW × price[hour] (incurred cost)

**Literature provenance**: `effective_kernel.py` DeleteMove/InsertMove pattern.

---

## 6. `clustered_integer` (n_t ± 1) — SURVIVES

**Source**: `generate_clustered_integer_moves()`, line 490

**Signature**:
- n_t − 1: `off_slots=(Slot(m_off, hour),)`, `on_slots=()`
- n_t + 1: `off_slots=()`, `on_slots=(Slot(m_on, hour),)`

**Cells**: Exactly one cell each — (module, hour).

**Geometric mapping**: n_t−1 → OFF primitive; n_t+1 → ON primitive. The move
selects an arbitrary available module (first OFF or ON module at the hour), so
each move maps to a well-defined single cell.

**Note**: The original `clustered_integer` logic picks the first available
module at the hour, which is deterministic for a given reference. In the
geometric kernel, all possible OFF/ON cells at the hour are generated
independently, producing a denser move set. The `clustered_integer` "n_t±1"
semantics are captured by the aggregation of multiple single-cell moves.

**Literature provenance**: Unit-commitment integer neighbourhood.

---

## Geometric Primitive Unification

After filtering, only two geometric primitives remain:

| Primitive | Move ID Pattern | Direction | Weight Formula |
|-----------|----------------|-----------|---------------|
| **OFF** | `off_m{module}_h{hour}` | Turn slot OFF | `EL_POWER_MW × price[hour]` |
| **ON** | `on_m{module}_h{hour}` | Turn slot ON | `−EL_POWER_MW × price[hour]` |

This is a **complete vocabulary**: every possible single-cell change to the
reference schedule is represented. The surviving Hybrid types (dc_ls2, delete,
insert, clustered_integer) all reduce to one of these two primitives.

## Atom Budget

- **Maximum atoms**: 64 (Aquila practical limit, enforced by `MAX_ATOMS = 64`)
- **Pruning**: Top-k by absolute weight, capped at min(top_k, 64)
- **Target configuration**: 6 modules × 24 hours = 144 candidate cells,
  pruned to top_k = 50 → well within budget

## Test Coverage

Verified by `scripts/tests/test_geometric_moves.py`:

- Single-cell mapping invariant (test a)
- Chebyshev ≤ 1 conflict edges (test b)
- Multi-atom types in exclusion log (test c)
- Trivial graph structure verification (test d)
- Atom budget enforcement (test e)
- Top-k pruning (test f)
- Node weight presence (test g)

10 tests, 10 pass.
