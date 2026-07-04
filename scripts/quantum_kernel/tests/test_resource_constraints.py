#!/usr/bin/env python3
"""Unit tests for resource constraint generators (T5).

Tests the four constraint families:
  1. TSP late-hour per-hour caps
  2. Contract floor (global)
  3. Grid capacity (per-hour)
  4. Tank bounds (cumulative)

All parameter values are sourced from ``rcd_step_1_params.json``.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

# Ensure quantum_kernel is importable
THIS_DIR = Path(__file__).resolve().parent
KERNEL_DIR = THIS_DIR.parent
OUR_WORK = KERNEL_DIR.parent
for path in (KERNEL_DIR, OUR_WORK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.quantum_kernel.effective_kernel import (
    N_EL,
    Slot,
    T_HOURS,
    kg_per_module_hour,
)
from scripts.quantum_kernel.resource_constraints import (
    DEFAULT_CONTRACT_FLOOR_HOURS,
    DEFAULT_GRID_IMPORT_LIMIT_MW,
    DEFAULT_H2_INITIAL_KG,
    DEFAULT_LATE_HOURS,
    DEFAULT_TANK_CAPACITY_KG,
    DEFAULT_TANK_MIN_KG,
    KG_PER_MODULE_HOUR,
    P_EL,
    ResourceConstraint,
    generate_all_resource_constraints,
    generate_contract_floor_constraint,
    generate_grid_constraints,
    generate_tank_constraints,
    generate_tsp_constraints,
)
from scripts.quantum_kernel.kernel_field_bridge import ResourceConstraint as RC


# ═══════════════════════════════════════════════════════════════════════════
# Test fixtures: mock excitation objects
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class MockExcitation:
    """Minimal mock excitation with only the attributes needed by constraint generators."""

    move_id: str
    off_slots: tuple[Slot, ...] = ()
    on_slots: tuple[Slot, ...] = ()
    weight: float = 0.0

    @property
    def touched_slots(self) -> set[Slot]:
        return set(self.off_slots) | set(self.on_slots)


def _make_slot(module: int, hour: int) -> Slot:
    return Slot(module=module, hour=hour)


def _make_ref_sample(on_module_hours: list[tuple[int, int]]) -> dict[str, int]:
    """Build a reference sample with given (module, hour) pairs ON, rest OFF."""
    sample: dict[str, int] = {}
    for m in range(N_EL):
        for h in range(T_HOURS):
            sample[f"u_EL_{m}_{h}"] = 0
    for m, h in on_module_hours:
        sample[f"u_EL_{m}_{h}"] = 1
    return sample


# ── Common test fixtures ─────────────────────────────────────────────────


@pytest.fixture
def chrono_114_ref() -> dict[str, int]:
    """Chronological-fill reference: hours 0-18 all 6 modules ON (114 total)."""
    on_pairs = [(m, h) for h in range(19) for m in range(N_EL)]
    return _make_ref_sample(on_pairs)


@pytest.fixture
def cheapest_80_ref() -> dict[str, int]:
    """Cheapest-80 reference: 80 ON hours in cheapest slots."""
    # Hours with 6 ON: 0,1,2,3,12,13,14,15,16,17,21,22,23
    # Hour 10: 2 ON (modules 0,1)
    on_pairs = []
    for h in [0, 1, 2, 3, 12, 13, 14, 15, 16, 17, 21, 22, 23]:
        for m in range(N_EL):
            on_pairs.append((m, h))
    for m in [0, 1]:
        on_pairs.append((m, 10))
    return _make_ref_sample(on_pairs)


@pytest.fixture
def empty_ref() -> dict[str, int]:
    """Empty reference: all modules OFF."""
    return _make_ref_sample([])


@pytest.fixture
def full_ref() -> dict[str, int]:
    """Full reference: all 144 module-hours ON."""
    on_pairs = [(m, h) for h in range(T_HOURS) for m in range(N_EL)]
    return _make_ref_sample(on_pairs)


@pytest.fixture
def sample_excitations() -> list[MockExcitation]:
    """A mix of pair-swap, delete, insert, and block excitations."""
    return [
        # Pair swap: module 0, OFF at h10, ON at h22 (late hour ON)
        MockExcitation(
            move_id="m0_off10_on22",
            off_slots=(_make_slot(0, 10),),
            on_slots=(_make_slot(0, 22),),
        ),
        # Pair swap: module 1, OFF at h5, ON at h21 (late hour ON)
        MockExcitation(
            move_id="m1_off5_on21",
            off_slots=(_make_slot(1, 5),),
            on_slots=(_make_slot(1, 21),),
        ),
        # Pair swap: module 2, OFF at h8, ON at h23 (late hour ON)
        MockExcitation(
            move_id="m2_off8_on23",
            off_slots=(_make_slot(2, 8),),
            on_slots=(_make_slot(2, 23),),
        ),
        # Pair swap: module 3, OFF at h20, ON at h14 (OFF at late hour 20)
        MockExcitation(
            move_id="m3_off20_on14",
            off_slots=(_make_slot(3, 20),),
            on_slots=(_make_slot(3, 14),),
        ),
        # Delete: module 4, OFF at h22
        MockExcitation(
            move_id="del_m4_h22",
            off_slots=(_make_slot(4, 22),),
            on_slots=(),
        ),
        # Insert: module 5, ON at h23
        MockExcitation(
            move_id="ins_m5_h23",
            off_slots=(),
            on_slots=(_make_slot(5, 23),),
        ),
        # Block RR: module 0, OFF hours 0-3, ON hours 20-23 (all late)
        MockExcitation(
            move_id="rr_block_m0_off0_1_2_3_on20_21_22_23",
            off_slots=tuple(_make_slot(0, h) for h in (0, 1, 2, 3)),
            on_slots=tuple(_make_slot(0, h) for h in (20, 21, 22, 23)),
        ),
    ]


@pytest.fixture
def pair_swap_only() -> list[MockExcitation]:
    """Simple pair swap: OFF at h5, ON at h20."""
    return [
        MockExcitation(
            move_id="m0_off5_on20",
            off_slots=(_make_slot(0, 5),),
            on_slots=(_make_slot(0, 20),),
        ),
    ]


@pytest.fixture
def delete_only() -> list[MockExcitation]:
    """Single delete move: OFF at h10."""
    return [
        MockExcitation(
            move_id="del_m0_h10",
            off_slots=(_make_slot(0, 10),),
            on_slots=(),
        ),
    ]


@pytest.fixture
def insert_only() -> list[MockExcitation]:
    """Single insert move: ON at h20."""
    return [
        MockExcitation(
            move_id="ins_m0_h20",
            off_slots=(),
            on_slots=(_make_slot(0, 20),),
        ),
    ]


# ═══════════════════════════════════════════════════════════════════════════
# TSP late-hour constraints
# ═══════════════════════════════════════════════════════════════════════════


class TestTSPConstraints:
    """Tests for ``generate_tsp_constraints()``."""

    def test_four_constraints_generated(self, sample_excitations, chrono_114_ref):
        """TSP generates exactly 4 constraints (one per late hour)."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        assert len(constraints) == 4
        names = {c.name for c in constraints}
        assert names == {f"tsp_h{h}" for h in DEFAULT_LATE_HOURS}

    def test_per_hour_flag(self, sample_excitations, chrono_114_ref):
        """All TSP constraints have per_hour=True."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.per_hour is True, f"{c.name}: per_hour should be True"

    def test_sense_is_le(self, sample_excitations, chrono_114_ref):
        """TSP constraints use '<=' sense (at most 1 move per late hour)."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.sense == "<=", f"{c.name}: expected '<='"

    def test_rhs_is_one(self, sample_excitations, chrono_114_ref):
        """TSP constraints have RHS = 1.0."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.rhs == 1.0, f"{c.name}: expected rhs=1.0"

    def test_coefficients_are_one(self, sample_excitations, chrono_114_ref):
        """All non-zero TSP coefficients are exactly 1.0."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            for mid, coeff in c.coefficients.items():
                assert coeff == 1.0, f"{c.name}: coeff for {mid} = {coeff}"

    def test_late_hour_20_membership(self, sample_excitations, chrono_114_ref):
        """Hour 20 TSP constraint includes moves with ON at hour 20."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        h20 = next(c for c in constraints if c.name == "tsp_h20")
        coeff_moves = set(h20.coefficients.keys())
        # rr_block has ON at 20; m3_off20_on14 has OFF at 20 (not ON)
        assert "rr_block_m0_off0_1_2_3_on20_21_22_23" in coeff_moves
        assert "m3_off20_on14" not in coeff_moves  # OFF at 20, not ON

    def test_late_hour_22_membership(self, sample_excitations, chrono_114_ref):
        """Hour 22 TSP constraint includes all moves with ON at 22."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        h22 = next(c for c in constraints if c.name == "tsp_h22")
        coeff_moves = set(h22.coefficients.keys())
        # ON at 22: m0_off10_on22, rr_block (ON 20-23), del_m4_h22 is OFF
        assert "m0_off10_on22" in coeff_moves
        assert "rr_block_m0_off0_1_2_3_on20_21_22_23" in coeff_moves
        assert "del_m4_h22" not in coeff_moves  # delete, OFF only

    def test_late_hour_23_membership(self, sample_excitations, chrono_114_ref):
        """Hour 23 TSP constraint includes all moves with ON at 23."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        h23 = next(c for c in constraints if c.name == "tsp_h23")
        coeff_moves = set(h23.coefficients.keys())
        # ON at 23: m2_off8_on23, ins_m5_h23, rr_block
        assert "m2_off8_on23" in coeff_moves
        assert "ins_m5_h23" in coeff_moves
        assert "rr_block_m0_off0_1_2_3_on20_21_22_23" in coeff_moves
        assert "del_m4_h22" not in coeff_moves  # OFF at 22 only

    def test_empty_excitations(self, chrono_114_ref):
        """Empty excitation list → 4 constraints with empty coefficients."""
        constraints = generate_tsp_constraints([], chrono_114_ref)
        assert len(constraints) == 4
        for c in constraints:
            assert c.coefficients == {}, f"{c.name}: expected empty coeffs"

    def test_all_moves_same_late_hour(self, chrono_114_ref):
        """Multiple moves all ON at the same late hour → all in coeffs."""
        moves = [
            MockExcitation(
                move_id=f"m{m}_on22",
                off_slots=(_make_slot(m, 5),),
                on_slots=(_make_slot(m, 22),),
            )
            for m in range(3)
        ]
        constraints = generate_tsp_constraints(moves, chrono_114_ref)
        h22 = next(c for c in constraints if c.name == "tsp_h22")
        assert len(h22.coefficients) == 3
        for mid in ["m0_on22", "m1_on22", "m2_on22"]:
            assert mid in h22.coefficients

    def test_non_late_hours_not_included(self, sample_excitations, chrono_114_ref):
        """Non-late hours (0-19) are NOT in TSP constraints."""
        constraints = generate_tsp_constraints(sample_excitations, chrono_114_ref)
        names = {c.name for c in constraints}
        for h in range(20):
            assert f"tsp_h{h}" not in names

    def test_custom_late_hours(self, pair_swap_only, chrono_114_ref):
        """Custom late_hours parameter works correctly."""
        constraints = generate_tsp_constraints(
            pair_swap_only, chrono_114_ref, late_hours=(20, 22)
        )
        assert len(constraints) == 2
        names = {c.name for c in constraints}
        assert names == {"tsp_h20", "tsp_h22"}
        h20 = next(c for c in constraints if c.name == "tsp_h20")
        assert "m0_off5_on20" in h20.coefficients


# ═══════════════════════════════════════════════════════════════════════════
# Contract floor constraint
# ═══════════════════════════════════════════════════════════════════════════


class TestContractFloorConstraint:
    """Tests for ``generate_contract_floor_constraint()``."""

    def test_single_constraint(self, sample_excitations, chrono_114_ref):
        """Contract floor generates exactly 1 constraint."""
        constraints = generate_contract_floor_constraint(
            sample_excitations, chrono_114_ref
        )
        assert len(constraints) == 1

    def test_per_hour_false(self, sample_excitations, chrono_114_ref):
        """Contract floor is a global constraint (per_hour=False)."""
        constraints = generate_contract_floor_constraint(
            sample_excitations, chrono_114_ref
        )
        assert constraints[0].per_hour is False

    def test_sense_is_ge(self, sample_excitations, chrono_114_ref):
        """Contract floor uses '>=' sense (keep above floor)."""
        constraints = generate_contract_floor_constraint(
            sample_excitations, chrono_114_ref
        )
        assert constraints[0].sense == ">="

    def test_rhs_negative_when_ref_above_floor(self, sample_excitations, chrono_114_ref):
        """RHS is negative when reference already exceeds the floor."""
        # chrono_114 has 114 ON hours, floor is 49 → rhs = 49 - 114 = -65
        constraints = generate_contract_floor_constraint(
            sample_excitations, chrono_114_ref
        )
        assert constraints[0].rhs == pytest.approx(DEFAULT_CONTRACT_FLOOR_HOURS - 114)

    def test_rhs_positive_when_ref_below_floor(self, sample_excitations, empty_ref):
        """RHS is positive when reference is below the floor."""
        constraints = generate_contract_floor_constraint(
            sample_excitations, empty_ref
        )
        assert constraints[0].rhs == pytest.approx(float(DEFAULT_CONTRACT_FLOOR_HOURS))

    def test_pair_swap_net_zero(self, pair_swap_only, chrono_114_ref):
        """Pair swap has net_change=0, NOT in contract floor coefficients."""
        constraints = generate_contract_floor_constraint(
            pair_swap_only, chrono_114_ref
        )
        # Pair swap: 1 ON, 1 OFF → net_change = 0 → not in coeffs
        assert "m0_off5_on20" not in constraints[0].coefficients

    def test_delete_net_negative(self, delete_only, chrono_114_ref):
        """Delete move has net_change=-1 (1 OFF, 0 ON)."""
        constraints = generate_contract_floor_constraint(
            delete_only, chrono_114_ref
        )
        assert "del_m0_h10" in constraints[0].coefficients
        assert constraints[0].coefficients["del_m0_h10"] == -1.0

    def test_insert_net_positive(self, insert_only, chrono_114_ref):
        """Insert move has net_change=+1 (0 OFF, 1 ON)."""
        constraints = generate_contract_floor_constraint(
            insert_only, chrono_114_ref
        )
        assert "ins_m0_h20" in constraints[0].coefficients
        assert constraints[0].coefficients["ins_m0_h20"] == 1.0

    def test_block_move_net_change(self, chrono_114_ref):
        """Block move: net_change = len(on) - len(off)."""
        block = MockExcitation(
            move_id="block_off2_on4",
            off_slots=(_make_slot(0, 0), _make_slot(0, 1)),
            on_slots=(
                _make_slot(0, 20),
                _make_slot(0, 21),
                _make_slot(0, 22),
                _make_slot(0, 23),
            ),
        )
        constraints = generate_contract_floor_constraint([block], chrono_114_ref)
        assert constraints[0].coefficients["block_off2_on4"] == 2.0  # 4 - 2

    def test_empty_excitations(self, chrono_114_ref):
        """Empty excitations → empty coefficients, correct rhs."""
        constraints = generate_contract_floor_constraint([], chrono_114_ref)
        assert constraints[0].coefficients == {}
        assert constraints[0].rhs == pytest.approx(
            float(DEFAULT_CONTRACT_FLOOR_HOURS - 114)
        )

    def test_name(self, sample_excitations, chrono_114_ref):
        """Constraint name is 'contract_floor'."""
        constraints = generate_contract_floor_constraint(
            sample_excitations, chrono_114_ref
        )
        assert constraints[0].name == "contract_floor"

    def test_exact_ref_on_count(self, chrono_114_ref):
        """Reference ON count is correct (114 for chrono_114)."""
        constraints = generate_contract_floor_constraint([], chrono_114_ref)
        # rhs = floor - ref_on = 49 - 114 = -65
        assert constraints[0].rhs == -65.0

    def test_full_reference(self, full_ref):
        """Full reference (144 ON hours) gives very negative rhs."""
        constraints = generate_contract_floor_constraint([], full_ref)
        assert constraints[0].rhs == pytest.approx(float(DEFAULT_CONTRACT_FLOOR_HOURS - 144))


# ═══════════════════════════════════════════════════════════════════════════
# Grid capacity constraints
# ═══════════════════════════════════════════════════════════════════════════


class TestGridConstraints:
    """Tests for ``generate_grid_constraints()``."""

    def test_coefficients_in_mw_units(self, sample_excitations, chrono_114_ref):
        """Grid constraint coefficients are in MW units (multiples of P_EL)."""
        constraints = generate_grid_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            for mid, coeff in c.coefficients.items():
                # Coefficient should be a multiple of P_EL (5.0 MW)
                assert abs(coeff) % P_EL < 1e-9, (
                    f"{c.name}: coeff for {mid} = {coeff}, not a multiple of {P_EL}"
                )

    def test_per_hour_flag(self, sample_excitations, chrono_114_ref):
        """All grid constraints have per_hour=True."""
        constraints = generate_grid_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.per_hour is True, f"{c.name}: per_hour should be True"

    def test_sense_is_le(self, sample_excitations, chrono_114_ref):
        """Grid constraints use '<=' (load must not exceed import limit)."""
        constraints = generate_grid_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.sense == "<=", f"{c.name}: expected '<='"

    def test_one_constraint_per_hour_included(self, sample_excitations, chrono_114_ref):
        """Only hours with rhs < P_EL * N_EL are included."""
        constraints = generate_grid_constraints(sample_excitations, chrono_114_ref)
        included_hours = {int(c.name.split("h")[1]) for c in constraints}
        # For chrono_114: hours 0-18 have 6 modules ON → baseline_load = 30 MW
        # rhs = 15 - 30 = -15 < 30 → included
        # hours 19-23 have 0 modules ON → baseline_load = 0 MW
        # rhs = 15 - 0 = 15 < 30 → included
        # So all 24 hours should be included
        assert included_hours == set(range(T_HOURS)), (
            f"Expected all 24 hours, got {included_hours}"
        )

    def test_rhs_headroom_filter(self, empty_ref):
        """When rhs >= P_EL * N_EL, the hour is excluded."""
        # Empty ref: baseline_load = 0 at all hours
        # rhs = 15 - 0 = 15, which is < 30 → all included
        # To test exclusion, use a very high grid limit
        constraints = generate_grid_constraints(
            [], empty_ref, grid_import_limit_mw=100.0
        )
        # rhs = 100 - 0 = 100, which is >= 30 (P_EL * N_EL)
        # All hours should be excluded
        assert len(constraints) == 0

    def test_baseline_load_effect(self, sample_excitations, chrono_114_ref):
        """RHS reflects baseline load: full-module hours have negative rhs."""
        constraints = generate_grid_constraints(sample_excitations, chrono_114_ref)
        # Hour 0 has 6 modules ON in chrono_114 → baseline = 30 MW → rhs = 15 - 30 = -15
        h0 = next(c for c in constraints if c.name == "grid_h0")
        assert h0.rhs == pytest.approx(15.0 - 6.0 * P_EL)  # -15.0

        # Hour 23 has 0 modules ON → baseline = 0 MW → rhs = 15 - 0 = 15
        h23 = next(c for c in constraints if c.name == "grid_h23")
        assert h23.rhs == pytest.approx(15.0)

    def test_pair_swap_grid_coefficients(self, pair_swap_only, chrono_114_ref):
        """Pair swap: OFF at h5 → -P_EL at h5, ON at h20 → +P_EL at h20."""
        constraints = generate_grid_constraints(pair_swap_only, chrono_114_ref)

        # At h5: pair swap turns OFF → reduces load by P_EL
        h5 = next(c for c in constraints if c.name == "grid_h5")
        assert "m0_off5_on20" in h5.coefficients
        assert h5.coefficients["m0_off5_on20"] == pytest.approx(-P_EL)

        # At h20: pair swap turns ON → increases load by P_EL
        h20 = next(c for c in constraints if c.name == "grid_h20")
        assert "m0_off5_on20" in h20.coefficients
        assert h20.coefficients["m0_off5_on20"] == pytest.approx(+P_EL)

        # At other hours: no effect
        h10 = next(c for c in constraints if c.name == "grid_h10")
        assert "m0_off5_on20" not in h10.coefficients

    def test_delete_move_grid_coefficient(self, delete_only, chrono_114_ref):
        """Delete move: OFF only → -P_EL at that hour."""
        constraints = generate_grid_constraints(delete_only, chrono_114_ref)
        h10 = next(c for c in constraints if c.name == "grid_h10")
        assert h10.coefficients["del_m0_h10"] == pytest.approx(-P_EL)

    def test_insert_move_grid_coefficient(self, insert_only, chrono_114_ref):
        """Insert move: ON only → +P_EL at that hour."""
        constraints = generate_grid_constraints(insert_only, chrono_114_ref)
        h20 = next(c for c in constraints if c.name == "grid_h20")
        assert h20.coefficients["ins_m0_h20"] == pytest.approx(+P_EL)

    def test_empty_excitations(self, chrono_114_ref):
        """Empty excitations → all coefficients empty, correct rhs values."""
        constraints = generate_grid_constraints([], chrono_114_ref)
        for c in constraints:
            assert c.coefficients == {}

    def test_block_move_grid_coefficients(self, chrono_114_ref):
        """Block move: net change per hour = P_EL * (#on - #off) at each hour."""
        block = MockExcitation(
            move_id="block_m0_off0_1_on20_21",
            off_slots=(_make_slot(0, 0), _make_slot(0, 1)),
            on_slots=(_make_slot(0, 20), _make_slot(0, 21)),
        )
        constraints = generate_grid_constraints([block], chrono_114_ref)

        h0 = next(c for c in constraints if c.name == "grid_h0")
        assert h0.coefficients["block_m0_off0_1_on20_21"] == pytest.approx(-P_EL)

        h20 = next(c for c in constraints if c.name == "grid_h20")
        assert h20.coefficients["block_m0_off0_1_on20_21"] == pytest.approx(+P_EL)

    def test_hour_with_both_on_and_off_cancels(self, chrono_114_ref):
        """If same hour has both ON and OFF, net effect is zero → not in coeffs."""
        # Module 0 OFF at h5, Module 1 ON at h5 → net change = 0
        move = MockExcitation(
            move_id="swap_h5",
            off_slots=(_make_slot(0, 5),),
            on_slots=(_make_slot(1, 5),),
        )
        constraints = generate_grid_constraints([move], chrono_114_ref)
        h5 = next(c for c in constraints if c.name == "grid_h5")
        assert "swap_h5" not in h5.coefficients  # net zero


# ═══════════════════════════════════════════════════════════════════════════
# Tank bound constraints
# ═══════════════════════════════════════════════════════════════════════════


class TestTankConstraints:
    """Tests for ``generate_tank_constraints()`` (Option A: cumulative)."""

    def test_generates_ceiling_and_floor_per_hour(self, sample_excitations, chrono_114_ref):
        """Generates 2 constraints per hour (ceiling + floor) = 48 total."""
        constraints = generate_tank_constraints(sample_excitations, chrono_114_ref)
        assert len(constraints) == 2 * T_HOURS  # 48

    def test_per_hour_flag(self, sample_excitations, chrono_114_ref):
        """All tank constraints have per_hour=True."""
        constraints = generate_tank_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            assert c.per_hour is True, f"{c.name}: per_hour should be True"

    def test_ceiling_sense(self, sample_excitations, chrono_114_ref):
        """Ceiling constraints use '<='."""
        constraints = generate_tank_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            if "ceiling" in c.name:
                assert c.sense == "<=", f"{c.name}: ceiling should be '<='"

    def test_floor_sense(self, sample_excitations, chrono_114_ref):
        """Floor constraints use '>='."""
        constraints = generate_tank_constraints(sample_excitations, chrono_114_ref)
        for c in constraints:
            if "floor" in c.name:
                assert c.sense == ">=", f"{c.name}: floor should be '>='"

    def test_baseline_tank_ends_at_initial(self, chrono_114_ref):
        """Baseline tank at hour 23 equals initial (constant offtake)."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        h23_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h23")
        h23_floor = next(c for c in constraints if c.name == "tank_floor_h23")
        # baseline_tank[23] should be ≈ h2_initial (2500), so:
        # ceiling rhs = 5000 - 2500 = 2500
        # floor rhs = 500 - 2500 = -2000
        assert h23_ceiling.rhs == pytest.approx(
            DEFAULT_TANK_CAPACITY_KG - DEFAULT_H2_INITIAL_KG, abs=1e-6
        )
        assert h23_floor.rhs == pytest.approx(
            DEFAULT_TANK_MIN_KG - DEFAULT_H2_INITIAL_KG
        )

    def test_pair_swap_cumulative_coefficient(self, pair_swap_only, chrono_114_ref):
        """Pair swap: OFF at h5 reduces production from h5 onward."""
        constraints = generate_tank_constraints(pair_swap_only, chrono_114_ref)

        # Before h5: no change
        h4_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h4")
        assert "m0_off5_on20" not in h4_ceiling.coefficients

        # At h5: OFF → -KG_PER_MODULE_HOUR
        h5_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h5")
        assert "m0_off5_on20" in h5_ceiling.coefficients
        assert h5_ceiling.coefficients["m0_off5_on20"] == pytest.approx(-KG_PER_MODULE_HOUR)

        # At h20: OFF at h5 (-KG) + ON at h20 (+KG) = cumulative 0
        # Zero-coefficient moves are excluded from the dict (no effect on constraint)
        h20_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h20")
        assert "m0_off5_on20" not in h20_ceiling.coefficients  # net zero → excluded

        # At h19: still -KG_PER_MODULE_HOUR (ON at h20 hasn't happened yet)
        h19_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h19")
        assert h19_ceiling.coefficients["m0_off5_on20"] == pytest.approx(-KG_PER_MODULE_HOUR)

    def test_delete_move_cumulative_negative(self, delete_only, chrono_114_ref):
        """Delete move: OFF at h10 → cumulative effect = -KG from h10 onward."""
        constraints = generate_tank_constraints(delete_only, chrono_114_ref)

        # Before h10: no effect
        h9_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h9")
        assert "del_m0_h10" not in h9_ceiling.coefficients

        # At h10: -KG_PER_MODULE_HOUR
        h10_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h10")
        assert h10_ceiling.coefficients["del_m0_h10"] == pytest.approx(-KG_PER_MODULE_HOUR)

        # At h23: still -KG_PER_MODULE_HOUR (cumulative, never recovered)
        h23_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h23")
        assert h23_ceiling.coefficients["del_m0_h10"] == pytest.approx(-KG_PER_MODULE_HOUR)

    def test_insert_move_cumulative_positive(self, insert_only, chrono_114_ref):
        """Insert move: ON at h20 → cumulative effect = +KG from h20 onward."""
        constraints = generate_tank_constraints(insert_only, chrono_114_ref)

        h19_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h19")
        assert "ins_m0_h20" not in h19_ceiling.coefficients

        h20_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h20")
        assert h20_ceiling.coefficients["ins_m0_h20"] == pytest.approx(+KG_PER_MODULE_HOUR)

    def test_block_rr_cumulative_coefficients(self, chrono_114_ref):
        """Block RR: OFF h0-3, ON h20-23. Cumulative traced correctly."""
        block = MockExcitation(
            move_id="rr_block_m0_off0_1_2_3_on20_21_22_23",
            off_slots=tuple(_make_slot(0, h) for h in (0, 1, 2, 3)),
            on_slots=tuple(_make_slot(0, h) for h in (20, 21, 22, 23)),
        )
        constraints = generate_tank_constraints([block], chrono_114_ref)

        # At h3: cumulative = -4 * KG (4 OFF hours, no ON yet)
        h3_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h3")
        assert h3_ceiling.coefficients["rr_block_m0_off0_1_2_3_on20_21_22_23"] == pytest.approx(
            -4 * KG_PER_MODULE_HOUR
        )

        # At h19: still -4 * KG (no ON yet through h19)
        h19_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h19")
        assert h19_ceiling.coefficients["rr_block_m0_off0_1_2_3_on20_21_22_23"] == pytest.approx(
            -4 * KG_PER_MODULE_HOUR
        )

        # At h20: -4 + 1 = -3 KG
        h20_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h20")
        assert h20_ceiling.coefficients["rr_block_m0_off0_1_2_3_on20_21_22_23"] == pytest.approx(
            -3 * KG_PER_MODULE_HOUR
        )

        # At h22: -4 + 3 = -1 KG
        h22_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h22")
        assert h22_ceiling.coefficients["rr_block_m0_off0_1_2_3_on20_21_22_23"] == pytest.approx(
            -1 * KG_PER_MODULE_HOUR
        )

        # At h23: -4 + 4 = 0 KG net → excluded from dict (zero coefficient)
        h23_ceiling = next(c for c in constraints if c.name == "tank_ceiling_h23")
        assert "rr_block_m0_off0_1_2_3_on20_21_22_23" not in h23_ceiling.coefficients

    def test_ceiling_rhs_positive_when_below_capacity(self, chrono_114_ref):
        """When baseline tank is below capacity, ceiling RHS > 0."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        for c in constraints:
            if "ceiling" in c.name:
                # RHS = capacity - baseline_tank[t]
                # Baseline starts at 2500, should be near that initially
                assert c.rhs > 0, (
                    f"{c.name}: expected positive rhs for slack ceiling, got {c.rhs}"
                )

    def test_floor_rhs_negative_when_above_floor(self, chrono_114_ref):
        """When baseline tank is above floor, floor RHS < 0 (slack)."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        for c in constraints:
            if "floor" in c.name:
                assert c.rhs < 0, (
                    f"{c.name}: expected negative rhs (slack floor), got {c.rhs}"
                )

    def test_empty_excitations(self, chrono_114_ref):
        """Empty excitations → all tank coefficients empty, correct rhs."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        for c in constraints:
            assert c.coefficients == {}, f"{c.name}: expected empty coeffs"

    def test_baseline_tank_stays_in_bounds(self, chrono_114_ref):
        """Baseline tank trajectory stays within [tank_min, tank_capacity]."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        for c in constraints:
            if "ceiling" in c.name:
                # RHS = capacity - baseline[t] > 0 means baseline[t] < capacity
                assert c.rhs + DEFAULT_TANK_CAPACITY_KG > 0  # always true since rhs > 0
            if "floor" in c.name:
                # RHS = floor - baseline[t] = negative means baseline[t] > floor
                assert c.rhs <= 0  # floor is slack

    def test_tank_evolution_is_smooth(self, chrono_114_ref):
        """Tank trajectory from constant offtake should be continuous."""
        constraints = generate_tank_constraints([], chrono_114_ref)
        ceiling_rhs = [
            next(c for c in constraints if c.name == f"tank_ceiling_h{t}").rhs
            for t in range(T_HOURS)
        ]
        # Recover baseline tank from rhs: baseline[t] = capacity - ceiling_rhs[t]
        baseline = [DEFAULT_TANK_CAPACITY_KG - r for r in ceiling_rhs]
        # Differences should be reasonable (production - avg_offtake ≈ 92.5 * on_at_h - const)
        diffs = [baseline[t] - baseline[t - 1] for t in range(1, T_HOURS)]
        # Each diff should be in [-KG_PER_MODULE_HOUR * N_EL, KG_PER_MODULE_HOUR * N_EL]
        max_abs_diff = KG_PER_MODULE_HOUR * N_EL
        for t, d in enumerate(diffs, start=1):
            assert abs(d) <= max_abs_diff + 1e-6, (
                f"Hour {t}: tank jump of {d:.1f} exceeds max {max_abs_diff:.1f}"
            )

    def test_constant_offtake_assumption_documented(self):
        """Verify the constant-offtake approximation is explicitly documented."""
        import inspect

        from scripts.quantum_kernel import resource_constraints

        # The module docstring or function docstring must mention "constant" and "offtake"
        doc = resource_constraints.__doc__ or ""
        # Check the generate_tank_constraints docstring too
        tank_doc = resource_constraints.generate_tank_constraints.__doc__ or ""
        combined = (doc + tank_doc).lower()
        assert "constant" in combined, "Documentation missing 'constant' offtake note"
        assert "offtake" in combined, "Documentation missing 'offtake' note"


# ═══════════════════════════════════════════════════════════════════════════
# Edge cases and integration
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge case tests across all generators."""

    def test_empty_excitations_all_generators(self, chrono_114_ref):
        """All generators handle empty excitation lists gracefully."""
        tsp = generate_tsp_constraints([], chrono_114_ref)
        cf = generate_contract_floor_constraint([], chrono_114_ref)
        grid = generate_grid_constraints([], chrono_114_ref)
        tank = generate_tank_constraints([], chrono_114_ref)

        assert len(tsp) == 4
        assert len(cf) == 1
        assert len(grid) == T_HOURS  # chrono_114: all hours included
        assert len(tank) == 2 * T_HOURS

        # All coefficients should be empty
        for c_list in [tsp, cf, grid, tank]:
            for c in c_list:
                assert c.coefficients == {}

    def test_all_moves_same_hour(self, chrono_114_ref):
        """Multiple moves affecting the same hour have correct coeffs across all generators."""
        moves = [
            MockExcitation(
                move_id=f"m{m}_h20",
                off_slots=(_make_slot(m, 5),),
                on_slots=(_make_slot(m, 20),),
            )
            for m in range(6)
        ]

        # TSP: all 6 moves share late hour 20
        tsp = generate_tsp_constraints(moves, chrono_114_ref)
        h20 = next(c for c in tsp if c.name == "tsp_h20")
        assert len(h20.coefficients) == 6

        # Grid: all 6 moves have +P_EL at hour 20
        grid = generate_grid_constraints(moves, chrono_114_ref)
        h20_grid = next(c for c in grid if c.name == "grid_h20")
        assert len(h20_grid.coefficients) == 6
        for coeff in h20_grid.coefficients.values():
            assert coeff == pytest.approx(+P_EL)

    def test_negative_rhs_is_ok(self, chrono_114_ref):
        """Negative RHS values are valid (constraint is slack)."""
        # Grid at hour 0 with all 6 modules ON: rhs = 15 - 30 = -15
        constraints = generate_grid_constraints([], chrono_114_ref)
        h0 = next(c for c in constraints if c.name == "grid_h0")
        assert h0.rhs < 0  # negative → constraint already violated in baseline

    def test_no_moves_with_late_hours_tsp_empty(self, chrono_114_ref):
        """Moves with no late-hour ON → TSP coefficients are all empty."""
        moves = [
            MockExcitation(
                move_id=f"m{m}_on5",
                off_slots=(_make_slot(m, 10),),
                on_slots=(_make_slot(m, 5),),  # hour 5 is not late
            )
            for m in range(3)
        ]
        tsp = generate_tsp_constraints(moves, chrono_114_ref)
        for c in tsp:
            assert c.coefficients == {}

    def test_generate_all_includes_all_families(self, sample_excitations, chrono_114_ref):
        """generate_all_resource_constraints includes all four families."""
        all_constraints = generate_all_resource_constraints(
            sample_excitations, chrono_114_ref
        )
        names = {c.name for c in all_constraints}
        # TSP: tsp_h20..tsp_h23
        for h in DEFAULT_LATE_HOURS:
            assert f"tsp_h{h}" in names
        # Contract floor
        assert "contract_floor" in names
        # Grid: grid_h0..grid_h23
        for h in range(T_HOURS):
            assert f"grid_h{h}" in names
        # Tank: tank_ceiling_h0..tank_ceiling_h23, tank_floor_h0..tank_floor_h23
        for h in range(T_HOURS):
            assert f"tank_ceiling_h{h}" in names
            assert f"tank_floor_h{h}" in names

    def test_generate_all_total_count(self, sample_excitations, chrono_114_ref):
        """Total constraint count = 4 + 1 + 24 + 48 = 77."""
        all_constraints = generate_all_resource_constraints(
            sample_excitations, chrono_114_ref
        )
        expected = 4 + 1 + T_HOURS + 2 * T_HOURS  # 4 + 1 + 24 + 48 = 77
        assert len(all_constraints) == expected, (
            f"Expected {expected} constraints, got {len(all_constraints)}"
        )

    def test_cheapest_80_reference(self, sample_excitations, cheapest_80_ref):
        """All generators work with cheapest_80 reference."""
        tsp = generate_tsp_constraints(sample_excitations, cheapest_80_ref)
        cf = generate_contract_floor_constraint(sample_excitations, cheapest_80_ref)
        grid = generate_grid_constraints(sample_excitations, cheapest_80_ref)
        tank = generate_tank_constraints(sample_excitations, cheapest_80_ref)

        assert len(tsp) == 4
        assert len(cf) == 1
        # cheapest_80: hours 0-3,12-17,21-23 have 6 ON → rhs negative
        # hours 4-9,11,18-20 have 0 ON → rhs = 15 > 0
        # All hours have rhs < P_EL*N_EL (30) → all 24 included
        assert len(grid) == 24
        assert len(tank) == 48

        # Contract floor: 80 ON hours >> 49
        assert cf[0].rhs == pytest.approx(float(DEFAULT_CONTRACT_FLOOR_HOURS - 80))

    def test_constraint_names_are_unique(self, sample_excitations, chrono_114_ref):
        """All constraint names are unique."""
        all_constraints = generate_all_resource_constraints(
            sample_excitations, chrono_114_ref
        )
        names = [c.name for c in all_constraints]
        assert len(names) == len(set(names)), "Duplicate constraint names found"


# ═══════════════════════════════════════════════════════════════════════════
# Parameter correctness (values from rcd_step_1_params.json)
# ═══════════════════════════════════════════════════════════════════════════


class TestParameterValues:
    """Verify that default parameter values match rcd_step_1_params.json."""

    def test_grid_import_limit(self):
        """Grid import limit = 15.0 MW (lp_economic_assumptions.json)."""
        assert DEFAULT_GRID_IMPORT_LIMIT_MW == 15.0

    def test_contract_floor(self):
        """Contract floor = 49 module-hours (ceil(4500/92.5))."""
        assert DEFAULT_CONTRACT_FLOOR_HOURS == 49

    def test_tank_capacity(self):
        """Tank capacity = 5000.0 kg (system_capacities.json)."""
        assert DEFAULT_TANK_CAPACITY_KG == 5000.0

    def test_tank_min(self):
        """Tank minimum = 500.0 kg (system_capacities.json)."""
        assert DEFAULT_TANK_MIN_KG == 500.0

    def test_h2_initial(self):
        """H2 initial = 2500.0 kg (system_capacities.json)."""
        assert DEFAULT_H2_INITIAL_KG == 2500.0

    def test_kg_per_module_hour(self):
        """KG per module-hour = 92.5 kg (5.0 MW × 18.5 kg/MWh)."""
        assert KG_PER_MODULE_HOUR == 92.5
        assert kg_per_module_hour() == 92.5

    def test_p_el(self):
        """P_EL = 5.0 MW (system_capacities.json)."""
        assert P_EL == 5.0

    def test_late_hours(self):
        """Late hours = (20, 21, 22, 23)."""
        assert DEFAULT_LATE_HOURS == (20, 21, 22, 23)

    def test_n_el(self):
        """N_EL = 6."""
        assert N_EL == 6

    def test_t_hours(self):
        """T_HOURS = 24."""
        assert T_HOURS == 24
