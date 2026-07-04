import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import (
    DEFAULT_CONTRACT_KG,
    EL_POWER_MW,
    EL_RATE_KG_PER_MWH,
    T_HOURS,
    build_chronological_fill_reference,
)
from scripts.quantum_kernel.resource_response import (
    build_bottleneck_metric,
    response_fields,
    response_weight,
    ResourceMetric,
    ResponseExcitation,
    Slot,
)
from scripts.quantum_kernel.unified_field_contract import UnifiedField
from scripts.quantum_kernel.unified_field_tank import (
    DEFAULT_DELIVERY_SCHEDULE,
    build_tank_field,
)

KG_PER_MODULE_HOUR = EL_POWER_MW * EL_RATE_KG_PER_MWH  # 92.5 kg


class DeliveryScheduleDefaultTest(unittest.TestCase):
    """DEFAULT_DELIVERY_SCHEDULE is a public, named constant — never inline."""

    def test_default_delivery_schedule_is_module_attribute(self):
        self.assertIsNotNone(DEFAULT_DELIVERY_SCHEDULE)
        self.assertIsInstance(DEFAULT_DELIVERY_SCHEDULE, dict)

    def test_default_matches_original_hidden_behaviour(self):
        """DEFAULT_DELIVERY_SCHEDULE == {23: 4500.0} exactly."""
        expected = {23: DEFAULT_CONTRACT_KG}
        self.assertEqual(DEFAULT_DELIVERY_SCHEDULE, expected)

    def test_build_bottleneck_metric_no_longer_inlines_hidden_dict(self):
        """Verify the helper constant is the actual runtime fallback."""
        import scripts.quantum_kernel.resource_response as rr

        src_lines = rr.build_bottleneck_metric.__code__.co_names
        # The constant name should appear in the code object — it's imported.
        self.assertIn("DEFAULT_DELIVERY_SCHEDULE", src_lines)


class TankFieldDeliveryHourTest(unittest.TestCase):
    """Delivery hour changes tank pressure shape — hour 12 vs 23 is different."""

    @staticmethod
    def _one_module_front_loaded():
        sample = {
            f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)
        }
        for hour in range(8):  # module 0 runs hours 0-7
            sample[f"u_EL_0_{hour}"] = 1
        return sample

    def test_hour23_vs_hour12_produce_different_tank_pressure(self):
        sample = self._one_module_front_loaded()

        # Hour-23 delivery — surplus builds up then plummets at hour 23
        field_23, _ = build_tank_field(
            sample, delivery_kg_by_hour={23: DEFAULT_CONTRACT_KG}
        )
        tank_23 = field_23.channel_array("tank_kg")

        # Hour-12 delivery — surplus resets much earlier
        field_12, _ = build_tank_field(
            sample, delivery_kg_by_hour={12: DEFAULT_CONTRACT_KG}
        )
        tank_12 = field_12.channel_array("tank_kg")

        # The shapes must differ — hour-12 delivery drops pressure sooner
        self.assertFalse(np.allclose(tank_23, tank_12))

        # After hour 12, the hour-12 schedule has already received the delivery:
        # cumulative surplus should be lower in the mid-day.
        # Before hour 12, both schedules are identical (no delivery yet).
        self.assertTrue(np.allclose(tank_23[:12], tank_12[:12]))

        # After hour 12, the shapes diverge
        self.assertFalse(np.allclose(tank_23[12:], tank_12[12:]))

        # At hour 23, hour-12 schedule has less surplus (delivery already consumed)
        self.assertLess(tank_12[23], tank_23[22])

    def test_single_module_production_cumulative_surplus_with_default(self):
        sample = self._one_module_front_loaded()
        field, diag = build_tank_field(sample)
        tank = field.channel_array("tank_kg")

        # Module 0 produces for 8 hours → 8 × 92.5 = 740 kg produced
        # Delivery of 4500 kg at hour 23 is larger than production
        # → tank should be deeply negative after hour 23
        self.assertGreater(tank[7], -40.0)  # near zero at end of production
        self.assertLess(tank[23], -40.0)   # negative after delivery dwarfs production


class ContractMismatchDiagnosticsTest(unittest.TestCase):
    """Contract mismatch is reported — explicit diagnostic, no silent success."""

    def _sample(self):
        sample = {
            f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)
        }
        sample["u_EL_0_0"] = 1
        return sample

    def test_exact_match_produces_zero_mismatch(self):
        sample = self._sample()
        _, diag = build_tank_field(
            sample,
            delivery_kg_by_hour={23: DEFAULT_CONTRACT_KG},
            contract_kg=DEFAULT_CONTRACT_KG,
        )
        self.assertEqual(diag["mismatch_kg"], 0.0)
        self.assertEqual(diag["delivery_kg_total"], DEFAULT_CONTRACT_KG)
        self.assertEqual(diag["contract_kg"], DEFAULT_CONTRACT_KG)

    def test_under_delivery_produces_positive_mismatch(self):
        sample = self._sample()
        _, diag = build_tank_field(
            sample,
            delivery_kg_by_hour={23: 3000.0},
            contract_kg=4500.0,
        )
        self.assertGreater(diag["mismatch_kg"], 0.0)
        self.assertAlmostEqual(diag["mismatch_kg"], 1500.0)

    def test_over_delivery_produces_negative_mismatch(self):
        sample = self._sample()
        _, diag = build_tank_field(
            sample,
            delivery_kg_by_hour={10: 2500.0, 20: 3000.0},
            contract_kg=4500.0,
        )
        self.assertLess(diag["mismatch_kg"], 0.0)
        self.assertAlmostEqual(diag["mismatch_kg"], -1000.0)

    def test_diagnostics_keys_present(self):
        sample = self._sample()
        _, diag = build_tank_field(sample)
        for key in ("delivery_hour", "delivery_kg_total", "contract_kg", "mismatch_kg"):
            self.assertIn(key, diag, f"diagnostics missing key: {key}")

    def test_delivery_hour_reports_actual_hours(self):
        sample = self._sample()
        _, diag = build_tank_field(
            sample, delivery_kg_by_hour={5: 2000.0, 18: 2500.0}
        )
        self.assertEqual(diag["delivery_hour"], [5, 18])

    def test_default_schedule_reports_hour_23(self):
        sample = self._sample()
        _, diag = build_tank_field(sample)
        self.assertEqual(diag["delivery_hour"], [23])

    def test_multiple_delivery_hours_aggregate_correctly(self):
        sample = self._sample()
        _, diag = build_tank_field(
            sample,
            delivery_kg_by_hour={0: 500.0, 6: 500.0, 12: 500.0, 18: 500.0},
        )
        self.assertEqual(diag["delivery_kg_total"], 2000.0)
        self.assertEqual(diag["mismatch_kg"], DEFAULT_CONTRACT_KG - 2000.0)


class Chrono114CompatibilityTest(unittest.TestCase):
    """Existing chrono_114 delivery-drop behaviour is preserved."""

    def test_chrono_114_delivery_drop_with_build_tank_field(self):
        sample = build_chronological_fill_reference(target_on_hours=114)

        # Old path: build_bottleneck_metric with no delivery arg (uses default)
        old_metric = build_bottleneck_metric(sample)
        # New path: build_tank_field with default schedule
        new_field, _ = build_tank_field(sample)
        new_tank = new_field.channel_array("tank_kg")

        # The default behaviour must match
        self.assertTrue(np.allclose(old_metric.tank_kg, new_tank))

        # Original test assertions
        self.assertGreater(new_tank[18], new_tank[17])
        self.assertLess(new_tank[23], new_tank[18])
        self.assertFalse(np.all(np.diff(new_tank) >= 0.0))

    def test_chrono_114_with_explicit_hour23_matches_default(self):
        sample = build_chronological_fill_reference(target_on_hours=114)
        field_default, _ = build_tank_field(sample)
        field_explicit, _ = build_tank_field(
            sample, delivery_kg_by_hour={23: DEFAULT_CONTRACT_KG}
        )
        np.testing.assert_array_equal(
            field_default.channel_array("tank_kg"),
            field_explicit.channel_array("tank_kg"),
        )


class TankSignConventionTest(unittest.TestCase):
    """Tank channel sign convention — negative dot-product → positive relief."""

    def test_relief_positive_when_response_opposes_pressure(self):
        """Delete at surplus hour → negative response dot positive metric → positive relief."""
        # Metric: surplus pressure at hour 2 (tank_kg > 0)
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 18),
            grid_mw=np.zeros(24),
        )
        # Response: delete at hour 2 (off_slots) → tank_kg response goes negative
        exc = ResponseExcitation(
            move_id="test",
            off_slots=(Slot(0, 2),),
            on_slots=(),
            price_benefit=0.0,
            response=response_fields(off_slots=[Slot(0, 2)], on_slots=[]),
            weight=0.0,
        )
        weight = response_weight(exc, metric)
        # Delete at surplus → relief should be positive
        self.assertGreater(weight, 0.0)

    def test_relief_negative_when_response_amplifies_pressure(self):
        """Insert at surplus hour → positive response dot positive metric → negative relief."""
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, 3.0, 3.0, 3.0, 0.0] + [0.0] * 18),
            grid_mw=np.zeros(24),
        )
        exc = ResponseExcitation(
            move_id="test",
            off_slots=(),
            on_slots=(Slot(0, 2),),
            price_benefit=0.0,
            response=response_fields(off_slots=[], on_slots=[Slot(0, 2)]),
            weight=0.0,
        )
        weight = response_weight(exc, metric)
        # Insert at surplus → amplifies pressure → negative relief
        self.assertLess(weight, 0.0)

    def test_relief_positive_when_insert_at_shortage(self):
        """Insert at shortage hour → positive response dot negative metric → positive relief."""
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, -3.0, -3.0, -3.0, 0.0] + [0.0] * 18),
            grid_mw=np.zeros(24),
        )
        exc = ResponseExcitation(
            move_id="test",
            off_slots=(),
            on_slots=(Slot(0, 2),),
            price_benefit=0.0,
            response=response_fields(off_slots=[], on_slots=[Slot(0, 2)]),
            weight=0.0,
        )
        weight = response_weight(exc, metric)
        # Insert at shortage → positive relief
        self.assertGreater(weight, 0.0)

    def test_relief_negative_when_delete_at_shortage(self):
        """Delete at shortage hour → negative response dot negative metric → negative relief."""
        metric = ResourceMetric(
            tank_kg=np.array([0.0, 0.0, -3.0, -3.0, -3.0, 0.0] + [0.0] * 18),
            grid_mw=np.zeros(24),
        )
        exc = ResponseExcitation(
            move_id="test",
            off_slots=(Slot(0, 2),),
            on_slots=(),
            price_benefit=0.0,
            response=response_fields(off_slots=[Slot(0, 2)], on_slots=[]),
            weight=0.0,
        )
        weight = response_weight(exc, metric)
        # Delete at shortage → worsens shortage → negative relief
        self.assertLess(weight, 0.0)


class UnifiedFieldChannelOutputTest(unittest.TestCase):
    """build_tank_field returns a proper UnifiedField with correct channels."""

    def _sample(self):
        sample = {
            f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)
        }
        for hour in range(4):
            sample[f"u_EL_0_{hour}"] = 1
        return sample

    def test_returns_unified_field_instance(self):
        sample = self._sample()
        field, diag = build_tank_field(sample)
        self.assertIsInstance(field, UnifiedField)

    def test_contains_tank_and_grid_channels(self):
        sample = self._sample()
        field, _ = build_tank_field(sample)
        self.assertIn("tank_kg", field)
        self.assertIn("grid_mw", field)

    def test_channel_metadata_is_correct(self):
        sample = self._sample()
        field, _ = build_tank_field(sample)
        tank = field["tank_kg"]
        grid = field["grid_mw"]
        self.assertEqual(tank.unit, "kg")
        self.assertEqual(tank.dimension, "mass")
        self.assertEqual(grid.unit, "MW")
        self.assertEqual(grid.dimension, "power")
        self.assertEqual(tank.sign_convention, "negative_dot_positive_relief")
        self.assertEqual(grid.sign_convention, "negative_dot_positive_relief")

    def test_channel_data_is_24_array(self):
        sample = self._sample()
        field, _ = build_tank_field(sample)
        self.assertEqual(len(field.channel_array("tank_kg")), T_HOURS)
        self.assertEqual(len(field.channel_array("grid_mw")), T_HOURS)

    def test_default_schedule_matches_build_bottleneck_metric(self):
        """build_tank_field with default == build_bottleneck_metric with no args."""
        sample = self._sample()
        metric = build_bottleneck_metric(sample)
        field, _ = build_tank_field(sample)
        np.testing.assert_array_equal(metric.tank_kg, field.channel_array("tank_kg"))
        np.testing.assert_array_equal(metric.grid_mw, field.channel_array("grid_mw"))

    def test_build_tank_field_respects_grid_capacity(self):
        sample = self._sample()
        field_default, _ = build_tank_field(sample)
        field_cap, _ = build_tank_field(sample, grid_capacity_mw=30.0)
        grid_default = field_default.channel_array("grid_mw")
        grid_cap = field_cap.channel_array("grid_mw")
        # Capacity mode vs centred mode — arrays must differ
        self.assertFalse(np.allclose(grid_default, grid_cap))

    def test_round_trip_serialization(self):
        sample = self._sample()
        field, diag = build_tank_field(sample)
        payload = field.to_json()
        restored = UnifiedField.from_json(payload)
        for name in ("tank_kg", "grid_mw"):
            np.testing.assert_array_equal(
                field.channel_array(name), restored.channel_array(name)
            )
        self.assertEqual(field["tank_kg"].unit, restored["tank_kg"].unit)
        self.assertEqual(field["tank_kg"].sign_convention, restored["tank_kg"].sign_convention)

    def test_to_response_dict_for_excitation_compatibility(self):
        sample = self._sample()
        field, _ = build_tank_field(sample)
        resp = field.to_response_dict()
        self.assertIsInstance(resp, dict)
        self.assertIn("tank_kg", resp)
        self.assertIn("grid_mw", resp)
        self.assertEqual(len(resp["tank_kg"]), T_HOURS)


if __name__ == "__main__":
    unittest.main()
