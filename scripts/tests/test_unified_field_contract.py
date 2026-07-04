#!/usr/bin/env python3
"""Unit tests for unified_field_contract.py — FieldChannel, UnifiedField, and bridges."""

import json
import unittest

import numpy as np

from scripts.quantum_kernel.effective_kernel import Slot
from scripts.quantum_kernel.resource_response import (
    ResourceMetric,
    ResponseExcitation,
    build_bottleneck_metric,
)
from scripts.quantum_kernel.unified_field_contract import (
    CHANNEL_DIMENSIONS,
    CHANNEL_UNITS,
    DEFAULT_SIGN_CONVENTION,
    T_HOURS,
    FieldChannel,
    UnifiedField,
    wrap_response_excitation,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _zeros24() -> np.ndarray:
    return np.zeros(T_HOURS, dtype=float)


def _ramp24() -> np.ndarray:
    return np.arange(T_HOURS, dtype=float)


# ---------------------------------------------------------------------------
# FieldChannel
# ---------------------------------------------------------------------------

class FieldChannelTest(unittest.TestCase):
    """Basic FieldChannel construction, validation, and serialisation."""

    def test_construct_with_explicit_metadata(self):
        ch = FieldChannel(
            name="tank_kg",
            unit="kg",
            dimension="mass",
            data=_zeros24(),
            sign_convention=DEFAULT_SIGN_CONVENTION,
        )
        self.assertEqual(ch.name, "tank_kg")
        self.assertEqual(ch.unit, "kg")
        self.assertEqual(ch.dimension, "mass")
        self.assertEqual(len(ch.data), T_HOURS)
        self.assertEqual(ch.sign_convention, DEFAULT_SIGN_CONVENTION)

    def test_construct_default_sign_convention(self):
        ch = FieldChannel(name="grid_mw", unit="MW", dimension="power", data=_ramp24())
        self.assertEqual(ch.sign_convention, DEFAULT_SIGN_CONVENTION)

    def test_rejects_short_data(self):
        with self.assertRaises(ValueError) as ctx:
            FieldChannel(name="bad", unit="kg", dimension="mass", data=np.array([1.0, 2.0]))
        self.assertIn("24", str(ctx.exception))

    def test_rejects_long_data(self):
        with self.assertRaises(ValueError) as ctx:
            FieldChannel(name="bad", unit="kg", dimension="mass", data=np.zeros(100))
        self.assertIn("24", str(ctx.exception))

    def test_json_round_trip(self):
        original = FieldChannel(
            name="battery_mwh",
            unit="MWh",
            dimension="energy",
            data=_ramp24(),
        )
        payload = original.to_json()
        self.assertIsInstance(payload["data"], list)
        self.assertEqual(len(payload["data"]), T_HOURS)
        self.assertEqual(payload["data"][0], 0.0)
        self.assertEqual(payload["data"][-1], float(T_HOURS - 1))

        reconstituted = FieldChannel.from_json(payload)
        self.assertEqual(reconstituted.name, original.name)
        self.assertEqual(reconstituted.unit, original.unit)
        self.assertEqual(reconstituted.dimension, original.dimension)
        self.assertEqual(reconstituted.sign_convention, original.sign_convention)
        np.testing.assert_array_equal(reconstituted.data, original.data)

    def test_from_json_missing_dimension_falls_back(self):
        payload = {
            "name": "tank_kg",
            "unit": "kg",
            "sign_convention": DEFAULT_SIGN_CONVENTION,
            "data": [float(x) for x in range(T_HOURS)],
        }
        ch = FieldChannel.from_json(payload)
        self.assertEqual(ch.dimension, CHANNEL_DIMENSIONS["tank_kg"])  # mass

    def test_from_json_unknown_channel_gets_unknown_dimension(self):
        payload = {
            "name": "custom_channel",
            "unit": "widgets",
            "sign_convention": DEFAULT_SIGN_CONVENTION,
            "data": [0.0] * T_HOURS,
        }
        ch = FieldChannel.from_json(payload)
        self.assertEqual(ch.dimension, "unknown")

    def test_frozen(self):
        ch = FieldChannel(name="x", unit="kg", dimension="mass", data=_zeros24())
        with self.assertRaises(Exception):
            ch.name = "y"  # type: ignore[misc]

    def test_str_repr_contains_name(self):
        ch = FieldChannel(name="delivery_kg", unit="kg", dimension="mass", data=_zeros24())
        r = repr(ch)
        self.assertIn("delivery_kg", r)


# ---------------------------------------------------------------------------
# UnifiedField
# ---------------------------------------------------------------------------

class UnifiedFieldConstructionTest(unittest.TestCase):
    """UnifiedField construction from arrays, metrics, and excitations."""

    def test_from_channel_arrays_basic(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _ramp24()},
        )
        self.assertEqual(len(field), 2)
        self.assertIn("tank_kg", field)
        self.assertIn("grid_mw", field)
        self.assertEqual(field["tank_kg"].unit, "kg")
        self.assertEqual(field["tank_kg"].dimension, "mass")
        self.assertEqual(field["grid_mw"].unit, "MW")
        self.assertEqual(field["grid_mw"].dimension, "power")

    def test_from_channel_arrays_zero_channels(self):
        field = UnifiedField.from_channel_arrays({})
        self.assertEqual(len(field), 0)
        self.assertEqual(field.channel_names(), [])
        self.assertEqual(field.to_response_dict(), {})
        self.assertIn("(empty)", repr(field))

    def test_from_channel_arrays_explicit_units_dimensions(self):
        field = UnifiedField.from_channel_arrays(
            {"custom_ch": _zeros24()},
            units={"custom_ch": "widgets"},
            dimensions={"custom_ch": "abstract"},
            sign_convention="custom_sign",
        )
        ch = field["custom_ch"]
        self.assertEqual(ch.unit, "widgets")
        self.assertEqual(ch.dimension, "abstract")
        self.assertEqual(ch.sign_convention, "custom_sign")

    def test_from_channel_arrays_unknown_channel_gets_unknown(self):
        field = UnifiedField.from_channel_arrays({"mystery": _ramp24()})
        self.assertEqual(field["mystery"].unit, "unknown")
        self.assertEqual(field["mystery"].dimension, "unknown")

    def test_from_resource_metric(self):
        sample = {f"u_EL_{module}_{hour}": 0 for module in range(6) for hour in range(24)}
        for hour in range(4):
            sample[f"u_EL_0_{hour}"] = 1
        metric = build_bottleneck_metric(sample, delivery_kg_by_hour={6: 185.0})
        field = UnifiedField.from_resource_metric(metric)

        self.assertIn("tank_kg", field)
        self.assertIn("grid_mw", field)
        np.testing.assert_array_equal(field.channel_array("tank_kg"), metric.tank_kg)
        np.testing.assert_array_equal(field.channel_array("grid_mw"), metric.grid_mw)
        self.assertEqual(field["tank_kg"].unit, "kg")
        self.assertEqual(field["grid_mw"].unit, "MW")

    def test_from_response_excitation(self):
        excitation = ResponseExcitation(
            move_id="test",
            off_slots=(),
            on_slots=(),
            price_benefit=0.0,
            response={"tank_kg": _zeros24(), "grid_mw": _ramp24()},
            weight=0.0,
        )
        field = UnifiedField.from_response_excitation(excitation)
        self.assertEqual(len(field), 2)
        self.assertIn("tank_kg", field)
        self.assertIn("grid_mw", field)
        np.testing.assert_array_equal(field.channel_array("tank_kg"), _zeros24())
        np.testing.assert_array_equal(field.channel_array("grid_mw"), _ramp24())


class UnifiedFieldAccessTest(unittest.TestCase):
    """Channel access methods and dict-like interface."""

    def setUp(self):
        self.field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _ramp24()},
        )

    def test_channel_names_sorted(self):
        names = self.field.channel_names()
        self.assertEqual(names, ["grid_mw", "tank_kg"])

    def test_channel_array_returns_data(self):
        np.testing.assert_array_equal(self.field.channel_array("tank_kg"), _zeros24())
        np.testing.assert_array_equal(self.field.channel_array("grid_mw"), _ramp24())

    def test_channel_array_missing_raises_keyerror(self):
        with self.assertRaises(KeyError):
            self.field.channel_array("battery_mwh")

    def test_contains(self):
        self.assertIn("tank_kg", self.field)
        self.assertNotIn("battery_mwh", self.field)

    def test_getitem(self):
        ch = self.field["grid_mw"]
        self.assertIsInstance(ch, FieldChannel)
        self.assertEqual(ch.name, "grid_mw")

    def test_getitem_missing_raises_keyerror(self):
        with self.assertRaises(KeyError):
            self.field["battery_mwh"]

    def test_len(self):
        self.assertEqual(len(self.field), 2)

    def test_to_response_dict(self):
        d = self.field.to_response_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("tank_kg", d)
        self.assertIn("grid_mw", d)
        np.testing.assert_array_equal(d["tank_kg"], _zeros24())
        np.testing.assert_array_equal(d["grid_mw"], _ramp24())


class UnifiedFieldSerialisationTest(unittest.TestCase):
    """JSON round-trip for UnifiedField."""

    def test_json_round_trip_two_channels(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _ramp24()},
        )
        payload = field.to_json()
        json_str = json.dumps(payload)
        parsed = json.loads(json_str)

        reconstituted = UnifiedField.from_json(parsed)
        self.assertEqual(len(reconstituted), 2)
        np.testing.assert_array_equal(reconstituted.channel_array("tank_kg"), _zeros24())
        np.testing.assert_array_equal(reconstituted.channel_array("grid_mw"), _ramp24())
        self.assertEqual(reconstituted["tank_kg"].unit, "kg")
        self.assertEqual(reconstituted["grid_mw"].unit, "MW")

    def test_json_round_trip_zero_channels(self):
        field = UnifiedField.from_channel_arrays({})
        reconstituted = UnifiedField.from_json(field.to_json())
        self.assertEqual(len(reconstituted), 0)

    def test_json_round_trip_three_channels(self):
        """Round-trip with all 5 documented channels (tank, grid, battery, delivery, custom)."""
        arrays = {
            "tank_kg": _zeros24(),
            "grid_mw": _ramp24(),
            "battery_mwh": np.full(T_HOURS, 2.5),
            "delivery_kg": np.full(T_HOURS, 4500.0),
            "custom_extra": np.linspace(0, 1, T_HOURS),
        }
        field = UnifiedField.from_channel_arrays(
            arrays,
            units={"custom_extra": "widgets"},
            dimensions={"custom_extra": "custom"},
        )
        reconstituted = UnifiedField.from_json(field.to_json())

        self.assertEqual(len(reconstituted), 5)
        for name in arrays:
            np.testing.assert_array_equal(reconstituted.channel_array(name), arrays[name])

        # Known channels keep correct metadata
        self.assertEqual(reconstituted["tank_kg"].unit, "kg")
        self.assertEqual(reconstituted["tank_kg"].dimension, "mass")
        self.assertEqual(reconstituted["battery_mwh"].unit, "MWh")
        self.assertEqual(reconstituted["battery_mwh"].dimension, "energy")
        self.assertEqual(reconstituted["delivery_kg"].unit, "kg")
        self.assertEqual(reconstituted["delivery_kg"].dimension, "mass")
        self.assertEqual(reconstituted["custom_extra"].unit, "widgets")
        self.assertEqual(reconstituted["custom_extra"].dimension, "custom")

    def test_json_round_trip_preserves_sign_convention(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24()},
            sign_convention="custom_sign_rule",
        )
        reconstituted = UnifiedField.from_json(field.to_json())
        self.assertEqual(reconstituted["tank_kg"].sign_convention, "custom_sign_rule")

    def test_json_is_idempotent(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _ramp24(), "grid_mw": _zeros24()},
        )
        r1 = UnifiedField.from_json(field.to_json())
        r2 = UnifiedField.from_json(r1.to_json())
        self.assertEqual(len(r1), len(r2))
        for name in r1.channel_names():
            np.testing.assert_array_equal(r1.channel_array(name), r2.channel_array(name))


class UnifiedFieldExtraChannelToleranceTest(unittest.TestCase):
    """Extra channels (beyond tank_kg/grid_mw) are tolerated."""

    def test_extra_channel_does_not_break_known_channels(self):
        field = UnifiedField.from_channel_arrays(
            {
                "tank_kg": _zeros24(),
                "grid_mw": _ramp24(),
                "battery_mwh": np.full(T_HOURS, 10.0),
                "delivery_kg": np.linspace(0, 4500, T_HOURS),
            },
        )
        self.assertEqual(len(field), 4)
        # known channels still have correct metadata
        self.assertEqual(field["tank_kg"].unit, "kg")
        self.assertEqual(field["grid_mw"].unit, "MW")
        self.assertEqual(field["battery_mwh"].unit, "MWh")
        self.assertEqual(field["delivery_kg"].unit, "kg")

    def test_extra_channel_survives_round_trip(self):
        field = UnifiedField.from_channel_arrays(
            {
                "tank_kg": _zeros24(),
                "my_channel": _ramp24(),
            },
            units={"my_channel": "widgets"},
        )
        reconstituted = UnifiedField.from_json(field.to_json())
        self.assertIn("my_channel", reconstituted)
        np.testing.assert_array_equal(reconstituted.channel_array("my_channel"), _ramp24())

    def test_frozen(self):
        field = UnifiedField.from_channel_arrays({"tank_kg": _zeros24()})
        with self.assertRaises(Exception):
            field.channels = {}  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Bridge: UnifiedField ↔ ResponseExcitation
# ---------------------------------------------------------------------------

class BridgeTest(unittest.TestCase):
    """Tests for wrap_response_excitation and ResponseExcitation compatibility."""

    def test_wrap_produces_valid_response_excitation(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _ramp24(), "grid_mw": _zeros24()},
        )
        exc = wrap_response_excitation(
            move_id="bridge_test",
            unified=field,
            off_slots=(Slot(0, 2),),
            on_slots=(Slot(0, 5),),
            price_benefit=100.0,
            weight=150.0,
        )
        self.assertIsInstance(exc, ResponseExcitation)
        self.assertEqual(exc.move_id, "bridge_test")
        self.assertEqual(exc.price_benefit, 100.0)
        self.assertEqual(exc.weight, 150.0)

    def test_bridge_preserves_response_channels(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _ramp24(), "grid_mw": _zeros24()},
        )
        exc = wrap_response_excitation(
            move_id="ch_test",
            unified=field,
            off_slots=(),
            on_slots=(),
            price_benefit=0.0,
            weight=0.0,
        )
        np.testing.assert_array_equal(exc.response["tank_kg"], _ramp24())
        np.testing.assert_array_equal(exc.response["grid_mw"], _zeros24())

    def test_bridge_touched_slots(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _zeros24()},
        )
        off = (Slot(0, 2), Slot(1, 3))
        on = (Slot(0, 5),)
        exc = wrap_response_excitation(
            move_id="ts_test",
            unified=field,
            off_slots=off,
            on_slots=on,
            price_benefit=50.0,
            weight=75.0,
        )
        touched = exc.touched_slots
        self.assertIn(Slot(0, 2), touched)
        self.assertIn(Slot(1, 3), touched)
        self.assertIn(Slot(0, 5), touched)
        self.assertEqual(len(touched), 3)

    def test_bridge_dual_score_is_none(self):
        """ResponseExcitation.dual_score is always None (not yet implemented)."""
        field = UnifiedField.from_channel_arrays({"tank_kg": _zeros24()})
        exc = wrap_response_excitation(
            move_id="ds_test",
            unified=field,
            off_slots=(),
            on_slots=(),
            price_benefit=0.0,
            weight=0.0,
        )
        self.assertIsNone(exc.dual_score)

    def test_bridge_to_json(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _ramp24()},
        )
        exc = wrap_response_excitation(
            move_id="json_test",
            unified=field,
            off_slots=(Slot(0, 1),),
            on_slots=(Slot(0, 6),),
            price_benefit=42.0,
            weight=99.0,
        )
        payload = exc.to_json()
        self.assertEqual(payload["move_id"], "json_test")
        self.assertEqual(payload["price_benefit"], 42.0)
        self.assertEqual(payload["weight"], 99.0)
        self.assertIn("response", payload)
        self.assertEqual(len(payload["response"]["tank_kg"]), T_HOURS)
        self.assertEqual(len(payload["response"]["grid_mw"]), T_HOURS)

    def test_bridge_compatible_with_graph_builder(self):
        """Excitations from the bridge satisfy graph-builder contract."""
        from scripts.quantum_kernel.effective_kernel import build_move_conflict_graph

        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _zeros24()},
        )
        exc_a = wrap_response_excitation(
            move_id="A",
            unified=field,
            off_slots=(Slot(0, 0),),
            on_slots=(Slot(0, 1),),
            price_benefit=10.0,
            weight=20.0,
        )
        exc_b = wrap_response_excitation(
            move_id="B",
            unified=field,
            off_slots=(Slot(1, 0),),
            on_slots=(Slot(1, 1),),
            price_benefit=5.0,
            weight=8.0,
        )
        graph = build_move_conflict_graph([exc_a, exc_b])
        self.assertIn("A", graph)
        self.assertIn("B", graph)
        # different modules → no conflict
        self.assertFalse(graph.has_edge("A", "B"))

    def test_bridge_graph_builder_detects_slot_conflict(self):
        """Two excitations touching same slot → conflict edge."""
        from scripts.quantum_kernel.effective_kernel import build_move_conflict_graph

        field = UnifiedField.from_channel_arrays({"tank_kg": _zeros24()})
        exc_a = wrap_response_excitation(
            move_id="X",
            unified=field,
            off_slots=(Slot(0, 0),),
            on_slots=(Slot(0, 1),),
            price_benefit=10.0,
            weight=20.0,
        )
        exc_b = wrap_response_excitation(
            move_id="Y",
            unified=field,
            off_slots=(Slot(0, 0),),  # same slot!
            on_slots=(Slot(0, 2),),
            price_benefit=5.0,
            weight=8.0,
        )
        graph = build_move_conflict_graph([exc_a, exc_b])
        self.assertTrue(graph.has_edge("X", "Y"))


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class EdgeCaseTest(unittest.TestCase):
    """Edge-case behaviour: empty fields, zero data, all-nan, immutability."""

    def test_empty_unified_field_to_json_and_back(self):
        field = UnifiedField.from_channel_arrays({})
        payload = field.to_json()
        self.assertEqual(payload, {"channels": {}})
        reconstituted = UnifiedField.from_json(payload)
        self.assertEqual(len(reconstituted), 0)

    def test_all_zero_channels_round_trip(self):
        arrays = {name: np.zeros(T_HOURS) for name in CHANNEL_UNITS}
        field = UnifiedField.from_channel_arrays(arrays)
        reconstituted = UnifiedField.from_json(field.to_json())
        for name in CHANNEL_UNITS:
            np.testing.assert_array_equal(reconstituted.channel_array(name), np.zeros(T_HOURS))

    def test_negative_data_preserved(self):
        data = np.full(T_HOURS, -42.5)
        field = UnifiedField.from_channel_arrays({"tank_kg": data})
        reconstituted = UnifiedField.from_json(field.to_json())
        np.testing.assert_array_equal(reconstituted.channel_array("tank_kg"), data)

    def test_channel_names_with_underscores_and_digits(self):
        """Channel names can include arbitrary characters (just strings)."""
        field = UnifiedField.from_channel_arrays(
            {"ch_v2_extra": _zeros24()},
            units={"ch_v2_extra": "custom"},
        )
        self.assertIn("ch_v2_extra", field)
        reconstituted = UnifiedField.from_json(field.to_json())
        self.assertIn("ch_v2_extra", reconstituted)

    def test_repr_with_channels(self):
        field = UnifiedField.from_channel_arrays(
            {"tank_kg": _zeros24(), "grid_mw": _ramp24()},
        )
        r = repr(field)
        self.assertIn("tank_kg", r)
        self.assertIn("grid_mw", r)
        self.assertTrue(r.startswith("UnifiedField("))

    def test_from_response_excitation_on_object_without_response_attr(self):
        """Degenerate case: object with no .response — returns empty field."""
        class Dummy:
            pass
        field = UnifiedField.from_response_excitation(Dummy())
        self.assertEqual(len(field), 0)

    def test_from_resource_metric_on_object_without_known_attrs(self):
        """Degenerate case: object without tank_kg/grid_mw — returns empty field."""
        class Dummy:
            pass
        field = UnifiedField.from_resource_metric(Dummy())
        self.assertEqual(len(field), 0)


if __name__ == "__main__":
    unittest.main()
