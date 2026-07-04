#!/usr/bin/env python3
"""Unified field contracts and generic channel schema.

Defines ``FieldChannel`` (name, unit, dimension, 24-length data array, sign convention)
and ``UnifiedField`` (a named collection of channels).  The unified field serializes
channel arrays with explicit units and dimensions, so downstream kernels are not
locked to one dataclass attribute per channel forever.

``ResponseExcitation`` (from ``resource_response.py``) is preserved unchanged;
bridge helpers wrap a ``UnifiedField`` into a plain ``{name: array}`` response dict
that feeds the existing excitation constructor.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen channel metadata
# ---------------------------------------------------------------------------

#: Unit strings keyed by canonical channel name.
CHANNEL_UNITS: dict[str, str] = {
    "tank_kg": "kg",
    "grid_mw": "MW",
    "battery_mwh": "MWh",
    "delivery_kg": "kg",
}

#: Physical-dimension labels keyed by canonical channel name.
CHANNEL_DIMENSIONS: dict[str, str] = {
    "tank_kg": "mass",
    "grid_mw": "power",
    "battery_mwh": "energy",
    "delivery_kg": "mass",
}

#: Canonical sign-convention label (unified across all channels per UFS-v1.0.0).
DEFAULT_SIGN_CONVENTION: str = "negative_dot_positive_relief"

#: Hours per day — the only supported horizon for channel arrays.
T_HOURS: int = 24


# ---------------------------------------------------------------------------
# FieldChannel
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldChannel:
    """One physical resource-response channel.

    Attributes:
        name: Canonical short name (``tank_kg``, ``grid_mw``, ``battery_mwh``,
            ``delivery_kg``, …).
        unit: Physical unit string (``kg``, ``MW``, ``MWh``, …).
        dimension: Physical-dimension label (``mass``, ``power``, ``energy``).
        data: 24-element float array — per-hour channel values.
        sign_convention: Canonical string describing the relief-sign rule.
            Defaults to ``"negative_dot_positive_relief"``.
    """

    name: str
    unit: str
    dimension: str
    data: np.ndarray
    sign_convention: str = DEFAULT_SIGN_CONVENTION

    def __post_init__(self) -> None:
        if len(self.data) != T_HOURS:
            raise ValueError(
                f"Channel '{self.name}' data must have {T_HOURS} elements, "
                f"got {len(self.data)}"
            )

    def to_json(self) -> dict[str, Any]:
        """Serialise to a JSON-safe dict (data → list of float)."""
        return {
            "name": self.name,
            "unit": self.unit,
            "dimension": self.dimension,
            "sign_convention": self.sign_convention,
            "data": [float(x) for x in self.data],
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> FieldChannel:
        """Reconstruct from a ``to_json()`` dict."""
        return cls(
            name=payload["name"],
            unit=payload["unit"],
            dimension=payload.get("dimension", CHANNEL_DIMENSIONS.get(payload["name"], "unknown")),
            data=np.array(payload["data"], dtype=float),
            sign_convention=payload.get("sign_convention", DEFAULT_SIGN_CONVENTION),
        )


# ---------------------------------------------------------------------------
# UnifiedField
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UnifiedField:
    """A named collection of ``FieldChannel`` objects.

    Channels are stored in a dictionary keyed by canonical channel name.
    This is the generic resource-field schema — no per-channel dataclass
    attribute is needed, and new channels are added by inserting a new key.

    Usage::

        field = UnifiedField.from_channel_arrays(
            {"tank_kg": tank_arr, "grid_mw": grid_arr},
            units={"tank_kg": "kg", "grid_mw": "MW"},
        )
        # Feed into existing ResponseExcitation:
        exc = ResponseExcitation(..., response=field.to_response_dict(), ...)
    """

    channels: dict[str, FieldChannel]

    # -- construction helpers --------------------------------------------------

    @classmethod
    def from_channel_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        *,
        units: dict[str, str] | None = None,
        dimensions: dict[str, str] | None = None,
        sign_convention: str | None = None,
    ) -> UnifiedField:
        """Build from a plain ``{name: 24-array}`` mapping.

        Args:
            arrays: Channel-name → (24,) ``np.ndarray``.
            units: Optional override for unit strings.  Falls back to
                ``CHANNEL_UNITS``, then ``"unknown"``.
            dimensions: Optional override for dimension labels.  Falls back to
                ``CHANNEL_DIMENSIONS``, then ``"unknown"``.
            sign_convention: Applied to every channel; defaults to
                ``DEFAULT_SIGN_CONVENTION``.
        """
        units = units or {}
        dims = dimensions or {}
        sc = sign_convention or DEFAULT_SIGN_CONVENTION
        channels: dict[str, FieldChannel] = {}
        for name, arr in arrays.items():
            channels[name] = FieldChannel(
                name=name,
                unit=units.get(name, CHANNEL_UNITS.get(name, "unknown")),
                dimension=dims.get(name, CHANNEL_DIMENSIONS.get(name, "unknown")),
                data=np.asarray(arr, dtype=float),
                sign_convention=sc,
            )
        return cls(channels=channels)

    @classmethod
    def from_response_excitation(cls, excitation: Any) -> UnifiedField:
        """Extract channel arrays from an existing ``ResponseExcitation``.

        Uses ``excitation.response`` (``dict[str, np.ndarray]``) as the source.
        """
        response: dict[str, np.ndarray] = getattr(excitation, "response", {})
        return cls.from_channel_arrays(response)

    @classmethod
    def from_resource_metric(cls, metric: Any) -> UnifiedField:
        """Wrap an existing ``ResourceMetric`` into a ``UnifiedField``.

        Reads ``metric.tank_kg`` and ``metric.grid_mw`` attributes.
        Extra channels (e.g. ``battery_mwh``) are included if present.
        """
        arrays: dict[str, np.ndarray] = {}
        for attr in ("tank_kg", "grid_mw", "battery_mwh", "delivery_kg"):
            try:
                val = getattr(metric, attr, None)
                if val is not None:
                    arrays[attr] = np.asarray(val, dtype=float)
            except Exception:
                pass
        return cls.from_channel_arrays(arrays)

    # -- channel access --------------------------------------------------------

    def channel_names(self) -> list[str]:
        """Sorted list of channel names present in this field."""
        return sorted(self.channels)

    def channel_array(self, name: str) -> np.ndarray:
        """Return the 24-element data array for *name*.

        Raises ``KeyError`` if the channel is not present.
        """
        return self.channels[name].data

    def to_response_dict(self) -> dict[str, np.ndarray]:
        """Plain ``{name: 24-array}`` dict — compatible with
        ``ResponseExcitation.response``.
        """
        return {name: ch.data for name, ch in self.channels.items()}

    # -- serialisation ---------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Serialise the full unified field to a JSON-safe dict."""
        return {
            "channels": {name: ch.to_json() for name, ch in self.channels.items()},
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> UnifiedField:
        """Reconstruct from a ``to_json()`` dict."""
        channels: dict[str, FieldChannel] = {}
        for name, ch_data in payload.get("channels", {}).items():
            channels[name] = FieldChannel.from_json(ch_data)
        return cls(channels=channels)

    # -- dunder helpers --------------------------------------------------------

    def __len__(self) -> int:
        return len(self.channels)

    def __contains__(self, name: str) -> bool:
        return name in self.channels

    def __getitem__(self, name: str) -> FieldChannel:
        return self.channels[name]

    def __repr__(self) -> str:
        names = ", ".join(self.channel_names()) if self.channels else "(empty)"
        return f"UnifiedField(channels=[{names}])"


# ---------------------------------------------------------------------------
# Bridge: UnifiedField ↔ ResponseExcitation
# ---------------------------------------------------------------------------

def wrap_response_excitation(
    move_id: str,
    unified: UnifiedField,
    *,
    off_slots: tuple[Any, ...],
    on_slots: tuple[Any, ...],
    price_benefit: float,
    weight: float,
) -> Any:
    """Build a ``ResponseExcitation`` from a ``UnifiedField``.

    This is the compatibility bridge — it constructs a standard
    ``ResponseExcitation`` whose ``.response`` dict is extracted from the
    unified field.  The returned object satisfies the graph-builder
    contract (``.move_id``, ``.weight``, ``.dual_score``, ``.touched_slots``,
    ``.to_json()``).

    Args:
        move_id: Unique excitation identifier.
        unified: Source unified field (provides channel arrays).
        off_slots: Tuple of ``Slot`` objects to turn OFF.
        on_slots: Tuple of ``Slot`` objects to turn ON.
        price_benefit: Electricity-price benefit of the move.
        weight: Pre-computed total move weight.

    Returns:
        A ``ResponseExcitation`` instance.
    """
    # Deferred import to avoid circular dependency at module level.
    from scripts.quantum_kernel.resource_response import ResponseExcitation  # noqa: E402

    return ResponseExcitation(
        move_id=move_id,
        off_slots=off_slots,
        on_slots=on_slots,
        price_benefit=float(price_benefit),
        response=unified.to_response_dict(),
        weight=float(weight),
    )
