#!/usr/bin/env python3
"""Unified field weight and scaling engine — kernel of the unified field framework.

Frozen spec: ``UNIFIED_FIELD_SCALING.md`` (UFS-v1.0.0).
No per-day retuning, no per-move scaling, no LP-in-the-loop.

Computes the total weight of a schedule excitation as:

    total = price_benefit
          + Σ_channel relief(channel) / channel_scale
          + Σ_penalty penalty_term

where ``relief(channel) = − dot(metric.data, response.data)`` (negative dot-product
→ positive relief → weight increases).  All channel scales and penalty forms are
frozen per UFS-v1.0.0.

Provides:
  - ``UnifiedWeightResult`` — dataclass with full per-channel + penalty breakdown
  - ``compute_unified_weight()`` — the central weight function
  - ``zero_scaling_weight()`` — helper returning price-only result (Gate-0 invariant)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scripts.quantum_kernel.unified_field_contract import UnifiedField

# ---------------------------------------------------------------------------
# Frozen channel scales (UFS-v1.0.0 §3)
# ---------------------------------------------------------------------------

#: Default per-channel normalisation scales.
#: tank_kg:  P_EL × η_EL = 5.0 MW × 18.5 kg/MWh = 92.5 kg
#: grid_mw:  P_EL = 5.0 MW
#: battery_mwh: P_EL = 5.0 MW (one module-hour energy equivalent)
#: delivery_kg: Contract_kg = 4500 kg (full-day contract)
#: feasibility_margin: contract_floor_hours = 49 (minimum module-hours)
DEFAULT_SCALES: dict[str, float] = {
    "tank_kg": 92.5,
    "grid_mw": 5.0,
    "battery_mwh": 5.0,
    "delivery_kg": 4500.0,
    "feasibility_margin": 49.0,
}

ZERO_EPS: float = 1e-12
"""Floating-point tolerance for zero-scaling checks."""


# ---------------------------------------------------------------------------
# UnifiedWeightResult
# ---------------------------------------------------------------------------


@dataclass
class UnifiedWeightResult:
    """Complete breakdown of a schedule excitation's weight.

    Attributes:
        price_benefit: Electricity-price benefit used in the total computation
            (£).  If a ``price_cap`` was applied in
            ``compute_unified_weight()``, this is the **capped** value.
        original_price_benefit: The raw ``price_benefit`` argument passed to
            ``compute_unified_weight()`` **before** any cap was applied.
            ``None`` when the result was constructed without a cap context
            (e.g. via ``zero_scaling_weight()``).
        per_channel: Dict mapping channel name → signed weighted contribution.
            Canonical channel names include ``tank_kg``, ``grid_mw``,
            ``battery_mwh``, ``delivery_kg``, ``feasibility_margin``.
        penalties: Dict mapping penalty name → signed penalty value.
            Always non-positive (penalties subtract from total).
        field_total: Sum of all channel contributions plus all penalties.
            ``field_total = sum(per_channel.values()) + sum(penalties.values())``.
        total: Final total weight = ``price_benefit + field_total``.
        scales_used: Dict of scales actually applied (channel_name → scale_factor).
    """

    price_benefit: float
    original_price_benefit: float | None = None
    per_channel: dict[str, float] = field(default_factory=dict)
    penalties: dict[str, float] = field(default_factory=dict)
    field_total: float = 0.0
    total: float = 0.0
    scales_used: dict[str, float] = field(default_factory=dict)

    # -- serialisation --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict with the full breakdown."""
        return {
            "price_benefit": self.price_benefit,
            "original_price_benefit": self.original_price_benefit,
            "per_channel": dict(self.per_channel),
            "penalties": dict(self.penalties),
            "field_total": self.field_total,
            "total": self.total,
            "scales_used": dict(self.scales_used),
        }

    def to_json(self) -> str:
        """Serialise the full breakdown to a JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def summary(self) -> str:
        """Human-readable breakdown showing price + channels + penalties = total."""
        lines: list[str] = []
        if self.original_price_benefit is not None and abs(self.original_price_benefit - self.price_benefit) > 1e-12:
            lines.append(
                f"price_benefit      = {self.price_benefit:+.6f}  "
                f"(orig={self.original_price_benefit:+.6f})"
            )
        else:
            lines.append(f"price_benefit      = {self.price_benefit:+.6f}")

        for name in sorted(self.per_channel):
            val = self.per_channel[name]
            lines.append(f"  {name:<18s} = {val:+.6f}")

        for name in sorted(self.penalties):
            val = self.penalties[name]
            lines.append(f"  {name:<18s} = {val:+.6f}")

        lines.append(f"field_total         = {self.field_total:+.6f}")
        lines.append(f"{'─' * 40}")
        lines.append(f"total               = {self.total:+.6f}")

        if self.scales_used:
            lines.append("")
            lines.append("scales used:")
            for name in sorted(self.scales_used):
                lines.append(f"  {name:<18s} = {self.scales_used[name]:.4f}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Zero-scaling helper (Gate-0 invariant)
# ---------------------------------------------------------------------------


def zero_scaling_weight(price_benefit: float) -> UnifiedWeightResult:
    """Return a ``UnifiedWeightResult`` with all field contributions zeroed.

    Satisfies the Gate-0 invariant: when all scales → 0 and all penalties
    disabled, the total weight MUST equal price_benefit exactly.
    """
    return UnifiedWeightResult(
        price_benefit=float(price_benefit),
        per_channel={},
        penalties={},
        field_total=0.0,
        total=float(price_benefit),
        scales_used={},
    )


# ---------------------------------------------------------------------------
# Startup cost penalty constants
# ---------------------------------------------------------------------------

#: Per-module startup cost in GBP.  Derived from LP repair constant
#: ``cold_start_cost_gbp`` in ``d.el_params``; physical estimate of one
#: module-hour production value (Todosijevic 2016) when LP constant is
#: unavailable.
STARTUP_COST_PER_MODULE: float = 50.0

#: Minimum consecutive OFF hours before an ON transition is considered a
#: cold start.  Consistent with LP repair ``_derive_vw`` convention
#: (u[-1]=0 → any ON at h=0 is a startup).
COLD_START_HOURS: int = 4

PENALTY_KEY_STARTUP: str = "startup_cost"
"""Canonical key for the startup-cost penalty in the penalties dict."""


# ---------------------------------------------------------------------------
# Core weight computation
# ---------------------------------------------------------------------------


def _compute_startup_penalty(
    on_slots: tuple | list,
    reference_sample: dict[str, int],
    cold_start_hours: int = COLD_START_HOURS,
    startup_cost: float = STARTUP_COST_PER_MODULE,
) -> float:
    """Compute startup-cost penalty for moves that turn ON electrolyser modules.

    A **cold start** occurs when a module is turned ON after being OFF for at
    least ``cold_start_hours`` consecutive hours.  The penalty is per-module
    per-cold-start and is returned as a **negative float** (reduces total weight).

    LP-repair convention: ``u[-1] = 0`` (all modules OFF before hour 0), so
    turning ON at hour 0 always counts as a cold start, and partial pre-day
    OFF gaps fill any missing hours for ``hour < cold_start_hours``.

    Args:
        on_slots: Tuple or list of objects with ``.module`` (int) and
            ``.hour`` (int) attributes (typically ``Slot`` instances).
        reference_sample: Current commitment dictionary
            ``{f"u_EL_{module}_{hour}": 0|1, ...}``.
        cold_start_hours: Minimum consecutive OFF hours for cold-start.
        startup_cost: Per-module startup cost in GBP.

    Returns:
        Non-positive float: ``−total_penalty`` (0.0 if no cold starts).
    """
    if not on_slots:
        return 0.0

    total_penalty = 0.0

    for slot in on_slots:
        module = slot.module
        hour = slot.hour

        is_cold_start = True
        for h in range(max(0, hour - cold_start_hours), hour):
            key = f"u_EL_{module}_{h}"
            if reference_sample.get(key, 0) != 0:
                is_cold_start = False
                break

        # LP convention: all hours before 0 are OFF (u[-1] = 0).
        # Therefore, if hour < cold_start_hours and all in-window hours
        # are OFF, the pre-day OFF gap fills the remainder → cold start.

        if is_cold_start:
            total_penalty += startup_cost

    return -total_penalty


def _resolve_data(obj: UnifiedField | dict[str, np.ndarray], name: str) -> np.ndarray | None:
    """Extract a channel's 24-array from a UnifiedField or response dict."""
    if isinstance(obj, UnifiedField):
        try:
            return obj.channel_array(name)
        except KeyError:
            return None
    # Plain dict
    return obj.get(name)


def _resolve_scale(name: str, scales: dict[str, float] | None) -> float:
    """Resolve the scale factor for *name*, falling back to DEFAULT_SCALES."""
    if scales is not None and name in scales:
        return float(scales[name])
    return DEFAULT_SCALES.get(name, 1.0)


def compute_unified_weight(
    metric: UnifiedField | dict[str, np.ndarray],
    response: UnifiedField | dict[str, np.ndarray],
    price_benefit: float,
    *,
    scales: dict[str, float] | None = None,
    penalties: dict[str, float] | None = None,
    startup_penalty: float = 0.0,
    price_cap: float | None = None,
) -> UnifiedWeightResult:
    """Compute the total unified-field weight for one schedule excitation.

    This is the **central kernel function** of the unified field framework.
    It combines price benefit, per-channel field relief, and constraint-distance
    penalties into a single dimensionless weight suitable for MWIS/QUBO node
    scoring.

    Args:
        metric: Reference metric pressures as a ``UnifiedField`` or
            ``{name: 24-array}`` dict.  Built by ``build_tank_field()``,
            ``build_delivery_channel()``, etc.
        response: Excitation response fields as a ``UnifiedField`` or
            ``{name: 24-array}`` dict.  Built by ``response_fields()``,
            ``build_delivery_response()``, etc.
        price_benefit: Electricity-price benefit of the move (£).
        scales: Optional per-channel scale overrides.  Keys are canonical
            channel names.  Defaults to ``DEFAULT_SCALES`` (UFS-v1.0.0 frozen).
            A scale of 0.0 disables the channel contribution.
        penalties: Optional pre-computed constraint-distance penalty dict.
            Keys are penalty names (e.g. ``"contract_distance"``,
            ``"terminal_h2"``).  Values should be non-positive.
        startup_penalty: Optional startup-cost penalty for moves that
            re-commit a recently-off electrolyser module.  Should be
            non-positive.  Use ``_compute_startup_penalty()`` to derive
            from the move and current reference sample.  Defaults to 0.0
            (no penalty).
        price_cap: Optional cap for positive ``price_benefit`` values.
            When set, any positive ``price_benefit`` exceeding this cap is
            clipped to ``price_cap``.  Negative values always pass through
            uncapped.  ``None`` (default) disables capping entirely,
            preserving backward compatibility.

    Returns:
        ``UnifiedWeightResult`` with full per-channel contribution breakdown,
        penalty totals, and serialisation support.

    Sign convention (UFS-v1.0.0 §5):
        - Negative dot-product → positive relief → weight **increases**.
        - Positive dot-product → negative relief → weight **decreases**.
        - All penalty terms are non-positive and subtract from total.

    Zero-scaling limit (UFS-v1.0.0 §8):
        When all scales → 0, ``field_total = 0`` and ``total = price_benefit``
        exactly (Gate-0 invariant, testable within ``ZERO_EPS`` tolerance).

    Examples:

        >>> import numpy as np
        >>> from scripts.quantum_kernel.unified_field_contract import UnifiedField
        >>> metric = UnifiedField.from_channel_arrays({
        ...     "tank_kg": np.array([0.0, 0.0, 3.0, 3.0] + [0.0]*20),
        ...     "grid_mw": np.zeros(24),
        ... })
        >>> response = {"tank_kg": np.zeros(24), "grid_mw": np.zeros(24)}
        >>> response["tank_kg"][2:] = -92.5  # delete at hour 2
        >>> result = compute_unified_weight(metric, response, 100.0)
        >>> result.total > 100.0  # positive relief adds to price
        True
    """
    original_price = float(price_benefit)

    if price_cap is not None and original_price >= 0:
        price = min(original_price, price_cap)
    else:
        price = original_price

    per_channel: dict[str, float] = {}
    applied_scales: dict[str, float] = {}

    # Gather all channel names present in the metric
    if isinstance(metric, UnifiedField):
        channel_names = metric.channel_names()
    else:
        channel_names = sorted(metric.keys())

    # -- per-channel relief ---------------------------------------------------
    for name in channel_names:
        metric_data = _resolve_data(metric, name)
        if metric_data is None:
            continue

        response_data = _resolve_data(response, name)
        if response_data is None:
            continue

        scale = _resolve_scale(name, scales)
        applied_scales[name] = scale

        if scale <= ZERO_EPS:
            # Zero-scaling: channel disabled
            per_channel[name] = 0.0
            continue

        # relief = − dot(metric, response / scale)
        # negative dot-product → positive relief → weight increases
        relief = -float(np.dot(
            np.asarray(metric_data, dtype=float),
            np.asarray(response_data, dtype=float) / scale,
        ))
        per_channel[name] = relief

    # -- penalties ------------------------------------------------------------
    penalty_dict: dict[str, float] = {}
    if penalties:
        for pname, pval in penalties.items():
            penalty_dict[pname] = float(pval)

    # -- startup-cost penalty -------------------------------------------------
    if startup_penalty < -ZERO_EPS:
        penalty_dict[PENALTY_KEY_STARTUP] = float(startup_penalty)

    # -- totals ---------------------------------------------------------------
    field_total = sum(per_channel.values()) + sum(penalty_dict.values())
    total = price + field_total

    return UnifiedWeightResult(
        price_benefit=price,
        original_price_benefit=original_price,
        per_channel=per_channel,
        penalties=penalty_dict,
        field_total=field_total,
        total=total,
        scales_used=applied_scales,
    )
