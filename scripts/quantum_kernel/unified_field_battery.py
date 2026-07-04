#!/usr/bin/env python3
"""Battery MWh diagnostic channel for the unified field kernel.

This module implements the ``battery_mwh`` channel as a **conservative
diagnostic** (not an exact dispatch model).  EL schedule changes affect
battery charge/discharge only indirectly — the LP repair stage determines
the actual BESS trajectory.  This channel models the battery pressure
(proximity to SOC bounds) and the terminal cyclic-storage penalty so that
the kernel can detect moves likely to stress or relieve the battery.

Design constraints (UFS-v1.0.0 frozen spec):
  * Name:      ``battery_mwh``
  * Unit:      ``MWh``
  * Dimension: ``energy``
  * Scale:     ``P_EL = 5.0 MW``  (one EL module-hour energy equivalent)
  * Sign:      negative dot-product → positive relief → weight increases

Approximation limits (documented explicitly):
  1. Battery SOC is not re-solved per move.  The channel uses a reference
     SOC profile supplied by the caller (estimated from schedule or LP
     repair snapshot).
  2. Response fields assume each EL module-hour shift translates to a
     ±P_EL MWh battery swing at the touched hour.  This ignores
     round-trip losses, BESS power limits, and grid interactions.
  3. Terminal deviation is measured as |SOC_final − SOC_initial| — it
     penalises moves that break the cyclic storage constraint.
  4. When ``battery_scale=0.0`` or ``battery_enabled=False`` the channel
     is a no-op and all methods return zero/unchanged values.

The channel can be safely disabled without affecting other field channels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scripts.quantum_kernel.unified_field_contract import (
    CHANNEL_DIMENSIONS,
    CHANNEL_UNITS,
    DEFAULT_SIGN_CONVENTION,
    T_HOURS,
    FieldChannel,
)

# ---------------------------------------------------------------------------
# Physical defaults (sourced from effective_kernel.py / UFS-v1.0.0)
# ---------------------------------------------------------------------------

DEFAULT_EL_POWER_MW: float = 5.0        # P_EL — per-module electrolyser power
DEFAULT_SOC_MIN_MWH: float = 0.0        # lower SOC bound
DEFAULT_SOC_MAX_MWH: float = 10.0       # upper SOC bound (typical BESS size)
DEFAULT_BATTERY_SCALE: float = 5.0      # P_EL — normalisation scale (MW → MWh after ×1h)

# SOC pressure thresholds (fraction of usable range)
LOW_SOC_THRESHOLD: float = 0.2          # SOC < 20% → stressed
HIGH_SOC_THRESHOLD: float = 0.8         # SOC > 80% → headroom available

# Terminal penalty: default multiplier on module-hour-equivalent deviation.
# When set to 0.0 the terminal penalty is fully disabled.
DEFAULT_TERMINAL_PENALTY_SCALE: float = 1.0

# ---------------------------------------------------------------------------
# Standalone functions (usable without the class)
# ---------------------------------------------------------------------------


def compute_battery_soc_pressure(
    soc_profile_mwh: np.ndarray,
    soc_min_mwh: float = DEFAULT_SOC_MIN_MWH,
    soc_max_mwh: float = DEFAULT_SOC_MAX_MWH,
    *,
    low_threshold: float = LOW_SOC_THRESHOLD,
    high_threshold: float = HIGH_SOC_THRESHOLD,
) -> np.ndarray:
    """Compute per-hour battery SOC pressure from a reference SOC trajectory.

    Pressure sign convention (consistent with tank_kg channel + UFS-v1.0.0 §3.3):

    * **Positive pressure** — SOC is *high* (above ``high_threshold``).
      Excess charge (like tank surplus).  Deleting EL production creates
      a discharge opportunity → response is negative → dot product negative
      → positive relief.

    * **Negative pressure** — SOC is *low* (below ``low_threshold``).
      Charge deficit (like tank shortage).  Inserting EL production helps
      charge → response is positive → dot product negative → positive relief.

    * **Zero pressure** — SOC is in the comfortable middle range.

    The pressure magnitude is the distance in MWh beyond the threshold,
    capped so that ``|pressure| ≤ usable_range``.

    Args:
        soc_profile_mwh: 24-element SOC trajectory in MWh.
        soc_min_mwh: Physically allowed minimum SOC (MWh).
        soc_max_mwh: Physically allowed maximum SOC (MWh).
        low_threshold: Fraction of usable range below which SOC is "low".
        high_threshold: Fraction of usable range above which SOC is "high".

    Returns:
        24-element float array; positive = stressed (need charge),
        negative = headroom (can discharge), zero = comfortable.
    """
    soc = np.asarray(soc_profile_mwh, dtype=float)
    if len(soc) != T_HOURS:
        raise ValueError(f"soc_profile must have {T_HOURS} elements, got {len(soc)}")

    usable_range = float(soc_max_mwh - soc_min_mwh)
    if usable_range <= 0.0:
        # Degenerate case: no usable range → no pressure
        return np.zeros(T_HOURS, dtype=float)

    # Normalise SOC to [0, 1] within [soc_min, soc_max]
    soc_norm = (soc - soc_min_mwh) / usable_range
    # Clamp to [0, 1] so out-of-range readings don't produce nonsense
    soc_norm = np.clip(soc_norm, 0.0, 1.0)

    pressure = np.zeros(T_HOURS, dtype=float)

    # Low SOC: below low_threshold → negative pressure (charge deficit)
    low_mask = soc_norm < low_threshold
    if np.any(low_mask):
        # Distance below threshold, scaled back to MWh, negative sign
        pressure[low_mask] = -(low_threshold - soc_norm[low_mask]) * usable_range

    # High SOC: above high_threshold → positive pressure (excess charge)
    high_mask = soc_norm > high_threshold
    if np.any(high_mask):
        # Distance above threshold, scaled back to MWh, positive sign
        pressure[high_mask] = (soc_norm[high_mask] - high_threshold) * usable_range

    return pressure


def build_battery_response_field(
    *,
    off_slots: tuple[Any, ...] = (),
    on_slots: tuple[Any, ...] = (),
    el_power_mw: float = DEFAULT_EL_POWER_MW,
    t_hours: int = T_HOURS,
) -> np.ndarray:
    """Approximate battery MWh response from a schedule excitation.

    Each touched EL module-hour is approximated as a ±P_EL MWh battery
    swing.  This is a **conservative diagnostic** — the LP repair stage
    determines the actual BESS trajectory, and this approximation ignores
    round-trip losses, BESS power limits, and grid interactions.

    Args:
        off_slots: ``Slot`` objects being turned OFF.
        on_slots: ``Slot`` objects being turned ON.
        el_power_mw: Per-module electrolyser power (MW = MWh after 1 hour).
        t_hours: Hours per day (default 24).

    Returns:
        ``(t_hours,)`` float array.  Positive entries mean the move is
        predicted to *add* energy to the battery (charging pressure);
        negative entries mean *withdraw* energy (discharging pressure).
    """
    response = np.zeros(t_hours, dtype=float)
    for slot in off_slots:
        hour = int(getattr(slot, "hour", slot))
        response[hour] -= el_power_mw  # delete EL → less charging → battery may discharge
    for slot in on_slots:
        hour = int(getattr(slot, "hour", slot))
        response[hour] += el_power_mw  # insert EL → more charging → battery may charge
    return response


def compute_terminal_deviation_mwh(
    soc_before: np.ndarray,
    soc_after: np.ndarray,
) -> float:
    """Terminal SOC deviation — violation of the cyclic storage constraint.

    The cyclic constraint requires ``SOC_final == SOC_initial``.  This
    function measures the absolute deviation after a schedule excitation.

    Args:
        soc_before: 24-hour SOC profile before the move.
        soc_after: 24-hour SOC profile after the move is applied.

    Returns:
        Absolute deviation ``|soc_after[-1] − soc_before[-1]|`` in MWh.
        Zero means the move preserves the cyclic constraint.
    """
    s_b = np.asarray(soc_before, dtype=float)
    s_a = np.asarray(soc_after, dtype=float)
    return float(abs(s_a[-1] - s_b[-1]))


def compute_battery_relief(
    metric_pressure: np.ndarray,
    response_field: np.ndarray,
    battery_scale: float = DEFAULT_BATTERY_SCALE,
) -> float:
    """Compute battery relief contribution to move weight.

    Sign convention (frozen, UFS-v1.0.0 section 3.3)::

        battery_relief = − dot(metric.battery_mwh, response.battery_mwh / battery_scale)

    * Negative dot-product → response field opposes metric pressure →
      positive relief → weight increases.
    * If ``battery_scale ≤ 0.0`` the channel is disabled and returns 0.

    Args:
        metric_pressure: 24-hour SOC pressure array (from ``compute_battery_soc_pressure``).
        response_field: 24-hour battery response array (from ``build_battery_response_field``).
        battery_scale: Normalisation scale in MW (default ``P_EL = 5.0``).

    Returns:
        Signed relief value (positive = beneficial, negative = detrimental).
    """
    if battery_scale <= 0.0:
        return 0.0
    m = np.asarray(metric_pressure, dtype=float)
    r = np.asarray(response_field, dtype=float)
    return -float(np.dot(m, r / battery_scale))


# ---------------------------------------------------------------------------
# BatteryChannel — high-level diagnostic class
# ---------------------------------------------------------------------------


@dataclass
class BatteryChannel:
    """Diagnostic battery channel with terminal-boundary awareness.

    Models battery SOC pressure and response for schedule excitations.
    Designed as a conservative diagnostic — it does NOT replace the LP
    repair stage and does NOT pretend EL changes directly determine BESS
    dispatch exactly.

    **Disable modes** (channel becomes a no-op):
        * ``battery_scale = 0.0``
        * ``battery_enabled = False``

    When disabled, ``compute_weight()`` returns 0.0 and
    ``compute_terminal_penalty()`` returns 0.0 regardless of inputs.

    Attributes:
        battery_scale: Normalisation scale (MW).  Use ``P_EL = 5.0`` per spec.
        battery_enabled: Set ``False`` to fully disable.
        soc_min_mwh: Lower SOC bound (MWh).
        soc_max_mwh: Upper SOC bound (MWh).
        el_power_mw: Per-module electrolyser power (MW).
        terminal_penalty_scale: Multiplier on terminal deviation penalty.
            Set to 0.0 to disable terminal penalty independently.
    """

    battery_scale: float = DEFAULT_BATTERY_SCALE
    battery_enabled: bool = True
    soc_min_mwh: float = DEFAULT_SOC_MIN_MWH
    soc_max_mwh: float = DEFAULT_SOC_MAX_MWH
    el_power_mw: float = DEFAULT_EL_POWER_MW
    terminal_penalty_scale: float = DEFAULT_TERMINAL_PENALTY_SCALE

    # -- mutable diagnostics (populated by caller after compute) -----------
    _terminal_deviation_mwh: float = field(default=0.0, init=False, repr=False)
    _soc_min: float = field(default=0.0, init=False, repr=False)
    _soc_max: float = field(default=0.0, init=False, repr=False)
    _soc_mean: float = field(default=0.0, init=False, repr=False)

    # -- disable probe -----------------------------------------------------

    @property
    def is_disabled(self) -> bool:
        """True when the battery channel is fully inactive."""
        return not self.battery_enabled or self.battery_scale <= 0.0

    # -- pressure ----------------------------------------------------------

    def compute_pressure(
        self,
        soc_profile: np.ndarray,
        *,
        low_threshold: float = LOW_SOC_THRESHOLD,
        high_threshold: float = HIGH_SOC_THRESHOLD,
    ) -> np.ndarray:
        """Compute battery SOC pressure (see ``compute_battery_soc_pressure``)."""
        return compute_battery_soc_pressure(
            soc_profile,
            soc_min_mwh=self.soc_min_mwh,
            soc_max_mwh=self.soc_max_mwh,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )

    # -- response ----------------------------------------------------------

    def compute_response(
        self,
        off_slots: tuple[Any, ...] = (),
        on_slots: tuple[Any, ...] = (),
        *,
        t_hours: int = T_HOURS,
    ) -> np.ndarray:
        """Compute approximate battery response field."""
        return build_battery_response_field(
            off_slots=off_slots,
            on_slots=on_slots,
            el_power_mw=self.el_power_mw,
            t_hours=t_hours,
        )

    # -- terminal deviation ------------------------------------------------

    def compute_terminal_deviation(
        self,
        soc_before: np.ndarray,
        soc_after: np.ndarray,
    ) -> float:
        """Compute and store terminal SOC deviation in MWh."""
        dev = compute_terminal_deviation_mwh(soc_before, soc_after)
        self._terminal_deviation_mwh = dev
        return dev

    def compute_terminal_penalty(
        self,
        soc_before: np.ndarray,
        soc_after: np.ndarray,
    ) -> float:
        """Compute terminal deviation penalty (always non-positive).

        Penalty = ``−terminal_penalty_scale × |ΔSOC_final|``.

        When ``terminal_penalty_scale = 0`` or the channel is disabled,
        returns 0.0.
        """
        if self.is_disabled or self.terminal_penalty_scale <= 0.0:
            return 0.0
        dev = compute_terminal_deviation_mwh(soc_before, soc_after)
        self._terminal_deviation_mwh = dev
        return -self.terminal_penalty_scale * dev

    # -- weight ------------------------------------------------------------

    def compute_weight(
        self,
        metric_pressure: np.ndarray,
        response_field: np.ndarray,
    ) -> float:
        """Compute battery relief weight contribution.

        Returns 0.0 when the channel is disabled (``battery_scale ≤ 0``
        or ``battery_enabled=False``).
        """
        if self.is_disabled:
            return 0.0
        return compute_battery_relief(
            metric_pressure,
            response_field,
            battery_scale=self.battery_scale,
        )

    # -- field channel export ----------------------------------------------

    def to_field_channel(self, data: np.ndarray) -> FieldChannel:
        """Wrap a pressure or response array as a ``FieldChannel``.

        Uses the canonical name ``battery_mwh``, unit ``MWh``,
        dimension ``energy``.
        """
        return FieldChannel(
            name="battery_mwh",
            unit=CHANNEL_UNITS.get("battery_mwh", "MWh"),
            dimension=CHANNEL_DIMENSIONS.get("battery_mwh", "energy"),
            data=np.asarray(data, dtype=float),
            sign_convention=DEFAULT_SIGN_CONVENTION,
        )

    # -- diagnostics -------------------------------------------------------

    def diagnostics(self, soc_profile: np.ndarray | None = None) -> dict[str, Any]:
        """Return a diagnostics dict for observability.

        Includes SOC statistics, terminal deviation, and approximation-level
        metadata.  Call after computing at least one move to get the latest
        terminal deviation.
        """
        diag: dict[str, Any] = {
            "soc_min": float(self._soc_min) if self._soc_min else self.soc_min_mwh,
            "soc_max": float(self._soc_max) if self._soc_max else self.soc_max_mwh,
            "soc_mean": float(self._soc_mean) if self._soc_mean else None,
            "terminal_deviation_mwh": float(self._terminal_deviation_mwh),
            "approximation_level": "conservative_diagnostic",
            "battery_scale": self.battery_scale,
            "battery_enabled": self.battery_enabled,
            "terminal_penalty_scale": self.terminal_penalty_scale,
        }
        if soc_profile is not None:
            s = np.asarray(soc_profile, dtype=float)
            diag["soc_min"] = float(np.min(s))
            diag["soc_max"] = float(np.max(s))
            diag["soc_mean"] = float(np.mean(s))
            diag["soc_initial_mwh"] = float(s[0]) if len(s) > 0 else None
            diag["soc_final_mwh"] = float(s[-1]) if len(s) > 0 else None
            self._soc_min = diag["soc_min"]
            self._soc_max = diag["soc_max"]
            self._soc_mean = diag["soc_mean"]
        return diag

    # -- full-move pipeline ------------------------------------------------

    def evaluate_move(
        self,
        *,
        soc_profile: np.ndarray,
        off_slots: tuple[Any, ...] = (),
        on_slots: tuple[Any, ...] = (),
    ) -> dict[str, Any]:
        """Full battery evaluation for one schedule excitation.

        Computes pressure, response, relief weight, terminal deviation, and
        diagnostics in one call.  When disabled, every output is zero/neutral.

        Returns:
            Dict with keys: ``pressure``, ``response``, ``battery_relief``,
            ``terminal_deviation_mwh``, ``terminal_penalty``, ``diagnostics``.
        """
        pressure = self.compute_pressure(soc_profile)
        response = self.compute_response(off_slots=off_slots, on_slots=on_slots)

        if self.is_disabled:
            return {
                "pressure": pressure,
                "response": response,
                "battery_relief": 0.0,
                "terminal_deviation_mwh": 0.0,
                "terminal_penalty": 0.0,
                "diagnostics": self.diagnostics(soc_profile),
            }

        relief = self.compute_weight(pressure, response)

        # Approximate post-move SOC: shift the reference SOC by the response field.
        # This is a crude projection — the LP would give the true post-move SOC.
        soc_after = np.asarray(soc_profile, dtype=float) + response
        # Clamp to physical bounds (projection, not a solve)
        soc_after = np.clip(soc_after, self.soc_min_mwh, self.soc_max_mwh)

        term_dev = compute_terminal_deviation_mwh(soc_profile, soc_after)
        self._terminal_deviation_mwh = term_dev

        term_penalty = 0.0
        if self.terminal_penalty_scale > 0.0:
            term_penalty = -self.terminal_penalty_scale * term_dev

        diag = self.diagnostics(soc_profile)
        diag["terminal_deviation_mwh"] = float(term_dev)
        diag["terminal_penalty"] = float(term_penalty)

        return {
            "pressure": pressure,
            "response": response,
            "battery_relief": float(relief),
            "terminal_deviation_mwh": float(term_dev),
            "terminal_penalty": float(term_penalty),
            "diagnostics": diag,
        }
