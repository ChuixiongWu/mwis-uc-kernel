#!/usr/bin/env python3
"""Unit tests for ahs_ground_truth.py pure utility functions.

Covers:
  - omega_schedule: ramp-up, plateau, ramp-down, beyond T
  - delta_global_schedule: linear sweep endpoints and midpoint
  - delta_local_schedule_plateau: sustained peak, ramp-down
  - delta_local_schedule_triangle: peak timing
  - pattern_from_weights: uniform and range patterns
  - compute_ising_energies: small N=2 system
"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.quantum_kernel.ahs_ground_truth import (
    compute_ising_energies,
    delta_global_schedule,
    delta_local_schedule_plateau,
    delta_local_schedule_triangle,
    omega_schedule,
    pattern_from_weights,
)

# ── Reference defaults from ahs_ground_truth.py ──────────────────────────────
OMEGA_MAX = 8.0e6
DET_START = -7.0e7
DET_END = 9.0e7
DELTA_LOCAL_PEAK = -8.0e7
T_EVOL = 4.0e-6
C6_SI = 5.42e-24


class TestOmegaSchedule(unittest.TestCase):
    """Tests for omega_schedule() — Rabi frequency piecewise-linear profile."""

    def test_ramp_up(self) -> None:
        """t=0 → 0, t=0.05T → omega_max/2, t=0.1T → omega_max."""
        T = T_EVOL
        om = OMEGA_MAX
        self.assertEqual(omega_schedule(0.0, om, T), 0.0)
        self.assertEqual(omega_schedule(0.05 * T, om, T), om / 2.0)
        self.assertEqual(omega_schedule(0.1 * T, om, T), om)

    def test_plateau(self) -> None:
        """t=0.5T (mid-plateau) → omega_max."""
        T = T_EVOL
        om = OMEGA_MAX
        self.assertEqual(omega_schedule(0.5 * T, om, T), om)
        # Just inside plateau start
        self.assertEqual(omega_schedule(0.11 * T, om, T), om)
        # Just inside plateau end
        self.assertEqual(omega_schedule(0.89 * T, om, T), om)

    def test_ramp_down(self) -> None:
        """t=0.95T → omega_max/2, t=T → 0."""
        T = T_EVOL
        om = OMEGA_MAX
        self.assertAlmostEqual(omega_schedule(0.95 * T, om, T), om / 2.0)
        self.assertEqual(omega_schedule(T, om, T), 0.0)

    def test_beyond_T(self) -> None:
        """t > T → 0 (beyond evolution)."""
        T = T_EVOL
        om = OMEGA_MAX
        self.assertEqual(omega_schedule(2.0 * T, om, T), 0.0)
        self.assertEqual(omega_schedule(1.5 * T, om, T), 0.0)

    def test_negative_t(self) -> None:
        """t < 0 → 0 (before evolution)."""
        T = T_EVOL
        om = OMEGA_MAX
        self.assertEqual(omega_schedule(-0.1 * T, om, T), 0.0)
        self.assertEqual(omega_schedule(-1e-9, om, T), 0.0)


class TestDeltaGlobalSchedule(unittest.TestCase):
    """Tests for delta_global_schedule() — linear global detuning sweep."""

    def test_linear_endpoints(self) -> None:
        """t=0 → det_start, t=T → det_end."""
        T = T_EVOL
        ds = DET_START
        de = DET_END
        self.assertEqual(delta_global_schedule(0.0, ds, de, T), ds)
        self.assertEqual(delta_global_schedule(T, ds, de, T), de)

    def test_midpoint(self) -> None:
        """t=T/2 → midpoint of sweep range."""
        T = T_EVOL
        ds = DET_START
        de = DET_END
        mid_expected = ds + (de - ds) / 2.0
        self.assertEqual(delta_global_schedule(T / 2.0, ds, de, T), mid_expected)

    def test_linear_progression(self) -> None:
        """Verify linearity at quarter and three-quarter points."""
        T = T_EVOL
        ds = DET_START
        de = DET_END
        span = de - ds
        self.assertAlmostEqual(
            delta_global_schedule(0.25 * T, ds, de, T),
            ds + 0.25 * span,
        )
        self.assertAlmostEqual(
            delta_global_schedule(0.75 * T, ds, de, T),
            ds + 0.75 * span,
        )


class TestDeltaLocalSchedulePlateau(unittest.TestCase):
    """Tests for delta_local_schedule_plateau() — sustained peak then ramp to 0."""

    def test_sustained_peak(self) -> None:
        """t ≤ 0.7T → delta_local_peak (sustained)."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_plateau(0.0, dlp, T), dlp)
        self.assertEqual(delta_local_schedule_plateau(0.5 * T, dlp, T), dlp)
        self.assertEqual(delta_local_schedule_plateau(0.7 * T, dlp, T), dlp)

    def test_ramp_down(self) -> None:
        """t=0.85T → partial value during ramp-down toward 0."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        t_sustain = 0.7 * T
        # At t=0.85T: fraction = (T - 0.85T) / (T - 0.7T) = 0.15/0.3 = 0.5
        expected = dlp * 0.5
        result = delta_local_schedule_plateau(0.85 * T, dlp, T)
        self.assertAlmostEqual(result, expected)

    def test_ramp_to_zero_at_T(self) -> None:
        """t=T → 0."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_plateau(T, dlp, T), 0.0)

    def test_beyond_T(self) -> None:
        """t > T → 0."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_plateau(2.0 * T, dlp, T), 0.0)

    def test_custom_t_sustain(self) -> None:
        """Custom t_sustain shifts the plateau end."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        custom_sustain = 0.5 * T
        # At t=0.6T > custom sustain: (T - 0.6T) / (T - 0.5T) = 0.4/0.5 = 0.8
        expected = dlp * 0.8
        result = delta_local_schedule_plateau(
            0.6 * T, dlp, T, t_sustain=custom_sustain,
        )
        self.assertAlmostEqual(result, expected)


class TestDeltaLocalScheduleTriangle(unittest.TestCase):
    """Tests for delta_local_schedule_triangle() — triangular local detuning."""

    def test_peak_at_mid(self) -> None:
        """t=0.5T → delta_local_peak."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_triangle(0.5 * T, dlp, T), dlp)

    def test_ramp_up(self) -> None:
        """t=0.25T → delta_local_peak / 2."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_triangle(0.25 * T, dlp, T), dlp / 2.0)

    def test_ramp_down(self) -> None:
        """t=0.75T → delta_local_peak / 2."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertAlmostEqual(
            delta_local_schedule_triangle(0.75 * T, dlp, T),
            dlp / 2.0,
        )

    def test_zero_at_ends(self) -> None:
        """t=0 → 0, t=T → 0."""
        T = T_EVOL
        dlp = DELTA_LOCAL_PEAK
        self.assertEqual(delta_local_schedule_triangle(0.0, dlp, T), 0.0)
        self.assertEqual(delta_local_schedule_triangle(T, dlp, T), 0.0)


class TestPatternFromWeights(unittest.TestCase):
    """Tests for pattern_from_weights() — weight-to-detuning-coefficient mapping."""

    def test_uniform_weights(self) -> None:
        """All equal weights → all 0.5 coefficients."""
        w = np.array([5.0, 5.0, 5.0])
        result = pattern_from_weights(w)
        np.testing.assert_array_equal(result, np.full(3, 0.5))

        # Single element
        w2 = np.array([42.0])
        result2 = pattern_from_weights(w2)
        np.testing.assert_array_equal(result2, np.full(1, 0.5))

    def test_range_mapping(self) -> None:
        """min → 1.0, max → 0.0, mid → ~0.5."""
        w = np.array([1.0, 2.0, 3.0, 4.0])
        result = pattern_from_weights(w)
        # w_max=4.0, w_min=1.0
        # h_k = (4.0 - w_k) / (4.0 - 1.0)
        expected = np.array([
            (4.0 - 1.0) / 3.0,  # = 1.0
            (4.0 - 2.0) / 3.0,  # = 2/3
            (4.0 - 3.0) / 3.0,  # = 1/3
            (4.0 - 4.0) / 3.0,  # = 0.0
        ])
        np.testing.assert_array_almost_equal(result, expected)

    def test_clipped_to_0_1(self) -> None:
        """Output is always within [0, 1]."""
        w = np.array([-100.0, 0.0, 100.0])
        result = pattern_from_weights(w)
        # w_min = -100, w_max = 100
        # h_0 = (100 - (-100)) / 200 = 1.0
        # h_1 = (100 - 0) / 200 = 0.5
        # h_2 = (100 - 100) / 200 = 0.0
        expected = np.array([1.0, 0.5, 0.0])
        np.testing.assert_array_almost_equal(result, expected)
        # All values must be in [0, 1]
        self.assertTrue(np.all(result >= 0.0))
        self.assertTrue(np.all(result <= 1.0))

    def test_output_shape(self) -> None:
        """Output has same length as input."""
        w = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result = pattern_from_weights(w)
        self.assertEqual(len(result), 5)

    def test_monotonic(self) -> None:
        """Higher weight → lower coefficient (monotonic decreasing)."""
        w = np.array([1.0, 5.0, 3.0, 8.0, 2.0])
        result = pattern_from_weights(w)
        # Verify: if w_i > w_j then coefficient_i <= coefficient_j
        for i in range(len(w)):
            for j in range(len(w)):
                if w[i] > w[j]:
                    self.assertLessEqual(
                        result[i], result[j],
                        f"weight[{i}]={w[i]} > weight[{j}]={w[j]} but "
                        f"coeff[{i}]={result[i]} > coeff[{j}]={result[j]}",
                    )


class TestComputeIsingEnergies(unittest.TestCase):
    """Tests for compute_ising_energies() — exact Ising eigenvalue computation."""

    def test_output_shape(self) -> None:
        """N atoms → 2^N energies."""
        for N in [1, 2, 3, 4]:
            positions = np.zeros((N, 2), dtype=float)
            # Place atoms far apart to avoid interaction
            for i in range(N):
                positions[i, 0] = float(i) * 1e-3  # 1 mm apart
            site_coeffs = np.ones(N, dtype=float) * 0.5
            energies = compute_ising_energies(
                positions, site_coeffs,
                dg=DET_START, dl=DELTA_LOCAL_PEAK,
            )
            self.assertEqual(len(energies), 1 << N)
            self.assertEqual(energies.dtype, np.float64)

    def test_energies_are_real_finite(self) -> None:
        """All energies are real and finite."""
        positions = np.array([[0.0, 0.0], [1e-6, 0.0]], dtype=float)
        site_coeffs = np.array([0.2, 0.8], dtype=float)
        energies = compute_ising_energies(
            positions, site_coeffs,
            dg=DET_START, dl=DELTA_LOCAL_PEAK,
        )
        self.assertTrue(np.all(np.isfinite(energies)))
        self.assertTrue(np.all(np.isreal(energies)))

    def test_all_zeros_state_energy(self) -> None:
        """|00…0⟩ state has zero energy (no bits set, no interaction)."""
        positions = np.array([[0.0, 0.0], [1e-6, 0.0]], dtype=float)
        site_coeffs = np.array([0.2, 0.8], dtype=float)
        energies = compute_ising_energies(
            positions, site_coeffs,
            dg=DET_START, dl=DELTA_LOCAL_PEAK,
        )
        # State 0 = |00⟩ should have E=0 (linear sum includes a_i only when bit=1)
        self.assertEqual(energies[0], 0.0)

    def test_ordering_no_interaction(self) -> None:
        """With far-apart atoms (V≈0), energies are just sum of single-bit terms."""
        N = 2
        positions = np.array([[0.0, 0.0], [1e-3, 0.0]], dtype=float)
        site_coeffs = np.array([0.3, 0.7], dtype=float)
        energies = compute_ising_energies(
            positions, site_coeffs,
            dg=DET_START, dl=DELTA_LOCAL_PEAK,
        )
        a0 = -(DET_START + DELTA_LOCAL_PEAK * 0.3)
        a1 = -(DET_START + DELTA_LOCAL_PEAK * 0.7)
        # MSB ordering for N=2: index 1=01→a1, index 2=10→a0
        self.assertAlmostEqual(energies[1], a1)
        self.assertAlmostEqual(energies[2], a0)
        # |11⟩ = a0+a1 + tiny V (≈5e-6 at 1mm) — interaction negligible
        v_interact = C6_SI / (1e-3) ** 6  # ≈ 5.42e-6
        self.assertAlmostEqual(energies[3], a0 + a1 + v_interact)

    def test_strong_interaction_suppresses_doubly_excited(self) -> None:
        """At close range, the |11⟩ state energy is dominated by V_ij > 0."""
        # 1 µm separation → strong C6/r^6
        positions = np.array([[0.0, 0.0], [1e-6, 0.0]], dtype=float)
        site_coeffs = np.array([0.5, 0.5], dtype=float)
        energies = compute_ising_energies(
            positions, site_coeffs,
            dg=DET_START, dl=DELTA_LOCAL_PEAK,
        )
        # |11⟩ should be highest energy (strong positive interaction)
        sorted_energies = np.sort(energies)
        self.assertEqual(energies[3], sorted_energies[-1],
                         "|11⟩ should be the highest-energy state")
        # |00⟩ should be lowest (zero energy, no bits set)
        self.assertEqual(energies[0], sorted_energies[0],
                         "|00⟩ should be the ground state")

    def test_single_atom_degenerate(self) -> None:
        """N=1: two states, energies determined by single-bit term only."""
        positions = np.array([[0.0, 0.0]], dtype=float)
        site_coeffs = np.array([0.5], dtype=float)
        energies = compute_ising_energies(
            positions, site_coeffs,
            dg=DET_START, dl=DELTA_LOCAL_PEAK,
        )
        self.assertEqual(len(energies), 2)
        # |0⟩: E = 0
        self.assertEqual(energies[0], 0.0)
        # |1⟩: E = a_0 = -(dg + dl * 0.5)
        a0 = -(DET_START + DELTA_LOCAL_PEAK * 0.5)
        self.assertAlmostEqual(energies[1], a0)


if __name__ == "__main__":
    unittest.main()
