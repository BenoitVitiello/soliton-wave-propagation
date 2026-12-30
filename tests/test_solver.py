"""Analytical checks for the optical pulse solver."""

import unittest
import numpy as np

from soliton_tipe import (
    Sampling,
    Fiber,
    propagate,
    spectrum,
    from_spectrum,
    pulse_energy_j,
    gaussian_pulse,
    sech_pulse,
    gaussian_dispersion_exact,
    soliton_exact,
    instantaneous_frequency_hz,
)


def relative_l2(actual, expected):
    return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.grid = Sampling(1024, 40.0 / 1024)
        self.field = gaussian_pulse(self.grid, 1, 1)

    def solve(self, fiber, steps=64, field=None):
        field = self.field if field is None else field
        return propagate(field, self.grid, fiber, steps, save_every=steps).fields[-1]

    def test_fourier_roundtrip_parseval_and_batch_axes(self):
        rng = np.random.default_rng(123)
        for points in (255, 256):
            with self.subTest(points=points):
                grid = Sampling(points, 0.03)
                fields = rng.normal(size=(2, 3, points)) + 1j * rng.normal(
                    size=(2, 3, points)
                )
                transformed = spectrum(fields, grid)
                self.assertEqual(transformed.shape, fields.shape)
                self.assertLess(
                    relative_l2(from_spectrum(transformed, grid), fields), 1e-13
                )
                df = 1 / (points * grid.dt_s)
                np.testing.assert_allclose(
                    df * np.sum(abs(transformed) ** 2, axis=-1),
                    pulse_energy_j(fields, grid),
                    rtol=1e-13,
                )
                for index in np.ndindex(fields.shape[:-1]):
                    np.testing.assert_allclose(
                        transformed[index], spectrum(fields[index], grid), atol=1e-13
                    )

    def test_optical_fft_peak_and_chirp_have_the_same_signed_frequency(self):
        for bin_number in (-37, 23):
            with self.subTest(bin_number=bin_number):
                f0 = bin_number / (self.grid.points * self.grid.dt_s)
                tone = np.exp(-2j * np.pi * f0 * self.grid.times_s)
                optical = spectrum(tone, self.grid)
                peak = np.argmax(abs(optical))
                self.assertAlmostEqual(self.grid.frequencies_hz[peak], f0, places=12)
                self.assertAlmostEqual(
                    abs(optical[peak]), self.grid.points * self.grid.dt_s, places=11
                )
                instantaneous = instantaneous_frequency_hz(tone, self.grid)
                np.testing.assert_allclose(instantaneous[1:-1], f0, atol=2e-13)
                self.assertTrue(np.isnan(instantaneous[[0, -1]]).all())

    def test_chirped_gaussian_matches_analytic_spectrum_and_frequency(self):
        t0, power, chirp, f0 = 1.3, 2.0, 1.0, 0.35
        field = gaussian_pulse(self.grid, t0, power, chirp=chirp, frequency_shift_hz=f0)
        detuning = self.grid.frequencies_hz - f0
        exact_spectrum = (
            np.sqrt(power)
            * t0
            * np.sqrt(2 * np.pi / (1 + 1j * chirp))
            * np.exp(-2 * np.pi**2 * t0**2 * detuning**2 / (1 + 1j * chirp))
        )
        self.assertLess(relative_l2(spectrum(field, self.grid), exact_spectrum), 1e-12)
        instantaneous = instantaneous_frequency_hz(field, self.grid)
        expected = f0 + chirp * self.grid.times_s / (2 * np.pi * t0**2)
        mask = np.isfinite(instantaneous)
        self.assertGreater(mask.sum(), 100)
        np.testing.assert_allclose(instantaneous[mask], expected[mask], atol=2e-13)
        self.assertAlmostEqual(
            pulse_energy_j(field, self.grid), power * t0 * np.sqrt(np.pi), places=11
        )

    def test_chirp_masks_weak_samples_and_neighbours_without_crossing_gaps(self):
        f0 = 0.2
        field = np.exp(-2j * np.pi * f0 * self.grid.times_s)
        field[300:330] = 0
        field[800:] = 1e-5
        fields = np.stack([field, np.zeros_like(field), field * 0.001])
        result = instantaneous_frequency_hz(fields, self.grid, power_threshold=1e-3)
        self.assertEqual(result.shape, fields.shape)
        self.assertTrue(np.isnan(result[1]).all())
        self.assertTrue(np.isnan(result[0, 299:331]).all())
        self.assertTrue(np.isnan(result[0, 799:]).all())
        valid = np.isfinite(result[0])
        np.testing.assert_allclose(result[0, valid], f0, atol=2e-13)
        np.testing.assert_allclose(result[2], result[0], equal_nan=True, atol=2e-13)

    def test_losses_match_exact_complex_field(self):
        fiber = Fiber(2.0, 0.0, 0.0, 1.5)
        exact = self.field * np.exp(-fiber.power_loss_per_m * fiber.length_m / 2)
        self.assertLess(relative_l2(self.solve(fiber), exact), 1e-11)

    def test_kerr_matches_exact_phase_and_keeps_power(self):
        fiber = Fiber(2.0, 0.0, 0.7)
        field = gaussian_pulse(self.grid, 1, 1, chirp=1)
        exact = field * np.exp(
            1j * fiber.gamma_per_w_m * fiber.length_m * abs(field) ** 2
        )
        actual = self.solve(fiber, field=field)
        self.assertLess(relative_l2(actual, exact), 1e-11)
        self.assertLess(relative_l2(abs(actual) ** 2, abs(field) ** 2), 1e-11)

    def test_dispersion_matches_closed_form_with_chirp_and_both_signs(self):
        for beta in (-0.4, 0.4):
            for chirp in (0.0, 1.0):
                with self.subTest(beta2=beta, chirp=chirp):
                    fiber = Fiber(2.0, beta, 0.0)
                    field = gaussian_pulse(self.grid, 1, 1, chirp=chirp)
                    q0 = 1 / (1 + 1j * chirp)
                    q = q0 - 1j * beta * fiber.length_m
                    exact = np.sqrt(q0 / q) * np.exp(-(self.grid.times_s**2) / (2 * q))
                    self.assertLess(
                        relative_l2(self.solve(fiber, field=field), exact), 1e-11
                    )
                    reference = gaussian_dispersion_exact(
                        self.grid, 1, 1, chirp, beta, 2
                    )
                    self.assertLess(relative_l2(reference, exact), 1e-14)

    def test_gaussian_reference_at_zero_distance_matches_input(self):
        for chirp in (-1, 0, 1):
            actual = gaussian_dispersion_exact(self.grid, 1.2, 0.7, chirp, 0.4, 0)
            expected = gaussian_pulse(self.grid, 1.2, 0.7, chirp=chirp)
            self.assertLess(relative_l2(actual, expected), 1e-14)

    def test_fundamental_soliton_accuracy_and_first_order_convergence(self):
        initial = sech_pulse(self.grid, 1, 1)
        fiber = Fiber(3 * np.pi / 4, -1.0, 1.0)
        exact = initial * np.exp(1j * fiber.length_m / 2)
        errors = []
        for steps in (64, 128, 256, 512):
            actual = self.solve(fiber, steps=steps, field=initial)
            errors.append(relative_l2(actual, exact))
            self.assertLess(
                abs(
                    pulse_energy_j(actual, self.grid)
                    / pulse_energy_j(initial, self.grid)
                    - 1
                ),
                1e-10,
            )
        for previous, current in zip(errors, errors[1:]):
            self.assertGreater(previous / current, 1.8)
            self.assertLess(previous / current, 2.2)
        self.assertLess(errors[-1], 0.0015)
        self.assertLess(relative_l2(abs(actual) ** 2, abs(exact) ** 2), 0.0008)

    def test_soliton_reference_batch_and_domain(self):
        fiber = Fiber(2, -0.4, 0.7)
        t0 = 1.2
        power = 0.4 / (0.7 * t0**2)
        distances = np.array([0, 0.5, 2])
        reference = soliton_exact(self.grid, t0, fiber, distances)
        expected = (
            np.sqrt(power)
            / np.cosh(self.grid.times_s / t0)
            * np.exp(1j * 0.7 * power * distances[:, None] / 2)
        )
        np.testing.assert_allclose(reference, expected, atol=1e-15)
        np.testing.assert_array_equal(
            soliton_exact(self.grid, t0, fiber, 2), reference[-1]
        )
        for invalid in (
            Fiber(2, 0.4, 0.7),
            Fiber(2, -0.4, 0),
            Fiber(2, -0.4, 0.7, 0.1),
        ):
            with self.assertRaises(ValueError):
                soliton_exact(self.grid, t0, invalid, 1)

    def test_input_preserved_sparse_snapshots_match_dense_and_endpoint(self):
        before = self.field.copy()
        fiber = Fiber(2, 0.4, 0.7)
        sparse = propagate(self.field, self.grid, fiber, 17, save_every=6)
        dense = propagate(self.field, self.grid, fiber, 17)
        np.testing.assert_array_equal(self.field, before)
        self.assertEqual(sparse.fields.shape, (4, self.grid.points))
        np.testing.assert_array_equal(sparse.fields, dense.fields[[0, 6, 12, 17]])
        np.testing.assert_allclose(
            sparse.positions_m, np.array([0, 6, 12, 17]) * 2 / 17
        )
        endpoints = propagate(self.field, self.grid, fiber, 17, save_every=99)
        np.testing.assert_array_equal(endpoints.fields, dense.fields[[0, -1]])

    def test_combined_case_energy_matches_attenuation_at_every_snapshot(self):
        fiber = Fiber(2, 0.4, 0.7, 1.5)
        result = propagate(self.field, self.grid, fiber, 64, save_every=7)
        expected = pulse_energy_j(self.field, self.grid) * np.exp(
            -fiber.power_loss_per_m * result.positions_m
        )
        np.testing.assert_allclose(
            pulse_energy_j(result.fields, self.grid), expected, rtol=1e-11
        )

    def test_grid_window_and_pulse_parameters_remain_independent(self):
        coarse = Sampling(512, 0.1)
        fine = Sampling(1024, 0.05)
        np.testing.assert_array_equal(coarse.times_s, fine.times_s[::2])
        self.assertAlmostEqual(
            coarse.times_s[-1] - coarse.times_s[0] + coarse.dt_s, 51.2
        )
        self.assertEqual(coarse.times_s[coarse.points // 2], 0)
        a = gaussian_pulse(coarse, 1.2, 0.7, chirp=1, offset_s=0.5)
        b = gaussian_pulse(fine, 1.2, 0.7, chirp=1, offset_s=0.5)
        np.testing.assert_array_equal(a, b[::2])
        self.assertLess(max(abs(a[0]), abs(a[-1])) / max(abs(a)), 1e-50)
        self.assertAlmostEqual(
            pulse_energy_j(a, coarse), pulse_energy_j(b, fine), places=12
        )

    def test_high_order_pulse_tails_and_zero_input(self):
        pulse = gaussian_pulse(self.grid, 1, 1, chirp=1, order=200)
        self.assertTrue(np.isfinite(pulse).all())
        zeros = gaussian_pulse(self.grid, 1, 0)
        self.assertEqual(pulse_energy_j(zeros, self.grid), 0)
        result = self.solve(Fiber(1, 0.4, 0.7), field=zeros)
        np.testing.assert_array_equal(result, zeros)

    def test_invalid_inputs_are_rejected(self):
        for points, dt in (
            (1024, 0),
            (False, 1),
            (1024, np.nan),
            (8.0, 1),
            (1024, "x"),
        ):
            with self.assertRaises(ValueError):
                Sampling(points, dt)
        with self.assertRaises(ValueError):
            Fiber(1, 0, 0, -1)
        with self.assertRaises(ValueError):
            Fiber(1, np.inf, 0)
        for invalid in (
            self.field[:-1],
            np.full(1024, np.nan),
            np.stack([self.field, self.field]),
        ):
            with self.assertRaises(ValueError):
                propagate(invalid, self.grid, Fiber(1, 0, 0), 8)
        for steps in (0, 3.5, True):
            with self.assertRaises(ValueError):
                propagate(self.field, self.grid, Fiber(1, 0, 0), steps)
        with self.assertRaises(ValueError):
            gaussian_pulse(self.grid, 0, 1)
        with self.assertRaises(ValueError):
            gaussian_pulse(self.grid, 1, -1)
        with self.assertRaises(ValueError):
            gaussian_pulse(self.grid, 1, 1, order=1.5)
        with self.assertRaises(ValueError):
            gaussian_pulse(self.grid, 1, 1, frequency_shift_hz=0.5 / self.grid.dt_s)
        with self.assertRaises(ValueError):
            instantaneous_frequency_hz(self.field, self.grid, power_threshold=1)
        with self.assertRaises(ValueError):
            soliton_exact(self.grid, 1, Fiber(2, -1, 1), -1)


if __name__ == "__main__":
    unittest.main()
