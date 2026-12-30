"""Check the plotted widths against the moments of a sech pulse."""

from pathlib import Path
import tempfile
import unittest

import matplotlib
import numpy as np

from soliton_tipe.comparison import compare
from soliton_tipe.scenarios import load_config


class ComparisonTests(unittest.TestCase):
    def test_pulse_width_along_the_fiber(self):
        matplotlib.use("Agg")
        config = load_config(Path(__file__).resolve().parents[1] / "configs/tipe.json")
        p = config["soliton"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            summary = compare(config, output)
            self.assertTrue((output / "comparison.png").is_file())
            z_km, linear, soliton = np.loadtxt(
                output / "widths.csv", delimiter=",", skiprows=1, unpack=True
            )
        # For an unchirped sech pulse the initial time-frequency covariance is zero.
        t0 = p["t0_s"]
        sigma0 = np.pi * t0 / np.sqrt(12)
        sigma_omega = 1 / (np.sqrt(3) * t0)
        expected = np.hypot(sigma0, p["beta2_s2_per_m"] * z_km * 1000 * sigma_omega)
        np.testing.assert_allclose(linear, expected * 1e12, rtol=1e-7)
        np.testing.assert_allclose(soliton, sigma0 * 1e12, rtol=1e-3)
        self.assertAlmostEqual(summary["linear_width_ps"], linear[-1])
        self.assertAlmostEqual(summary["soliton_width_ps"], soliton[-1])
        self.assertLess(summary["relative_l2_field_error"], 0.001)
