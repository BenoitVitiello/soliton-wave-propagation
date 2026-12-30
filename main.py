"""Run the soliton comparison or the full set of optical simulations."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

from soliton_tipe.comparison import compare
from soliton_tipe.figures import FigureWriter
from soliton_tipe.scenarios import generate_optics, load_config


ROOT = Path(__file__).resolve().parent


def _quality_checks(metrics):
    checks = {}
    for name in ("loss_only", "dispersion_only", "kerr_only"):
        checks[f"{name}: analytical complex field"] = (
            metrics[name]["relative_l2_complex_field"] < 1e-8
        )
    checks["Gaussian analytical Fourier transform"] = (
        metrics["input"]["relative_l2_complex_spectrum"] < 1e-8
    )
    checks["N=1 complex-field error < 0.005"] = (
        metrics["soliton"]["relative_l2_complex_field"] < 0.005
    )
    checks["Gaussian refined-reference difference < 0.01"] = (
        metrics["gaussian"]["relative_l2_vs_reference"] < 0.01
    )
    for name in ("gaussian", "soliton"):
        m = metrics[name]
        checks[f"{name}: energy vs expected loss"] = (
            m["max_relative_energy_error_vs_exact_loss"] < 1e-8
        )
        checks[f"{name}: temporal boundary fraction"] = (
            m["max_energy_fraction_in_outer_10_percent_time"] < 1e-5
        )
        checks[f"{name}: near-Nyquist fraction"] = (
            m["max_energy_fraction_above_80_percent_nyquist"] < 1e-5
        )
        checks[f"{name}: fixed-window dt refinement"] = (
            m["grid_sensitivity"]["relative_l2_vs_halved_dt_fixed_window"] < 1e-3
        )
        checks[f"{name}: fixed-dt window refinement"] = (
            m["grid_sensitivity"]["relative_l2_vs_doubled_window_fixed_dt"] < 1e-3
        )
        errors = [v["relative_l2_complex_field"] for v in m["convergence"]]
        checks[f"{name}: decreasing propagation-step errors"] = all(
            b < a for a, b in zip(errors, errors[1:])
        )
    return checks


def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tipe.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also run the Gaussian pulse, isolated effects and convergence checks.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = compare(config, args.output)
    print(f"Fiber length: {summary['distance_km']:.4f} km")
    print(f"Input RMS width: {summary['input_width_ps']:.4f} ps")
    for key, label in [("linear", "Dispersion only"), ("soliton", "Dispersion + Kerr")]:
        width = summary[f"{key}_width_ps"]
        print(f"{label}: {width:.4f} ps ({width / summary['input_width_ps'] - 1:+.3%})")
    print(f"Soliton relative L2 field error: {summary['relative_l2_field_error']:.4%}")
    print(f"Saved {args.output / 'comparison.png'}")
    if not args.full:
        return 0

    writer = FigureWriter(args.output)
    metrics = generate_optics(writer, config)
    checks = _quality_checks(metrics)
    results = {
        "configuration": config,
        "comparison": summary,
        "metrics": metrics,
        "checks": checks,
        "figures": writer.entries,
    }
    (args.output / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(writer.entries)} more figures in {writer.figure_dir}")
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        print("Failed checks: " + ", ".join(failed), file=sys.stderr)
        return 1
    print(f"All {len(checks)} numerical checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
