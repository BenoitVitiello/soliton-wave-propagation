"""Optical simulations and figures using the supplied pulse and fiber parameters."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .core import (
    Sampling,
    Fiber,
    propagate,
    spectrum,
    from_spectrum,
    gaussian_pulse,
    sech_pulse,
    gaussian_dispersion_exact,
    soliton_exact,
    instantaneous_frequency_hz,
)
from .figures import (
    BLUE,
    ORANGE,
    INK,
    FigureWriter,
    propagation_figures,
    isolated_figure,
    convergence_figure,
)


def relative_l2(actual, expected):
    denominator = np.linalg.norm(expected)
    if denominator == 0:
        raise ValueError("relative error needs a nonzero reference")
    return float(np.linalg.norm(actual - expected) / denominator)


def load_config(path):
    config = json.loads(Path(path).read_text())
    for name in ("gaussian", "soliton", "isolated", "display"):
        if name not in config or not isinstance(config[name], dict):
            raise ValueError(f"missing configuration object: {name}")
    for name in ("gaussian", "soliton"):
        if config[name]["points"] % 2:
            raise ValueError(
                "the fixed-grid sensitivity checks require an even point count"
            )
        counts = config[name]["convergence_steps"]
        if (
            len(counts) < 3
            or any(
                isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in counts
            )
            or counts != sorted(set(counts))
        ):
            raise ValueError(
                "convergence_steps must contain at least three increasing positive integers"
            )
    if config["gaussian"]["reference_steps"] <= max(
        config["gaussian"]["convergence_steps"]
    ):
        raise ValueError(
            "the Gaussian reference must have more steps than every compared run"
        )
    return config


def parameters(config, name):
    p = config[name]
    grid = Sampling(p["points"], p["dt_s"])
    if name == "soliton":
        beta, gamma = p["beta2_s2_per_m"], p["gamma_per_w_m"]
        if beta >= 0 or gamma <= 0 or p["loss_db_per_m"] != 0:
            raise ValueError("N=1 case requires beta2 < 0, gamma > 0 and zero loss")
        peak = abs(beta) / (gamma * p["t0_s"] ** 2)
        length = p["length_dispersion_units"] * p["t0_s"] ** 2 / abs(beta)
        initial = sech_pulse(grid, p["t0_s"], peak)
    else:
        peak = p["peak_power_w"]
        length = p["length_m"]
        initial = gaussian_pulse(grid, p["t0_s"], peak, p["chirp"])
    fiber = Fiber(length, p["beta2_s2_per_m"], p["gamma_per_w_m"], p["loss_db_per_m"])
    return (
        grid,
        fiber,
        initial,
        {
            "sampling": asdict(grid),
            "fiber": asdict(fiber),
            "t0_s": p["t0_s"],
            "peak_power_w": peak,
            "chirp": p.get("chirp", 0.0),
            "steps": p["steps"],
            "save_every": p["save_every"],
            "soliton_order_squared": float(
                fiber.gamma_per_w_m * peak * p["t0_s"] ** 2 / abs(fiber.beta2_s2_per_m)
            ),
        },
    )


def rms_width_s(times_s, power):
    """Power-weighted standard deviation of time at each saved distance."""
    energy = power.sum(axis=-1, keepdims=True)
    center = (power * times_s).sum(axis=-1, keepdims=True) / energy
    return np.sqrt((power * (times_s - center) ** 2).sum(axis=-1) / energy[..., 0])


def diagnostics(result, grid, fiber):
    power = np.abs(result.fields) ** 2
    energies = grid.dt_s * np.sum(power, axis=-1)
    expected = energies[0] * np.exp(-fiber.power_loss_per_m * result.positions_m)
    spectral = np.abs(spectrum(result.fields, grid)) ** 2
    temporal_edge = np.abs(grid.times_s) >= 0.9 * (grid.points * grid.dt_s / 2)
    spectral_edge = np.abs(grid.frequencies_hz) >= 0.8 / (2 * grid.dt_s)
    rms = rms_width_s(grid.times_s, power)
    return {
        "input_energy_j": float(energies[0]),
        "output_energy_j": float(energies[-1]),
        "max_relative_energy_error_vs_exact_loss": float(
            np.max(np.abs(energies / expected - 1))
        ),
        "max_energy_fraction_in_outer_10_percent_time": float(
            np.max(np.sum(power[:, temporal_edge], axis=-1) / np.sum(power, axis=-1))
        ),
        "max_energy_fraction_above_80_percent_nyquist": float(
            np.max(
                np.sum(spectral[:, spectral_edge], axis=-1) / np.sum(spectral, axis=-1)
            )
        ),
        "input_rms_width_s": float(rms[0]),
        "output_rms_width_s": float(rms[-1]),
        "input_peak_power_w": float(power[0].max()),
        "output_peak_power_w": float(power[-1].max()),
        "scope": "Diagnostics cover the saved snapshots only.",
    }


def numerical_grid_checks(config, name, grid, fiber, initial, final):
    """One doubled-window and one halved-dt comparison at fixed dz.

    These checks are a finite sensitivity study, not an arbitrary-parameter
    convergence theorem. Centered grids make the sample correspondence exact.
    """
    p = config[name]
    finer = Sampling(grid.points * 2, grid.dt_s / 2)
    wider = Sampling(grid.points * 2, grid.dt_s)
    peak = float(abs(initial[grid.points // 2]) ** 2)

    def new_field(g):
        return (
            sech_pulse(g, p["t0_s"], peak)
            if name == "soliton"
            else gaussian_pulse(g, p["t0_s"], peak, p["chirp"])
        )

    fine_result = propagate(
        new_field(finer), finer, fiber, p["steps"], p["steps"]
    ).fields[-1]
    wide_result = propagate(
        new_field(wider), wider, fiber, p["steps"], p["steps"]
    ).fields[-1]
    start = grid.points // 2
    return {
        "relative_l2_vs_halved_dt_fixed_window": relative_l2(final, fine_result[::2]),
        "relative_l2_vs_doubled_window_fixed_dt": relative_l2(
            final, wide_result[start : start + grid.points]
        ),
        "sampling_fine": asdict(finer),
        "sampling_wide": asdict(wider),
        "steps_fixed": p["steps"],
    }


def input_figures(writer, grid, t0, peak, chirp):
    initial = gaussian_pulse(grid, t0, peak, chirp)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    index = np.arange(grid.points)
    ax.plot(
        index,
        np.fft.fftfreq(grid.points, grid.dt_s) * 1e-9,
        color=ORANGE,
        ls="--",
        label="Original order",
    )
    ax.plot(index, grid.frequencies_hz * 1e-9, color=BLUE, label="Centered order")
    ax.set(
        xlabel="Array index",
        ylabel="Frequency [GHz]",
        title="FFT frequency grid",
    )
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    writer.save(
        fig,
        "fft_grid",
        "FFT frequencies in their original and centered order.",
        "input",
    )
    np.savetxt(
        writer.data_dir / "fft_grid.csv",
        np.column_stack(
            (index, np.fft.fftfreq(grid.points, grid.dt_s), grid.frequencies_hz)
        ),
        delimiter=",",
        header="index,raw_frequency_hz,centered_frequency_hz",
        comments="",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    mask = np.abs(grid.times_s) < 4 * t0
    numeric = instantaneous_frequency_hz(initial, grid)
    expected = chirp * grid.times_s / (2 * np.pi * t0**2)
    axes[0].plot(grid.times_s[mask] * 1e12, np.abs(initial[mask]) ** 2, color=BLUE)
    axes[0].set(
        xlabel="Retarded time [ps]",
        ylabel="Power [W]",
        title="Chirped Gaussian input pulse",
    )
    axes[0].set_ylim(bottom=0)
    valid = mask & np.isfinite(numeric)
    axes[1].plot(
        grid.times_s[valid] * 1e12,
        expected[valid] * 1e-9,
        color=INK,
        ls=":",
        lw=2.5,
        label="Exact",
    )
    axes[1].plot(
        grid.times_s[valid] * 1e12,
        numeric[valid] * 1e-9,
        color=ORANGE,
        ls="--",
        label="From the numerical phase",
    )
    axes[1].set(
        xlabel="Retarded time [ps]",
        ylabel="Frequency offset [GHz]",
        title="Input chirp",
    )
    for ax in axes:
        ax.grid(alpha=0.18)
    axes[1].legend(frameon=False)
    writer.save(
        fig,
        "gaussian_input",
        "Gaussian pulse power and input chirp compared with the formula C T/(2π T₀²).",
        "input",
    )
    # Closed continuous transform; independent of spectrum()/from_spectrum().
    a = 1 + 1j * chirp
    exact = (
        np.sqrt(peak)
        * np.sqrt(2 * np.pi)
        * t0
        / np.sqrt(a)
        * np.exp(-2 * np.pi**2 * t0**2 * grid.frequencies_hz**2 / a)
    )
    transformed = spectrum(initial, grid)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    mask = np.abs(grid.frequencies_hz) < 5 * np.sqrt(1 + chirp**2) / (2 * np.pi * t0)
    ax.plot(
        grid.frequencies_hz[mask] * 1e-9,
        np.abs(exact[mask]) ** 2 * 1e21,
        color=INK,
        ls=":",
        lw=2.5,
        label="Exact transform",
    )
    ax.plot(
        grid.frequencies_hz[mask] * 1e-9,
        np.abs(transformed[mask]) ** 2 * 1e21,
        color=BLUE,
        ls="--",
        label="Numerical transform",
    )
    unchirped = (
        np.sqrt(peak)
        * np.sqrt(2 * np.pi)
        * t0
        * np.exp(-2 * np.pi**2 * t0**2 * grid.frequencies_hz**2)
    )
    ax.plot(
        grid.frequencies_hz[mask] * 1e-9,
        np.abs(unchirped[mask]) ** 2 * 1e21,
        color=ORANGE,
        ls="-",
        label="Unchirped pulse (C = 0, same T₀ and P₀)",
    )
    ax.set(
        xlabel="Optical frequency offset [GHz]",
        ylabel="Spectral energy density [pJ/GHz]",
        title="Spectra of chirped and unchirped Gaussian pulses",
    )
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    writer.save(
        fig,
        "gaussian_spectrum_check",
        "Numerical and exact spectra of the chirped Gaussian pulse. "
        "The unchirped reference (C = 0) uses the same T₀ and P₀.",
        "input",
    )
    np.savetxt(
        writer.data_dir / "gaussian_input.csv",
        np.column_stack((grid.times_s, np.abs(initial) ** 2, numeric, expected)),
        delimiter=",",
        header="time_s,power_w,chirp_hz,exact_chirp_hz",
        comments="",
    )
    np.savetxt(
        writer.data_dir / "gaussian_spectrum_check.csv",
        np.column_stack(
            (
                grid.frequencies_hz,
                transformed.real,
                transformed.imag,
                exact.real,
                exact.imag,
                unchirped.real,
            )
        ),
        delimiter=",",
        header="frequency_hz,spectrum_real,spectrum_imag,exact_real,exact_imag,unchirped_real",
        comments="",
    )
    return {
        "relative_l2_complex_spectrum": relative_l2(transformed, exact),
        "relative_l2_roundtrip": relative_l2(from_spectrum(transformed, grid), initial),
        "max_chirp_error_hz_in_mask": float(np.nanmax(np.abs(numeric - expected))),
        "parameters": {
            "points": grid.points,
            "dt_s": grid.dt_s,
            "t0_s": t0,
            "peak_power_w": peak,
            "chirp": chirp,
        },
    }


def generate_optics(writer: FigureWriter, config, progress=print):
    """Generate the complete optical suite and return metrics for every scenario."""
    metrics = {}
    p = config["gaussian"]
    q = config["isolated"]
    grid = Sampling(q["points"], q["dt_s"])
    initial = gaussian_pulse(grid, p["t0_s"], p["peak_power_w"], p["chirp"])
    metrics["input"] = input_figures(
        writer, grid, p["t0_s"], p["peak_power_w"], p["chirp"]
    )
    for name, title, beta, gamma, loss in (
        ("loss_only", "Attenuation alone", 0.0, 0.0, p["loss_db_per_m"]),
        ("dispersion_only", "Dispersion alone", p["beta2_s2_per_m"], 0.0, 0.0),
        ("kerr_only", "Kerr effect alone", 0.0, p["gamma_per_w_m"], 0.0),
    ):
        progress(f"{title} — checking against the exact solution")
        fiber = Fiber(p["length_m"], beta, gamma, loss)
        result = propagate(initial, grid, fiber, q["steps"], q["steps"])
        phase = None
        if name == "loss_only":
            exact = initial * np.exp(-fiber.power_loss_per_m * fiber.length_m / 2)
        elif name == "dispersion_only":
            exact = gaussian_dispersion_exact(
                grid, p["t0_s"], p["peak_power_w"], p["chirp"], beta, fiber.length_m
            )
        else:
            phase = gamma * np.abs(initial) ** 2 * fiber.length_m
            exact = initial * np.exp(1j * phase)
        actual = result.fields[-1]
        metrics[name] = {
            **diagnostics(result, grid, fiber),
            "parameters": {
                "sampling": asdict(grid),
                "fiber": asdict(fiber),
                "steps": q["steps"],
                "t0_s": p["t0_s"],
                "peak_power_w": p["peak_power_w"],
                "chirp": p["chirp"],
            },
            "relative_l2_complex_field": relative_l2(actual, exact),
            "relative_l2_power": relative_l2(np.abs(actual) ** 2, np.abs(exact) ** 2),
        }
        isolated_figure(
            writer, name, title, grid, initial, actual, exact, phase, fiber.length_m
        )
    for name, title in (
        ("gaussian", "Chirped Gaussian pulse"),
        ("soliton", "Fundamental soliton (N = 1)"),
    ):
        progress(f"{title} — simulating propagation")
        grid, fiber, initial, params = parameters(config, name)
        p = config[name]
        result = propagate(initial, grid, fiber, p["steps"], p["save_every"])
        exact = (
            soliton_exact(grid, p["t0_s"], fiber, fiber.length_m)
            if name == "soliton"
            else None
        )
        values = {**diagnostics(result, grid, fiber), "parameters": params}
        propagation_figures(
            writer,
            name,
            title,
            grid,
            result,
            exact,
            config["display"]["floor_db"],
            config["display"]["chirp_power_threshold"],
        )
        progress(f"{title} — checking convergence and grid sensitivity")
        counts = p["convergence_steps"]
        reference = (
            exact
            if name == "soliton"
            else propagate(
                initial, grid, fiber, p["reference_steps"], p["reference_steps"]
            ).fields[-1]
        )
        errors = []
        for count in counts:
            final = (
                result.fields[-1]
                if count == p["steps"]
                else propagate(initial, grid, fiber, count, count).fields[-1]
            )
            errors.append(relative_l2(final, reference))
        values["convergence"] = [
            {"steps": n, "relative_l2_complex_field": e} for n, e in zip(counts, errors)
        ]
        values["reference"] = (
            "exact complex N=1 solution"
            if name == "soliton"
            else f"same grid, numerical reference with {p['reference_steps']} propagation steps"
        )
        values["relative_l2_vs_reference"] = relative_l2(result.fields[-1], reference)
        values["grid_sensitivity"] = numerical_grid_checks(
            config, name, grid, fiber, initial, result.fields[-1]
        )
        if exact is not None:
            values["relative_l2_complex_field"] = relative_l2(result.fields[-1], exact)
            values["relative_l2_power"] = relative_l2(
                np.abs(result.fields[-1]) ** 2, np.abs(exact) ** 2
            )
            chirp = instantaneous_frequency_hz(
                result.fields, grid, config["display"]["chirp_power_threshold"]
            )
            values["max_abs_residual_chirp_hz_in_mask"] = float(
                np.nanmax(np.abs(chirp))
            )
        convergence_figure(
            writer,
            f"{name}_convergence",
            counts,
            errors,
            f"{title} — convergence",
            "Relative error in the complex field compared with the exact N = 1 solution."
            if name == "soliton"
            else (
                "Relative difference in the complex field compared with a numerical "
                f"reference using {p['reference_steps']} steps on the same time grid."
            ),
        )
        metrics[name] = values
    return metrics
