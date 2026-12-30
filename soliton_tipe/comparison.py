"""Compare the same input pulse in a lossless fiber with and without Kerr."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from .core import propagate, soliton_exact
from .scenarios import parameters, relative_l2, rms_width_s


def compare(config, output):
    grid, fiber, initial, params = parameters(config, "soliton")
    steps, stride = params["steps"], params["save_every"]
    # Hold the pulse, dispersion and propagation distance fixed.
    linear = propagate(initial, grid, replace(fiber, gamma_per_w_m=0), steps, stride)
    soliton = propagate(initial, grid, fiber, steps, stride)
    z_km = soliton.positions_m / 1000
    exact = soliton_exact(grid, params["t0_s"], fiber, fiber.length_m)

    def profiles(run):
        power = np.abs(run.fields) ** 2
        return power[-1] * 1e3, rms_width_s(grid.times_s, power) * 1e12

    runs = {"linear": profiles(linear), "soliton": profiles(soliton)}
    _, linear_ps = runs["linear"]
    _, soliton_ps = runs["soliton"]
    summary = {
        "distance_km": float(z_km[-1]),
        "input_width_ps": float(linear_ps[0]),
        "linear_width_ps": float(linear_ps[-1]),
        "soliton_width_ps": float(soliton_ps[-1]),
        "relative_l2_field_error": relative_l2(soliton.fields[-1], exact),
    }
    np.savetxt(
        output / "widths.csv",
        np.column_stack((z_km, linear_ps, soliton_ps)),
        fmt="%.9f",
        delimiter=",",
        header="distance_km,dispersion_rms_ps,soliton_rms_ps",
        comments="",
    )
    plot_comparison(grid.times_s * 1e12, z_km, runs, output / "comparison.png")
    return summary


def plot_comparison(t_ps, z_km, runs, path):
    ink = "#192d41"
    fig, (shape, width) = plt.subplots(1, 2, figsize=(10, 4.1))
    fig.subplots_adjust(left=0.075, right=0.973, bottom=0.16, top=0.76, wspace=0.29)
    for key, label, color, style in [
        ("linear", "Dispersion only", "#bd561c", "--"),
        ("soliton", "Dispersion + Kerr (soliton)", "#12688f", "-"),
    ]:
        power_mw, rms_ps = runs[key]
        for ax, x, y in [(shape, t_ps, power_mw), (width, z_km, rms_ps)]:
            ax.plot(x, y, color=color, ls=style, lw=2.3, label=label)
        shape.fill_between(t_ps, power_mw, color=color, alpha=0.07)
    extent = min(abs(t_ps).max(), 3.3 * runs["linear"][1][-1])
    shape.set(xlim=(-extent, extent), xlabel="Retarded time (ps)", ylabel="Power (mW)")
    shape.set_ylim(bottom=0)
    width.set(xlim=(0, z_km[-1]), xlabel="Distance (km)", ylabel="RMS width (ps)")
    width.margins(y=0.12)
    for ax, title in [
        (shape, f"Pulse shape after {z_km[-1]:.3g} km"),
        (width, "Pulse width along the fiber"),
    ]:
        ax.set_title(title, color=ink, fontsize=13, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#dde4ea", lw=0.8)
        ax.tick_params(length=0, pad=6, colors=ink)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_color(ink)
            label.set_size(11)
    fig.legend(
        *shape.get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        handlelength=3,
        fontsize=11,
        labelcolor=ink,
    )
    fig.savefig(path, facecolor="white", dpi=180)
    plt.close(fig)
