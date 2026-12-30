"""Figure exports for the TIPE: one data source per curve, explicit SI conversions."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from .core import Sampling, Propagation, spectrum, instantaneous_frequency_hz

BLUE = "#215DB2"
ORANGE = "#C76A14"
INK = "#343434"


class FigureWriter:
    """Save each figure as a vector PDF and a PNG."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.figure_dir = self.output_dir / "figures"
        self.data_dir = self.output_dir / "data"
        self.figure_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.entries = []
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 10,
                "axes.titleweight": "bold",
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.labelcolor": INK,
                "text.color": INK,
                "axes.edgecolor": INK,
                "savefig.facecolor": "white",
                "pdf.fonttype": 42,
            }
        )

    def save(self, fig, stem, caption, scenario, notes=None):
        fig.tight_layout()
        for extension in ("pdf", "png"):
            fig.savefig(
                self.figure_dir / f"{stem}.{extension}",
                dpi=180,
                bbox_inches="tight",
                pad_inches=0.50 if stem.endswith("_3d") else 0.14,
            )
        plt.close(fig)
        entry = {
            "id": stem,
            "scenario": scenario,
            "caption": caption,
            "pdf": f"figures/{stem}.pdf",
            "png": f"figures/{stem}.png",
            "notes": list(notes or []),
        }
        self.entries.append(entry)
        return entry


def power_db(power, reference, floor_db=-60.0):
    """Fixed-reference power dB; values above 0 dB remain above zero."""
    if not np.isfinite(reference) or reference <= 0 or floor_db >= 0:
        raise ValueError("positive finite reference and negative floor_db required")
    return 10 * np.log10(
        np.maximum(np.asarray(power) / reference, 10 ** (floor_db / 10))
    )


def _limits(axis, density, threshold=1e-6):
    """Use a common extent for every snapshot, including input and output."""
    envelope = np.max(density, axis=0)
    indices = np.flatnonzero(envelope >= threshold * envelope.max())
    if not len(indices):
        return np.ones(axis.shape, dtype=bool)
    radius = max(abs(axis[indices[0]]), abs(axis[indices[-1]])) * 1.12
    return np.abs(axis) <= min(radius, max(abs(axis)))


def propagation_figures(
    writer: FigureWriter,
    name: str,
    title: str,
    grid: Sampling,
    result: Propagation,
    exact=None,
    floor_db=-60.0,
    chirp_threshold=1e-3,
):
    """Seven views from the same stored fields, without per-slice renormalization."""
    power = np.abs(result.fields) ** 2
    spectral_field = spectrum(result.fields, grid)
    spectral_density = np.abs(spectral_field) ** 2
    t_ps, f_ghz, z_km = (
        grid.times_s * 1e12,
        grid.frequencies_hz * 1e-9,
        result.positions_m * 1e-3,
    )
    time_mask = _limits(t_ps, power)
    frequency_mask = _limits(f_ghz, spectral_density)
    peak = float(power[0].max())
    spectral_peak = float(spectral_density[0].max())
    chirp = instantaneous_frequency_hz(result.fields, grid, chirp_threshold) * 1e-9
    np.savez_compressed(
        writer.data_dir / f"{name}.npz",
        times_s=grid.times_s,
        frequencies_hz=grid.frequencies_hz,
        positions_m=result.positions_m,
        fields_sqrt_w=result.fields,
        spectral_fields_sqrt_w_s=spectral_field,
        instantaneous_frequency_hz=chirp * 1e9,
    )
    entries = []
    for domain, axis, density, selected, scale, unit, stem in (
        ("temporal", t_ps, power, time_mask, 1.0, "Power [W]", "power"),
        (
            "spectral",
            f_ghz,
            spectral_density,
            frequency_mask,
            1e21,
            "Spectral energy density [pJ/GHz]",
            "spectrum",
        ),
    ):
        xlabel = (
            "Retarded time [ps]"
            if stem == "power"
            else "Optical frequency offset [GHz]"
        )
        reference = peak if stem == "power" else spectral_peak
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(
            axis[selected],
            density[0, selected] * scale,
            color=BLUE,
            lw=2,
            label="Input",
        )
        if exact is not None:
            exact_density = (
                np.abs(exact if stem == "power" else spectrum(exact, grid)) ** 2
            )
            ax.plot(
                axis[selected],
                exact_density[selected] * scale,
                color=INK,
                linestyle=":",
                lw=2.4,
                label="Exact output",
            )
        ax.plot(
            axis[selected],
            density[-1, selected] * scale,
            color=ORANGE,
            linestyle="--",
            lw=1.8,
            label="SSFM output",
        )
        ax.set(xlabel=xlabel, ylabel=unit, title=f"{title} — {domain} profile")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
        entries.append(
            writer.save(
                fig,
                f"{name}_{stem}",
                f"{title} — {domain} profiles at the input and after {z_km[-1]:.3g} km.",
                name,
            )
        )
        values_db = power_db(density, reference, floor_db)
        vmax = max(0.0, float(values_db.max()))
        fig, ax = plt.subplots(figsize=(8, 4.8))
        mesh = ax.pcolormesh(
            axis[selected],
            z_km,
            values_db[:, selected],
            shading="auto",
            cmap="cividis",
            vmin=floor_db,
            vmax=vmax,
            rasterized=True,
        )
        ax.set(
            xlabel=xlabel,
            ylabel="Distance [km]",
            title=f"{title} — {domain} evolution",
        )
        fig.colorbar(mesh, ax=ax, label="Level relative to input peak [dB]")
        entries.append(
            writer.save(
                fig,
                f"{name}_{stem}_map",
                f"{title} — {domain} evolution relative to the input peak, "
                f"with a lower limit of {floor_db:g} dB.",
                name,
                ["All distances use the same reference level."],
            )
        )
        # Downsampling changes only the displayed surface, never the simulation.
        indices = np.flatnonzero(selected)
        indices = indices[:: max(1, int(np.ceil(len(indices) / 240)))]
        rows = np.arange(len(z_km))[:: max(1, int(np.ceil(len(z_km) / 70)))]
        xx, zz = np.meshgrid(axis[indices], z_km[rows])
        fig = plt.figure(figsize=(8, 5.4))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(
            xx,
            zz,
            values_db[np.ix_(rows, indices)],
            cmap="cividis",
            vmin=floor_db,
            vmax=vmax,
            linewidth=0,
            antialiased=False,
            rcount=len(rows),
            ccount=len(indices),
            rasterized=True,
        )
        ax.set(
            xlabel=xlabel,
            ylabel="Distance [km]",
            zlabel="Relative level [dB]",
            title=f"{title} — {domain} evolution in 3D",
            zlim=(floor_db, vmax),
        )
        ax.view_init(elev=25, azim=-65)
        ax.zaxis.labelpad = 10
        entries.append(
            writer.save(
                fig,
                f"{name}_{stem}_3d",
                f"{title} — {domain} evolution in 3D, "
                "using the same data and reference level as the 2D map.",
                name,
                ["Only the 3D view uses downsampled data."],
            )
        )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    selected_chirp = chirp[:, time_mask]
    amplitude = max(float(np.nanmax(np.abs(selected_chirp))), 1e-6)
    mesh = ax.pcolormesh(
        t_ps[time_mask],
        z_km,
        np.ma.masked_invalid(selected_chirp),
        shading="auto",
        cmap="PuOr",
        norm=TwoSlopeNorm(vmin=-amplitude, vcenter=0, vmax=amplitude),
        rasterized=True,
    )
    ax.set(
        xlabel="Retarded time [ps]",
        ylabel="Distance [km]",
        title=(
            "Fundamental soliton (N = 1) — residual numerical chirp"
            if name == "soliton"
            else f"{title} — instantaneous frequency"
        ),
    )
    fig.colorbar(mesh, ax=ax, label="Frequency offset [GHz]")
    entries.append(
        writer.save(
            fig,
            f"{name}_chirp",
            f"{title} — chirp. The plot masks samples below "
            f"{100 * chirp_threshold:g}% of the local peak and their neighbors.",
            name,
            [
                "White areas mark regions where the power is too low to estimate the phase.",
                "The exact fundamental soliton has zero chirp.",
            ]
            if name == "soliton"
            else [
                "White areas mark regions where the power is too low to estimate the phase."
            ],
        )
    )
    return entries


def isolated_figure(
    writer, name, title, grid, initial, actual, exact, phase_added=None, length_m=1000.0
):
    """Power and, for Kerr, the independent added-phase check."""
    power = np.abs(initial) ** 2
    selected = _limits(
        grid.times_s, np.vstack((power, np.abs(actual) ** 2, np.abs(exact) ** 2))
    )
    t = grid.times_s[selected] * 1e12
    fig, axes = plt.subplots(
        1,
        2 if phase_added is not None else 1,
        figsize=(11, 4.6) if phase_added is not None else (8, 4.8),
        squeeze=False,
    )
    ax = axes[0, 0]
    ax.plot(t, power[selected], color=BLUE, label="Input", lw=2)
    ax.plot(
        t,
        np.abs(exact[selected]) ** 2,
        color=INK,
        label="Exact output",
        lw=2.3,
        ls=":",
    )
    ax.plot(
        t,
        np.abs(actual[selected]) ** 2,
        color=ORANGE,
        label="SSFM output",
        lw=1.8,
        ls="--",
    )
    ax.set(xlabel="Retarded time [ps]", ylabel="Power [W]", title=title)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    if phase_added is not None:
        mask = power > 1e-3 * power.max()
        # The pulse has a single connected significant interval. Its low-power
        # leading edge anchors the added phase near zero, independently of theory.
        ratio_phase = np.full(initial.shape, np.nan)
        ratio_phase[mask] = np.unwrap(np.angle(actual[mask] * np.conj(initial[mask])))
        np.savetxt(
            writer.data_dir / f"{name}_phase.csv",
            np.column_stack((grid.times_s[mask], ratio_phase[mask], phase_added[mask])),
            delimiter=",",
            header="time_s,ssfm_added_phase_rad,exact_added_phase_rad",
            comments="",
        )
        ax = axes[0, 1]
        ax.plot(
            grid.times_s[mask] * 1e12,
            phase_added[mask],
            color=INK,
            ls=":",
            lw=2.3,
            label="Exact phase",
        )
        ax.plot(
            grid.times_s[mask] * 1e12,
            ratio_phase[mask],
            color=ORANGE,
            ls="--",
            label="SSFM phase",
        )
        ax.set(
            xlabel="Retarded time [ps]",
            ylabel="Phase shift [rad]",
            title="Self-phase modulation",
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    np.savetxt(
        writer.data_dir / f"{name}.csv",
        np.column_stack(
            (
                grid.times_s,
                power,
                np.abs(actual) ** 2,
                np.abs(exact) ** 2,
                actual.real,
                actual.imag,
                exact.real,
                exact.imag,
            )
        ),
        delimiter=",",
        header="time_s,input_power_w,ssfm_power_w,exact_power_w,ssfm_real,ssfm_imag,exact_real,exact_imag",
        comments="",
    )
    return writer.save(
        fig,
        name,
        f"{title} — simulated and exact outputs after {length_m / 1000:g} km.",
        name,
        ["The comparison covers both power and phase."]
        if phase_added is not None
        else [],
    )


def convergence_figure(writer, name, counts, errors, title, reference_description):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    is_numerical_reference = name.startswith("gaussian")
    ax.loglog(
        counts,
        errors,
        "o-",
        color=BLUE,
        label=(
            "Difference from the finer solution"
            if is_numerical_reference
            else "Complex field error"
        ),
    )
    ax.loglog(
        counts,
        errors[0] * np.asarray(counts)[0] / np.asarray(counts),
        "--",
        color=INK,
        label="First-order convergence",
    )
    ax.set(
        xlabel="Number of propagation steps",
        ylabel=(
            "Relative L² difference" if is_numerical_reference else "Relative L² error"
        ),
        title=title,
    )
    ax.grid(which="both", alpha=0.18)
    ax.legend(frameon=False)
    np.savetxt(
        writer.data_dir / f"{name}.csv",
        np.column_stack((counts, errors)),
        delimiter=",",
        header="steps,relative_l2_complex_field",
        comments="",
    )
    return writer.save(fig, name, reference_description, name)
