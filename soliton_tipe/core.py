"""Scalar optical NLSE and first-order split-step Fourier propagation.

Convention: A has units sqrt(W), and the carrier is exp(-i*omega0*T).
The optical transform is Ahat(f) = integral A(T)*exp(+i*2*pi*f*T) dT.
Thus A=exp(-i*2*pi*f0*T) has both a spectral peak and instantaneous
frequency at +f0.

    dA/dz = -alpha_p*A/2 - i*beta2*A_TT/2 + i*gamma*|A|**2*A

Propagation uses full Kerr then full linear steps (Lie splitting, order 1),
with periodic time boundaries. This module has no plotting or file effects.
"""

from dataclasses import dataclass
from numbers import Real
import numpy as np


def _positive_int(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")


def _real(value, name, *, positive=False, nonnegative=False):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True)
class Sampling:
    """Uniform periodic grid, with a sample at T=0 and no repeated endpoint."""

    points: int
    dt_s: float

    def __post_init__(self):
        _positive_int(self.points, "points")
        if self.points < 8:
            raise ValueError("points must be at least 8")
        _real(self.dt_s, "dt_s", positive=True)

    @property
    def times_s(self):
        return (np.arange(self.points) - self.points // 2) * self.dt_s

    @property
    def frequencies_hz(self):
        """Ascending optical frequency offsets, matching the positive FFT."""
        return np.fft.fftshift(np.fft.fftfreq(self.points, self.dt_s))


@dataclass(frozen=True)
class Fiber:
    """Constant coefficients; loss is POWER attenuation in dB per metre."""

    length_m: float
    beta2_s2_per_m: float
    gamma_per_w_m: float
    loss_db_per_m: float = 0.0

    def __post_init__(self):
        _real(self.length_m, "length_m", positive=True)
        _real(self.beta2_s2_per_m, "beta2_s2_per_m")
        _real(self.gamma_per_w_m, "gamma_per_w_m")
        _real(self.loss_db_per_m, "loss_db_per_m", nonnegative=True)

    @property
    def power_loss_per_m(self):
        return self.loss_db_per_m * np.log(10.0) / 10.0


@dataclass
class Propagation:
    """Selected distances and complex fields, shaped (saved_states, points)."""

    positions_m: np.ndarray
    fields: np.ndarray


def _field_array(field, sampling):
    try:
        array = np.asarray(field, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError("field must be a rectangular numeric array") from exc
    if (
        array.ndim < 1
        or array.shape[-1] != sampling.points
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(
            "field must be finite and have sampling.points on its last axis"
        )
    return array


def spectrum(field, sampling):
    """Positive optical FFT along the last axis; units sqrt(W)*s.

    Accepts one field or a batch (..., points). Leading axes are preserved.
    Squared modulus is energy spectral density in J/Hz.
    """
    array = _field_array(field, sampling)
    return np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(array, axes=-1), axis=-1), axes=-1
    ) * (sampling.points * sampling.dt_s)


def from_spectrum(spectral_field, sampling):
    """Inverse of spectrum; accepts batches along leading axes."""
    array = _field_array(spectral_field, sampling)
    return np.fft.fftshift(
        np.fft.fft(np.fft.ifftshift(array, axes=-1), axis=-1), axes=-1
    ) / (sampling.points * sampling.dt_s)


def pulse_energy_j(field, sampling):
    """Periodic-grid energy: dt*sum(|A|²); scalar or leading-axis array.

    Exact discrete Parseval is possible on this grid; truncation and aliasing
    errors relative to the continuous problem are not estimated here.
    """
    array = _field_array(field, sampling)
    energy = sampling.dt_s * np.sum(np.abs(array) ** 2, axis=-1)
    return float(energy) if energy.ndim == 0 else energy


def _pulse_parameters(
    sampling, t0_s, peak_power_w, chirp, offset_s, frequency_shift_hz
):
    _real(t0_s, "t0_s", positive=True)
    _real(peak_power_w, "peak_power_w", nonnegative=True)
    _real(chirp, "chirp")
    _real(offset_s, "offset_s")
    _real(frequency_shift_hz, "frequency_shift_hz")
    if abs(frequency_shift_hz) >= 0.5 / sampling.dt_s:
        raise ValueError(
            "frequency_shift_hz must be strictly inside the Nyquist interval"
        )


def gaussian_pulse(
    sampling, t0_s, peak_power_w, chirp=0, offset_s=0, frequency_shift_hz=0, order=1
):
    """Generate sqrt(P0)*exp[-(1+i*C)*x**(2*order)/2] with x=(T-offset)/T0.

    A frequency shift multiplies by exp(-i*2*pi*f0*T), giving +f0 on the
    optical spectral axis. Order is a positive integer; for order>1 the
    phase follows the same power as the super-Gaussian envelope, as in the
    TIPE function. Width and frequency resolution remain separate inputs.
    """
    _pulse_parameters(sampling, t0_s, peak_power_w, chirp, offset_s, frequency_shift_hz)
    _positive_int(order, "order")
    t = sampling.times_s
    x = (t - offset_s) / t0_s
    # Remote tails of a high-order super-Gaussian can overflow before exp
    # underflows. Leave their field exactly zero instead of evaluating inf*i.
    with np.errstate(over="ignore"):
        shape = np.abs(x) ** (2 * order)
    envelope = np.exp(-shape / 2)
    active = envelope > 0
    field = np.zeros(sampling.points, dtype=np.complex128)
    phase = -chirp * shape[active] / 2 - 2 * np.pi * frequency_shift_hz * t[active]
    field[active] = np.sqrt(peak_power_w) * envelope[active] * np.exp(1j * phase)
    return field


def sech_pulse(sampling, t0_s, peak_power_w, chirp=0, offset_s=0, frequency_shift_hz=0):
    """Generate a sech envelope with quadratic chirp and optical shift +f0."""
    _pulse_parameters(sampling, t0_s, peak_power_w, chirp, offset_s, frequency_shift_hz)
    t = sampling.times_s
    x = (t - offset_s) / t0_s
    tail = np.exp(-np.abs(x))
    envelope = 2 * tail / (1 + tail * tail)
    active = envelope > 0
    field = np.zeros(sampling.points, dtype=np.complex128)
    phase = -chirp * x[active] ** 2 / 2 - 2 * np.pi * frequency_shift_hz * t[active]
    field[active] = np.sqrt(peak_power_w) * envelope[active] * np.exp(1j * phase)
    return field


def gaussian_dispersion_exact(
    sampling, t0_s, peak_power_w, chirp, beta2_s2_per_m, length_m
):
    """Closed-form dispersed centered Gaussian (no Kerr or loss).

    Includes initial chirp C: q0=T0²/(1+i*C), q=q0-i*beta2*L.
    The initial field equals gaussian_pulse(..., chirp=C, order=1).
    This reference is evaluated directly without a Fourier propagator.
    """
    _pulse_parameters(sampling, t0_s, peak_power_w, chirp, 0, 0)
    _real(beta2_s2_per_m, "beta2_s2_per_m")
    _real(length_m, "length_m", nonnegative=True)
    q0 = t0_s**2 / (1 + 1j * chirp)
    q = q0 - 1j * beta2_s2_per_m * length_m
    return (
        np.sqrt(peak_power_w)
        * np.sqrt(q0 / q)
        * np.exp(-(sampling.times_s**2) / (2 * q))
    )


def soliton_exact(sampling, t0_s, fiber, z_m):
    """Fundamental soliton, including global phase; scalar or 1D distances.

    Requires beta2<0, gamma>0 and zero loss. P0=|beta2|/(gamma*T0²).
    Returns (points,) for scalar z, or (len(z), points) for a vector of z.
    """
    _real(t0_s, "t0_s", positive=True)
    if (
        fiber.beta2_s2_per_m >= 0
        or fiber.gamma_per_w_m <= 0
        or fiber.loss_db_per_m != 0
    ):
        raise ValueError("fundamental soliton requires beta2<0, gamma>0 and zero loss")
    z = np.asarray(z_m)
    if (
        z.dtype.kind not in "iuf"
        or z.ndim > 1
        or not np.all(np.isfinite(z))
        or np.any(z < 0)
    ):
        raise ValueError("z_m must be a finite nonnegative scalar or 1D distance array")
    peak = abs(fiber.beta2_s2_per_m) / (fiber.gamma_per_w_m * t0_s**2)
    initial = sech_pulse(sampling, t0_s, peak)
    return initial * np.exp(1j * fiber.gamma_per_w_m * peak * z[..., None] / 2)


def instantaneous_frequency_hz(fields, sampling, power_threshold=1e-3):
    """Return -d(arg A)/dT/(2*pi), using centered differences on valid regions.

    Accepts (..., points). Power below threshold times each row's peak is
    masked as NaN, as are its immediate differentiation neighbours and the
    two endpoints. Unwrapping is confined to contiguous valid intervals;
    all-zero rows yield all NaN. Phase increments must still be resolved
    by the sampling: unwrap cannot recover an aliased frequency.
    """
    _real(power_threshold, "power_threshold", nonnegative=True)
    if power_threshold >= 1:
        raise ValueError("power_threshold must be less than 1")
    array = _field_array(fields, sampling)
    rows = array.reshape((-1, sampling.points))
    output = np.full(rows.shape, np.nan)
    for row_index, row in enumerate(rows):
        power = np.abs(row) ** 2
        peak = np.max(power)
        if peak == 0:
            continue
        valid = power > power_threshold * peak
        transitions = np.diff(np.r_[False, valid, False].astype(np.int8))
        starts = np.flatnonzero(transitions == 1)
        stops = np.flatnonzero(transitions == -1)
        for start, stop in zip(starts, stops):
            if stop - start < 3:
                continue
            phase = np.unwrap(np.angle(row[start:stop]))
            output[row_index, start + 1 : stop - 1] = -(phase[2:] - phase[:-2]) / (
                4 * np.pi * sampling.dt_s
            )
    return output.reshape(array.shape)


def propagate(field, sampling, fiber, steps, save_every=1):
    """Propagate one finite field with first-order Lie splitting.

    Copy the input. Save selected states including z=0 and the final step,
    even when steps is not divisible by save_every. Saving fewer states
    changes memory only, not integration accuracy. Uses periodic boundaries.
    """
    _positive_int(steps, "steps")
    _positive_int(save_every, "save_every")
    current = _field_array(field, sampling)
    if current.ndim != 1:
        raise ValueError("propagate expects one 1D field")
    current = current.copy()
    saved_steps = np.arange(0, steps + 1, save_every, dtype=int)
    if saved_steps[-1] != steps:
        saved_steps = np.append(saved_steps, steps)
    fields = np.empty((len(saved_steps), sampling.points), dtype=np.complex128)
    fields[0] = current
    dz = fiber.length_m / steps
    omega = 2 * np.pi * sampling.frequencies_hz
    linear = np.exp(
        (1j * fiber.beta2_s2_per_m * omega**2 / 2 - fiber.power_loss_per_m / 2) * dz
    )
    next_saved = 1
    for step in range(1, steps + 1):
        with np.errstate(over="raise", invalid="raise"):
            current *= np.exp(1j * fiber.gamma_per_w_m * np.abs(current) ** 2 * dz)
            current = from_spectrum(spectrum(current, sampling) * linear, sampling)
        if not np.all(np.isfinite(current)):
            raise FloatingPointError("nonfinite field during propagation")
        if next_saved < len(saved_steps) and step == saved_steps[next_saved]:
            fields[next_saved] = current
            next_saved += 1
    return Propagation(saved_steps * dz, fields)
