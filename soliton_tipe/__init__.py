"""TIPE optical simulation: first-order SSFM with a positive optical FFT.

Adapted with Codex assistance from the model and parameters of Benoit
Vitiello's 2024–2025 TIPE on optical solitons.

A field exp(-i*2*pi*f0*T) has optical frequency offset +f0 in both the
spectrum and chirp.
"""

from .core import (
    Sampling,
    Fiber,
    Propagation,
    spectrum,
    from_spectrum,
    pulse_energy_j,
    gaussian_pulse,
    sech_pulse,
    gaussian_dispersion_exact,
    soliton_exact,
    instantaneous_frequency_hz,
    propagate,
)

__all__ = [
    "Sampling",
    "Fiber",
    "Propagation",
    "spectrum",
    "from_spectrum",
    "pulse_energy_j",
    "gaussian_pulse",
    "sech_pulse",
    "gaussian_dispersion_exact",
    "soliton_exact",
    "instantaneous_frequency_hz",
    "propagate",
]
