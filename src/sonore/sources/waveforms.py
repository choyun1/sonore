"""Waveforms made from parameters: silence, tones, harmonic complexes, chirps, noises,
and the LF glottal source.

Every generator returns a :class:`~sonore.Sound` normalized to RMS = 1.
Anything random takes an ``rng`` argument (a seed or ``np.random.Generator``)
so stimuli can be regenerated exactly.
"""

from __future__ import annotations

import inspect
import numbers
import warnings
from collections.abc import Callable
from functools import lru_cache
from typing import Literal, Protocol, cast, get_args, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.signal import chirp

from sonore.core.sound import Sound
from sonore.core.utils import RNG, as_rng, db_to_amp, n_samples, time_axis
from sonore.views.view import TimeFrequencyGrid

__all__ = [
    "silence",
    "pure_tone",
    "harmonic_complex",
    "schroeder_complex",
    "square_wave",
    "sawtooth_wave",
    "pulse_train",
    "linear_chirp",
    "exponential_chirp",
    "gaussian_noise",
    "correlated_noise",
    "iterated_ripple_noise",
    "lf_harmonics",
    "lf_pulse",
    "glottal_source",
]


def _finish(data: np.ndarray, fs: float) -> Sound:
    sound = Sound(data, fs)
    return sound.normalize() if sound.rms > 0 else sound


def silence(duration: float, fs: float, *, n_channels: int = 1) -> Sound:
    """Zeros, ``duration`` seconds long, in ``n_channels`` channels (RMS 0, the
    one generator not scaled to 1)."""
    return Sound(np.zeros((n_samples(duration, fs), n_channels)), fs)


def _check_below_nyquist(fs: float, **freqs: float) -> None:
    """Refuse a frequency at or above Nyquist: sampled, it would come out as
    another, lower frequency (aliasing)."""
    for name, freq in freqs.items():
        if not abs(freq) < fs / 2:
            raise ValueError(f"{name}={freq:g} Hz is not below Nyquist ({fs / 2:g} Hz) and would alias")


def pure_tone(duration: float, fs: float, freq: float, *, phase: float = 0.0) -> Sound:
    """``cos(2*pi*freq*t + phase)``, for ``freq`` below Nyquist."""
    _check_below_nyquist(fs, freq=freq)
    t = time_axis(n_samples(duration, fs), fs)
    return _finish(np.cos(2 * np.pi * freq * t + phase), fs)


# ----------------------------------------------------------- harmonic sounds
PhasePreset = Literal["cosine", "sine", "alternating", "random", "schroeder+", "schroeder-"]
_PHASE_PRESETS = get_args(PhasePreset)


class F0Contour(Protocol):
    """Anything with window times ``t`` [s] and F0 values ``f0`` [Hz], 0 where
    unvoiced, such as an :class:`~sonore.views.f0.F0Track`. ``f0`` is one
    row of values per channel, or a single row."""

    t: ArrayLike
    f0: ArrayLike


#: An F0 contour: a ``(times, values)`` pair or an :class:`F0Contour`; and an F0 that may also be fixed [Hz].
ContourLike = tuple[ArrayLike, ArrayLike] | F0Contour
F0Like = float | ContourLike

Amplitudes = (
    ArrayLike
    | Callable[[np.ndarray, np.ndarray], ArrayLike]
    | Callable[[np.ndarray, np.ndarray, int], ArrayLike]
    | TimeFrequencyGrid
    | None
)


def _harmonic_phases(harmonics: np.ndarray, phases, rng: RNG) -> np.ndarray:
    if not isinstance(phases, str):
        phases = np.asarray(phases, float)
        if phases.ndim > 0 and phases.shape != harmonics.shape:
            raise ValueError(
                f"phases has {phases.size} values; this sound has {harmonics.size} harmonics "
                "and needs one starting phase for each"
            )
        return np.broadcast_to(phases, harmonics.shape)
    n_harmonics = len(harmonics)
    match phases:
        case "cosine":
            return np.zeros(n_harmonics)
        case "sine":
            return np.full(n_harmonics, -np.pi / 2)
        case "alternating":
            return np.where(harmonics % 2 == 1, 0.0, -np.pi / 2)
        case "random":
            return as_rng(rng).uniform(-np.pi, np.pi, n_harmonics)
        case "schroeder+" | "schroeder-":
            sign = 1 if phases.endswith("+") else -1
            return sign * np.pi * harmonics * (harmonics + 1) / n_harmonics
    raise ValueError(f"phases must be an array or one of {_PHASE_PRESETS}")


def _contour(f0) -> tuple[np.ndarray, np.ndarray] | None:
    """``(window times, values of shape (n_channels, n_windows))`` for an F0
    contour, or None for a fixed F0 (a number)."""
    match f0:
        case numbers.Real():
            return None
        case (t, values):
            pass
        case object(t=t, f0=values):
            pass
        case _:
            raise TypeError(
                "f0 must be a number, a (times, values) pair, or an object with .t and .f0 such as an F0Track"
            )
    t = np.asarray(t, float)
    values = np.atleast_2d(np.asarray(values, float))
    if t.ndim != 1 or len(t) == 0 or values.ndim != 2 or values.shape[1] != len(t):
        raise ValueError(
            f"an F0 contour needs one value per time: got {np.shape(t)} times and {values.shape} values"
        )
    if np.any(np.diff(t) <= 0):
        raise ValueError("an F0 contour's times must increase")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("an F0 contour's values must be finite and >= 0 (0 where unvoiced)")
    return t, values


def _contour_per_channel(f0, n_channels: int, whose: str) -> tuple[np.ndarray, np.ndarray]:
    """``(window times, values of shape (n_channels, n_windows))`` for an F0
    contour that is required (not a fixed number), one row given for every
    channel or one row per channel; ``whose`` names what sets the channels in
    the error."""
    contour = _contour(f0)
    if contour is None:
        raise TypeError("f0 must be an F0 track: a (times, values) pair or an object with .t and .f0")
    t, values = contour
    if len(values) == 1:
        values = np.repeat(values, n_channels, axis=0)
    if len(values) != n_channels:
        raise ValueError(f"f0 has {len(values)} channels, {whose} {n_channels}")
    return t, values


def _max_harmonic(values: np.ndarray, f_max: float) -> int:
    """The highest harmonic number that is below ``f_max`` somewhere on the contour."""
    voiced = values[values > 0]
    return int(f_max // voiced.min()) if voiced.size else 0


def _n_max(f0: F0Like, fs: float, f_max: float | None) -> int:
    """The highest harmonic number a harmonic waveform on ``f0`` can hold:
    below ``f_max`` (by default Nyquist for a fixed F0, 0.45 fs for a contour)
    somewhere on it."""
    contour = _contour(f0)
    if contour is None:
        return int(np.ceil((fs / 2 if f_max is None else f_max) / cast(float, f0))) - 1
    return _max_harmonic(contour[1], 0.45 * fs if f_max is None else f_max)


def _taper(freq: np.ndarray, f_max: float) -> np.ndarray:
    """1 below 0.9 f_max, falling as cos^2 to 0 at f_max and above."""
    fade_start = 0.9 * f_max
    fade_position = np.clip((freq - fade_start) / (f_max - fade_start), 0.0, 1.0)
    return np.cos(np.pi / 2 * fade_position) ** 2


def _voicing_gate(
    t: np.ndarray, window_times: np.ndarray, voiced: np.ndarray, ramp: float, fs: float
) -> np.ndarray:
    """1 where the nearest time window is voiced, 0 elsewhere, every step smoothed by
    a Hann window ``ramp`` seconds long. The ends are extended, not faded."""
    gate = (np.interp(t, window_times, voiced.astype(float)) >= 0.5).astype(float)
    n_ramp = n_samples(ramp, fs)
    if n_ramp < 2:
        return gate
    window = np.hanning(n_ramp + 2)[1:-1]
    padded = np.pad(gate, n_ramp, mode="edge")
    return np.convolve(padded, window / window.sum(), mode="same")[n_ramp:-n_ramp]


GainFunction = Callable[[np.ndarray, np.ndarray, int], ArrayLike]


def _amplitude_function(amplitudes: Callable) -> GainFunction:
    """``amplitudes`` as a function of time, frequency and harmonic number,
    whether it takes the harmonic number or not. A spectral envelope view
    (power on a grid, with an ``amplitude`` method that reads it point by
    point) is read through that method, from its first channel."""
    reader = getattr(amplitudes, "amplitude", None)
    if callable(reader):
        return lambda t, freq, number: reader(t, freq)
    try:
        inspect.signature(amplitudes).bind(None, None, None)
    except (TypeError, ValueError):  # takes only (t, f), or has no signature to read
        return lambda t, freq, number: amplitudes(t, freq)
    return amplitudes


def _add_harmonic(total: np.ndarray, amplitude, argument: np.ndarray) -> None:
    """Add ``amplitude * cos(argument)`` to ``total``; a complex amplitude
    adds ``Re(amplitude * exp(i * argument))``, its angle shifting the phase."""
    if np.iscomplexobj(amplitude):
        total += amplitude.real * np.cos(argument) - amplitude.imag * np.sin(argument)
    else:
        total += amplitude * np.cos(argument)


def _gains(amplitudes: Amplitudes, harmonics: np.ndarray) -> np.ndarray | GainFunction:
    """Per-harmonic amplitudes as an array, or as a function of time,
    frequency and harmonic number (see :func:`_amplitude_function`)."""
    if callable(amplitudes):
        return _amplitude_function(amplitudes)
    if amplitudes is None:
        return np.ones(len(harmonics))
    amplitudes = np.asarray(amplitudes, float)
    if amplitudes.shape != harmonics.shape:
        raise ValueError("amplitudes must match harmonics")
    return amplitudes


def harmonic_complex(
    duration: float,
    fs: float,
    f0: F0Like,
    *,
    harmonics: ArrayLike | None = None,
    amplitudes: Amplitudes = None,
    phases: ArrayLike | PhasePreset = "cosine",
    rng: RNG = None,
    f_max: float | None = None,
    ramp: float = 0.005,
    unvoiced: Literal["silence", "noise"] = "silence",
) -> Sound:
    """Sum of harmonics ``a_n cos(n * Phi(t) + phi_n)`` of a fixed or moving F0.

    ``f0`` is either a number, for ``Phi = 2*pi*f0*t``, or an F0 contour:
    a ``(times, values)`` pair or anything with ``.t`` and ``.f0``, such as
    an :class:`~sonore.views.f0.F0Track`, with values in Hz and 0 where
    unvoiced (one row per channel for a multichannel sound).

    ``harmonics`` are the harmonic numbers; by default every one below
    Nyquist (fixed F0) or below ``f_max`` (contour). ``amplitudes`` is one
    value per harmonic, or a function ``amplitudes(t, f)`` giving the gain
    at times ``t`` and frequencies ``f`` (a spectral envelope, evaluated at
    every harmonic's frequency). It is called with ``t`` and ``f`` of equal
    shape, one time and one frequency per sample, and its value is taken as
    amplitude; a function that expects a grid of times and frequencies, or
    returns power, should be made into a
    :class:`~sonore.views.spectral_envelope.SpectralEnvelope` first. The
    function may also take the harmonic
    number as a third argument, ``amplitudes(t, f, n)``, and may return
    complex values: harmonic ``n`` is then ``Re(a_n exp(i(n Phi + phi_n)))``,
    so the angle of ``a_n`` adds to its phase and can change over time (an
    LF glottal pulse whose shape changes, as in :func:`glottal_source`).
    ``amplitudes`` may also be a spectral envelope, a
    :class:`~sonore.views.spectral_envelope.SpectralEnvelope` or any other
    :class:`~sonore.views.view.TimeFrequencyGrid` (power on a grid of times
    and frequencies), which is read point by point as amplitude, from its
    first channel.
    ``phases`` are starting phases: an array,
    one per harmonic, or one of ``"cosine"``, ``"sine"``, ``"alternating"``,
    ``"random"``, ``"schroeder+"``, ``"schroeder-"``.

    A fixed F0 drops harmonics at or above Nyquist, with a warning. Given
    ``f_max``, it also takes harmonics only below ``f_max`` by default and
    fades them out as a contour does (below); without it, nothing is faded.

    A contour (``docs/design/sources/harmonic-source.md``) is filled across its
    unvoiced gaps and interpolated linearly to the sample rate, and the phase
    is its exact running integral, so every harmonic follows ``n`` times the
    contour with no jumps. Each harmonic fades out (``cos^2``) between
    ``0.9 * f_max`` and ``f_max`` (default ``0.45 * fs``), so nothing aliases
    as the pitch rises. Harmonics are switched off where the contour is
    unvoiced, with Hann ramps ``ramp`` seconds long; ``unvoiced="noise"``
    fills those stretches with white noise of the harmonics' power instead
    of silence. Values are held beyond the first and last times. With a
    contour, ``phases`` has one value per harmonic number up to the highest
    that fits below ``f_max`` at the lowest voiced F0, unless ``harmonics``
    is given.

    Octave-numbered harmonics (``harmonics=2 ** np.arange(n)``) with a
    bell-shaped level over log frequency make a Shepard tone, and the same
    with a rising contour a Risset glide; the recipes are on the gallery
    page "Pitch class and height" (``docs/gallery/music/chroma.py``).
    """
    contour = _contour(f0)
    if contour is not None:
        return _contour_complex(
            duration, fs, *contour, harmonics, amplitudes, phases, rng, f_max, ramp, unvoiced
        )
    f0 = cast(float, f0)  # not a contour, so a number
    if f_max is not None and not 0 < f_max <= fs / 2:
        raise ValueError(f"f_max must be in (0, fs/2], got {f_max:g}")
    if harmonics is None:
        if f0 <= 0:
            raise ValueError(f"f0 must be positive, got {f0:g}")
        harmonics = np.arange(1, int(np.ceil((fs / 2 if f_max is None else f_max) / f0)))
        if not len(harmonics):
            raise ValueError(
                f"f0={f0:g} Hz leaves no harmonic below {'Nyquist' if f_max is None else 'f_max'}"
            )
    harmonics = np.atleast_1d(np.asarray(harmonics))
    gains = _gains(amplitudes, harmonics)
    start_phases = _harmonic_phases(harmonics, phases, rng)
    # the same taper as for a contour, so f_max means the same for both
    taper = np.ones(len(harmonics)) if f_max is None else _taper(harmonics * f0, f_max)

    below_nyquist = harmonics * f0 < fs / 2
    if not below_nyquist.all():
        warnings.warn(f"dropping {np.sum(~below_nyquist)} harmonic(s) at or above Nyquist", stacklevel=2)
    keep = below_nyquist & (taper > 0)
    t = time_axis(n_samples(duration, fs), fs)
    data = np.zeros_like(t)
    if callable(gains):
        kept_gains = [
            weight * gains(t, np.full_like(t, number * f0), number)
            for number, weight in zip(harmonics[keep], taper[keep], strict=True)
        ]
    else:
        kept_gains = gains[keep] * taper[keep]
    for number, amplitude, start_phase in zip(harmonics[keep], kept_gains, start_phases[keep], strict=True):
        _add_harmonic(data, amplitude, 2 * np.pi * number * f0 * t + start_phase)
    return _finish(data, fs)


def _contour_complex(
    duration, fs, window_times, values, harmonics, amplitudes, phases, rng, f_max, ramp, unvoiced
) -> Sound:
    f_max = 0.45 * fs if f_max is None else float(f_max)
    if not 0 < f_max <= fs / 2:
        raise ValueError(f"f_max must be in (0, fs/2], got {f_max:g}")
    if unvoiced not in ("silence", "noise"):
        raise ValueError(f"unvoiced must be 'silence' or 'noise', got {unvoiced!r}")
    rng = as_rng(rng)
    if harmonics is None:
        harmonics = np.arange(1, _max_harmonic(values, f_max) + 1)
    harmonics = np.atleast_1d(np.asarray(harmonics))
    gains = _gains(amplitudes, harmonics)
    start_phases = _harmonic_phases(harmonics, phases, rng)

    length = n_samples(duration, fs)
    t = time_axis(length, fs)
    data = np.zeros((length, len(values)))
    for channel, channel_f0 in enumerate(values):
        voiced = channel_f0 > 0
        harmonic_sum = np.zeros(length)
        gate = np.zeros(length)
        if voiced.any():
            window_index = np.arange(len(channel_f0))
            f0_at_sample = np.interp(
                t, window_times, np.interp(window_index, window_index[voiced], channel_f0[voiced])
            )
            # the trapezoid rule: exact for an F0 linear between samples
            cumulative_f0 = np.concatenate([[0.0], np.cumsum((f0_at_sample[1:] + f0_at_sample[:-1]) / 2)])
            phase = 2 * np.pi / fs * cumulative_f0
            for index, (number, start_phase) in enumerate(zip(harmonics, start_phases, strict=True)):
                freq = number * f0_at_sample
                amplitude = gains(t, freq, number) if callable(gains) else gains[index]
                _add_harmonic(harmonic_sum, amplitude * _taper(freq, f_max), number * phase + start_phase)
            gate = _voicing_gate(t, window_times, voiced, ramp, fs)
        data[:, channel] = gate * harmonic_sum
        if unvoiced == "noise":
            weight = gate.sum()
            power = np.sum(gate * harmonic_sum**2) / weight if weight > 0 else 1.0
            data[:, channel] += (1 - gate) * np.sqrt(power) * rng.standard_normal(length)
    return _finish(data, fs)


def schroeder_complex(
    duration: float,
    fs: float,
    f0: F0Like,
    *,
    n_harmonics: int | None = None,
    sign: int = 1,
    **contour,
) -> Sound:
    """Equal-amplitude harmonic complex with Schroeder phases
    ``sign * pi * n(n+1)/N``. ``n_harmonics`` defaults to all below Nyquist
    (or below ``f_max`` for an F0 contour). ``f0`` and the keyword arguments
    for a contour are as in :func:`harmonic_complex`."""
    n_max = _n_max(f0, fs, contour.get("f_max"))
    count = n_max if n_harmonics is None else min(n_harmonics, n_max)
    return harmonic_complex(
        duration,
        fs,
        f0,
        harmonics=np.arange(1, count + 1),
        phases="schroeder+" if sign > 0 else "schroeder-",
        **contour,
    )


def _waveform(duration, fs, f0, phase, harmonics, amplitudes, kind, contour) -> Sound:
    """A named band-limited waveform as a harmonic complex: harmonic ``n`` has
    amplitude ``amplitudes[i]`` and phase ``n * phase``, as a sine or a cosine."""
    phases = harmonics * phase - (np.pi / 2 if kind == "sin" else 0.0)
    return harmonic_complex(
        duration, fs, f0, harmonics=harmonics, amplitudes=amplitudes, phases=phases, **contour
    )


def _fixed_only(f0: F0Like, name: str) -> float:
    """``f0``, refused unless it is a number."""
    if _contour(f0) is not None:
        raise ValueError(
            f"a {name} that is not band-limited needs a fixed f0; use bandlimited=True for a contour"
        )
    return cast(float, f0)


def square_wave(
    duration: float,
    fs: float,
    f0: F0Like,
    *,
    phase: float = 0.0,
    bandlimited: bool = True,
    **contour,
) -> Sound:
    """Square wave. Band-limited (odd harmonics below Nyquist) unless
    ``bandlimited=False``, which aliases badly at high f0. A band-limited
    square wave also takes an F0 contour, as :func:`harmonic_complex` does."""
    if not bandlimited:
        f0 = _fixed_only(f0, "square wave")
        t = time_axis(n_samples(duration, fs), fs)
        return _finish(np.sign(np.sin(2 * np.pi * f0 * t + phase)), fs)
    numbers = np.arange(1, _n_max(f0, fs, contour.get("f_max")) + 1, 2)
    return _waveform(duration, fs, f0, phase, numbers, 1 / numbers, "sin", contour)


def sawtooth_wave(
    duration: float,
    fs: float,
    f0: F0Like,
    *,
    phase: float = 0.0,
    bandlimited: bool = True,
    **contour,
) -> Sound:
    """Rising sawtooth. Band-limited unless ``bandlimited=False``. A
    band-limited sawtooth also takes an F0 contour, as
    :func:`harmonic_complex` does."""
    if not bandlimited:
        from scipy.signal import sawtooth

        f0 = _fixed_only(f0, "sawtooth")
        t = time_axis(n_samples(duration, fs), fs)
        return _finish(sawtooth(2 * np.pi * f0 * t + phase + np.pi), fs)
    numbers = np.arange(1, _n_max(f0, fs, contour.get("f_max")) + 1)
    return _waveform(duration, fs, f0, phase, numbers, (-1.0) ** (numbers + 1) / numbers, "sin", contour)


def pulse_train(
    duration: float,
    fs: float,
    f0: F0Like,
    *,
    phase: float = 0.0,
    bandlimited: bool = True,
    **contour,
) -> Sound:
    """Periodic pulse (click) train.

    Band-limited: equal-amplitude cosine-phase harmonics up to Nyquist; this
    also takes an F0 contour, as :func:`harmonic_complex` does. Otherwise
    single-sample impulses at the nearest sample to each period.
    ``phase`` (radians of the fundamental) shifts the pulses in time.
    """
    if bandlimited:
        numbers = np.arange(1, _n_max(f0, fs, contour.get("f_max")) + 1)
        return _waveform(duration, fs, f0, phase, numbers, np.ones(len(numbers)), "cos", contour)
    f0 = _fixed_only(f0, "pulse train")
    length = n_samples(duration, fs)
    times = (np.arange(0, duration * f0 + 1) - phase / (2 * np.pi)) / f0
    pulse_samples = np.round(times * fs).astype(int)
    data = np.zeros(length)
    data[pulse_samples[(pulse_samples >= 0) & (pulse_samples < length)]] = 1.0
    return _finish(data, fs)


def linear_chirp(duration: float, fs: float, f0: float, f1: float, *, phase: float = 0.0) -> Sound:
    """Linear frequency sweep from ``f0`` to ``f1``, both below Nyquist."""
    _check_below_nyquist(fs, f0=f0, f1=f1)
    t = time_axis(n_samples(duration, fs), fs)
    return _finish(chirp(t, f0, duration, f1, "linear", phi=np.degrees(phase)), fs)


def exponential_chirp(duration: float, fs: float, f0: float, f1: float, *, phase: float = 0.0) -> Sound:
    """Exponential (log-frequency) sweep from ``f0`` to ``f1``, both below Nyquist."""
    _check_below_nyquist(fs, f0=f0, f1=f1)
    t = time_axis(n_samples(duration, fs), fs)
    return _finish(chirp(t, f0, duration, f1, "logarithmic", phi=np.degrees(phase)), fs)


# ------------------------------------------------------------------- noises
@runtime_checkable
class MeasuredSpectrum(Protocol):
    """Anything with ``level_in_range(freqs)``, levels [dB] that fall to a
    floor outside the frequencies it was measured at, such as a
    :class:`~sonore.views.spectra.Spectrum` (named by what it does, since
    sources sit below views)."""

    def level_in_range(self, freqs: np.ndarray) -> np.ndarray: ...


#: A target spectrum: a function ``f -> dB``, a ``(freqs, dB)`` pair, or a :class:`MeasuredSpectrum`.
SpectrumLike = Callable[[np.ndarray], np.ndarray] | tuple[ArrayLike, ArrayLike] | MeasuredSpectrum


def _spectral_gain(
    freqs: np.ndarray,
    band: tuple[float, float] | None,
    tilt: float,
    spectrum: SpectrumLike | None,
) -> np.ndarray:
    gain = np.ones_like(freqs)
    if band is not None:
        f_lo, f_hi = band
        in_band = (freqs >= f_lo) & (freqs <= f_hi)
        if not in_band.any():
            raise ValueError(
                f"band {band} holds no frequency between 0 and Nyquist; give (f_lo, f_hi) with f_lo < f_hi"
            )
        gain[~in_band] = 0.0
    if tilt:
        with np.errstate(divide="ignore"):
            # any reference frequency would do, since the output is scaled to RMS 1
            gain *= np.where(freqs > 0, (freqs / 1000.0) ** (tilt / (20 * np.log10(2))), 0.0)
    if spectrum is not None:
        if isinstance(spectrum, MeasuredSpectrum):  # e.g. a sonore Spectrum: silent outside its frequencies
            level_db = spectrum.level_in_range(freqs)
        elif callable(spectrum):
            level_db = spectrum(freqs)
        else:
            table_freqs, table_db = map(np.asarray, spectrum)
            level_db = np.interp(freqs, table_freqs, table_db)
        gain *= db_to_amp(level_db)
    return gain


def gaussian_noise(
    duration: float,
    fs: float,
    *,
    band: tuple[float, float] | None = None,
    tilt: float = 0.0,
    spectrum: SpectrumLike | None = None,
    n_channels: int = 1,
    rng: RNG = None,
) -> Sound:
    """Gaussian noise, optionally spectrally shaped.

    White Gaussian noise for the whole duration is shaped in the frequency
    domain: each bin of its FFT is multiplied by ``10^(L(f)/20)``, the target
    level ``L(f)`` in dB at that bin from ``band``, ``tilt`` and ``spectrum``
    together, then transformed back, its mean removed, and scaled to RMS 1.
    The shape is the expected spectrum: the bins of any one draw scatter
    around it, as they do for any Gaussian noise.

    Parameters
    ----------
    band
        ``(f_lo, f_hi)`` passband in Hz (brick-wall).
    tilt
        Spectral slope in dB/octave (``-3`` = pink, power ``1/f``;
        ``-6`` = brown, power ``1/f^2``).
    spectrum
        Target spectrum level in dB (its shape only; the output is scaled to
        RMS 1): a :class:`~sonore.Spectrum`, a function ``f -> dB``, or a
        ``(freqs, dB)`` pair, interpolated linearly in Hz. A ``Spectrum`` is
        silent outside its frequencies, since it was measured only there; a
        pair is held flat beyond its ends.
    n_channels
        Independent noise in each channel.
    """
    rng = as_rng(rng)
    length = n_samples(duration, fs)
    freqs = np.fft.rfftfreq(length, 1 / fs)
    gain = _spectral_gain(freqs, band, tilt, spectrum)
    noise_spectrum = np.fft.rfft(rng.standard_normal((length, n_channels)), axis=0) * gain[:, None]
    data = np.fft.irfft(noise_spectrum, n=length, axis=0)
    data -= data.mean(axis=0)
    return _finish(data, fs)


def correlated_noise(
    duration: float, fs: float, *, corr: float = 1.0, rng: RNG = None, **noise_kwargs
) -> Sound:
    """Two-channel noise whose interaural correlation is exactly ``corr`` (in
    [-1, 1]), each channel at RMS 1. Extra keyword arguments go to
    :func:`gaussian_noise`.

    The symmetric-generator method, made exact as Hartmann and Cho (2011)
    describe: two independent noises ``x1`` and ``x2`` are made orthogonal
    (Gram-Schmidt) and equal in power, then mixed as ``a x1 + b x2`` (left)
    and ``a x1 - b x2`` (right) with ``a^2 - b^2 = corr``. Without those two
    steps each draw would miss ``corr`` by chance, more so for few spectral
    components (narrow bands, short sounds). The correlation is the zero-lag
    one, over the whole sound."""
    if not -1 <= corr <= 1:
        raise ValueError("corr must be in [-1, 1]")
    noise = gaussian_noise(duration, fs, n_channels=2, rng=rng, **noise_kwargs).data
    first, second = noise[:, 0], noise[:, 1]
    second = second - (first @ second) / (first @ first) * first
    second *= np.linalg.norm(first) / np.linalg.norm(second)
    shared_weight, difference_weight = np.sqrt((1 + corr) / 2), np.sqrt((1 - corr) / 2)
    left = shared_weight * first + difference_weight * second
    right = shared_weight * first - difference_weight * second
    return _finish(np.column_stack([left, right]), fs)


def iterated_ripple_noise(
    duration: float,
    fs: float,
    delay: float,
    *,
    gain: float = 1.0,
    iterations: int = 16,
    network: Literal["add-same", "add-original"] = "add-same",
    rng: RNG = None,
    **noise_kwargs,
) -> Sound:
    """Iterated rippled noise (Yost, 1996). Pitch is at ``1/delay``.

    ``network="add-same"`` (IRNS) iterates ``y <- y + g*delay(y)``;
    ``"add-original"`` (IRNO) iterates ``y <- x + g*delay(y)``. Implemented
    exactly in the frequency domain (fractional delays are fine), with a
    warm-up segment discarded so the output is stationary.
    """
    warmup = int(np.ceil(iterations * delay * fs))
    length = n_samples(duration, fs)
    noise = gaussian_noise((length + warmup) / fs, fs, rng=rng, **noise_kwargs).data[:, 0]
    freqs = np.fft.rfftfreq(len(noise), 1 / fs)
    one_pass = gain * np.exp(-2j * np.pi * freqs * delay)
    transfer: np.ndarray
    match network:
        case "add-same":
            transfer = (1 + one_pass) ** iterations
        case "add-original":
            transfer = cast(np.ndarray, sum(one_pass**i for i in range(iterations + 1)))
        case _:
            raise ValueError("network must be 'add-same' or 'add-original'")
    output = np.fft.irfft(np.fft.rfft(noise) * transfer, n=len(noise))[warmup:]
    return _finish(output, fs)


# The Liljencrants-Fant (LF) glottal pulse, and a voiced source made from it
# (docs/design/sources/glottal-source.md). Names follow the papers, an exception to
# sonore's descriptive names: ``tp``, ``te``, ``ta`` (times of peak flow, of the
# main excitation and of the return phase's time constant, in fractions of a
# period), ``alpha``, ``epsilon``, ``omega_g`` and ``e0`` (the waveform's
# constants), and Fant's normalized parameters ``rd``, ``ra``, ``rg``, ``rk``.

#: Fant's (1995) main range of Rd, from tight, adducted to breathy phonation:
#: the range his predictions of Ra, Rg and Rk were fitted to, and the only one
#: sonore accepts (from about 2.6 the pulse no longer peaks at -1 at the
#: excitation, and it grows ever larger as Rd nears 6.6, where Fant's Rk
#: reaches 1).
RD_RANGE = (0.3, 2.7)


#: Spacing of the Rd table used when Rd changes over time: fine enough that
#: interpolated phases of the first 80 harmonics stay within 0.001 rad.
_RD_STEP = 0.002


#: How far past either end of RD_RANGE a value may lie and still be taken as
#: that end: enough for rounding, as in ``np.arange(0.3, 2.71, 0.1)``, whose
#: last value is 2.7000000000000006.
_RD_ROUNDING = 1e-9


def _check_rd(rd_values: ArrayLike) -> np.ndarray:
    """Rd values as an array, refused outside Fant's range and clipped to it
    when they lie past an end by rounding only."""
    values = np.atleast_1d(np.asarray(rd_values, float))
    low, high = RD_RANGE
    outside = values[~((values >= low - _RD_ROUNDING) & (values <= high + _RD_ROUNDING))]
    if outside.size:
        raise ValueError(
            f"Rd = {outside[0]:g} is outside Fant's (1995) range {low}-{high}, "
            "the range his predictions of Ra, Rg and Rk were fitted to"
        )
    return np.clip(values, low, high)


def _excitation_times(rd_values: ArrayLike) -> np.ndarray:
    """The excitation time te, in fractions of a period, for each Rd, from
    Fant's (1995) prediction: te = tp (1 + Rk) with tp = 1 / (2 Rg)."""
    _, rg, rk = _r_parameters(rd_values)
    return (1 + rk) / (2 * rg)


def _r_parameters(rd_values: ArrayLike) -> tuple:
    """Fant's (1995) prediction of (Ra, Rg, Rk) from Rd: his Eqs. 2 and 3 for
    Ra and Rk, and Rg from his Eq. 4 given those. A single Rd gives floats,
    an array of them gives arrays."""
    rd = _check_rd(rd_values)
    ra = (-1 + 4.8 * rd) / 100
    rk = (22.4 + 11.8 * rd) / 100
    rg = rk * (0.5 + 1.2 * rk) / (4 * (0.11 * rd - ra * (0.5 + 1.2 * rk)))
    if np.ndim(rd_values) == 0:
        return float(ra[0]), float(rg[0]), float(rk[0])
    return ra, rg, rk


def _exp_remainder(z: ArrayLike) -> np.ndarray:
    """R(z) = (exp(-z) - 1 + z) / z^2 for z >= 0, which falls from 1/2 at z = 0.

    The LF return phase's integral uses it for z < 1. Below z = 0.1 it is summed as its
    Taylor series, sum over n >= 2 of (-z)^(n - 2) / n!, because the plain
    form loses its digits to cancellation there; twelve terms leave less
    than 1e-16 of relative error.
    """
    z = np.asarray(z, float)
    small = z < 0.1
    series = np.zeros_like(z)
    term = np.full_like(z, 0.5)
    for n in range(2, 14):
        series = series + term
        term = term * (-z) / (n + 1)
    safe_z = np.where(small, 1.0, z)
    return np.where(small, series, (np.expm1(-safe_z) + safe_z) / safe_z**2)


class _LFShape:
    """One period of the LF flow derivative E(x), x in fractions of the
    period, scaled so that E(te) = -1 (Ee = 1):

    - open phase, 0 <= x <= te: E(x) = e0 exp(alpha x) sin(omega_g x),
      omega_g = pi / tp;
    - return phase, te < x <= 1: E(x) = -(exp(-epsilon (x - te))
      - exp(-epsilon (1 - te))) / (epsilon ta), with
      epsilon ta = 1 - exp(-epsilon (1 - te));
    - alpha set so E integrates to zero over the period, e0 so E is
      continuous at te.

    These are Eqs. 1, 11 and 12 of Fant, Liljencrants & Lin (1985), with the
    period's end tc at x = 1.
    """

    def __init__(self, tp: float, te: float, ta: float):
        # te < 2 tp (Rk < 1): with te any later, the open phase's sine passes zero
        # again before the excitation, and the pulse blows up or the flow goes negative
        if not (0 < tp < te < min(1, 2 * tp) and 0 < ta < 1 - te):
            raise ValueError(
                f"no LF pulse with tp = {tp:g}, te = {te:g}, ta = {ta:g} "
                "(it needs 0 < tp < te < 1, te < 2 tp, that is rk < 1, and 0 < ta < 1 - te)"
            )
        self.tp, self.te, self.ta = tp, te, ta
        self.omega_g = np.pi / tp
        self.epsilon = self._solve_epsilon()
        self.alpha = self._solve_alpha()
        self.e0 = -1.0 / (np.exp(self.alpha * te) * np.sin(self.omega_g * te))

    def _solve_epsilon(self) -> float:
        # epsilon ta = 1 - exp(-epsilon (1 - te)), written as g(z) = ta / (1 - te) with
        # z = epsilon (1 - te) and g(z) = (1 - exp(-z)) / z, which falls from 1 at z = 0
        # toward 0. Since g(z) >= 1 - z/2, g at z = 1 - ratio is above the ratio by half
        # that shortfall; at z = 2 / ratio, g is at most ratio / 2. So the root lies between.
        # expm1 keeps g accurate when ta nears 1 - te and z is tiny, where the plain
        # form loses every digit to cancellation.
        closed_length = 1 - self.te
        ratio = self.ta / closed_length
        shortfall = (closed_length - self.ta) / closed_length

        def mismatch(z):
            return -np.expm1(-z) / z - ratio

        z = brentq(mismatch, shortfall, 2 / ratio, xtol=1e-300, rtol=1e-15)
        return z / closed_length

    def _return_integral(self, since_te: np.ndarray) -> np.ndarray:
        """The integral of the return phase from te to te + s, for s = ``since_te``.

        Written plainly it is -(s (g(epsilon s) - exp(-epsilon (1 - te)))) / (epsilon ta),
        with g(y) = (1 - exp(-y)) / y, which is accurate once epsilon s >= 1. Below
        that the two terms nearly cancel, and the same integral is taken as
        -s (ta - s R(epsilon s)) / ta (``_exp_remainder``), using epsilon ta =
        1 - exp(-epsilon (1 - te)); this keeps every digit as ta nears 1 - te,
        where epsilon goes to 0.
        """
        since_te = np.asarray(since_te, float)
        scaled = self.epsilon * since_te
        near = scaled < 1
        near_form = since_te * (self.ta - since_te * _exp_remainder(scaled)) / self.ta
        far_scaled = np.where(near, 1.0, scaled)
        tail = np.exp(-self.epsilon * (1 - self.te))
        far_form = since_te * (-np.expm1(-far_scaled) / far_scaled - tail) / (self.epsilon * self.ta)
        return -np.where(near, near_form, far_form)

    def _return_area(self) -> float:
        return float(self._return_integral(np.array(1 - self.te)))

    def _open_area(self, alpha: float) -> float:
        omega_g, te = self.omega_g, self.te
        integral = (
            np.exp(alpha * te) * (alpha * np.sin(omega_g * te) - omega_g * np.cos(omega_g * te)) + omega_g
        ) / (alpha**2 + omega_g**2)
        return -integral / (np.exp(alpha * te) * np.sin(omega_g * te))

    def _solve_alpha(self) -> float:
        target = -self._return_area()
        refusal = ValueError(
            f"no LF pulse with tp = {self.tp:g}, te = {self.te:g}, ta = {self.ta:g} has zero net "
            "flow that floating point can find (te is too close to tp or to 2 tp)"
        )

        def mismatch(alpha):
            with np.errstate(all="ignore"):
                value = self._open_area(alpha) - target
            if not np.isfinite(value):
                raise refusal
            return value

        lower, upper = -1.0, 1.0
        while mismatch(lower) * mismatch(upper) > 0:
            lower, upper = 2 * lower, 2 * upper
            if upper > 1e4:
                raise refusal
        alpha = brentq(mismatch, lower, upper, xtol=1e-14, rtol=1e-15)
        # the root must leave a net flow small beside the return phase's own area
        if abs(mismatch(alpha)) > 1e-9 * abs(target) + 1e-15:
            raise refusal
        return alpha

    def derivative(self, x: np.ndarray) -> np.ndarray:
        x = np.mod(x, 1.0)
        open_part = self.e0 * np.exp(self.alpha * x) * np.sin(self.omega_g * x)
        # exp(-a) - exp(-b) as expm1(-a) - expm1(-b), accurate when epsilon is tiny
        since_te = np.maximum(x - self.te, 0.0)
        decay = np.expm1(-self.epsilon * since_te) - np.expm1(-self.epsilon * (1 - self.te))
        return_part = -decay / (self.epsilon * self.ta)
        return np.where(x <= self.te, open_part, return_part)

    def flow(self, x: np.ndarray) -> np.ndarray:
        x = np.mod(x, 1.0)
        alpha, omega_g, te = self.alpha, self.omega_g, self.te

        def open_flow(position):
            oscillation = alpha * np.sin(omega_g * position) - omega_g * np.cos(omega_g * position)
            return self.e0 * (np.exp(alpha * position) * oscillation + omega_g) / (alpha**2 + omega_g**2)

        return_flow = open_flow(te) + self._return_integral(np.maximum(x - te, 0.0))
        return np.where(x <= te, open_flow(np.minimum(x, te)), return_flow)

    def harmonics(self, numbers: np.ndarray) -> np.ndarray:
        """c_k = integral over one period of E(x) exp(-2 pi i k x) dx, in closed form."""
        beta = 2 * np.pi * np.asarray(numbers, float)
        te, epsilon, omega_g, alpha = self.te, self.epsilon, self.omega_g, self.alpha

        def exp_integral(rate, stop):  # integral of exp(rate x) from 0 to stop
            return (np.exp(rate * stop) - 1) / rate

        rising = exp_integral(alpha + 1j * (omega_g - beta), te)
        falling = exp_integral(alpha - 1j * (omega_g + beta), te)
        open_part = self.e0 * (rising - falling) / 2j
        # The return phase, -(exp(-epsilon s) - exp(-epsilon (1 - te))) / (epsilon ta) for
        # s = x - te, has the integral exp(-i beta te) (F(epsilon) - exp(-epsilon (1 - te)) F(0))
        # / (epsilon ta), with F(a) the integral of exp(-(a + i beta) s) from 0 to 1 - te.
        # Taken apart as written that loses its digits when epsilon is tiny; dividing out
        # epsilon by hand and using epsilon ta = 1 - exp(-epsilon (1 - te)) leaves this form.
        closed_length, ta = 1 - te, self.ta
        rotation = 1j * beta
        wrap = np.exp(-rotation * closed_length)
        whole_return = (1 - wrap) / rotation  # F(0)
        quotient = (-(1 - wrap) + rotation * ta * wrap) / (rotation * (epsilon + rotation))
        quotient = quotient + ta * whole_return
        return open_part - np.exp(-1j * beta * te) * quotient / ta


@lru_cache(maxsize=4096)
def _shape(ra: float, rg: float, rk: float) -> _LFShape:
    tp = 1 / (2 * rg)
    return _LFShape(tp, tp * (1 + rk), ra)


@lru_cache(maxsize=4096)
def _shape_of_rd(rd: float) -> _LFShape:
    return _shape(*_r_parameters(rd))


def _shape_from(rd, ra, rg, rk) -> _LFShape:
    given = [value is not None for value in (ra, rg, rk)]
    if any(given):
        if not all(given):
            raise ValueError("give all of ra, rg and rk, or rd alone")
        return _shape(float(ra), float(rg), float(rk))
    return _shape_of_rd(float(rd))


def lf_harmonics(
    harmonics: ArrayLike,
    rd: float = 0.7,
    *,
    ra: float | None = None,
    rg: float | None = None,
    rk: float | None = None,
    flow: bool = False,
) -> np.ndarray:
    """Complex Fourier coefficients of the LF pulse, one per harmonic number.

    Harmonic ``k`` of a train of LF pulses is ``2 |c_k| cos(k Phi + angle(c_k))``
    where ``Phi`` is the running phase of F0, so ``c_k`` depends only on ``k``
    and the pulse's shape, not on F0. The coefficients are those of the flow
    derivative scaled to -1 at the main excitation (``Ee = 1``); with ``flow=True``,
    those of the flow itself, ``c_k / (2 pi i k)``, in units of ``Ee * T0``.
    They are exact (a closed form), so a source built from them does not
    alias.

    The shape is set by Fant's (1995) ``rd`` (0.3-2.7, his main range, the
    one his predictions were fitted to; 0.7 is close to his typical adult
    male values), through his prediction of ``ra``, ``rg`` and ``rk`` from
    it; or directly by ``ra = ta/T0``,
    ``rg = T0/(2 tp)`` and ``rk = (te - tp)/tp`` (below 1), given together.
    """
    harmonic_numbers = np.asarray(harmonics)
    if np.any(harmonic_numbers < 1) or np.any(harmonic_numbers != np.round(harmonic_numbers)):
        raise ValueError("harmonic numbers must be whole numbers >= 1")
    coefficients = _shape_from(rd, ra, rg, rk).harmonics(harmonic_numbers)
    return coefficients / (2j * np.pi * harmonic_numbers) if flow else coefficients


def lf_pulse(
    x: ArrayLike,
    rd: float = 0.7,
    *,
    ra: float | None = None,
    rg: float | None = None,
    rk: float | None = None,
    flow: bool = False,
) -> np.ndarray:
    """The LF flow derivative (or with ``flow=True``, the flow) at times ``x``
    in fractions of a period (wrapped into [0, 1)), scaled to -1 at the main
    excitation ``te`` (``Ee = 1``; for the laxest voices, near Rd 2.7, the
    open phase dips slightly below that just before it).

    Evaluating the formula at sample times aliases, most for tense voices
    with an abrupt closure; use it to draw a period, and
    :func:`glottal_source` to make a sound. The shape is set as in
    :func:`lf_harmonics`.
    """
    shape = _shape_from(rd, ra, rg, rk)
    x = np.asarray(x, float)
    return shape.flow(x) if flow else shape.derivative(x)


def _rd_track_gains(rd_times: np.ndarray, rd_values: np.ndarray, harmonic_numbers: np.ndarray, flow: bool):
    """A gain function ``(t, f, n)`` giving harmonic ``n``'s complex
    coefficient at Rd(t): a table over Rd at ``_RD_STEP`` spacing,
    interpolated in log level and unwrapped phase.

    Before the phases are unwrapped, each row is advanced by the delay of
    its own excitation, ``exp(2 pi i n te)``, and the same delay is put back
    at every sample from te at Rd(t), which has a closed form. The sharp
    excitation at te sets most of a high harmonic's phase, so as Rd moves te
    turns harmonic n's phase by 2 pi n times te's change; above about
    harmonic 200 that reaches pi between rows of the table, and unwrapping
    could then take either branch. What is left after removing the delay
    turns slowly (at most 0.12 rad between rows for 960 harmonics), so
    interpolating it is safe for every harmonic below Nyquist.
    """
    low, high = float(rd_values.min()), float(rd_values.max())
    grid = low + _RD_STEP * np.arange(int(np.ceil((high - low) / _RD_STEP)) + 1)
    # the last row may lie up to one step past high, and so past Fant's range;
    # it is only interpolated toward, so take it at the range's end there
    grid = np.minimum(grid, RD_RANGE[1])
    table = np.array([lf_harmonics(harmonic_numbers, rd, flow=flow) for rd in grid])
    table = table * np.exp(2j * np.pi * np.outer(_excitation_times(grid), harmonic_numbers))
    log_levels = np.log(np.abs(table))
    phases = np.unwrap(np.angle(table), axis=0)
    grid_index = np.arange(len(grid))
    column = {int(number): position for position, number in enumerate(harmonic_numbers)}
    cache: dict = {}

    def gain(t, freq, number):
        if cache.get("t") is not t:  # Rd(t) and te(t) once per call of harmonic_complex
            rd_at_sample = np.interp(t, rd_times, rd_values)
            cache.update(
                t=t, position=(rd_at_sample - low) / _RD_STEP, excitation=_excitation_times(rd_at_sample)
            )
        position = cache["position"]
        index = column[int(number)]
        level = np.exp(np.interp(position, grid_index, log_levels[:, index]))
        phase = np.interp(position, grid_index, phases[:, index]) - 2 * np.pi * number * cache["excitation"]
        return 2 * level * np.exp(1j * phase)

    return gain


def glottal_source(
    duration: float,
    fs: float,
    f0: F0Like,
    rd: float | tuple[ArrayLike, ArrayLike] = 0.7,
    *,
    flow: bool = False,
    f_max: float | None = None,
    ramp: float = 0.005,
) -> Sound:
    """A voiced source of LF glottal pulses on a fixed F0 or an F0 contour.

    The LF model (Fant, Liljencrants & Lin, 1985) describes one period of the
    glottal flow derivative: an exponentially growing sinusoid while the
    glottis opens, a sharp negative peak where it closes, and an exponential
    return phase. Fant's (1995) single shape parameter Rd sets the whole
    pulse, from tense, pressed voice (small Rd: short open phase, abrupt
    closure, strong high harmonics) to lax, breathy voice (large Rd: long open
    phase, gradual closure, a dominant fundamental). The design, and the
    checks behind it, are in ``docs/design/sources/glottal-source.md``.

    The pulses are built from their harmonics (:func:`lf_harmonics`) by
    :func:`harmonic_complex`, so they do not alias, each period takes its
    own length on a moving F0, and ``f0``, ``f_max`` and ``ramp`` work as
    there (unvoiced time windows are silent, and a contour that is never
    voiced gives silence). The result is the flow derivative, the source as
    it excites the vocal tract with radiation folded in, or with
    ``flow=True`` the flow itself; normalized to RMS 1.

    ``rd`` is Fant's (1995) shape parameter (0.3-2.7, default 0.7, close to
    his typical adult male values): a number, or a ``(times,
    values)`` track for a voice quality that changes, interpolated to every
    sample. LF models the periodic pulse only: breathy voice also needs
    aspiration noise, as in :func:`~sonore.klatt_synthesize`.
    """
    harmonic_numbers = np.arange(1, _n_max(f0, fs, f_max) + 1)
    if harmonic_numbers.size == 0:
        contour = _contour(f0)
        if contour is not None and not np.any(contour[1] > 0):  # never voiced, as harmonic_complex
            return silence(duration, fs, n_channels=contour[1].shape[0])
        raise ValueError("no harmonic of this F0 fits below f_max")
    if isinstance(rd, numbers.Real):
        coefficients = lf_harmonics(harmonic_numbers, rd, flow=flow)
        amplitudes, phases = 2 * np.abs(coefficients), np.angle(coefficients)
        return harmonic_complex(
            duration,
            fs,
            f0,
            harmonics=harmonic_numbers,
            amplitudes=amplitudes,
            phases=phases,
            f_max=f_max,
            ramp=ramp,
        )
    try:
        rd_times, rd_values = (np.asarray(part, float) for part in cast(tuple, rd))
    except (TypeError, ValueError):
        raise ValueError("rd must be a number or a (times, values) pair") from None
    if rd_times.ndim != 1 or rd_times.shape != rd_values.shape or len(rd_times) == 0:
        raise ValueError("an rd track needs one value per time")
    rd_values = _check_rd(rd_values)
    gains = _rd_track_gains(rd_times, rd_values, harmonic_numbers, flow)
    return harmonic_complex(
        duration, fs, f0, harmonics=harmonic_numbers, amplitudes=gains, f_max=f_max, ramp=ramp
    )
