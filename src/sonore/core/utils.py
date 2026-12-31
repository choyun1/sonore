"""Small numerical helpers: levels and decibels, the ERB and mel scales and
the frequency scales built on them, cents and note names, time axes, random generators, and
internal array helpers used across sonore."""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import resample_poly, sosfiltfilt
from scipy.special import i0

__all__ = [
    "rms",
    "amp_to_db",
    "power_to_db",
    "db_to_power",
    "db_to_amp",
    "freq_to_erb",
    "erb_to_freq",
    "erb_bandwidth",
    "freq_to_mel",
    "mel_to_freq",
    "ratio_to_cents",
    "cents_to_ratio",
    "note_to_freq",
    "FrequencyScale",
    "FREQUENCY_SCALES",
    "cents_scale",
    "n_samples",
    "time_axis",
    "as_rng",
]


def rms(x: ArrayLike, axis: int | None = None) -> np.ndarray | float:
    """Root-mean-square value."""
    return np.sqrt(np.mean(np.square(np.asarray(x)), axis=axis))


def amp_to_db(x: ArrayLike, *, ref: float = 1.0, floor_db: float = -300.0) -> np.ndarray:
    """Amplitude (not power) to decibels: ``20*log10(|x|/ref)``, floored."""
    x = np.abs(np.asarray(x)).astype(float) / ref
    with np.errstate(divide="ignore"):
        return np.maximum(20 * np.log10(x), floor_db)


def power_to_db(x: ArrayLike, *, ref: float = 1.0, floor_db: float = -300.0) -> np.ndarray:
    """Power (not amplitude) to decibels: ``10*log10(x/ref)``, floored at
    ``floor_db``.

    A power is never negative. A negative value is treated as zero and
    returns ``floor_db``, never the level of its absolute value: a tiny
    negative from round-off (a power of -1e-17 where the true value is 0)
    lands where true zeros do, and a negative from a bug upstream shows up
    at the floor instead of as a plausible level. (``amp_to_db`` takes the
    absolute value instead, because amplitudes are signed.)"""
    x = np.maximum(np.asarray(x, dtype=float), 0.0) / ref
    with np.errstate(divide="ignore"):
        return np.maximum(10 * np.log10(x), floor_db)


def db_to_amp(db: ArrayLike) -> np.ndarray:
    """Decibels to amplitude factor: ``10**(db/20)``."""
    return np.power(10.0, np.asarray(db, dtype=float) / 20)


def db_to_power(db: ArrayLike) -> np.ndarray:
    """Decibels to power factor: ``10**(db/10)``."""
    return np.power(10.0, np.asarray(db, dtype=float) / 10)


def freq_to_erb(freq: ArrayLike) -> np.ndarray:
    """Frequency [Hz] to ERB-number [Cams] (Glasberg & Moore, 1990).

    The exact integral of ``1 / erb_bandwidth``, ``9.265 ln(1 + f / 228.8)``.
    The paper prints the rounded form ``21.4 log10(1 + 0.00437 f)``, which
    is about 0.3% higher (15.62 rather than 15.57 Cams at 1 kHz)."""
    return 9.265 * np.log1p(np.asarray(freq, dtype=float) / (24.7 * 9.265))


def erb_to_freq(erb: ArrayLike) -> np.ndarray:
    """ERB-number [Cams] to frequency [Hz]; inverse of :func:`freq_to_erb`."""
    return 24.7 * 9.265 * np.expm1(np.asarray(erb, dtype=float) / 9.265)


def erb_bandwidth(freq: ArrayLike) -> np.ndarray:
    """Equivalent rectangular bandwidth [Hz] of the auditory filter at ``freq``."""
    return 24.7 * (4.37 * np.asarray(freq, dtype=float) / 1000 + 1)


_SLANEY_HZ_PER_MEL = 200 / 3  # linear part: 15 mel at 1000 Hz
_SLANEY_LOG_STEP = np.log(6.4) / 27  # logarithmic part: 27 mel per factor of 6.4


#: The two mel scales: HTK's formula and Slaney's (as librosa uses).
MelScale = Literal["htk", "slaney"]


def freq_to_mel(freq: ArrayLike, *, scale: MelScale = "htk") -> np.ndarray:
    """Frequency [Hz] to mel.

    ``scale="htk"`` is ``2595 log10(1 + f / 700)``, the formula HTK uses,
    as printed in O'Shaughnessy (2000, Eq. 4.2, p. 128), which gives no
    earlier source for it. ``"slaney"`` is the scale of
    Slaney's Auditory Toolbox and librosa: linear below 1 kHz (15 mel at
    1000 Hz) and logarithmic above it (27 mel per factor of 6.4)."""
    freq = np.asarray(freq, dtype=float)
    match scale:
        case "htk":
            return 2595 * np.log10(1 + freq / 700)
        case "slaney":
            above = 15 + np.log(np.maximum(freq, 1000) / 1000) / _SLANEY_LOG_STEP
            return np.where(freq < 1000, freq / _SLANEY_HZ_PER_MEL, above)
        case _:
            raise ValueError(f"scale must be 'htk' or 'slaney', not {scale!r}")


def mel_to_freq(mel: ArrayLike, *, scale: MelScale = "htk") -> np.ndarray:
    """Mel to frequency [Hz]; the inverse of :func:`freq_to_mel`."""
    mel = np.asarray(mel, dtype=float)
    match scale:
        case "htk":
            return 700 * (10 ** (mel / 2595) - 1)
        case "slaney":
            above = 1000 * np.exp(_SLANEY_LOG_STEP * (np.maximum(mel, 15) - 15))
            return np.where(mel < 15, mel * _SLANEY_HZ_PER_MEL, above)
        case _:
            raise ValueError(f"scale must be 'htk' or 'slaney', not {scale!r}")


def ratio_to_cents(ratio: ArrayLike) -> np.ndarray:
    """The size of a frequency ratio in cents, ``1200 log2(ratio)``: an
    octave (2) is 1200 cents, an equal-tempered semitone 100, a just fifth
    (3/2) 702.0."""
    return 1200 * np.log2(np.asarray(ratio, float))


def cents_to_ratio(cents: ArrayLike) -> np.ndarray:
    """The frequency ratio of an interval ``cents`` wide, ``2 ** (cents / 1200)``."""
    return np.exp2(np.asarray(cents, float) / 1200)


# Semitones above C within an octave, for note names
_NOTE_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTALS = {"#": 1, "\u266f": 1, "b": -1, "\u266d": -1}


def note_to_freq(note: str, *, a4: float = 440.0) -> float:
    """The frequency [Hz] of a note name such as ``"A4"``, ``"C#3"`` or
    ``"Bb2"`` in equal temperament, with A4 at ``a4`` Hz (by default 440 Hz,
    the standard pitch of ISO 16).

    Scientific pitch notation: a letter A-G (either case), then any number
    of sharps (``#`` or ♯) and flats (``b`` or ♭), then the octave as a whole
    number, which may be negative; octave 4 starts at middle C. Spaces
    around the name are ignored; nothing else is accepted."""
    if not a4 > 0:
        raise ValueError(f"a4 must be a frequency above 0 Hz, not {a4!r}")
    name = note.strip()
    letter, rest = name[:1].upper(), name[1:]
    if letter not in _NOTE_STEPS:
        raise ValueError(f"note must start with a letter A-G, as in 'A4' or 'C#3', not {note!r}")
    step = _NOTE_STEPS[letter]
    while rest[:1] in _ACCIDENTALS:
        step += _ACCIDENTALS[rest[:1]]
        rest = rest[1:]
    if not re.fullmatch(r"-?[0-9]+", rest):
        raise ValueError(f"note must end with an octave number, as in 'A4' or 'C#3', not {note!r}")
    octave = int(rest)
    semitones_from_a4 = step - 9 + 12 * (octave - 4)
    return float(a4 * cents_to_ratio(100 * semitones_from_a4))


def _identity(value):
    return value


# Named wrappers rather than np.log2 and np.exp2 themselves, whose stub types
# don't match FrequencyScale's conversions; the values are the same.
def _octaves(freqs: ArrayLike) -> np.ndarray:
    return np.log2(np.asarray(freqs, dtype=float))


def _octaves_to_freq(octaves: ArrayLike) -> np.ndarray:
    return np.exp2(np.asarray(octaves, dtype=float))


@dataclass(frozen=True)
class FrequencyScale:
    """A frequency axis, such as the one filterbank centers are equally
    spaced on: its ``name``, the ``unit`` of one step on it, and the
    conversions to and from Hz."""

    name: str
    unit: str
    to_scale: Callable[[ArrayLike], np.ndarray]  # Hz to scale units
    from_scale: Callable[[ArrayLike], np.ndarray]  # scale units to Hz

    def __post_init__(self):
        # A mismatched or mistyped pair would still build a bank, with every
        # filter in the wrong place; check a round trip where the scale is defined.
        freqs = np.array([100.0, 1000.0, 10000.0])
        with np.errstate(all="ignore"):
            back = np.asarray(self.from_scale(self.to_scale(freqs)), float)
        defined = np.isfinite(back)
        if not np.allclose(back[defined], freqs[defined], rtol=1e-9):
            raise ValueError(
                f"scale {self.name!r}: from_scale(to_scale(f)) does not give f back "
                f"({freqs[defined]} Hz -> {back[defined]} Hz): the two conversions must invert each other"
            )


def cents_scale(reference: float = 440.0) -> FrequencyScale:
    """Cents from ``reference`` [Hz]: ``1200 log2(f / reference)``. By
    default the reference is A4 at 440 Hz, the standard pitch of ISO 16, so
    whole hundreds of cents are the notes of equal temperament.
    A factor of 2 is 1200 cents and an equal-tempered semitone 100, so a
    filterbank on this scale with ``spacing=100`` has one band per semitone.
    The reference only shifts the positions: the bank is the one built on
    octaves with ``spacing=1/12``. The same reference gives the same scale,
    so ``cents_scale(440) == cents_scale()``."""
    if not reference > 0:
        raise ValueError(f"reference must be a frequency above 0 Hz, not {reference!r}")
    return _cents_scale(float(reference))


@functools.cache  # one scale per reference: scales hold functions, which compare equal only to themselves
def _cents_scale(reference: float) -> FrequencyScale:
    return FrequencyScale(
        "cents",
        "cent",
        lambda freq: ratio_to_cents(np.asarray(freq, float) / reference),
        lambda cents: reference * cents_to_ratio(cents),
    )


#: The name of a scale in :data:`FREQUENCY_SCALES` (any capitalization works).
ScaleName = Literal["erb", "octave", "cents", "mel", "linear"]
#: Where shorter sounds sit when lengths are matched: at the start, centered, or at the end.
Align = Literal["start", "center", "end"]

#: The scales a filterbank can be built on by name: the ERB-number scale
#: (Glasberg & Moore, 1990), octaves (log2 frequency), cents from A4 at 440 Hz (ISO 16),
#: the HTK mel scale, and Hz.
FREQUENCY_SCALES = {
    "erb": FrequencyScale("erb", "ERB", freq_to_erb, erb_to_freq),
    "octave": FrequencyScale("octave", "oct", _octaves, _octaves_to_freq),
    "cents": cents_scale(),
    "mel": FrequencyScale("mel", "mel", freq_to_mel, mel_to_freq),
    "linear": FrequencyScale("linear", "Hz", _identity, _identity),
}


def _as_frequency_scale(scale: ScaleName | FrequencyScale) -> FrequencyScale:
    if isinstance(scale, FrequencyScale):
        return scale
    try:
        return FREQUENCY_SCALES[scale.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"scale must be one of {sorted(FREQUENCY_SCALES)} or a FrequencyScale, not {scale!r}"
        ) from None


def n_samples(duration: float, fs: float) -> int:
    """Number of samples in ``duration`` seconds, rounded to the nearest whole
    number rather than floored (exact halves round to even, as Python's
    ``round`` does)."""
    return int(round(duration * fs))


def time_axis(n: int, fs: float) -> np.ndarray:
    """Sample times ``k/fs``. Use this instead of ``np.linspace(0, dur, n)``,
    whose spacing is ``dur/(n-1)`` rather than ``1/fs``."""
    return np.arange(n) / fs


#: A random seed, a NumPy ``Generator``, or None for fresh entropy.
RNG = int | np.random.Generator | None


def as_rng(rng: RNG) -> np.random.Generator:
    """Accept a seed, a Generator, or None and return a Generator."""
    return np.random.default_rng(rng)


# Internal helpers on plain arrays, imported by other modules of sonore. They
# are not in processing.py because Sound uses two of them and processing
# imports Sound; an underscore name is never API (docs/design/layout.md).


def _parabola_vertex(before: np.ndarray, at: np.ndarray, after: np.ndarray, dip: bool = False) -> np.ndarray:
    """Offset, in samples, of the vertex of the parabola through three equally
    spaced values (``at`` in the middle): the usual sub-sample refinement of a
    peak or a dip. The offset is 0 where the parabola is flat, and with
    ``dip=True`` also where it opens downward (no dip to refine)."""
    curvature = before - 2 * at + after
    curved = curvature > 0 if dip else curvature != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(curved, 0.5 * (before - after) / curvature, 0.0)


def _resample_poly(data: np.ndarray, fs: float, fs_new: float, axis: int = 0, **kwargs) -> np.ndarray:
    """Polyphase resampling of ``data`` along ``axis`` from ``fs`` to ``fs_new``, the
    rate ratio approximated by a fraction with denominator at most 10000.
    ``kwargs`` go to ``scipy.signal.resample_poly`` (``padtype``)."""
    ratio = Fraction(fs_new / fs).limit_denominator(10000)
    return resample_poly(data, ratio.numerator, ratio.denominator, axis=axis, **kwargs)


def _check_long_enough(n_samples: int, minimum: int, what: str) -> None:
    """Refuse a sound shorter than ``minimum`` samples, naming ``what`` needs
    that many, so the error says what is wrong in sonore's terms instead of
    in those of the SciPy routine that would otherwise fail on it."""
    if n_samples >= minimum:
        return
    if n_samples == 0:
        at_least = "one sample" if minimum == 1 else f"{minimum} samples"
        raise ValueError(f"the sound is empty; {what} needs at least {at_least}")
    raise ValueError(f"the sound ({n_samples} samples) is shorter than {what} ({minimum} samples)")


def _zero_phase_sos(sos: np.ndarray, data: np.ndarray, axis: int = 0) -> np.ndarray:
    """``scipy.signal.sosfiltfilt`` with a length check first. Run forward and
    backward, the filter pads each end with a reflection of the signal
    ``3 * n_taps`` samples long (SciPy's default ``padlen``), so the signal
    must be longer than that."""
    n_taps = 2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    _check_long_enough(data.shape[axis], 3 * n_taps + 1, "a zero-phase filter's padding")
    return sosfiltfilt(sos, data, axis=axis)


def _fit_length(data: np.ndarray, length: int, mode: Literal["constant", "edge"] = "constant") -> np.ndarray:
    """``data`` cut or padded at the end (axis 0) to ``length`` samples; ``mode``
    is ``np.pad``'s (zeros by default, ``"edge"`` repeats the last sample)."""
    if data.shape[0] >= length:
        return data[:length]
    return np.pad(data, [(0, length - data.shape[0])] + [(0, 0)] * (data.ndim - 1), mode=mode)


def _phase_ramp_delay(data: np.ndarray, shift: ArrayLike, n_fft: int, n_out: int) -> np.ndarray:
    """Delay signals along the last axis by ``shift`` samples (fractional, one per
    signal, broadcast over the leading axes) with an FFT phase ramp: band-limited
    interpolation. ``n_fft`` must leave room for the delay and the sinc tails, which
    otherwise wrap around; the first ``n_out`` samples are returned."""
    spectrum = np.fft.rfft(data, n=n_fft, axis=-1)
    freqs = np.fft.rfftfreq(n_fft)
    spectrum *= np.exp(-2j * np.pi * freqs * np.asarray(shift)[..., None])
    return np.fft.irfft(spectrum, n=n_fft, axis=-1)[..., :n_out]


_READ_HALF_WIDTH = 16  # the windowed sinc spans 32 samples
_READ_KAISER_BETA = 8.0
_READ_PHASES = 512  # fractional positions at which the windowed sinc is tabulated


def _windowed_sinc_table() -> np.ndarray:
    """The 32 taps of the Kaiser-windowed sinc for reading at a fraction
    k / _READ_PHASES of a sample past a whole sample, k = 0 .. _READ_PHASES,
    shape (_READ_PHASES + 1, 32)."""
    fraction = np.arange(_READ_PHASES + 1) / _READ_PHASES
    distance = fraction[:, None] - np.arange(-_READ_HALF_WIDTH + 1, _READ_HALF_WIDTH + 1)[None, :]
    window = i0(_READ_KAISER_BETA * np.sqrt(np.clip(1 - (distance / _READ_HALF_WIDTH) ** 2, 0, None)))
    return np.sinc(distance) * window / i0(_READ_KAISER_BETA)


_SINC_TABLE = _windowed_sinc_table()


def _read_between_samples(
    signal: np.ndarray, positions: np.ndarray, *, stretch: float = 1.0, chunk: int = 32768
) -> np.ndarray:
    """``signal`` read at fractional sample ``positions`` with a 32-sample
    Kaiser-windowed sinc; zero outside the signal. The taps are interpolated
    linearly between 512 tabulated fractions of a sample, which changes the
    result by -117 dB for white noise. For a tone, the error is about -90 dB re the
    signal up to a third of the sampling rate and -80 dB at 0.42 of it
    (20 kHz at 48 kHz); above that the sinc rolls off.

    ``stretch`` above 1 widens the sinc that many times and scales it down by
    as much, which lowers its cutoff to fs / (2 * stretch): reading every
    ``stretch`` samples then filters out what would otherwise fold back below
    the new Nyquist frequency."""
    if stretch < 1:
        raise ValueError("stretch must be at least 1")
    reach = int(np.ceil(_READ_HALF_WIDTH * stretch))
    margin = 2 * reach
    padded = np.concatenate([np.zeros(margin), signal, np.zeros(margin)])
    offsets = np.arange(-reach + 1, reach + 1)
    out = np.zeros(len(positions))
    inside = np.flatnonzero((positions > -reach) & (positions < len(signal) + reach - 1))
    for start in range(0, len(inside), chunk):
        rows = inside[start : start + chunk]
        whole = np.floor(positions[rows]).astype(int)
        samples = padded[whole[:, None] + offsets[None, :] + margin]
        if stretch == 1:
            phase = (positions[rows] - whole) * _READ_PHASES
            below = np.minimum(phase.astype(int), _READ_PHASES - 1)
            above_share = (phase - below)[:, None]
            taps = _SINC_TABLE[below] * (1 - above_share) + _SINC_TABLE[below + 1] * above_share
        else:
            # The stretched sinc at u = distance / stretch is the table's tap for the
            # whole-sample offset -floor(u), read at the fraction u - floor(u).
            distance = (positions[rows, None] - (whole[:, None] + offsets[None, :])) / stretch
            column = _READ_HALF_WIDTH - 1 - np.floor(distance).astype(int)
            phase = (distance - np.floor(distance)) * _READ_PHASES
            below = np.minimum(phase.astype(int), _READ_PHASES - 1)
            within = (column >= 0) & (column < 2 * _READ_HALF_WIDTH)
            column = np.clip(column, 0, 2 * _READ_HALF_WIDTH - 1)
            above_share = phase - below
            taps = (
                _SINC_TABLE[below, column] * (1 - above_share) + _SINC_TABLE[below + 1, column] * above_share
            )
            taps = np.where(within, taps, 0.0) / stretch
        out[rows] = np.einsum("ij,ij->i", samples, taps)
    return out
