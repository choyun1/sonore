"""A Klatt-style cascade/parallel formant synthesizer.

Speech from named acoustic parameters, after Klatt (1980): a voiced source
and two noise sources, formant resonators in cascade (voicing and
aspiration) and in parallel (frication), and radiation from the lips. Every
control is something visible on a spectrogram, so the source-filter model
can be taken apart one parameter at a time, and stimuli such as vowel and
/ba/-/da/-/ga/ continua are set exactly. The design, and the checks behind
it, are in ``docs/design/sources/klatt.md``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import cast

import numpy as np
from scipy.signal import firwin, resample_poly

from sonore.core.processing import (
    Track,
    _check_resonance,
    _resonator_coefs,
    _track,
    antiresonator,
    resonator,
)
from sonore.core.sound import Sound
from sonore.core.utils import as_rng, db_to_amp, n_samples, time_axis
from sonore.sources.waveforms import RNG, F0Contour, _finish, glottal_source, harmonic_complex

__all__ = ["KLATT_DEFAULTS", "klatt_synthesize", "klatt_continuum"]

#: Every parameter :func:`klatt_synthesize` takes, with its default: a
#: neutral adult male vowel, voiced at 100 Hz, with no noise. Frequencies and
#: bandwidths are in Hz, amplitudes in dB (60 = the source at unit level, 0
#: or less = off).
KLATT_DEFAULTS = MappingProxyType(
    {
        "F0": 100.0,  # fundamental frequency; 0 = unvoiced
        "AV": 60.0,  # voicing amplitude
        "SS": 1,  # voicing source: 1 = impulses through a glottal low-pass, 3 = LF pulses
        "RD": 0.7,  # shape of the LF pulses (SS = 3): Fant's Rd, tense 0.3 to lax 2.7
        "AH": 0.0,  # aspiration amplitude (through the cascade)
        "AF": 0.0,  # frication amplitude (through the parallel branch)
        "AB": 0.0,  # frication bypassing the formants (flat)
        "F1": 500.0,
        "B1": 60.0,
        "F2": 1500.0,
        "B2": 90.0,
        "F3": 2500.0,
        "B3": 150.0,
        "F4": 3500.0,
        "B4": 200.0,
        "F5": 4500.0,
        "B5": 250.0,
        "F6": 4900.0,  # parallel branch only
        "B6": 1000.0,
        "A1": 0.0,  # parallel formant amplitudes; A1 must stay 0 (voicing goes through the cascade)
        "A2": 0.0,
        "A3": 0.0,
        "A4": 0.0,
        "A5": 0.0,
        "A6": 0.0,
        "FNP": 250.0,  # nasal pole and zero; equal values cancel (no nasality)
        "BNP": 100.0,
        "FNZ": 250.0,
        "BNZ": 100.0,
    }
)

_CASCADE = (1, 2, 3, 4, 5)
_PARALLEL = (2, 3, 4, 5, 6)

#: Speed of sound in the vocal tract [m/s], for the resonances of a uniform
#: tube. Warm, moist air in the tract is faster than room air (343 m/s); 350
#: makes the default 17.5 cm tube's resonances odd multiples of exactly
#: 500 Hz, the frequencies of KLATT_DEFAULTS' neutral vowel.
_TRACT_SPEED_OF_SOUND = 350.0
#: How long an added resonance takes to fade in or out when a moving top
#: formant comes within a bandwidth of it [s]; switching it at once would click.
_HIGHER_RESONANCE_FADE = 0.005


def _gain(level_db):
    """dB (60 = unit) to a linear gain; 0 dB or less is silence."""
    level_db = np.asarray(level_db, float)
    return np.where(level_db > 0, db_to_amp(level_db - 60), 0.0)


def _resonator_gain(f_res, bw, f, fs: float):
    """|H(f)| of Klatt's resonator at ``f_res`` with bandwidth ``bw``."""
    a, b, c = _resonator_coefs(f_res, bw, fs)
    z_inv = np.exp(-2j * np.pi * np.asarray(f, float) / fs)
    return np.abs(a / (1 - b * z_inv - c * z_inv**2))


def _rgp(f, fs: float):
    """Klatt's glottal low-pass RGP (a resonator at 0 Hz, 100 Hz wide): the
    harmonic amplitudes of an impulse train shaped by it, falling about
    12 dB per octave above 50 Hz."""
    return _resonator_gain(0.0, 100.0, f, fs)


def klatt_synthesize(
    duration: float,
    fs: float,
    params: Mapping[str, Track | F0Contour] | None = None,
    *,
    rng: RNG = None,
    higher_resonances: bool = False,
    tract_length: float = 0.175,
    **kwargs: Track | F0Contour,
) -> Sound:
    """Speech from Klatt's (1980) parameters, as a cascade/parallel formant synthesizer.

    Parameters are given by Klatt's names, in ``params`` (a mapping, such as
    one made by :func:`klatt_continuum`) or as keyword arguments, which take
    precedence; anything not given takes its value in :data:`KLATT_DEFAULTS`.
    Each is a number, or a ``(times, values)`` pair: times in seconds,
    interpolated linearly to every sample and held beyond the ends. A table
    of values every 5 ms, as Klatt used, is the pair
    ``(0.005 * np.arange(len(values)), values)``. ``F0`` may also be an
    :class:`~sonore.F0Track`, to resynthesize a measured pitch contour.

    - **Sources.** Voicing: harmonics of ``F0`` (:func:`harmonic_complex`, so
      the pitch can glide with no phase jumps or aliasing) at level ``AV``,
      with the spectrum set by the source switch ``SS``, numbered as in
      KLSYN88 (Klatt & Klatt, 1990). ``SS = 1`` (the default): Klatt's (1980)
      impulses through his glottal low-pass, falling about 12 dB per octave.
      ``SS = 3``: Liljencrants-Fant glottal pulses (:func:`glottal_source`),
      their shape set by Fant's ``RD``, from tense (0.3, strong high
      harmonics) to lax (2.7, a dominant fundamental); at the default 0.7
      its 3 kHz harmonic is about 12 dB weaker, relative to the first, than
      with ``SS = 1``.
      KLSYN88's ``SS = 2`` (KLGLOTT88) is not included. Where ``F0`` is 0
      the harmonics are switched off. Aspiration
      (``AH``) and frication (``AF``, ``AB``): white Gaussian noise. While
      voicing is on, both noises are amplitude modulated by a square wave at
      ``F0``, 50% deep, as in Klatt's synthesizer: full level in the half
      period that starts at each impulse of ``SS = 1`` (periods counted from
      t = 0 with the harmonics' own phase), half level in the other.
    - **Cascade branch.** Voicing and aspiration pass through the nasal pole
      and zero (``FNP``, ``BNP``, ``FNZ``, ``BNZ``) and formants 1-5
      (``F1``-``F5``, bandwidths ``B1``-``B5``) in series: formant levels
      follow from the frequencies, as in a vowel. A formant default at or
      above Nyquist is left out (``F5`` at ``fs`` of 9 kHz or below).
    - **Parallel branch.** Frication passes through formants 2-6 side by
      side, each at its own level ``A2``-``A6`` (dB at the formant's peak),
      added with alternating signs, as in Klatt's (1980) program: there
      formants 2-6 get the frication as white noise, and formant 1 gets
      voicing only, which goes through the cascade here, so ``A1`` must stay
      0. ``AB`` subtracts the frication (at level ``AF``) with no formants,
      as Klatt's bypass does, so it is silent unless ``AF`` is on.
    - **Radiation.** The voiced source is differenced (+6 dB per octave), the
      radiation from the lips; the noises are white as they leave the lips.

    Amplitudes are in dB: at 60 the voiced source has RMS 1 as it leaves the
    lips (before the formants), and so does each noise where voicing is off;
    each 20 dB is a factor of 10, and 0 or less is off. It does not equalize
    two things. While voicing is on, the 50% modulation leaves a noise 2.0 dB
    below that. And after the formants, voicing and noise at the same value
    differ by an amount that depends on F0, because the harmonics fall at
    different places against the formants while noise fills every frequency:
    through an /a/ (F1-F5 at 730, 1090, 2440, 3400 and 4500 Hz) with
    ``SS = 1``, unvoiced aspiration re voicing is -0.7 dB at 90 Hz, +0.2 at
    100, +0.3 at 110, -1.4 at 125, -2.4 at 150 and 0.0 at 200 Hz
    (``tools/check_klatt_claims.py``, C7). The result is normalized to RMS 1,
    like every generator; relative levels within one call are kept. Klatt's
    quasi-sinusoidal voicing (``AVS``) and KLSYN88's other voice-quality
    controls (open quotient, spectral tilt, flutter, double pulsing) are not
    included.

    ``rng`` seeds the noise, so a call can be repeated exactly.

    **Higher resonances** (``higher_resonances=True``; off by default, so
    existing sounds do not change). A real vocal tract has resonances above
    F5, about every 1 kHz, and each one raises the spectrum below it. Klatt
    ran his five-formant cascade at 10 kHz, where the digital response's
    repeats happen to stand in for them (Gold & Rabiner, 1968); at higher
    rates they are missing, and for the neutral vowel the cascade at
    44.1 kHz is 31 dB below Klatt's own at 4 kHz. With this option the
    cascade also holds a uniform tube's resonances above the top formant,
    at its sixth and higher resonances, odd multiples of
    ``c / (4 * tract_length)`` (``tract_length`` in meters, ``c`` = 350 m/s;
    5.5, 6.5, 7.5 kHz and so on for the default 17.5 cm), with ``B5``'s
    bandwidth; F1 to F5 stand for the first five. The whole synthesizer runs at an internal rate that
    is a whole multiple of four times that spacing and at least ``fs``, with the
    resonances built up to its Nyquist, and the result is resampled to
    ``fs``: at such a rate the response's repeats fall on the tube's own
    resonances, so the cascade matches a lossy analog tube at any ``fs`` and
    any tract length (``docs/design/sources/klatt-higher-poles.md``, tables
    1 and 2, and H1). An added resonance less than one bandwidth above the
    top formant would merge with it and raise its level, so it is left out
    while the top formant (F5, or the highest one present) is that close,
    fading in and out over 5 ms. The noise then comes out differently for
    the same ``rng``, since it is drawn at the internal rate.
    """
    settings: dict[str, Track] = dict(KLATT_DEFAULTS)
    given = dict(params or {}) | kwargs
    unknown = sorted(set(given) - set(settings))
    if unknown:
        raise ValueError(f"unknown Klatt parameter(s) {unknown}; the names are {sorted(settings)}")
    for name, value in given.items():
        match value:
            case object(t=times, f0=values) if name == "F0":  # an F0Track or any F0 contour object
                settings[name] = (np.asarray(times, float), np.ravel(values))
            case _:
                settings[name] = cast(Track, value)
    source_switch = settings["SS"]
    if not isinstance(source_switch, numbers.Real) or source_switch not in (1, 2, 3):
        raise ValueError(f"SS must be 1 (impulses) or 3 (LF pulses), got {source_switch!r}")
    if source_switch == 2:
        raise ValueError("SS = 2 (the KLGLOTT88 source) is not implemented; use 1 or 3")
    rng = as_rng(rng)
    if not higher_resonances:
        return _finish(_synthesize(duration, fs, settings, given, rng, None), fs)
    if not (isinstance(tract_length, numbers.Real) and 0.05 <= tract_length <= 0.3):
        raise ValueError(f"tract_length is in meters, from 0.05 to 0.3; got {tract_length!r}")
    # An internal rate that is a whole multiple of twice the tube's spacing,
    # so that the resonances' repeats above Nyquist land on the tube's own
    # (klatt-higher-poles.md, table 2). It is a multiple of four times the
    # spacing, so that Nyquist falls between two resonances: one exactly at
    # Nyquist cannot be built, and leaving it out tilts the spectrum by
    # about 1 dB below 7 kHz. The spacing is moved by at most a few parts
    # per million so that the rate is a simple fraction of fs.
    spacing = _TRACT_SPEED_OF_SOUND / (4 * tract_length)
    multiple = math.ceil(fs / (4 * spacing))
    ratio = Fraction(fs / (4 * multiple * spacing)).limit_denominator(1000)
    internal_fs = fs * ratio.denominator / ratio.numerator
    out = _synthesize(duration, internal_fs, settings, given, rng, internal_fs / (4 * multiple))
    if ratio != 1:
        # SciPy's default anti-aliasing filter is already 0.8 dB down at
        # 10 kHz when going from 23 to 22.05 kHz; a longer one that passes up
        # to 95% of the lower Nyquist keeps more of the band flat.
        up, down = ratio.numerator, ratio.denominator
        taps = firwin(2 * 64 * max(up, down) + 1, 0.95 / max(up, down), window=("kaiser", 8.0))
        out = resample_poly(out, up, down, window=up * taps)
    length = n_samples(duration, fs)
    out = np.concatenate([out[:length], np.zeros(max(0, length - len(out)))])
    return _finish(out, fs)


def _synthesize(
    duration: float,
    fs: float,
    settings: dict[str, Track],
    given: Mapping[str, object],
    rng: np.random.Generator,
    spacing: float | None,
) -> np.ndarray:
    """The synthesizer at rate ``fs``, before normalization. With ``spacing``
    (Hz), a uniform tube's resonances at odd multiples of it, above the top
    formant and below Nyquist, are added to the cascade."""
    source_switch = settings["SS"]
    length = n_samples(duration, fs)
    t = time_axis(length, fs)

    def track(name):
        return np.broadcast_to(_track(settings[name], t, name), t.shape)

    def formant(k):
        f, bw = _track(settings[f"F{k}"], t, f"F{k}"), _track(settings[f"B{k}"], t, f"B{k}")
        if f"F{k}" not in given and np.any(np.asarray(f) >= fs / 2):
            return None  # a default formant that doesn't fit at this rate
        _check_resonance(f, bw, fs)
        return settings[f"F{k}"], settings[f"B{k}"]

    # --- sources
    f0 = track("F0")
    if np.any(f0 < 0):
        raise ValueError("F0 must be >= 0 (0 where unvoiced)")
    av = _gain(track("AV"))
    contour = ([0.0], [settings["F0"]]) if isinstance(settings["F0"], numbers.Real) else settings["F0"]
    voice = np.zeros(length)
    if np.any(av > 0) and np.any(f0 > 0):
        if source_switch == 1:
            glottal = harmonic_complex(duration, fs, contour, amplitudes=lambda _, f: _rgp(f, fs)).data[:, 0]
        else:  # the LF flow, so that the lips' difference makes its derivative
            glottal = glottal_source(duration, fs, contour, settings["RD"], flow=True).data[:, 0]
        # Radiation from the lips, a first difference taken from the first
        # value, so the sound does not open with a click; then RMS 1 where voiced.
        lips = np.diff(glottal, prepend=glottal[:1])
        voice = av * lips / np.sqrt(np.mean(lips[glottal != 0] ** 2))
    # Noise modulated at F0 while voiced: full level in the first half of
    # each period, half in the second.
    phase = np.concatenate([[0.0], np.cumsum((f0[1:] + f0[:-1]) / 2)]) / fs
    voiced = (f0 > 0) & (av > 0)
    modulation = np.where(voiced & (np.mod(phase, 1.0) >= 0.5), 0.5, 1.0)
    noise = rng.standard_normal(length) * modulation

    # --- cascade: voicing and aspiration
    cascade = Sound(voice + _gain(track("AH")) * noise, fs)
    cascade = resonator(cascade, settings["FNP"], settings["BNP"])
    cascade = antiresonator(cascade, settings["FNZ"], settings["BNZ"])
    present = []
    for k in _CASCADE:
        formant_pair = formant(k)
        if formant_pair is not None:
            cascade = resonator(cascade, *formant_pair)
            present.append(k)
    out = cascade.data[:, 0]
    if spacing is not None and present:
        out = _add_higher_resonances(out, fs, spacing, track(f"F{present[-1]}"), settings["B5"], track("B5"))

    # --- parallel: frication
    # In Klatt's (1980) listing, formants 2-4 get "fric noise plus first-diff.
    # voicing", formants 5 and 6 the frication alone, and formant 1 voicing
    # only; the bypass is subtracted. Voicing goes through the cascade here,
    # as in Klatt's cascade configuration, where his code zeroes the voicing
    # input to the parallel branch. So the frication reaches formants 2-6 as
    # white noise, not differenced, and A1 has nothing to excite.
    if np.any(_gain(track("A1")) > 0):
        raise ValueError(
            "A1 is on, but in Klatt's synthesizer the parallel first formant is excited by voicing "
            "only, and voicing goes through the cascade here; frication reaches formants 2-6 (A2-A6)"
        )
    frication = _gain(track("AF")) * noise
    if np.any(frication):
        for k in _PARALLEL:
            a_k = _gain(track(f"A{k}"))
            if not np.any(a_k > 0):
                continue
            formant_pair = formant(k)
            if formant_pair is None:
                raise ValueError(f"A{k} is on, but F{k} is at or above Nyquist ({fs / 2:g} Hz)")
            formant_out = resonator(Sound(frication, fs), *formant_pair).data[:, 0]
            peak = _resonator_gain(track(f"F{k}"), track(f"B{k}"), track(f"F{k}"), fs)
            out = out + (-1) ** (k + 1) * a_k / peak * formant_out
        out = out - _gain(track("AB")) * frication

    return out


def _add_higher_resonances(x: np.ndarray, fs: float, spacing: float, top, bandwidth: Track, bandwidth_values):
    """``x`` through resonators at the tube's sixth and higher resonances
    (odd multiples of ``spacing``, from 11 times it) below Nyquist that lie
    more than a bandwidth above the top formant ``top`` (per sample). They
    start at the sixth because F1 to F5 stand for the first five: a tube has
    one resonance per twice the spacing, so adding the fourth or fifth again
    after a singer's low F3-F5 cluster would give the tract more resonances
    below 5 kHz than it has, and raise the cluster's level. A resonance that
    is that far above only some of the time is cross-faded with its input
    over _HIGHER_RESONANCE_FADE, so it comes and goes without a click."""
    fade_length = max(1, round(_HIGHER_RESONANCE_FADE * fs))
    fade_kernel = np.ones(fade_length) / fade_length
    frequency = 11 * spacing
    while frequency < fs / 2:
        clear = frequency > np.asarray(top) + np.asarray(bandwidth_values)
        if np.all(clear):
            x = resonator(Sound(x, fs), frequency, bandwidth).data[:, 0]
        elif np.any(clear):
            # Edge values are held so the fade does not pull the ends toward 0.
            padded = np.pad(clear.astype(float), fade_length, mode="edge")
            weight = np.convolve(padded, fade_kernel, mode="same")[fade_length:-fade_length]
            resonated = resonator(Sound(x, fs), frequency, bandwidth).data[:, 0]
            x = weight * resonated + (1 - weight) * x
        frequency += 2 * spacing
    return x


def klatt_continuum(
    start: Mapping[str, Track], end: Mapping[str, Track], steps: int
) -> list[dict[str, Track]]:
    """``steps`` parameter sets for :func:`klatt_synthesize`, evenly spaced from
    ``start`` to ``end`` (both included), such as a /ba/-/da/ continuum.

    A parameter given in only one of them takes its :data:`KLATT_DEFAULTS`
    value in the other. The source switch ``SS`` is not interpolated: it
    must be the same at both ends. Numbers are interpolated directly; ``(times,
    values)`` pairs are interpolated value by value, so they must share their
    times (a number paired with a track is held at every one of its times).
    """
    if steps < 2:
        raise ValueError("a continuum needs at least 2 steps")
    out: list[dict[str, Track]] = [{} for _ in range(steps)]
    for name in sorted(set(start) | set(end)):
        if name not in KLATT_DEFAULTS:
            raise ValueError(f"unknown Klatt parameter {name!r}")
        start_value = start.get(name, KLATT_DEFAULTS[name])
        end_value = end.get(name, KLATT_DEFAULTS[name])
        if name == "SS":
            if start_value != end_value:
                raise ValueError("SS (the voicing source) must be the same at both ends of a continuum")
            for step in out:
                step[name] = start_value
            continue
        start_times, start_values = _as_points(start_value)
        end_times, end_values = _as_points(end_value)
        times = start_times if start_times is not None else end_times
        if times is None:  # two numbers
            for i, weight in enumerate(np.linspace(0, 1, steps)):
                out[i][name] = float((1 - weight) * start_values + weight * end_values)
            continue
        if start_times is not None and end_times is not None and not np.array_equal(start_times, end_times):
            raise ValueError(f"{name}: the two tracks must share their times to be interpolated")
        start_values, end_values = (
            np.broadcast_to(start_values, times.shape),
            np.broadcast_to(end_values, times.shape),
        )
        for i, weight in enumerate(np.linspace(0, 1, steps)):
            out[i][name] = (times.copy(), (1 - weight) * start_values + weight * end_values)
    return out


def _as_points(value: Track) -> tuple[np.ndarray | None, np.ndarray | float]:
    if isinstance(value, numbers.Real):
        return None, float(value)
    message = "a Klatt parameter must be a number or a (times, values) pair"
    try:
        times, values = (np.asarray(v, float) for v in cast(tuple, value))
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if times.ndim == 1 and times.shape == values.shape:
        return times, values
    raise ValueError(message)
