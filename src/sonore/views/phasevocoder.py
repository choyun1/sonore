"""Phase vocoder (Gordon & Strawn, 1985; Dolson, 1986).

The phase vocoder treats each STFT channel as a slowly varying sinusoid with an
amplitude and an *instantaneous frequency*, estimated from how much the
channel's phase advances between time windows beyond what its center frequency
predicts. With amplitudes and frequencies in hand you can:

- change duration without changing pitch (:func:`time_stretch`), by
  re-accumulating phase at a different hop and overlap-adding;
- change pitch without changing duration (:func:`pitch_shift`), by stretching
  and then resampling;
- go back to a sound through an oscillator bank with any frequency
  remapping (:meth:`PVAnalysis.to_sound`), e.g. to shift or stretch partials.

Time stretching uses identity phase locking (Laroche & Dolson, 1999) by default:
bins around each spectral peak keep their original phase relationship to the
peak, which removes most of the classic "phasiness".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import ShortTimeFFT, resample_poly
from scipy.signal.windows import hann

from sonore.core.sound import Sound
from sonore.core.utils import _check_long_enough, _fit_length, db_to_amp, n_samples, time_axis
from sonore.frames.gabor import _bin_weights
from sonore.views.view import View

__all__ = ["PVAnalysis", "pv_analyze", "time_stretch", "pitch_shift"]


def _wrap(phase: np.ndarray) -> np.ndarray:
    return (phase + np.pi) % (2 * np.pi) - np.pi


def _check_window_fits(sound: Sound, n_win: int) -> None:
    """SciPy's ShortTimeFFT needs at least half a window of sound."""
    _check_long_enough(sound.n_samples, -(-n_win // 2), "half the window")


def _sft(n_win: int, hop: int, fs: float) -> ShortTimeFFT:
    return ShortTimeFFT(hann(n_win, sym=False), hop=hop, fs=fs, fft_mode="onesided")


def _inst_freq(phase: np.ndarray, n_win: int, hop: int) -> np.ndarray:
    """Instantaneous frequency [rad/sample] of each bin from successive phases."""
    omega = 2 * np.pi * np.arange(phase.shape[-2]) / n_win  # bin centers
    phase_deviation = _wrap(np.diff(phase, axis=-1) - omega[:, None] * hop)
    inst_freq = omega[:, None] + phase_deviation / hop
    return np.concatenate([inst_freq[..., :1], inst_freq], axis=-1)  # time window 0 borrows time window 1


def _win_len(win_dur: float, fs: float) -> int:
    n_win = n_samples(win_dur, fs)
    return n_win + (n_win % 2)  # even, so the window has a single center sample


@dataclass(frozen=True)
class PVAnalysis(View):
    """Phase-vocoder analysis: per-channel magnitude, phase and instantaneous
    frequency, all shaped ``(n_channels, n_bins, n_windows)``. A view: it
    reads each bin as one sinusoid, and :meth:`to_sound` rebuilds a
    sound from those sinusoids, closely for tonal sounds but not exactly."""

    discards = (
        "PVAnalysis reads each STFT bin as a single sinusoid, which a sound with more than one component "
        "per bin (noise, close partials) is not, so its oscillator resynthesis is not an inverse."
    )
    back_to_sound = (
        "PVAnalysis.to_sound rebuilds an approximation through an oscillator bank; "
        "so.GaborFrame gives an exact STFT."
    )
    no_plot = (
        "PVAnalysis has no plot: its magnitudes are those of an STFT, so plot "
        "so.GaborFrame(...).analyze(sound)."
    )

    magnitude: np.ndarray
    phase: np.ndarray
    freq: np.ndarray  # Hz
    t: np.ndarray  # window center times [s]
    fs: float
    n_win: int
    hop: int
    n_samples: int

    def to_sound(
        self,
        *,
        time_scale: float = 1.0,
        freq_map: float | Callable[[np.ndarray], np.ndarray] | None = None,
        floor_db: float = -80.0,
        chunk: int = 64,
    ) -> Sound:
        """Oscillator-bank resynthesis.

        Each bin drives a sinusoid whose amplitude and frequency are
        interpolated between time windows and whose phase is the running integral of
        frequency. ``time_scale`` stretches the time axis; ``freq_map`` is a
        ratio (e.g. ``1.5``) or a function mapping frequencies in Hz to new
        frequencies. For example ``lambda f: f + 70`` makes a 220 Hz harmonic
        complex inharmonic; note that shifting by a multiple of half the f0
        keeps it harmonic (``f + 110`` gives odd harmonics of 110 Hz).
        Bins that never come within ``floor_db`` of the loudest
        bin are skipped, and partials mapped above Nyquist are dropped.

        This is designed for tonal sounds, which it reconstructs closely
        (r > 0.999 for harmonic complexes). For noise, neighboring channels
        drift out of phase and partially cancel (about 2 dB low, r about 0.93);
        use :func:`time_stretch` for noisy material. Both figures are measured
        by tools/measure_docstring_numbers.py.
        """
        if freq_map is None:
            map_freqs = None
        elif callable(freq_map):
            map_freqs = freq_map
        else:
            ratio = float(freq_map)
            map_freqs = lambda freqs: ratio * freqs  # noqa: E731

        n_out = int(round(self.n_samples * time_scale))
        sample_times = time_axis(n_out, self.fs)
        window_times = self.t * time_scale
        # filterbank-summation gain: sum over bins of |X| equals N*w(center)*amplitude
        gain = _bin_weights(self.n_win) / self.n_win * hann(self.n_win, sym=False)[self.n_win // 2]
        # Anchor each oscillator's phase at the first time window that lies
        # fully inside the signal; edge time windows are truncated, which scrambles
        # the phase relationship between neighboring bins.
        half = self.n_win / 2 / self.fs
        interior = np.flatnonzero((self.t - half >= 0) & (self.t + half <= self.n_samples / self.fs))
        anchor_window = int(interior[0]) if len(interior) else int(np.argmin(np.abs(self.t)))
        anchor_sample = min(int(round(window_times[anchor_window] * self.fs)), n_out - 1)

        out = np.zeros((n_out, self.magnitude.shape[0]))
        for channel in range(self.magnitude.shape[0]):
            magnitude = self.magnitude[channel]
            active = np.flatnonzero(magnitude.max(axis=1) > magnitude.max() * db_to_amp(floor_db))
            for start in range(0, len(active), chunk):
                bins = active[start : start + chunk]
                amplitude = (
                    np.array([np.interp(sample_times, window_times, magnitude[k]) for k in bins])
                    * gain[bins, None]
                )
                freqs = np.array([np.interp(sample_times, window_times, self.freq[channel, k]) for k in bins])
                if map_freqs is not None:
                    freqs = map_freqs(freqs)
                    amplitude = np.where((freqs > 0) & (freqs < self.fs / 2), amplitude, 0.0)
                cycles = np.cumsum(freqs, axis=1) / self.fs
                osc_phase = self.phase[channel, bins, anchor_window][:, None] + 2 * np.pi * (
                    cycles - cycles[:, anchor_sample : anchor_sample + 1]
                )
                out[:, channel] += np.sum(amplitude * np.cos(osc_phase), axis=0)
        return Sound(out, self.fs)


def pv_analyze(sound: Sound, *, win_dur: float = 46e-3, hop_dur: float | None = None) -> PVAnalysis:
    """Phase-vocoder analysis with a Hann window of ``win_dur`` seconds and a hop
    of ``hop_dur`` (default: a quarter window, the largest hop at which
    instantaneous frequency is unambiguous across a Hann main lobe)."""
    n_win = _win_len(win_dur, sound.fs)
    hop = max(1, n_samples(hop_dur, sound.fs)) if hop_dur else n_win // 4
    _check_window_fits(sound, n_win)
    sft = _sft(n_win, hop, sound.fs)
    spectrum = sft.stft(sound.data.T, axis=-1)
    phase = np.angle(spectrum)
    freq = _inst_freq(phase, n_win, hop) * sound.fs / (2 * np.pi)
    return PVAnalysis(np.abs(spectrum), phase, freq, sft.t(len(sound)), sound.fs, n_win, hop, len(sound))


def _lock_phases(
    magnitude: np.ndarray, analysis_phase: np.ndarray, peak_synthesis_phase: np.ndarray, peaks: np.ndarray
) -> np.ndarray:
    """Identity phase locking: every bin inherits its nearest peak's synthesis
    phase plus its original offset from that peak."""
    bounds = (peaks[:-1] + peaks[1:]) / 2
    owner = np.searchsorted(bounds, np.arange(len(magnitude)), side="right")
    return peak_synthesis_phase[owner] + (analysis_phase - analysis_phase[peaks[owner]])


def time_stretch(sound: Sound, factor: float, *, win_dur: float = 46e-3, phase_lock: bool = True) -> Sound:
    """Change duration by ``factor`` (2 = twice as long) without changing pitch.

    The standard phase vocoder: the synthesis hop is fixed at a quarter
    window and the analysis hop is ``synthesis_hop / factor`` rounded to
    whole samples, so the content is stretched by ``synthesis_hop /
    analysis_hop``. The output length is ``round(len(sound) * factor)``
    whatever that ratio, so where the two differ the end is cut off or
    followed by silence. With the default 46 ms window the gap is at most
    1.1% for factors 1 to 4 and 2.8% for 4 to 10 at 16 kHz (0.4% and 1.0% at
    44.1 kHz), and grows beyond. A longer window means longer hops and a
    smaller gap: twice the ``win_dur`` halves it, at the cost of time
    resolution (transients smear over a longer window). Measured by
    tools/measure_docstring_numbers.py.
    """
    if factor <= 0:
        raise ValueError("factor must be positive")
    fs = sound.fs
    n_win = _win_len(win_dur, fs)
    _check_window_fits(sound, n_win)
    n_out = int(round(len(sound) * factor))
    if n_out < -(-n_win // 2):  # the resynthesis needs half a window too
        raise ValueError(
            f"factor {factor:g} makes the result ({n_out} samples) shorter than half the window "
            f"({-(-n_win // 2)} samples)"
        )
    synthesis_hop = n_win // 4
    analysis_hop = max(1, int(round(synthesis_hop / factor)))
    analysis_sft, synthesis_sft = _sft(n_win, analysis_hop, fs), _sft(n_win, synthesis_hop, fs)

    spectrum = analysis_sft.stft(sound.data.T, axis=-1)  # (C, F, T)
    magnitude, analysis_phase = np.abs(spectrum), np.angle(spectrum)
    inst_freq = _inst_freq(analysis_phase, n_win, analysis_hop)

    # Seed synthesis phases from the first time window that lies fully inside
    # the signal. Earlier (zero-padded) time windows have distorted phases, and any
    # error in the seed persists as lost phase coherence between partials.
    starts = np.round(analysis_sft.t(len(sound)) * fs).astype(int) - analysis_sft.m_num_mid
    interior = np.flatnonzero((starts >= 0) & (starts + n_win <= len(sound)))
    first_window = int(interior[0]) if len(interior) else 0
    synthesis_phase = np.empty_like(analysis_phase)
    synthesis_phase[..., : first_window + 1] = analysis_phase[..., : first_window + 1]
    for window_index in range(first_window + 1, analysis_phase.shape[-1]):
        advanced = synthesis_phase[..., window_index - 1] + inst_freq[..., window_index] * synthesis_hop
        if not phase_lock:
            synthesis_phase[..., window_index] = advanced
            continue
        for channel in range(analysis_phase.shape[0]):
            window_magnitude = magnitude[channel, :, window_index]
            is_peak = np.zeros(len(window_magnitude), bool)
            is_peak[1:-1] = (
                (window_magnitude[1:-1] > window_magnitude[:-2])
                & (window_magnitude[1:-1] >= window_magnitude[2:])
                & (window_magnitude[1:-1] > 1e-6 * window_magnitude.max())
            )
            peaks = np.flatnonzero(is_peak)
            if len(peaks) == 0:
                synthesis_phase[channel, :, window_index] = advanced[channel]
            else:
                synthesis_phase[channel, :, window_index] = _lock_phases(
                    window_magnitude,
                    analysis_phase[channel, :, window_index],
                    advanced[channel, peaks],
                    peaks,
                )
    stretched = magnitude * np.exp(1j * synthesis_phase)

    # place analysis time window m (time (analysis_sft.p_min + m)*analysis_hop) at synthesis
    # slot analysis_sft.p_min + m
    n_slots = synthesis_sft.p_max(n_out) - synthesis_sft.p_min
    offset = analysis_sft.p_min - synthesis_sft.p_min
    slotted = np.zeros(stretched.shape[:-1] + (n_slots,), complex)
    source_windows = np.arange(stretched.shape[-1])
    target_slots = source_windows + offset
    in_range = (target_slots >= 0) & (target_slots < n_slots)
    slotted[..., target_slots[in_range]] = stretched[..., source_windows[in_range]]
    signal = synthesis_sft.istft(slotted, k1=n_out)
    return Sound(np.real(signal).T, fs)


def pitch_shift(sound: Sound, semitones: float, *, win_dur: float = 46e-3, phase_lock: bool = True) -> Sound:
    """Shift pitch by ``semitones`` without changing duration (time-stretch,
    then resample). Formants shift along with the pitch."""
    ratio = Fraction(2 ** (semitones / 12)).limit_denominator(1000)
    stretched = time_stretch(sound, float(ratio), win_dur=win_dur, phase_lock=phase_lock)
    resampled = resample_poly(stretched.data, ratio.denominator, ratio.numerator, axis=0)
    return Sound(_fit_length(resampled, len(sound)), sound.fs)
