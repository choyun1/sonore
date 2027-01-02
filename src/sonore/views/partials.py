"""Partials: spectral peaks linked across time windows and played back by an
oscillator bank.

:func:`partial_tracks` finds the peaks of each time window's spectrum, links
each to the nearest peak in frequency in the next time window (McAulay &
Quatieri, 1986) and returns a :class:`PartialTracks`, a table of breakpoints.
By default the peaks are read by reassignment with a Kaiser window and
cropped, as in Fitz & Haken's Loris (2002); ``peaks="parabolic"`` reads them
as McAulay & Quatieri do. :meth:`PartialTracks.to_sound` plays one sinusoid
per partial, and can stretch time and move frequencies on the way. The
design and its measurements are in docs/design/views/sharpened-resynthesis.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from sonore.core.sound import Sound
from sonore.core.utils import _check_long_enough, _parabola_vertex
from sonore.frames.gabor import GaborFrame
from sonore.views.spectra import _reassigned_frequency, _weighted_window_stfts
from sonore.views.view import View

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["PartialTracks", "partial_tracks"]


@dataclass(frozen=True)
class PartialTracks(View):
    """Partials as one table of breakpoints, made by :func:`partial_tracks`.

    Each breakpoint is one row across the flat arrays ``partial`` (which
    partial it belongs to, numbered from 0), ``channel``, ``time`` [s],
    ``freq`` [Hz], ``amp`` (the amplitude of the sinusoid, in the sound's
    units) and ``phase`` [rad] (its phase at ``time``). A partial's rows are
    consecutive and in the order they were found. ``hop`` [s] is the analysis
    hop: each partial fades in over one hop before its first breakpoint and
    out over one hop after its last.

    A table is easy to edit with masks, for example
    ``tracks.select(tracks.freq < 1000)``, and to plot; one row per partial
    of different lengths is not.
    """

    discards = (
        "PartialTracks keeps only spectral peaks that link into partials and assumes each changes smoothly "
        "between breakpoints; noise, breath, frication and clicks are dropped."
    )
    back_to_sound = (
        "PartialTracks.to_sound plays one sinusoid per partial through its breakpoints, and can stretch "
        "time and move frequencies on the way."
    )

    partial: np.ndarray
    channel: np.ndarray
    time: np.ndarray
    freq: np.ndarray
    amp: np.ndarray
    phase: np.ndarray
    fs: float
    n_samples: int
    n_channels: int
    hop: float

    @property
    def n_partials(self) -> int:
        """How many partials the table holds (numbers that no row uses count too)."""
        return int(self.partial.max()) + 1 if len(self.partial) else 0

    def select(self, rows) -> PartialTracks:
        """The breakpoints where ``rows`` (a boolean mask or indices) is true.
        A partial cut into pieces stays one partial, played straight across
        the gap."""
        names = ("partial", "channel", "time", "freq", "amp", "phase")
        return replace(self, **{name: getattr(self, name)[rows] for name in names})

    def to_sound(
        self,
        *,
        time_scale: float = 1.0,
        freq_map: float | Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> Sound:
        """One sinusoid per partial, its amplitude linear between breakpoints.

        With neither argument, each partial's phase is McAulay & Quatieri's
        cubic, which meets every breakpoint's measured frequency and phase
        (as written out by Fitz, 1999, equations 3.9 to 3.11). ``time_scale``
        stretches the time axis (2 doubles the duration) and ``freq_map`` is
        a ratio or a function from frequencies [Hz] to new ones, as in
        :meth:`~sonore.views.phasevocoder.PVAnalysis.to_sound`. With either,
        the measured phases no longer fit, so frequency is linear between
        breakpoints and phase is its running sum from each partial's first
        breakpoint, as Fitz & Haken (2002) do. Breakpoints moved to Nyquist
        or above are silent.
        """
        n_out = int(round(self.n_samples * time_scale))
        out = np.zeros((n_out, self.n_channels))
        if freq_map is None:
            freqs_out = self.freq
        elif callable(freq_map):
            freqs_out = np.asarray(freq_map(self.freq), dtype=float)
        else:
            freqs_out = float(freq_map) * self.freq
        changed = time_scale != 1.0 or freq_map is not None
        amps = np.where(freqs_out < self.fs / 2, self.amp, 0.0)
        times = self.time * time_scale
        starts = np.flatnonzero(np.diff(self.partial, prepend=-1, append=-1))
        for first, last in zip(starts[:-1], starts[1:], strict=True):
            rows = slice(first, last)
            _play_partial(
                out[:, self.channel[first]],
                times[rows],
                freqs_out[rows],
                amps[rows],
                self.phase[rows],
                self.fs,
                self.hop * time_scale,
                cubic=not changed,
            )
        return Sound(out, self.fs)

    def plot(self, ax: Axes | None = None, *, channel: int = 0, **kwargs) -> Axes:
        """One line per partial, darker where it is louder (see
        :func:`~sonore.plotting.plot_partial_tracks`)."""
        from sonore.plotting import plot_partial_tracks

        return plot_partial_tracks(self, ax=ax, channel=channel, **kwargs)


def _play_partial(out, times, freqs, amps, phases, fs, ramp, *, cubic):
    """Add one partial into ``out``: amplitude linear between breakpoints and
    zero one ``ramp`` before the first and after the last (McAulay &
    Quatieri's birth and death, also Serra & Smith's), phase cubic or
    integrated."""
    if np.any(np.diff(times) <= 0):  # reassigned times can cross; keep them in order
        order = np.argsort(times, kind="stable")
        times, freqs, amps, phases = times[order], freqs[order], amps[order], phases[order]
        later = np.concatenate([[True], np.diff(times) > 0])
        times, freqs, amps, phases = times[later], freqs[later], amps[later], phases[later]
    times = np.concatenate([[times[0] - ramp], times, [times[-1] + ramp]])
    freqs = np.concatenate([[freqs[0]], freqs, [freqs[-1]]])
    amps = np.concatenate([[0.0], amps, [0.0]])
    phases = np.concatenate(
        [[phases[0] - 2 * np.pi * freqs[0] * ramp], phases, [phases[-1] + 2 * np.pi * freqs[-1] * ramp]]
    )
    first = max(int(np.ceil(times[0] * fs)), 0)
    last = min(int(np.floor(times[-1] * fs)), len(out) - 1)
    if last < first:
        return
    sample_times = np.arange(first, last + 1) / fs
    amplitude = np.interp(sample_times, times, amps)
    if cubic:
        # McAulay & Quatieri's cubic per segment, with the unwrapping count M
        # that makes it smoothest (Fitz, 1999, equations 3.9 to 3.11)
        span = np.diff(times)
        w0, w1 = 2 * np.pi * freqs[:-1], 2 * np.pi * freqs[1:]
        M = np.round(((phases[:-1] + w0 * span - phases[1:]) + (w1 - w0) * span / 2) / (2 * np.pi))
        target = phases[1:] + 2 * np.pi * M - phases[:-1] - w0 * span
        alpha = 3 / span**2 * target - (w1 - w0) / span
        beta = -2 / span**3 * target + (w1 - w0) / span**2
        segment = np.clip(np.searchsorted(times, sample_times, side="right") - 1, 0, len(span) - 1)
        local = sample_times - times[segment]
        phase = phases[segment] + w0[segment] * local + alpha[segment] * local**2 + beta[segment] * local**3
    else:
        freq = np.interp(sample_times, times, freqs)
        phase = phases[0] + 2 * np.pi * freqs[0] * (sample_times[0] - times[0])
        phase = phase + 2 * np.pi * np.concatenate([[0.0], np.cumsum(freq[:-1]) / fs])
    out[first : last + 1] += amplitude * np.cos(phase)


def partial_tracks(
    sound: Sound,
    *,
    win_dur: float = 0.03,
    hop_dur: float = 0.005,
    peaks: Literal["reassigned", "parabolic"] = "reassigned",
    window: str | tuple = ("kaiser", 12.0),
    crop: bool = True,
    floor_db: float = -60.0,
    max_jump: float | None = None,
) -> PartialTracks:
    """Track the partials of each channel of a sound.

    1. **Peaks.** Every ``hop_dur`` seconds from time 0, the spectrum of a
       ``win_dur`` window (zero-padded to twice its length) is searched for
       local maxima within ``floor_db`` of the channel's loudest cell.
       ``peaks="reassigned"`` (the default) takes each peak's frequency and
       time from reassignment and its amplitude at the bin (Fitz & Haken,
       2002), so a sinusoid halfway between bins reads up to 2.3% (0.2 dB)
       low with the default window (measured on steady tones). With
       ``crop=True`` a peak whose time correction is more than one hop is
       dropped, since its energy belongs to another time window
       (their "cropping"). ``peaks="parabolic"`` reads frequency and
       amplitude from a parabola through the dB magnitudes at the peak and
       its two neighbors and keeps the window's center as the time (McAulay
       & Quatieri, 1986; Serra & Smith, 1990); ``crop`` does not apply.
    2. **Linking.** Each partial still going takes the unclaimed peak of the
       next time window nearest it in frequency, within ``max_jump`` Hz
       (default ``fs / n_win``, about half a Hann main lobe), closest pairs
       first. A peak left over starts a partial; a partial left over ends.
       A partial of one breakpoint is dropped.

    ``window`` is one that reassignment accepts: ``("kaiser", beta)``,
    ``"hann"`` or ``("gaussian", std)``. The Kaiser window with ``beta`` 12
    has sidelobes about 90 dB down, against 31 dB for Hann, whose sidelobes
    beside a loud harmonic become false partials. The defaults were measured
    on a harmonic complex with vibrato and on speech
    (tools/check_synchrosqueeze_claims.py), not tuned; choose the window for
    the sound, long enough to resolve its partials, as Fitz & Haken do.
    """
    if peaks not in ("reassigned", "parabolic"):
        raise ValueError(f"peaks must be 'reassigned' or 'parabolic', not {peaks!r}")
    _check_long_enough(sound.n_samples, 1, "partial tracking")
    fs = sound.fs
    n_win, hop, _ = GaborFrame(win_dur, hop_dur).lengths(fs)
    frame = GaborFrame(win_dur, hop_dur, window=window, n_fft=2 * n_win)
    # SciPy needs half a window of sound; zeros after the end change no time window centered inside it
    analyzed = (
        sound if len(sound) >= n_win else Sound(np.pad(sound.data, ((0, n_win - len(sound)), (0, 0))), fs)
    )
    short_time_fft, X, X_dw, X_tw = _weighted_window_stfts(analyzed, frame, time_weighted=True)
    n_fft = short_time_fft.mfft
    # the time windows centered on samples 0, hop, 2 hop, ... inside the sound
    first = -short_time_fft.p_min
    n_windows = -(-len(sound) // hop)
    columns = slice(first, first + n_windows)
    X, X_dw, X_tw = X[..., columns], X_dw[..., columns], X_tw[..., columns]
    centers = np.arange(n_windows) * hop / fs
    magnitude = np.abs(X)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_hat = _reassigned_frequency(short_time_fft, X, X_dw)
        time_shift = np.real(X_tw * X.conj()) / magnitude**2
    amplitude_scale = 2 / frame.window_samples(fs).sum()  # a cosine of amplitude a peaks at a sum(w) / 2
    jump = fs / n_win if max_jump is None else float(max_jump)

    tables = []
    partial_offset = 0
    for row_channel in range(X.shape[0]):
        mag = magnitude[row_channel]
        floor = mag.max() * 10 ** (floor_db / 20)
        is_peak = np.zeros(mag.shape, bool)
        is_peak[1:-1] = (mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]) & (mag[1:-1] > floor)
        if peaks == "reassigned":
            is_peak &= np.isfinite(f_hat[row_channel]) & np.isfinite(time_shift[row_channel])
            if crop:
                is_peak &= np.abs(time_shift[row_channel]) <= hop / fs
        bins, windows = np.nonzero(is_peak)
        if peaks == "reassigned":
            shift = time_shift[row_channel, bins, windows]
            freq = f_hat[row_channel, bins, windows]
            amp = mag[bins, windows] * amplitude_scale
            time = centers[windows] + shift
            # carry the phase from the window center to the reassigned time
            phase = np.angle(X[row_channel, bins, windows]) + 2 * np.pi * freq * shift
        else:
            with np.errstate(divide="ignore"):
                left, middle, right = (20 * np.log10(mag[bins + d, windows]) for d in (-1, 0, 1))
            offset = _parabola_vertex(left, middle, right)
            freq = (bins + offset) * fs / n_fft
            amp = 10 ** ((middle - 0.25 * (left - right) * offset) / 20) * amplitude_scale
            time = centers[windows]
            phase = np.angle(X[row_channel, bins, windows])
        order = np.lexsort((freq, windows))
        windows, time, freq, amp, phase = windows[order], time[order], freq[order], amp[order], phase[order]
        partial = _link(windows, freq, n_windows, jump)
        table = _drop_single_breakpoints(partial, time, freq, amp, phase)
        partial_numbers = table[0] + partial_offset
        partial_offset = int(partial_numbers.max()) + 1 if len(partial_numbers) else partial_offset
        tables.append((partial_numbers, np.full(len(partial_numbers), row_channel), *table[1:]))

    partial, channel, time, freq, amp, phase = (np.concatenate(parts) for parts in zip(*tables, strict=True))
    return PartialTracks(partial, channel, time, freq, amp, phase, fs, len(sound), X.shape[0], hop / fs)


def _link(windows: np.ndarray, freq: np.ndarray, n_windows: int, jump: float) -> np.ndarray:
    """Partial number of each peak (peaks sorted by time window): greedy
    nearest-frequency linking from each time window to the next, closest
    pairs first (McAulay & Quatieri, 1986)."""
    partial = np.empty(len(freq), dtype=np.intp)
    bounds = np.searchsorted(windows, np.arange(n_windows + 1))
    live = np.empty(0, dtype=np.intp)  # peak indices that end a live partial
    n_partials = 0
    for window in range(n_windows):
        here = np.arange(bounds[window], bounds[window + 1])
        claimed = np.zeros(len(here), bool)
        if len(live) and len(here):
            distance = np.abs(freq[live][:, None] - freq[here][None, :])
            ends, starts = np.nonzero(distance <= jump)
            taken = np.zeros(len(live), bool)
            for pair in np.argsort(distance[ends, starts], kind="stable"):
                end, start = ends[pair], starts[pair]
                if taken[end] or claimed[start]:
                    continue
                taken[end] = claimed[start] = True
                partial[here[start]] = partial[live[end]]
        new = here[~claimed]
        partial[new] = n_partials + np.arange(len(new))
        n_partials += len(new)
        live = here
    return partial


def _drop_single_breakpoints(partial, time, freq, amp, phase):
    """The table sorted by partial (rows of a partial in time order),
    without partials of one breakpoint, partials renumbered from 0."""
    counts = np.bincount(partial, minlength=1)
    keep = counts[partial] > 1
    order = np.argsort(partial[keep], kind="stable")
    columns = [column[keep][order] for column in (partial, time, freq, amp, phase)]
    _, renumbered = np.unique(columns[0], return_inverse=True)
    return (renumbered.astype(np.intp), *columns[1:])
