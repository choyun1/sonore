"""Period marks: one mark per glottal cycle, and the jitter and shimmer read
from them.

:func:`period_marks` follows the voiced stretches of an
:class:`~sonore.views.f0.F0Track` and places a mark on every cycle of the
waveform by waveform matching (the method Titze & Liang, 1993, found the most
precise of those they compared): from one mark, the next is where one period
of the waveform best matches the period before it. It returns a
:class:`PeriodMarks`, whose :meth:`~PeriodMarks.jitter` and
:meth:`~PeriodMarks.shimmer` give the measures in the variants the Praat
manual defines. The design and its measurements are in
docs/design/views/voice-measures.md and tools/check_voice_measures_claims.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from sonore.core.sound import Sound
from sonore.core.utils import _parabola_vertex
from sonore.views.f0 import F0Track
from sonore.views.view import View

__all__ = ["PeriodMarks", "period_marks"]


JitterKind = Literal["local", "local, absolute", "rap", "ppq5", "ddp"]
ShimmerKind = Literal["local", "local, dB", "apq3", "apq5", "apq11", "dda"]


@dataclass(frozen=True)
class PeriodMarks(View):
    """One mark per glottal cycle, made by :func:`period_marks`, as a table.

    Each mark is one row across the flat arrays ``channel``, ``stretch``
    (which voiced stretch it is in, numbered from 0 over the whole table)
    and ``time`` [s]. A stretch's rows are consecutive and in time order, so
    the period that starts at a mark ends at the next mark of the same
    stretch. ``peak`` and ``rms`` hold, for each such period, its largest
    absolute sample (refined between samples by a parabola) and its RMS,
    read over the period's length centered on its first mark, so that a
    peak sitting on a mark is counted in its own period only; they are NaN
    on the last mark of each stretch, where no period starts.

    The marks sit at the same point of every cycle as nearly as waveform
    matching can put them, which is what jitter needs: only differences of
    marks are used. They are not glottal closure instants.
    """

    discards = (
        "PeriodMarks keeps one time and two amplitudes per glottal cycle and drops the waveform between them."
    )
    no_plot = "PeriodMarks has no plot: draw the sound and mark PeriodMarks.time on it."

    channel: np.ndarray
    stretch: np.ndarray
    time: np.ndarray
    peak: np.ndarray
    rms: np.ndarray
    n_channels: int

    def __repr__(self) -> str:
        n_stretches = len(np.unique(self.stretch))
        return f"PeriodMarks({len(self.time)} marks in {n_stretches} voiced stretches, {self.n_channels} ch)"

    def periods(self, channel: int = 0) -> list[np.ndarray]:
        """The period lengths [s] of each voiced stretch of a channel, one array per stretch."""
        return [np.diff(self.time[rows]) for rows in self._stretch_rows(channel)]

    def amplitudes(self, channel: int = 0, *, amplitude: Literal["peak", "rms"] = "peak") -> list[np.ndarray]:
        """The amplitude of every period of each voiced stretch of a channel:
        ``"peak"`` (the largest absolute sample) or ``"rms"``."""
        match amplitude:
            case "peak":
                values = self.peak
            case "rms":
                values = self.rms
            case _:
                raise ValueError(f"amplitude must be 'peak' or 'rms', not {amplitude!r}")
        return [values[rows[:-1]] for rows in self._stretch_rows(channel)]

    def jitter(
        self,
        kind: JitterKind = "local",
        *,
        period_floor: float = 0.0001,
        period_ceiling: float = 0.02,
        period_factor: float = 1.3,
    ) -> np.ndarray:
        """Jitter, one value per channel, as the Praat manual ("Voice 2.
        Jitter") defines it, over periods ``T_i``:

        - ``"local"``: mean ``|T_i - T_(i-1)|`` over the mean period;
        - ``"local, absolute"``: mean ``|T_i - T_(i-1)|``, in seconds;
        - ``"rap"`` (relative average perturbation): mean ``|T_i - (T_(i-1) + T_i + T_(i+1)) / 3|``
          over the mean period;
        - ``"ppq5"`` (five-point period perturbation quotient): the same with five neighbors;
        - ``"ddp"``: mean ``|(T_(i+1) - T_i) - (T_i - T_(i-1))|`` over the mean
          period, three times ``"rap"`` up to rounding.

        Only periods between ``period_floor`` and ``period_ceiling`` [s]
        count, and neighbors only where the longer is at most
        ``period_factor`` times the shorter; the defaults are those of Praat's
        voice report, so the numbers can be set beside Praat's. Each run of
        periods that passes these rules gives its terms, and the terms of all
        runs of a channel are averaged together, over the mean of all their
        periods. NaN where a channel has too few periods.

        Meant for sustained vowels. On running speech, the intonation and
        the starts and ends of voicing add to every variant: on a male
        talker's read sentences (the FDA database) local jitter is about 2%,
        twice the pathology threshold Praat's manual quotes from MDVP.
        """
        if kind not in ("local", "local, absolute", "rap", "ppq5", "ddp"):
            raise ValueError(f"unknown jitter kind {kind!r}")
        rules = dict(period_floor=period_floor, period_ceiling=period_ceiling, period_factor=period_factor)
        out = np.full(self.n_channels, np.nan)
        for channel in range(self.n_channels):
            runs = [run for periods in self.periods(channel) for run, _ in _runs(periods, None, **rules)]
            out[channel] = _perturbation(runs, kind, relative=kind != "local, absolute")
        return out

    def shimmer(
        self,
        kind: ShimmerKind = "local",
        *,
        amplitude: Literal["peak", "rms"] = "peak",
        period_floor: float = 0.0001,
        period_ceiling: float = 0.02,
        period_factor: float = 1.3,
        amplitude_factor: float = 1.6,
    ) -> np.ndarray:
        """Shimmer, one value per channel, as the Praat manual ("Voice 3.
        Shimmer") defines it, over period amplitudes ``A_i``:

        - ``"local"``: mean ``|A_i - A_(i-1)|`` over the mean amplitude;
        - ``"local, dB"``: mean ``|20 log10(A_i / A_(i-1))|``, in dB;
        - ``"apq3"``, ``"apq5"``, ``"apq11"`` (amplitude perturbation quotients):
          mean ``|A_i - (mean of A over 3, 5 or 11 neighbors)|`` over the mean amplitude;
        - ``"dda"``: as ``"ddp"`` in :meth:`jitter`, for amplitudes.

        ``amplitude`` is ``"peak"``, the largest absolute sample of each
        period, or ``"rms"``, its RMS; the Praat manual does not say which it
        uses. The period rules are those of :meth:`jitter`, and neighbors
        count only where the larger amplitude is at most ``amplitude_factor``
        times the smaller (Praat's default).

        This is the shimmer of the waveform, not of the source: each cycle
        rings on into the next through the vocal tract, so a cycle's peak in
        the waveform is not only the strength of the glottal pulse that made
        it. On synthetic vowels at 110 and 220 Hz with known pulse strengths,
        RMS shimmer was within 7% of the shimmer put in, and peak shimmer
        read 16 to 29% high, within 5% of Praat's. In noise 10 dB below the
        vowel, peak shimmer read 9.1% where the truth was 5.4%, and RMS
        shimmer 4.6%.
        """
        if kind not in ("local", "local, dB", "apq3", "apq5", "apq11", "dda"):
            raise ValueError(f"unknown shimmer kind {kind!r}")
        if not amplitude_factor > 1:
            raise ValueError(f"amplitude_factor must exceed 1, not {amplitude_factor!r}")
        rules = dict(period_floor=period_floor, period_ceiling=period_ceiling, period_factor=period_factor)
        out = np.full(self.n_channels, np.nan)
        for channel in range(self.n_channels):
            runs = []
            stretches = zip(self.periods(channel), self.amplitudes(channel, amplitude=amplitude), strict=True)
            for periods, amplitudes in stretches:
                for _, run_amplitudes in _runs(periods, amplitudes, **rules):
                    runs += _split(run_amplitudes, amplitude_factor)
            if kind == "local, dB":
                terms = [np.abs(20 * np.log10(run[1:] / run[:-1])) for run in runs if len(run) > 1]
                out[channel] = np.mean(np.concatenate(terms)) if terms else np.nan
            else:
                out[channel] = _perturbation(runs, "ddp" if kind == "dda" else kind)
        return out

    def _stretch_rows(self, channel: int) -> list[np.ndarray]:
        if not 0 <= channel < self.n_channels:
            raise IndexError(f"channel {channel} out of range for {self.n_channels} channels")
        rows = np.flatnonzero(self.channel == channel)
        return [rows[self.stretch[rows] == number] for number in np.unique(self.stretch[rows])]


def _runs(periods, amplitudes, *, period_floor, period_ceiling, period_factor):
    """Split one stretch's periods (and their amplitudes, if given) into runs
    that pass the period rules: each period within the floor and ceiling, and
    neighbors within the period factor. Yields (periods, amplitudes) pairs."""
    if not 0 < period_floor < period_ceiling:
        raise ValueError(f"need 0 < period_floor < period_ceiling, got {period_floor!r}, {period_ceiling!r}")
    if not period_factor > 1:
        raise ValueError(f"period_factor must exceed 1, not {period_factor!r}")
    kept = (periods >= period_floor) & (periods <= period_ceiling)
    joined = np.zeros(len(periods), bool)  # True where period i continues the run of period i - 1
    ratio = periods[1:] / np.where(periods[:-1] > 0, periods[:-1], np.inf)
    joined[1:] = kept[1:] & kept[:-1] & (ratio <= period_factor) & (ratio >= 1 / period_factor)
    starts = np.flatnonzero(kept & ~joined)
    for start in starts:
        end = start + 1
        while end < len(periods) and joined[end]:
            end += 1
        yield periods[start:end], None if amplitudes is None else amplitudes[start:end]


def _split(values, factor):
    """Split a run of amplitudes where neighbors differ by more than a factor."""
    breaks = np.flatnonzero(
        np.maximum(values[1:], values[:-1]) > factor * np.minimum(values[1:], values[:-1])
    )
    return np.split(values, breaks + 1)


def _perturbation(runs, kind, relative=True):
    """The mean of a perturbation's terms over all runs long enough to have
    one, over the mean of those runs' values (unless ``relative`` is False)."""
    width = {
        "local": 2,
        "local, absolute": 2,
        "ddp": 3,
        "rap": 3,
        "apq3": 3,
        "ppq5": 5,
        "apq5": 5,
        "apq11": 11,
    }[kind]
    terms, used = [], []
    for run in runs:
        if len(run) < width:
            continue
        used.append(run)
        match kind:
            case "local" | "local, absolute":
                terms.append(np.abs(np.diff(run)))
            case "ddp":
                terms.append(np.abs(np.diff(run, 2)))
            case _:
                neighborhood = np.convolve(run, np.ones(width) / width, "valid")
                half = width // 2
                terms.append(np.abs(run[half:-half] - neighborhood))
    if not terms:
        return np.nan
    scale = np.mean(np.concatenate(used)) if relative else 1.0
    return float(np.mean(np.concatenate(terms)) / scale)


def period_marks(sound: Sound, track: F0Track, *, search: float = 0.2) -> PeriodMarks:
    """Mark every glottal cycle in the voiced stretches of ``track``, by
    waveform matching.

    In each run of voiced time windows of ``track`` (from
    :func:`~sonore.views.f0.f0_track` on the same sound), the first mark is
    the largest positive sample within the first tracked period; when that
    sample is too near the start of the sound for a period centered on it,
    the first mark is the largest sample one period (give or take
    ``search``) later instead, on the same point of the next cycle. From a mark
    at ``m``, with ``T`` the tracked period there, the next mark is ``m + L``
    for the shift ``L`` within ``(1 - search) T`` to ``(1 + search) T`` at
    which one period of the waveform centered on ``m`` best matches the same
    stretch ``L`` later (the largest normalized correlation), refined between
    samples by a parabola through the correlation at the best whole-sample
    shift and its two neighbors. Each period is therefore one matched shift,
    as in the waveform matching that Titze & Liang (1993) compared with
    zero-crossing and peak-picking methods. A stretch ends half a period
    after its last voiced time window.

    The window centered on the mark was chosen among four on synthetic
    vowels: one starting at the mark read jitter 15% low at 110 Hz, one two
    periods long 40% low. On synthetic sustained vowels with 1% jitter, the
    local jitter read from these marks is 0.49 to 1.23 times the jitter
    between the vowels' glottal closures as F0 goes from 90 to 250 Hz: near
    1 at 100 and 110 Hz, 0.86 at 120 Hz, 1.18 at 130 Hz and about half above
    230 Hz. Praat's reading moves with it (0.53 to 1.09 times), so the
    swing comes from what the waveform shows, not from these marks alone.
    Read a jitter value as good to within a few tens of percent
    (voice-measures.md, C8). On the FDA database's male talker, the marks'
    periods are a median 0.4% from those of the laryngograph's, and the
    jitter on the cycles both mark 1.89% against the laryngograph's 1.97%.

    Parameters
    ----------
    sound
        The sound to mark.
    track
        Its F0 track, which gives the voiced stretches and the period to
        search around. Its settings (range, threshold) decide which cycles
        are marked.
    search
        How far from the tracked period the shift is searched, as a fraction
        of it.
    """
    if not isinstance(track, F0Track):
        raise TypeError(f"track must be an F0Track, not {type(track).__name__}")
    if track.f0.shape[0] != sound.n_channels:
        raise ValueError(f"the track has {track.f0.shape[0]} channels and the sound {sound.n_channels}")
    if not 0 < search < 0.5:
        raise ValueError(f"search must be between 0 and 0.5, not {search!r}")
    fs = sound.fs
    columns: dict[str, list[np.ndarray]] = {
        name: [] for name in ("channel", "stretch", "time", "peak", "rms")
    }
    stretch_number = 0
    for channel in range(sound.n_channels):
        samples = sound.data[:, channel]
        voiced_f0 = np.where(track.voiced[channel], track.f0[channel], np.nan)
        for start, end in _voiced_stretches(track.t, track.voiced[channel]):
            marks = _match_periods(samples, fs, track.t, voiced_f0, start, end, search)
            if len(marks) < 2:
                continue
            peak, rms = _period_amplitudes(samples, marks)
            columns["channel"].append(np.full(len(marks), channel))
            columns["stretch"].append(np.full(len(marks), stretch_number))
            columns["time"].append(marks / fs)
            columns["peak"].append(np.append(peak, np.nan))
            columns["rms"].append(np.append(rms, np.nan))
            stretch_number += 1
    table = {
        name: np.concatenate(parts)
        if parts
        else np.zeros(0, int if name in ("channel", "stretch") else float)
        for name, parts in columns.items()
    }
    return PeriodMarks(**table, n_channels=sound.n_channels)


def _voiced_stretches(times, voiced):
    """(first, last) time [s] of each run of voiced time windows."""
    edges = np.diff(np.concatenate([[0], voiced.astype(int), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(times[first], times[last - 1]) for first, last in zip(starts, ends, strict=True)]


def _sample_at(samples, positions):
    """The sound at fractional sample positions, by linear interpolation."""
    return np.interp(positions, np.arange(len(samples)), samples)


def _match_periods(samples, fs, times, voiced_f0, start, end, search):
    """The marks [samples, fractional] of one voiced stretch."""
    first_period = fs / np.interp(start, times, voiced_f0)
    if not np.isfinite(first_period):
        return np.zeros(0)
    begin = int(round(start * fs))
    opening = samples[begin : begin + int(first_period)]
    if len(opening) < 3:
        return np.zeros(0)
    mark = float(begin + np.argmax(opening))
    # Each mark's window is centered on it, so a first mark less than half a
    # period into the sound (with room for the period to grow by ``search``)
    # has no window. The mark moves to the same peak one cycle later rather
    # than to the largest sample past that point, which can be another part
    # of the cycle: marks there read the jitter of a vowel low by a quarter.
    if mark < (1 + search) * first_period / 2:
        lowest = int(mark + (1 - search) * first_period)
        next_cycle = samples[lowest : int(np.ceil(mark + (1 + search) * first_period)) + 1]
        if len(next_cycle) < 3:
            return np.zeros(0)
        mark = float(lowest + np.argmax(next_cycle))
    marks = [mark]
    while True:
        period = fs / np.interp(mark / fs, times, voiced_f0)
        if not np.isfinite(period):  # past the last voiced window: keep the last period
            if len(marks) < 2:
                break
            period = marks[-1] - marks[-2]
        length = int(round(period))
        shortest, longest = int(np.floor((1 - search) * period)), int(np.ceil((1 + search) * period))
        first = mark - period / 2  # the window is centered on the mark
        if (
            first < 0
            or int(mark) + longest + length + 2 >= len(samples)
            or mark + period > (end * fs) + period / 2
        ):
            break
        here = _sample_at(samples, first + np.arange(length))
        shifts = np.arange(shortest, longest + 1)
        later = _sample_at(samples, first + shifts[:, None] + np.arange(length)[None, :])
        norm = np.sqrt(np.sum(here**2) * np.sum(later**2, axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.where(norm > 0, later @ here / norm, 0.0)
        best = int(np.argmax(correlation[1:-1])) + 1
        mark = mark + shifts[best] + float(_parabola_vertex(*correlation[best - 1 : best + 2]))
        marks.append(mark)
    return np.array(marks)


def _period_amplitudes(samples, marks):
    """The peak (refined by a parabola) and the RMS of each period, read over
    the period's length centered on its first mark, so that the cycle at that
    mark is the one measured and the next one is not."""
    peaks, rms_values = [], []
    for start, end in zip(marks[:-1], marks[1:], strict=True):
        half = (end - start) / 2
        first, stop = max(int(np.ceil(start - half)), 0), min(int(np.ceil(start + half)), len(samples))
        inside = samples[first:stop]
        magnitude = np.abs(inside)
        best = int(np.argmax(magnitude))
        peak = magnitude[best]
        if 0 < best < len(magnitude) - 1:
            before, at, after = magnitude[best - 1 : best + 2]
            curvature = before - 2 * at + after
            if curvature < 0:
                peak = at - 0.125 * (before - after) ** 2 / curvature
        peaks.append(peak)
        rms_values.append(np.sqrt(np.mean(inside**2)))
    return np.array(peaks), np.array(rms_values)
