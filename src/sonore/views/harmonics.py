"""Harmonic tracks: a recorded note measured as harmonics of one pitch contour,
and rebuilt at any frequency.

:func:`harmonic_tracks` runs :func:`~sonore.views.partials.partial_tracks` on
a single note and keeps, every hop, the level of each harmonic of the note's
pitch, the pitch contour as a ratio to its median, and the noise left when
the harmonics are taken out. :meth:`HarmonicTracks.to_sound` builds the note
again from those numbers at any center frequency: "as played", with the
recorded vibrato and level changes, or "steady", held at its median levels.
Voices can keep their formants in place when moved (``keep="envelope"``),
and notes can be made longer or shorter than the recording. The design, and
what Cho heard in the listening rounds that chose these settings, is in
docs/design/music/instrument-tones.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import signal

from sonore.core.sound import Sound
from sonore.views.f0 import f0_track
from sonore.views.partials import partial_tracks
from sonore.views.view import View

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["HarmonicTracks", "harmonic_line", "harmonic_tracks"]

# The level crossfades and fades below are raised cosines of these lengths [s].
_STEADY_CROSSFADE = 0.15


@dataclass(frozen=True)
class HarmonicTracks(View):
    """One note as harmonics of one pitch contour, made by :func:`harmonic_tracks`.

    Every array is on a grid of ``hop`` seconds from the start of the sound.
    ``amp`` has shape ``(n_harmonics, n_hops)``: row k - 1 is the amplitude of
    harmonic k in the sound's units (the RMS over channels, for a sound with
    more than one). ``contour`` is the fundamental over time divided by
    ``f0``, the median fundamental [Hz] over the steady part, which runs from
    ``steady[0]`` to ``steady[1]`` seconds. The noise is what is left when the
    harmonics, played with their measured phases, are subtracted from the
    sound: ``noise_psd`` is its power spectral density [units²/Hz] over the
    steady part at ``noise_freqs`` [Hz], and ``noise_level`` its RMS every hop
    divided by its RMS over the steady part.
    """

    discards = (
        "HarmonicTracks keeps each harmonic's level and one pitch contour; harmonic phases, partials that "
        "are not harmonics of that pitch, and the noise's fine structure over time are dropped."
    )
    back_to_sound = (
        "HarmonicTracks.to_sound rebuilds the note at any frequency and length, with its levels, contour "
        "and noise spectrum."
    )

    amp: np.ndarray
    contour: np.ndarray
    f0: float
    steady: tuple[float, float]
    noise_freqs: np.ndarray
    noise_psd: np.ndarray
    noise_level: np.ndarray
    fs: float
    hop: float

    @property
    def n_harmonics(self) -> int:
        """How many harmonics are stored (the silent ones above Nyquist count too)."""
        return self.amp.shape[0]

    @property
    def times(self) -> np.ndarray:
        """The hop grid [s]."""
        return np.arange(self.amp.shape[1]) * self.hop

    def settled(self, *, max_cents: float = 25.0, hold: float = 0.1, max_db: float = 3.0) -> float:
        """The first time [s] after which the pitch stays within ``max_cents``
        of ``f0`` for ``hold`` seconds while the summed harmonic level is within
        ``max_db`` of its median over the steady part; 0 if there is none.

        Singers often start a note below or above it and quieter, and Cho heard
        these recorded entrances as wrong once a note was placed in a chord
        (up to 123 cents off and 0.8 s to reach the level in VocalSet's straight
        tones). Passing this time as ``skip`` to :meth:`to_sound`, with a short
        ``fade_in``, starts the note where it has settled (instrument-tones.md,
        D7)."""
        cents = 1200 * np.log2(self.contour)
        level = 20 * np.log10(np.sqrt((self.amp**2).sum(axis=0)) + 1e-300)
        steady_level = np.median(level[self._steady_hops()])
        span = max(1, int(round(hold / self.hop)))
        for i in range(len(cents) - span):
            if np.all(np.abs(cents[i : i + span]) < max_cents) and level[i] > steady_level - max_db:
                return i * self.hop
        return 0.0

    def to_sound(
        self,
        frequency: float | None = None,
        *,
        mode: Literal["as played", "steady"] = "as played",
        keep: Literal["harmonics", "envelope"] = "harmonics",
        duration: float | None = None,
        skip: float = 0.0,
        fade_in: float = 0.0,
        release: float = 0.08,
        crossfade: float = 0.1,
        ending: bool = True,
        noise: bool = True,
        seed: int = 0,
    ) -> Sound:
        """The note rebuilt with its median fundamental at ``frequency`` [Hz]
        (``f0`` if None), as a mono :class:`Sound`.

        ``mode="as played"`` keeps the recorded pitch contour, scaled to the
        new center, and every harmonic's level over time; Cho preferred it to
        "steady" for strings, winds and voices, whose light vibrato it keeps
        (instrument-tones.md, D5). ``mode="steady"`` plays the recorded attack,
        crosses over 0.15 s into each harmonic's median level over the steady
        part, holds the pitch fixed, and ends with a ``release`` fade; an organ
        pipe has no vibrato, and held levels keep a chord's beats easy to hear.

        ``keep="harmonics"`` moves every harmonic's level with the pitch, as
        for an instrument. ``keep="envelope"`` holds the spectral envelope in
        place, as for a voice, whose formants do not move with its pitch:
        harmonic k takes the level the measured harmonics have at k times the
        new frequency, interpolated linearly in dB between them; the noise then
        stays in place too (D6). At the recorded pitch the two are the same.

        ``duration`` [s] sets the length; None keeps the recording's (from
        ``skip`` on). A note made longer repeats the steady part with a
        ``crossfade`` in the measured levels and contour (not in the sound, so
        the vibrato runs on), then plays the recorded ending; a note made
        shorter leaves out part of the steady part the same way. A note too
        short to reach its steady part is cut and ends with a ``release``
        fade (D11). ``ending=False`` leaves out the recorded ending: the note holds
        its steady part to the end, for a caller that shapes the ending itself.
        ``skip`` [s] starts later in the recording (see
        :meth:`settled`), and ``fade_in`` [s] adds a raised-cosine onset.
        ``noise=False`` leaves out the noise. ``seed`` sets the harmonics'
        random start phases and the noise; the phases were not stored.
        """
        frequency = self.f0 if frequency is None else float(frequency)
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
        if mode not in ("as played", "steady"):
            raise ValueError(f"mode must be 'as played' or 'steady', got {mode!r}")
        if keep not in ("harmonics", "envelope"):
            raise ValueError(f"keep must be 'harmonics' or 'envelope', got {keep!r}")
        end = self.times[-1]
        if not 0 <= skip < end:
            raise ValueError(f"skip must be at least 0 and below the note's length {end:.3f} s, got {skip}")
        rng = np.random.default_rng(seed)
        amp = self._amp_at(frequency) if keep == "envelope" else self.amp
        if mode == "as played":
            amp_out, log_contour, noise_out, cut = self._as_played(
                amp, duration, skip, crossfade, ending=ending
            )
            cut = cut and ending
        else:
            amp_out, log_contour, noise_out = self._steady(amp, duration, skip)
            cut = True
        n_hops = amp_out.shape[1]
        n = int(round((n_hops - 1) * self.hop * self.fs))
        hop_times = np.arange(n_hops) * self.hop
        t = np.arange(n) / self.fs
        ratio = np.exp(np.interp(t, hop_times, log_contour))
        phase = np.cumsum(2 * np.pi * frequency * ratio / self.fs)
        out = np.zeros(n)
        for k in range(1, self.n_harmonics + 1):
            # Below 0.45 fs rather than Nyquist, so vibrato cannot carry a harmonic over it.
            if k * frequency >= 0.45 * self.fs:
                break
            out += np.interp(t, hop_times, amp_out[k - 1]) * np.cos(k * phase + rng.uniform(0, 2 * np.pi))
        if noise:
            out += self._noise(
                frequency, np.interp(t, hop_times, noise_out), n, rng, move=keep == "harmonics"
            )
        if fade_in > 0:
            n_in = min(n, int(fade_in * self.fs))
            out[:n_in] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_in))
        if cut and release > 0:
            n_out = min(n, int(release * self.fs))
            out[n - n_out :] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_out))
        return Sound(out, self.fs)

    def plot(self, ax: Axes | None = None, *, n_harmonics: int = 12, **kwargs) -> Axes:
        """The level of the first ``n_harmonics`` harmonics over time [dB]."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        peak = self.amp.max()
        for k in range(min(n_harmonics, self.n_harmonics)):
            ax.plot(self.times, 20 * np.log10(self.amp[k] / peak + 1e-12), label=f"{k + 1}", **kwargs)
        ax.set_ylim(-80, 3)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Level [dB re the loudest]")
        ax.legend(title="Harmonic", fontsize="small", ncols=2)
        return ax

    # ---------------------------------------------------------------- helpers

    def _steady_hops(self) -> slice:
        return slice(int(round(self.steady[0] / self.hop)), int(round(self.steady[1] / self.hop)) + 1)

    def _amp_at(self, frequency: float) -> np.ndarray:
        """Harmonic levels read off the measured spectral envelope at k * frequency."""
        k = np.arange(1, self.n_harmonics + 1)
        level_db = 20 * np.log10(self.amp + 1e-300)
        out = np.empty_like(self.amp)
        for hop in range(self.amp.shape[1]):
            out[:, hop] = np.interp(k * frequency, k * self.f0, level_db[:, hop])
        amp = 10 ** (out / 20)
        amp[out < -290] = 0.0
        return amp

    def _tracks(self, amp: np.ndarray, start: float, n_hops: int) -> np.ndarray:
        """Rows (amplitudes..., log contour, noise level) at n_hops hops from ``start`` [s]."""
        times = start + np.arange(n_hops) * self.hop
        rows = np.vstack([amp, np.log(self.contour), self.noise_level])
        return np.array([np.interp(times, self.times, row) for row in rows])

    def _as_played(self, amp, duration, skip, crossfade, *, attack=True, ending=True):
        """Parameters on the output hop grid, joined from pieces of the recording. Without
        ``attack`` the note starts in its steady part, and without ``ending`` it holds its
        steady part to the end: the inner notes of a legato line (:func:`harmonic_line`)."""
        end = self.times[-1]
        start, stop = self.steady
        if not attack:
            skip = max(skip, start)
        natural = end - skip
        fade_hops = max(1, int(round(crossfade / self.hop)))
        if not ending:
            duration = natural if duration is None else duration
            want = int(round(duration / self.hop)) + 1
            loop_hops = int(round((stop - start) / self.hop)) + 1
            first = max(1, int(round((stop - skip) / self.hop)) + 1)
            pieces = [(skip, min(first, want))]
            remaining = want - pieces[0][1]
            while remaining > 0:
                length = min(loop_hops, remaining + fade_hops)
                pieces.append((start, length))
                remaining -= length - fade_hops
            cut = True
        elif duration is None or abs(duration - natural) < self.hop / 2:
            pieces = [(skip, int(round(natural / self.hop)) + 1)]
            cut = False
        else:
            want = int(round(duration / self.hop)) + 1
            head_start, tail_start = max(skip, start), max(skip, stop)
            head_end_min = head_start + 2 * fade_hops * self.hop
            tail_hops = int(round((end - tail_start) / self.hop)) + 1
            head_hops = want - tail_hops + fade_hops
            head_needed_end = skip + (head_hops - 1) * self.hop
            head_min_hops = int(round((head_end_min - skip) / self.hop)) + 1
            if stop - start < 3 * crossfade or want < head_min_hops + 2 * fade_hops:
                # No steady part to join from, or too short even for the attack and a
                # crossfade: cut, and end with the release fade.
                pieces = [(skip, want)]
                cut = True
            elif head_needed_end < head_end_min:
                # Shorter than the attack plus the whole recorded ending: the attack, a
                # crossfade into the ending, and the ending cut short with the release
                # fade. Cho heard a 1 s cello cut in its steady part, with only an 80 ms
                # fade, as clipped; the recorded ending has already fallen by 10 to 17 dB
                # within 0.2 to 0.5 s of where it starts (cello C3, TinySOL).
                pieces = [(skip, head_min_hops), (tail_start, want - head_min_hops + fade_hops)]
                cut = True
            else:
                pieces, cut = [], False
                loop_hops = int(round((stop - start) / self.hop)) + 1
                first = int(round((tail_start - skip) / self.hop)) + 1
                remaining = head_hops
                length = min(first, remaining)
                pieces.append((skip, length))
                remaining -= length
                while remaining > 0:
                    length = min(loop_hops, remaining + fade_hops)
                    pieces.append((start, length))
                    remaining -= length - fade_hops
                pieces.append((tail_start, tail_hops))
        joined = None
        for piece_start, n_hops in pieces:
            part = self._tracks(amp, piece_start, n_hops)
            joined = part if joined is None else _join(joined, part, fade_hops)
        assert joined is not None
        return joined[: self.n_harmonics], joined[self.n_harmonics], joined[self.n_harmonics + 1], cut

    def _steady(self, amp, duration, skip):
        """The recorded attack, then each harmonic's median steady level, pitch fixed."""
        natural = self.times[-1] - skip
        n_hops = int(round((natural if duration is None else duration) / self.hop)) + 1
        recorded = self._tracks(amp, skip, n_hops)
        times = skip + np.arange(n_hops) * self.hop
        ramp = np.clip((times - self.steady[0]) / _STEADY_CROSSFADE, 0, 1)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        held = np.median(amp[:, self._steady_hops()], axis=1)
        amp_out = (1 - ramp) * recorded[: self.n_harmonics] + ramp * held[:, None]
        noise_out = (1 - ramp) * recorded[self.n_harmonics + 1] + ramp
        return amp_out, np.zeros(n_hops), noise_out

    def _noise(self, frequency, level, n, rng, *, move):
        """Noise with the measured spectrum, moved with the pitch if ``move``."""
        spectrum = np.fft.rfft(rng.standard_normal(n))
        bins = np.fft.rfftfreq(n, 1 / self.fs)
        scale = self.f0 / frequency if move else 1.0
        shape = np.sqrt(np.interp(bins * scale, self.noise_freqs, self.noise_psd))
        # White noise of variance 1 through a gain whose square averages to the PSD's mean
        # over 0..fs/2 has that mean as its variance; times fs/2 gives the PSD's integral.
        return np.fft.irfft(spectrum * shape, n) * np.sqrt(self.fs / 2) * level


def _join(first: np.ndarray, second: np.ndarray, fade_hops: int) -> np.ndarray:
    """Two runs of parameters overlapped by ``fade_hops`` with a raised-cosine crossfade."""
    fade_hops = min(fade_hops, first.shape[1], second.shape[1])
    weight = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade_hops))
    middle = first[:, -fade_hops:] * (1 - weight) + second[:, :fade_hops] * weight
    return np.hstack([first[:, :-fade_hops], middle, second[:, fade_hops:]])


def _lowpass(values: np.ndarray, cutoff: float, hop: float) -> np.ndarray:
    """Second-order Butterworth run forward and backward: gain 1 / (1 + (f/cutoff)^4)."""
    b, a = signal.butter(2, cutoff / (0.5 / hop))
    return signal.filtfilt(b, a, values, padlen=min(50, len(values) - 1))


def _fill_and_smooth(amp: np.ndarray, cutoff: float | None, hop: float) -> np.ndarray:
    """Fill hops where a harmonic's peak was not found, inside its life only, then low-pass.

    Missed peaks read as zero for one hop and jitter between hops; played back,
    they were the wobble and blips Cho heard in the second listening round."""
    out = np.zeros_like(amp)
    hops = np.arange(amp.shape[1])
    for k, row in enumerate(amp):
        found = np.flatnonzero(row > 0)
        if len(found) < 2:
            continue
        filled = np.interp(hops, found, row[found])
        filled[: found[0]] = 0
        filled[found[-1] + 1 :] = 0
        out[k] = filled if cutoff is None else np.maximum(_lowpass(filled, cutoff, hop), 0)
    return out


def harmonic_line(
    notes,
    *,
    join: float = 0.06,
    glide: float | None = None,
    crossfade: float = 0.1,
    release: float = 0.08,
    fade_in: float = 0.0,
    ending: bool = True,
    noise: bool = True,
    seed: int = 0,
) -> Sound:
    """Notes played as one legato line: each note passes into the next without a new attack.

    ``notes`` is a sequence of ``(tracks, frequency, duration)`` or ``(tracks, frequency,
    duration, keep, skip)``: a :class:`HarmonicTracks`, the note's median frequency [Hz], the
    time until the next note starts [s] (for the last note, its whole length), and
    ``keep`` and ``skip`` as in :meth:`HarmonicTracks.to_sound`. The first note keeps its
    recorded attack and the last its recorded ending; the others play only their steady parts,
    repeated as needed with a ``crossfade`` in the measurements. Over ``join`` seconds from
    each new note's start, every harmonic's level crosses from one note's to the next, and
    the pitch glides between them in log frequency over ``glide`` seconds (``join`` if None),
    centered in the join, as one continuous oscillator per harmonic,
    as a slurred string or a sung legato does. Each note's noise keeps its own spectrum and
    crosses over in the sound. Cho heard notes rebuilt one by one, each with its own attack and
    ending, as losing the legato of a chorale's lines (instrument-tones.md, D11).

    All the notes must have the same sample rate and hop. ``fade_in`` adds a raised-cosine
    onset, and ``release`` a fade at the end when the last note was cut short.
    ``ending=False`` holds the last note's steady part to its end in place of its recorded
    ending, for a caller that shapes the ending itself.
    """
    notes = [tuple(note) + ("harmonics", 0.0)[len(note) - 3 :] for note in notes]
    if not notes:
        raise ValueError("a line needs at least one note")
    fs, hop = notes[0][0].fs, notes[0][0].hop
    if any(tracks.fs != fs or tracks.hop != hop for tracks, *_ in notes):
        raise ValueError("every note of a line must have the same fs and hop")
    join_hops = max(1, int(round(join / hop)))
    n_harmonics = max(tracks.n_harmonics for tracks, *_ in notes)
    rng = np.random.default_rng(seed)
    runs, noise_runs, cut = [], [], False
    for i, (tracks, frequency, duration, keep, skip) in enumerate(notes):
        first, last = i == 0, i == len(notes) - 1
        # The join is centered on the written onset: a note starts half a join early and
        # runs half a join past its written end, so the notes change at their written times.
        length = (
            duration
            + (0 if last else (join_hops // 2) * hop)
            + (0 if first else (join_hops - join_hops // 2) * hop)
        )
        amp = tracks._amp_at(frequency) if keep == "envelope" else tracks.amp
        amp, log_contour, level, cut = tracks._as_played(
            amp, length, skip, crossfade, attack=first, ending=last and ending
        )
        cut = cut and ending
        k = np.arange(1, amp.shape[0] + 1)
        amp = np.where((k * frequency < 0.45 * fs)[:, None], amp, 0.0)
        rows = np.zeros((n_harmonics + 1, amp.shape[1]))
        rows[: amp.shape[0]] = amp
        rows[n_harmonics] = log_contour + np.log(frequency)
        runs.append(rows)
        noise_runs.append((tracks, frequency, keep, level))
    glide_hops = join_hops if glide is None else min(join_hops, max(1, int(round(glide / hop))))
    joined = runs[0]
    starts = [0]
    for rows in runs[1:]:
        starts.append(joined.shape[1] - join_hops)
        pitch_before, pitch_after = (
            joined[n_harmonics, -join_hops:].copy(),
            rows[n_harmonics, :join_hops].copy(),
        )
        joined = _join(joined, rows, join_hops)
        # The pitch crosses over ``glide_hops`` in the middle of the join, not the whole join.
        lead = (join_hops - glide_hops) // 2
        weight = np.zeros(join_hops)
        weight[lead : lead + glide_hops] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, glide_hops))
        weight[lead + glide_hops :] = 1.0
        joined[n_harmonics, starts[-1] : starts[-1] + join_hops] = (
            1 - weight
        ) * pitch_before + weight * pitch_after
    n_hops = joined.shape[1]
    n = int(round((n_hops - 1) * hop * fs))
    hop_times = np.arange(n_hops) * hop
    t = np.arange(n) / fs
    phase = np.cumsum(2 * np.pi * np.exp(np.interp(t, hop_times, joined[n_harmonics])) / fs)
    out = np.zeros(n)
    for harmonic in range(1, n_harmonics + 1):
        if np.any(joined[harmonic - 1] > 0):
            out += np.interp(t, hop_times, joined[harmonic - 1]) * np.cos(
                harmonic * phase + rng.uniform(0, 2 * np.pi)
            )
    if noise:
        weight = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, join_hops))
        for i, ((tracks, frequency, keep, level), start) in enumerate(zip(noise_runs, starts, strict=True)):
            level = level.copy()
            if i > 0:
                level[:join_hops] *= weight
            if i < len(runs) - 1:
                level[-join_hops:] *= weight[::-1]
            first_sample = int(round(start * hop * fs))
            m = min(int(round((len(level) - 1) * hop * fs)), n - first_sample)
            samples = np.interp(np.arange(m) / fs, np.arange(len(level)) * hop, level)
            out[first_sample : first_sample + m] += tracks._noise(
                frequency, samples, m, rng, move=keep == "harmonics"
            )
    if fade_in > 0:
        n_in = min(n, int(fade_in * fs))
        out[:n_in] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_in))
    if cut and release > 0:
        n_out = min(n, int(release * fs))
        out[n - n_out :] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_out))
    return Sound(out, fs)


def harmonic_tracks(
    sound: Sound,
    *,
    f_lo: float = 50.0,
    f_hi: float = 1200.0,
    n_harmonics: int = 40,
    hop_dur: float = 0.005,
    smooth_hz: float | None = 20.0,
) -> HarmonicTracks:
    """Measure one recorded note as harmonics of one pitch contour.

    1. **Pitch.** :func:`~sonore.views.f0.f0_track` between ``f_lo`` and
       ``f_hi`` Hz gives the note's pitch, the median over its voiced time
       windows.
    2. **Partials.** :func:`~sonore.views.partials.partial_tracks` runs with
       a window six periods long (clipped to 0.02 to 0.12 s), a ``hop_dur``
       hop and a floor 90 dB under the loudest peak.
    3. **Harmonics.** At each hop, harmonic k is the loudest breakpoint within
       a quarter of the pitch of k times the pitch, for k up to
       ``n_harmonics``. The pitch at each hop is the amplitude-weighted mean of
       frequency / k over harmonics 1 to 6, so a weak fundamental (oboe,
       bassoon) does not matter; a sound with several channels is measured on
       all of them, and each harmonic's amplitude is the RMS over channels.
    4. **Smoothing.** A harmonic missing from a hop inside its life is filled
       by interpolating over time, and the amplitudes and the pitch are
       low-passed at ``smooth_hz`` (second-order Butterworth, forward and
       backward), which passes a 5 Hz vibrato at -0.03 dB and removes the
       hop-to-hop jitter Cho heard as wobble (instrument-tones.md, D8).
       ``smooth_hz=None`` fills the gaps without low-passing.
    5. **Steady part.** From 0.25 s after the summed harmonic level first
       comes within 6 dB of its median over the loud part (within 20 dB of the
       peak), but not before 0.2 s, to 0.15 s before it last does; ``f0`` is
       the median pitch there.
    6. **Noise.** The sound minus the selected breakpoints played with their
       phases (:meth:`~sonore.views.partials.PartialTracks.to_sound`); its
       Welch power spectral density over the steady part (4096-sample
       segments) and its RMS every hop.

    The sound should hold one note; trim silence and other notes first.
    """
    data = sound.data
    fs = sound.fs
    coarse = f0_track(sound.mono(), f_lo=f_lo, f_hi=f_hi)
    voiced = np.where(coarse.voiced, coarse.f0, np.nan)
    if not np.any(np.isfinite(voiced)):
        raise ValueError("no voiced time windows found: is the sound a pitched note between f_lo and f_hi?")
    guess = float(np.nanmedian(voiced))
    win = float(np.clip(6 / guess, 0.02, 0.12))
    tracks = partial_tracks(sound, win_dur=win, hop_dur=hop_dur, floor_db=-90)
    n = int(sound.n_samples / fs / hop_dur) + 1
    hop_index = np.clip(np.rint(tracks.time / hop_dur).astype(int), 0, n - 1)

    # A first pitch per hop, from the loudest breakpoint within 100 cents of one of the
    # first eight harmonics of the guess, divided by its harmonic number. Taking it from
    # the fundamental alone failed on the cello, whose fundamental is 20 dB or more below
    # its strongest harmonics: a stray peak 8% off the note there shifted every higher
    # harmonic to the wrong number for a hop, which Cho heard as a click.
    pitch = np.full(n, np.nan)
    loudest = np.zeros(n)
    number = np.rint(tracks.freq / guess)
    near = (number >= 1) & (number <= 8)
    with np.errstate(divide="ignore"):  # a breakpoint at 0 Hz is simply not near
        near &= np.abs(1200 * np.log2(tracks.freq / (np.maximum(number, 1) * guess))) < 100
    for row in np.flatnonzero(near):
        h = hop_index[row]
        if tracks.amp[row] > loudest[h]:
            loudest[h] = tracks.amp[row]
            pitch[h] = tracks.freq[row] / number[row]
    guide = np.where(np.isnan(pitch), guess, pitch)[hop_index]
    harmonic = np.rint(tracks.freq / guide).astype(int)
    close = (np.abs(tracks.freq - harmonic * guide) < guide / 4) & (harmonic >= 1) & (harmonic <= n_harmonics)
    per_channel = np.zeros((sound.n_channels, n_harmonics, n))
    freq = np.zeros((sound.n_channels, n_harmonics, n))
    chosen = np.full((sound.n_channels, n_harmonics, n), -1)
    for row in np.flatnonzero(close):
        c, k, h = tracks.channel[row], harmonic[row] - 1, hop_index[row]
        if tracks.amp[row] > per_channel[c, k, h]:
            per_channel[c, k, h] = tracks.amp[row]
            freq[c, k, h] = tracks.freq[row]
            chosen[c, k, h] = row
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = per_channel[:, :6].reshape(-1, n)
        per_k = (freq[:, :6] / np.arange(1, 7)[None, :, None]).reshape(-1, n)
        pitch = np.where(weights.sum(axis=0) > 0, (per_k * weights).sum(axis=0) / weights.sum(axis=0), np.nan)
    amp = np.sqrt(np.mean(per_channel**2, axis=0))
    amp = _fill_and_smooth(amp, smooth_hz, hop_dur)
    good = np.isfinite(pitch)
    pitch = np.interp(np.arange(n), np.flatnonzero(good), pitch[good])
    if smooth_hz is not None:
        pitch = _lowpass(pitch, smooth_hz, hop_dur)

    total = np.sqrt((amp**2).sum(axis=0))
    loud = total > total.max() * 10 ** (-20 / 20)
    median = np.median(total[loud])
    level_ok = np.flatnonzero(total > median * 10 ** (-6 / 20))
    times = np.arange(n) * hop_dur
    start = max(times[level_ok[0]] + 0.25, 0.2)
    stop = times[level_ok[-1]] - 0.15
    if stop <= start:
        raise ValueError("the note has no steady part: it is shorter than about 0.5 s above its attack")
    steady = (times >= start) & (times <= stop)
    f0 = float(np.median(pitch[steady]))
    contour = np.where(np.isfinite(pitch) & (pitch > 0), pitch / f0, 1.0)

    rows = np.unique(chosen[chosen >= 0])
    sines = tracks.select(rows).to_sound().data[: sound.n_samples]
    residual = data - sines
    i0, i1 = int(start * fs), int(stop * fs)
    noise_freqs, noise_psd = signal.welch(residual[i0:i1], fs, nperseg=min(4096, i1 - i0), axis=0)
    noise_psd = noise_psd.mean(axis=1)
    hop_n = int(round(hop_dur * fs))
    power = np.mean(residual**2, axis=1)
    level = np.array(
        [
            np.sqrt(np.mean(power[i : i + 2 * hop_n])) if i < len(power) else 0.0
            for i in range(0, n * hop_n, hop_n)
        ]
    )
    level = np.nan_to_num(level[:n] / np.sqrt(np.mean(power[i0:i1])))
    return HarmonicTracks(
        amp=amp,
        contour=contour,
        f0=f0,
        steady=(float(start), float(stop)),
        noise_freqs=noise_freqs,
        noise_psd=noise_psd,
        noise_level=level,
        fs=fs,
        hop=hop_dur,
    )
