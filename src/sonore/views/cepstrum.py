"""The real cepstrum of a short-time Fourier transform: liftering,
resynthesis with the original or minimum phase, and cepstral F0."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from sonore.core.sound import Sound
from sonore.core.utils import _parabola_vertex, db_to_amp
from sonore.frames.gabor import STFT, TVSTFT
from sonore.views.spectral_envelope import SpectralEnvelope, _fft_frequencies
from sonore.views.view import View

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["Cepstrum"]


def _minimum_phase(cepstrum: np.ndarray, n_fft: int, axis: int) -> np.ndarray:
    """The minimum-phase spectrum (``n_fft // 2 + 1`` bins along ``axis``)
    whose log magnitude has the real cepstrum ``cepstrum``, given at
    quefrencies ``0 .. n_fft // 2`` along ``axis``: the folded cepstrum
    (``c[0]`` kept, ``2 c[n]`` up to ``n_fft / 2``, zero beyond), exponentiated.
    Used by :meth:`Cepstrum.to_stft` and ``Spectrum.to_sound``."""
    half = np.moveaxis(cepstrum, axis, 0)
    n_mid = (n_fft + 1) // 2
    folded = np.zeros((n_fft, *half.shape[1:]))
    folded[0] = half[0]
    folded[1:n_mid] = 2 * half[1:n_mid]
    if n_fft % 2 == 0:
        folded[n_mid] = half[n_mid]
    return np.moveaxis(np.exp(np.fft.rfft(folded, axis=0)), 0, axis)


class Cepstrum(View):
    """The real cepstrum of each time window of an :class:`~sonore.frames.gabor.STFT`
    or :class:`~sonore.frames.gabor.TVSTFT`.

    For a time window with spectrum ``X[k]`` on ``n_fft`` bins, the cepstrum is
    ``c[n] = IDFT(ln |X[k]|)`` at quefrency ``n / fs`` seconds. It is real and
    even in ``n`` because the sound is real, so only ``n = 0 .. n_fft // 2``
    is stored: ``data`` has shape ``(n_channels, n_fft // 2 + 1, n_windows)``
    on quefrencies :attr:`q` [s] and window times :attr:`t` [s].

    The natural log is used, so ``exp`` undoes it exactly: without liftering,
    :meth:`to_sound` gives back the analyzed sound. Scaling the sound changes
    only ``c[0]``. Before the log, magnitudes are floored at ``floor_db``
    below the channel's largest magnitude over all time windows, so a time window of
    digital silence has a flat log spectrum rather than ``-inf``; real
    recordings stay far above the default. With ``reference`` the floor is
    fixed instead, ``floor_db`` below that magnitude in every time window, so
    each time window depends on its own samples only: this is what a stream
    needs, since it can't know the loudest moment in advance, and cepstra of
    a stream's STFT parts then join (:meth:`concatenate`) into exactly the
    cepstrum of the whole sound with the same ``reference``. Only the real cepstrum is
    provided: the complex cepstrum needs phase unwrapping, and the minimum
    phase comes from the real one.

    Parameters
    ----------
    coefs
        The coefficients to take the cepstrum of. They are kept (as
        :attr:`source`) for their phase, frame and times.
    floor_db
        The floor, in dB below each channel's maximum (or below
        ``reference``); negative.
    reference
        A fixed magnitude, in the STFT's units, for the floor to be set
        below; ``None`` (the default) sets it below each channel's maximum.
    """

    discards = (
        "Cepstrum discards the phase: its coefficients are the transform of the log magnitude alone, "
        "and only the source STFT it keeps holds the phase."
    )
    back_to_sound = (
        "Cepstrum.to_sound borrows the phase of the STFT it was computed from, and gives the sound back "
        "exactly only for an unliftered cepstrum with phase='original'."
    )

    def __init__(self, coefs: STFT | TVSTFT, *, floor_db: float = -200.0, reference: float | None = None):
        if not isinstance(coefs, (STFT, TVSTFT)):
            raise TypeError(f"expected an STFT or TVSTFT, not {type(coefs).__name__}")
        if not floor_db < 0:
            raise ValueError(f"floor_db must be negative (dB below each channel's maximum), not {floor_db!r}")
        if reference is not None and not reference > 0:
            raise ValueError(f"reference must be a positive magnitude, not {reference!r}")
        self.source = coefs
        self.fs = coefs.fs
        self.n_fft = coefs.n_fft
        self.floor_db, self.reference = floor_db, reference
        magnitude = np.abs(coefs.data)
        if reference is None:
            peak = magnitude.max(axis=(1, 2), keepdims=True, initial=0.0)
            floor = np.where(peak > 0, peak * db_to_amp(floor_db), np.finfo(float).tiny)
        else:
            floor = np.asarray(reference * db_to_amp(floor_db))
        log_magnitude = np.log(np.maximum(magnitude, floor))
        self.data = np.fft.irfft(log_magnitude, n=self.n_fft, axis=1)[:, : self.n_fft // 2 + 1]

    @classmethod
    def _from(cls, template: Cepstrum, data: np.ndarray) -> Cepstrum:
        new = cls.__new__(cls)
        new.source, new.fs, new.n_fft, new.data = template.source, template.fs, template.n_fft, data
        new.floor_db, new.reference = template.floor_db, template.reference
        return new

    @classmethod
    def concatenate(cls, parts: Sequence[Cepstrum]) -> Cepstrum:
        """Cepstra of a stream's STFT parts joined in order: exactly the
        cepstrum of the whole sound, if every part has the same fixed
        ``reference``."""
        parts = list(parts)
        if not parts:
            raise ValueError("no parts to join")
        first = parts[0]
        if first.reference is None or any(
            (part.reference, part.floor_db) != (first.reference, first.floor_db) for part in parts
        ):
            raise ValueError(
                "cepstra join exactly only with the same fixed floor: "
                "compute each part with the same reference="
            )
        source = STFT.concatenate([part.source for part in parts])  # also checks they are consecutive
        n_channels = source.data.shape[0]
        data = np.concatenate([part.data for part in parts if part.data.shape[0] == n_channels], axis=-1)
        new = cls._from(first, data)
        new.source = source
        return new

    def __repr__(self) -> str:
        n_channels, n_quefrencies, n_windows = self.data.shape
        return (
            f"Cepstrum({n_quefrencies} quefrencies x {n_windows} time windows, {n_channels} ch, "
            f"up to {self.q[-1] * 1e3:.1f} ms)"
        )

    @property
    def q(self) -> np.ndarray:
        """Quefrencies [s]."""
        return np.arange(self.data.shape[1]) / self.fs

    @property
    def t(self) -> np.ndarray:
        """Window center times [s], those of :attr:`source`."""
        return self.source.t

    def _full(self) -> np.ndarray:
        """All ``n_fft`` quefrencies, mirrored from the stored half."""
        n_half = self.data.shape[1]
        mirror = self.data[:, 1 : self.n_fft - n_half + 1][:, ::-1]
        return np.concatenate([self.data, mirror], axis=1)

    def lifter(self, cutoff: float | Sequence[float], *, keep: Literal["low", "high"] = "low") -> Cepstrum:
        """A rectangular lifter. ``keep="low"`` keeps the quefrencies below
        ``cutoff`` [s], the smooth spectral envelope; ``"high"`` keeps the
        rest, the fine structure such as the harmonics. ``cutoff`` is one
        value or one per time window, so it can follow an F0 track (half a period
        separates the envelope from the harmonics)."""
        cutoffs = np.asarray(cutoff, dtype=float)
        n_windows = self.data.shape[2]
        if cutoffs.ndim > 1 or (cutoffs.ndim == 1 and len(cutoffs) != n_windows):
            raise ValueError(f"cutoff must be a scalar or have one value per time window ({n_windows})")
        below = self.q[:, None] < np.broadcast_to(cutoffs, (n_windows,))[None, :]
        match keep:
            case "low":
                mask = below
            case "high":
                mask = ~below
            case _:
                raise ValueError(f"keep must be 'low' or 'high', not {keep!r}")
        return Cepstrum._from(self, self.data * mask)

    def envelope(self) -> np.ndarray:
        """``exp(DFT(c))``: the magnitude spectrum this cepstrum stands for,
        shape ``(n_channels, n_freqs, n_windows)`` on the source's frequencies.
        After a low lifter it is the cepstral spectral envelope, which follows
        the shape of the true envelope but sits a few dB below the harmonic
        peaks, because the lifter averages the peaks with the dips between them."""
        return np.exp(np.fft.rfft(self._full(), axis=1).real)

    def envelope_view(self) -> SpectralEnvelope:
        """:meth:`envelope` as a :class:`~sonore.views.spectral_envelope.SpectralEnvelope`
        (``method="cepstrum"``): power on this cepstrum's time windows and
        frequencies, read as ``env(t, f)``, so it goes wherever a spectral
        envelope is taken (:func:`~sonore.views.spectral_envelope.warp_frequency`,
        :func:`~sonore.sources.source_filter.source_filter_synthesize`,
        :func:`~sonore.sources.waveforms.harmonic_complex`). Lifter first:
        ``cep.lifter(0.5 / f0).envelope_view()``."""
        freqs = _fft_frequencies(self.fs, self.n_fft)
        return SpectralEnvelope(self.envelope() ** 2, self.t, freqs, fs=self.fs, method="cepstrum")

    def to_stft(self, *, phase: Literal["original", "minimum"] = "original") -> STFT | TVSTFT:
        """Coefficients of the source's type and frame with :meth:`envelope`
        as magnitude.

        ``phase="original"`` takes the phase from :attr:`source`, so an
        unliftered cepstrum returns the source's coefficients. ``"minimum"``
        uses the minimum phase for that magnitude, from the folded cepstrum
        (``c[0]`` kept, ``2 c[n]`` up to ``n_fft / 2``, zero beyond). Each
        time window's response then starts at its phase reference, the
        middle of its window. The fold is exact up to the time aliasing of
        the cepstrum on ``n_fft`` bins, which is negligible once ``n_fft``
        is several times the response's length.
        """
        match phase:
            case "original":
                data = self.envelope() * np.exp(1j * np.angle(self.source.data))
            case "minimum":
                data = _minimum_phase(self.data, self.n_fft, axis=1)
            case _:
                raise ValueError(f"phase must be 'original' or 'minimum', not {phase!r}")
        return self.source._with_data(data)

    def to_sound(self, *, phase: Literal["original", "minimum"] = "original") -> Sound:
        """:meth:`to_stft` synthesized by the source's frame: exact for an
        unliftered cepstrum with the original phase, as long as no
        magnitude fell below ``floor_db`` (those are raised to the floor),
        and otherwise the least-squares signal for those coefficients. It is not an inverse of
        the cepstrum alone: the phase comes from the source STFT."""
        return self.to_stft(phase=phase).to_sound()

    def f0(
        self, *, f_lo: float = 75.0, f_hi: float = 400.0, threshold: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Classic cepstral F0 (Noll, 1967): the largest cepstral peak between
        quefrencies ``1/f_hi`` and ``1/f_lo``, refined by a parabola through it
        and its neighbors.

        Returns ``(t, f0, peak)``: window times [s], and F0 [Hz] and the peak's
        height for each channel and time window, shape ``(n_channels, n_windows)``.
        F0 is 0 where the peak is below ``threshold``, a crude voicing rule.

        A periodic sound puts ripples in the log spectrum, one per harmonic,
        and they are resolved only if the window holds about three periods: at
        two periods, many time windows come out an octave off. So every window must
        be at least ``3 / f_lo`` long, or this raises. On a male spoken
        sentence (CMU ARCTIC ``bdl``, 40 ms Hann time windows), the result agrees
        with WORLD's Harvest within 5% on about 79% of the time windows Harvest
        calls voiced, and on 95% of those whose peak also exceeds 0.1. It is a
        baseline, not an F0 tracker: each time window is judged alone.
        """
        if not 0 < f_lo < f_hi < self.fs / 2:
            raise ValueError(f"need 0 < f_lo < f_hi < fs/2, got f_lo={f_lo:g}, f_hi={f_hi:g}")
        shortest = self.source.shortest_window / self.fs
        if shortest < 3 / f_lo:
            raise ValueError(
                f"the shortest window is {shortest * 1e3:.1f} ms; cepstral F0 down to f_lo={f_lo:g} Hz "
                f"needs windows of at least three periods, {3 / f_lo * 1e3:.1f} ms"
            )
        q_lo, q_hi = max(int(np.floor(self.fs / f_hi)), 1), int(np.ceil(self.fs / f_lo))
        q_hi = min(q_hi, self.data.shape[1] - 2)
        peak_index = q_lo + np.argmax(self.data[:, q_lo : q_hi + 1], axis=1)[:, None, :]
        left, peak, right = (
            np.take_along_axis(self.data, peak_index + offset, axis=1)[:, 0] for offset in (-1, 0, 1)
        )
        shift = _parabola_vertex(left, peak, right)
        f0 = self.fs / (peak_index[:, 0] + shift)
        return self.t, np.where(peak >= threshold, f0, 0.0), peak

    def peak_prominence(
        self,
        f_lo: float = 60.0,
        f_hi: float = 330.0,
        *,
        smooth_time: float | None = None,
        smooth_quefrency: float | None = None,
    ) -> np.ndarray:
        """Cepstral peak prominence (CPP; Hillenbrand, Cleveland & Erickson,
        1994) [dB] of each time window, shape ``(n_channels, n_windows)``.

        With the cepstrum in dB, ``C(q) = 20 log10 |c(q)|``, a straight line
        is fitted to it by least squares over quefrencies from 1 ms to the
        largest, and the CPP is the height of the largest value of ``C``
        between quefrencies ``1/f_hi`` and ``1/f_lo`` above the line. The paper
        ignored quefrencies below 1 ms because they follow the spectral
        envelope rather than the periodicity. A regular voice with strong
        harmonics has a tall peak; noise and irregularity flatten it. It
        needs no F0 track, and like the paper it reports every time window,
        voiced or not (NaN only where a window is digital silence, with no
        cepstrum beyond quefrency 0); the paper took the mean over all of them. The default
        range is Praat's for CPPS; the paper does not state its own.

        With both ``smooth_time`` and ``smooth_quefrency`` [s], ``C`` is first
        averaged over that many seconds of time windows and of quefrency,
        centered, which is the smoothed CPPS (Hillenbrand & Houde, 1996); 0.02
        and 0.0005 are Praat's defaults. On a steady synthetic 150 Hz vowel
        with white noise from 0 to 20 dB below it, CPPS with those widths and
        40 ms Hann windows every 5 ms was within 0.4 dB of Praat's; with the
        noise 30 dB below, 0.8 dB below Praat's.

        The natural log that this cepstrum takes, where Praat takes the log
        of the power, scales every quefrency by the same factor, which adds
        the same number of dB to the peak and to the line, so the prominence
        is the same.
        """
        if not 0 < f_lo < f_hi < self.fs / 2:
            raise ValueError(f"need 0 < f_lo < f_hi < fs/2, got f_lo={f_lo:g}, f_hi={f_hi:g}")
        if (smooth_time is None) != (smooth_quefrency is None):
            raise ValueError("give both smooth_time and smooth_quefrency for CPPS, or neither for CPP")
        quefrency = self.q
        if 1 / f_lo > quefrency[-1]:
            raise ValueError(
                f"f_lo={f_lo:g} Hz needs quefrencies up to {1e3 / f_lo:.1f} ms; "
                f"this cepstrum reaches {quefrency[-1] * 1e3:.1f} ms"
            )
        cepstrum_db = 20 * np.log10(np.maximum(np.abs(self.data), np.finfo(float).tiny))
        # A window of digital silence has a flat log spectrum, so its cepstrum
        # is zero beyond quefrency 0 up to rounding, and has no peak to measure.
        flat = np.abs(self.data[:, 1:, :]).max(axis=1) <= 1e-9 * np.abs(self.data[:, 0, :])
        if smooth_time is not None and smooth_quefrency is not None:
            from scipy.ndimage import uniform_filter1d

            hop = np.median(np.diff(self.t)) if len(self.t) > 1 else 1.0
            time_width = max(int(round(smooth_time / hop)), 1)
            quefrency_width = max(int(round(smooth_quefrency * self.fs)), 1)
            # Silent windows are left out of the average over time, not counted as -inf dB.
            sound_windows = (~flat)[:, None, :].astype(float)
            total = uniform_filter1d(
                np.where(sound_windows > 0, cepstrum_db, 0.0), time_width, axis=2, mode="nearest"
            )
            count = uniform_filter1d(sound_windows, time_width, axis=2, mode="nearest")
            with np.errstate(invalid="ignore", divide="ignore"):
                cepstrum_db = np.where(count > 0, total / count, cepstrum_db)
            cepstrum_db = uniform_filter1d(cepstrum_db, quefrency_width, axis=1, mode="nearest")
        trend = quefrency >= 1e-3
        design = np.column_stack([quefrency[trend], np.ones(trend.sum())])
        n_channels, _, n_windows = cepstrum_db.shape
        values = cepstrum_db[:, trend, :].transpose(1, 0, 2).reshape(trend.sum(), -1)
        slope, intercept = np.linalg.lstsq(design, values, rcond=None)[0]
        search = (quefrency >= 1 / f_hi) & (quefrency <= 1 / f_lo)
        searched = np.where(search[None, :, None], cepstrum_db, -np.inf)
        peak_index = np.argmax(searched, axis=1)
        peak = np.take_along_axis(cepstrum_db, peak_index[:, None, :], axis=1)[:, 0]
        line = slope.reshape(n_channels, n_windows) * quefrency[peak_index] + intercept.reshape(
            n_channels, n_windows
        )
        return np.where(flat, np.nan, peak - line)

    def plot(self, ax: Axes | None = None, *, channel: int = 0, **kwargs) -> Axes:
        """Cepstrum against time and quefrency in ms (see
        :func:`~sonore.plotting.plot_cepstrum`)."""
        from sonore.plotting import plot_cepstrum

        return plot_cepstrum(self, ax=ax, channel=channel, **kwargs)
