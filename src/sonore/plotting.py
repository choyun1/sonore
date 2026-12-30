"""Matplotlib plotting. Every function takes an optional ``ax`` and returns it.

Nothing here touches global matplotlib settings; style your notebook however
you like (e.g. ``plt.style.use(...)``).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike

from sonore.core.utils import time_axis

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation
    from matplotlib.axes import Axes
    from matplotlib.collections import QuadMesh
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure

    from sonore.core.sound import Sound
    from sonore.frames.filterbank import DecimatedSubbands, Subbands
    from sonore.frames.gabor import STFT
    from sonore.sources.ripples import Pattern
    from sonore.spatial.binaural import InterauralCues
    from sonore.views.cepstrum import Cepstrum
    from sonore.views.chroma import Chroma
    from sonore.views.envelope_peaks import EnvelopePeaks
    from sonore.views.f0 import F0Track
    from sonore.views.lpc import LPC, FormantTrack
    from sonore.views.mask import Mask
    from sonore.views.mfcc import MFCC
    from sonore.views.modspectrogram import ModulationSpectrogram
    from sonore.views.modulation import ModulationSpectrum
    from sonore.views.partials import PartialTracks
    from sonore.views.spectra import Spectrum
    from sonore.views.temporal_envelope import TemporalEnvelope
    from sonore.views.timbre import DescriptorTrack

__all__ = [
    "plot_waveform",
    "plot_spectrum",
    "plot_stft",
    "plot_mask",
    "plot_modulation_spectrum",
    "plot_modulation_spectrogram",
    "plot_modulation_slices",
    "animate_modulation_spectrogram",
    "plot_subbands",
    "plot_envelope",
    "plot_envelopes",
    "plot_envelope_peaks",
    "plot_decimated_subbands",
    "plot_tf_db",
    "plot_cepstrum",
    "plot_mfcc",
    "plot_f0_track",
    "plot_partial_tracks",
    "plot_lpc",
    "plot_formant_track",
    "plot_descriptor_track",
    "plot_chroma",
    "plot_interaural_cues",
    "plot_ripple_pattern",
    "plot_lissajous",
    "overview",
    "log_frequency_axis",
]


# Tick multiples of each power of ten for log_frequency_axis, coarsest first.
_PLAIN_SUBS = (
    (1.0,),
    (1.0, 2.0, 5.0),
    (1.0, 2.0, 3.0, 5.0),
    (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0),
    (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0),
)


def log_frequency_axis(ax: Axes, axis: Literal["x", "y", "both"] = "y") -> Axes:
    """Put ``axis`` of ``ax`` on a log scale labeled in plain numbers (20, 50,
    100, 200, 500, 1000, ...) instead of powers of ten. The ticks are the
    densest set that fits the axis's length: a range of many decades on a
    small panel gets only 10, 100, 1000, ..., and a narrow one gets denser
    ticks (100, 200, 300, 500; then 800, 1000, 1500, ...). Returns ``ax``."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    class PlainLocator(LogLocator):
        def tick_values(self, vmin: float, vmax: float) -> Sequence[float]:
            low, high = sorted((vmin, vmax))
            room = max(self.axis.get_tick_space() if self.axis is not None else 9, 3)
            sets, counts = [], []
            if not low > 0:
                return super().tick_values(vmin, vmax)
            # each set is built here rather than by LogLocator, whose answer for a
            # range narrower than a decade differs between matplotlib releases
            decades = np.arange(np.floor(np.log10(low)) - 1, np.ceil(np.log10(high)) + 1)
            for subs in _PLAIN_SUBS:
                values = np.sort(np.outer(10.0**decades, subs).ravel())
                sets.append(values.tolist())
                counts.append(np.count_nonzero((values >= low) & (values <= high)))
            # the 1-2-5 set or the first denser one with three ticks, coarser while it does not fit
            pick = next((k for k in range(1, len(sets)) if counts[k] >= 3), len(sets) - 1)
            while pick > 0 and counts[pick] > room:
                pick -= 1
            return sets[pick]

    for name in ("x", "y") if axis == "both" else (axis,):
        getattr(ax, f"set_{name}scale")("log")
        target = getattr(ax, f"{name}axis")
        target.set_major_locator(PlainLocator(numticks=30))
        target.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        target.set_minor_locator(LogLocator(subs=tuple(np.arange(2.0, 10.0)), numticks=30))
        target.set_minor_formatter(NullFormatter())
    return ax


def _ax(ax: Axes | None) -> Axes:
    if ax is None:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
    return ax


def plot_waveform(
    sound: Sound, ax: Axes | None = None, *, labels: Sequence[str] | None = None, **kwargs
) -> Axes:
    """The waveform over time, one line per channel. A two-channel sound gets
    the legend ``L`` and ``R`` unless ``labels`` names the channels; other
    ``kwargs`` go to ``ax.plot``."""
    ax = _ax(ax)
    kwargs.setdefault("alpha", 0.6)
    kwargs.setdefault("lw", 0.8)
    lines = ax.plot(sound.t, sound.data, **kwargs)
    if sound.n_channels == 2 and labels is None:
        labels = ["L", "R"]
    if labels:
        for line, label in zip(lines, labels, strict=False):
            line.set_label(label)
        ax.legend(loc="upper right")
    ax.axhline(0, color="k", alpha=0.25, lw=0.8)
    ax.set(title="Waveform", xlabel="Time [s]", ylabel="Amplitude", xlim=(0, sound.duration))
    ax.grid(ls=":")
    return ax


def plot_spectrum(
    spectrum: Spectrum,
    ax: Axes | None = None,
    *,
    fscale: Literal["log", "linear"] = "log",
    relative: bool = True,
    **kwargs,
) -> Axes:
    """The level spectrum in dB against frequency, in dB re its maximum when
    ``relative`` (the default). On the log frequency scale the 0 Hz bin is
    left out. ``kwargs`` go to ``ax.plot``."""
    ax = _ax(ax)
    spec = spectrum.relative() if relative else spectrum
    freqs, levels = (spec.f[1:], spec.level[1:]) if fscale == "log" else (spec.f, spec.level)
    ax.plot(freqs, levels, **kwargs)
    if fscale == "log":
        log_frequency_axis(ax, "x")
    else:
        ax.set_xscale(fscale)
    ax.set(
        title="Magnitude spectrum",
        xlabel="Frequency [Hz]",
        ylabel="Level re max [dB]" if relative else "Level [dB]",
        xlim=(freqs[0], freqs[-1]),
    )
    ax.grid(ls=":", which="both")
    return ax


def _image(
    ax: Axes,
    x: ArrayLike,
    y: ArrayLike,
    values: ArrayLike,
    cmap: str | Colormap,
    vmin: float,
    vmax: float,
    colorbar: bool = False,
    label: str = "",
) -> QuadMesh:
    """Every image plot's drawing: ``values`` on the ``x`` by ``y`` grid, each
    cell halfway to its neighbors, rasterized so vector files stay small, with
    an optional colorbar."""
    im = ax.pcolormesh(x, y, values, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    if colorbar:
        ax.figure.colorbar(im, ax=ax, label=label)
    return im


def _db_limits(db: np.ndarray, db_range: float, db_max: float | None = None) -> tuple[float, float]:
    """Color limits for levels in dB: the ``db_range`` dB below ``db_max``
    (default: the maximum of ``db``)."""
    vmax = float(np.max(db)) if db_max is None else db_max
    return vmax - db_range, vmax


def _tf_image(
    ax: Axes,
    values: np.ndarray,
    t: np.ndarray,
    f: np.ndarray,
    cmap: str | Colormap,
    vmin: float,
    vmax: float,
    colorbar: bool,
    label: str,
    fmax: float | None = None,
) -> QuadMesh:
    """A linear time-frequency image, in Hz up to ``fmax`` (or the top of
    ``f``) under 10 kHz, in kHz above; ``fmax`` [Hz] also limits the axis."""
    top = fmax if fmax else float(np.max(f))
    scale, unit = _frequency_unit(top)
    ax.set(xlabel="Time [s]", ylabel=f"Frequency [{unit}]")
    image = _image(ax, t, f / scale, values, cmap, vmin, vmax, colorbar, label)
    if fmax:
        ax.set_ylim(0, fmax / scale)
    return image


def _frequency_unit(top: float) -> tuple[float, str]:
    """(divisor, unit) for a linear frequency axis reaching ``top`` [Hz]: Hz
    below 10 kHz, kHz from there up."""
    return (1000.0, "kHz") if top >= 10000 else (1.0, "Hz")


def _axis_frequency_scale(ax: Axes) -> float:
    """The divisor an axis drawn by this module uses for frequency: 1000 if its
    label says kHz, otherwise 1 (Hz)."""
    return 1000.0 if "[kHz]" in ax.get_ylabel() else 1.0


def _interior(stft: STFT) -> slice:
    """Time windows that lie entirely inside the signal (edge time windows are
    zero-padded, which looks like a click)."""
    start = np.round(stft.t * stft.fs).astype(int) - stft.sft.m_num_mid
    inside = np.flatnonzero((start >= 0) & (start + stft.sft.m_num <= stft.n_samples))
    return slice(inside[0], inside[-1] + 1) if len(inside) else slice(None)


def plot_stft(
    stft: STFT,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    db_range: float = 80.0,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
    fmax: float | None = None,
    trim_edges: bool = True,
) -> Axes:
    """One channel's spectrogram in dB, the colors spanning
    the ``db_range`` dB below its maximum. With ``trim_edges`` (the default)
    the time windows that reach past either end of the sound are left out:
    they are zero-padded, which looks like a click. ``fmax`` [Hz] limits the
    frequency axis. Frequency is in Hz when the axis tops out below 10 kHz,
    in kHz above."""
    ax = _ax(ax)
    keep = _interior(stft) if trim_edges else slice(None)
    levels_db = stft.db[channel][:, keep]
    limits = _db_limits(levels_db, db_range)
    _tf_image(ax, levels_db, stft.t[keep], stft.f, cmap, *limits, colorbar, "dB", fmax)
    ax.set_title("Spectrogram")
    ax.set_xlim(0, stft.n_samples / stft.fs)
    return ax


def plot_mask(
    mask: Mask,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    cmap: str | Colormap = "Greys_r",
    colorbar: bool = False,
    fmax: float | None = None,
) -> Axes:
    """A mask's gains as an image, black 0 to white 1: time windows by FFT
    bins for an STFT mask (frequency in Hz or kHz as in :func:`plot_stft`,
    up to ``fmax`` [Hz] if given), samples by bands for a subband mask."""
    from sonore.frames.filterbank import Subbands

    ax = _ax(ax)
    like = mask._like
    if isinstance(like, Subbands):
        values = mask.values[like.pad : mask.values.shape[0] - like.pad, :, channel].T
        _image(ax, mask.t, mask.f, values, cmap, 0, 1, colorbar, "")
        ax.set(xlabel="Time [s]", ylabel="Frequency [Hz]")
        log_frequency_axis(ax)
    else:
        _tf_image(ax, mask.values[channel], mask.t, mask.f, cmap, 0, 1, colorbar, "", fmax)
    ax.set_title("Mask")
    return ax


def plot_modulation_spectrum(
    ms: ModulationSpectrum,
    ax: Axes | None = None,
    *,
    db_range: float = 60.0,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
    wt_max: float | None = None,
    wf_max: float | None = None,
) -> Axes:
    """The modulation spectrum's level in dB, temporal modulation [Hz] across
    and spectral modulation up, the colors spanning the ``db_range`` dB below
    its maximum. ``wt_max`` [Hz] and ``wf_max`` (in the spectrum's spectral
    unit) limit the axes."""
    ax = _ax(ax)
    _image(ax, ms.w_t, ms.w_f, ms.level, cmap, *_db_limits(ms.level, db_range), colorbar, "dB")
    ax.set(
        title="Modulation spectrum",
        xlabel="Temporal modulation [Hz]",
        ylabel=f"Spectral modulation [{ms.spectral_unit}]",
    )
    if wt_max:
        wt_max = min(wt_max, np.abs(ms.w_t).max())
        ax.set_xlim(-wt_max, wt_max)
    if wf_max:
        ax.set_ylim(0, min(wf_max, ms.w_f.max()))
    return ax


def _depth_db(depth: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Depth in dB with invalid or undefined cells as NaN (drawn gray)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 20 * np.log10(depth)
    if valid is not None:
        db = np.where(valid, db, np.nan)
    return np.where(np.isfinite(db), db, np.nan)


def _depth_cmap(cmap: str) -> Colormap:
    import matplotlib

    return matplotlib.colormaps[cmap].with_extremes(bad="0.75")


def _depth_limits(db: np.ndarray, db_range: float) -> tuple[float, float]:
    vmax = np.nanmax(db) if np.isfinite(db).any() else 0.0
    return vmax - db_range, vmax


def _modulation_view(
    msg: ModulationSpectrogram, channel: int, band: float | None, rate: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str]:
    """(values in dB, x, y, ylabel, title) for one 2-D view; y is drawn on a log scale."""
    if band is not None and rate is not None:
        raise ValueError("give band or rate, not both")
    if rate is not None:
        rate_idx = int(np.argmin(np.abs(np.log(msg.fm / rate))))
        db = _depth_db(msg.depth[channel, :, rate_idx], msg.valid[:, rate_idx])
        return db, msg.t, msg.f, "Frequency [Hz]", f"Modulation depth at {msg.fm[rate_idx]:.3g} Hz"
    if band is not None:
        band_idx = int(np.argmin(np.abs(msg.f - band)))
        db = _depth_db(msg.depth[channel, band_idx], msg.valid[band_idx])
        return (
            db,
            msg.t,
            msg.fm,
            "Modulation rate [Hz]",
            f"Modulation depth, band at {msg.f[band_idx]:.0f} Hz",
        )
    db = _depth_db(msg.pooled_depth()[channel])
    return db, msg.t, msg.fm, "Modulation rate [Hz]", "Modulation spectrogram"


def plot_modulation_spectrogram(
    msg: ModulationSpectrogram,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    band: float | None = None,
    rate: float | None = None,
    db_range: float = 30.0,
    cmap: str = "magma",
    colorbar: bool = True,
) -> Axes:
    """Modulation depth in dB as an image; cells the analysis marks invalid
    (rate too fast for the band to pass, window past either end) are gray. The
    default view is modulation rate against time, pooled over bands;
    ``band=`` [Hz] picks one acoustic band, ``rate=`` [Hz] shows acoustic
    band against time at one modulation rate. 0 dB is 100% modulation."""
    ax = _ax(ax)
    db, x, y, ylabel, title = _modulation_view(msg, channel, band, rate)
    vmin, vmax = _depth_limits(db, db_range)
    _image(ax, x, y, db, _depth_cmap(cmap), vmin, vmax, colorbar, "Depth [dB]")
    log_frequency_axis(ax)
    ax.set(xlabel="Time [s]", ylabel=ylabel, title=title)
    return ax


def _plot_band_rate(
    msg: ModulationSpectrogram, ax: Axes, i: int, channel: int, vmin: float, vmax: float, cmap: Colormap
) -> QuadMesh:
    db = _depth_db(msg.depth[channel, :, :, i], msg.valid[:, :, i])
    im = _image(ax, msg.fm, msg.f, db, cmap, vmin, vmax)
    log_frequency_axis(ax, "both")
    ax.set(xlabel="Modulation rate [Hz]", ylabel="Frequency [Hz]")
    ax.set_title(f"Band x rate at {msg.t[i]:.2f} s")
    return im


def plot_modulation_slices(
    msg: ModulationSpectrogram,
    t: float,
    *,
    rate: float = 4.0,
    channel: int = 0,
    db_range: float = 30.0,
    cmap: str = "magma",
    figsize: tuple[float, float] = (13, 3.8),
) -> Figure:
    """Three linked cuts through a modulation spectrogram's time x band x
    rate cube, with a cursor at ``t`` [s]: rate against time (pooled over
    bands), band against time at ``rate`` [Hz], and band against rate at
    ``t`` (Atlas and Shamma's joint display). One color scale for all
    three. Returns the figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    colormap = _depth_cmap(cmap)
    views = [_modulation_view(msg, channel, None, None), _modulation_view(msg, channel, None, rate)]
    t_idx = int(np.argmin(np.abs(msg.t - t)))
    band_rate_db = _depth_db(msg.depth[channel, :, :, t_idx], msg.valid[:, :, t_idx])
    vmin, vmax = _depth_limits(
        np.concatenate([view[0].ravel() for view in views] + [band_rate_db.ravel()]), db_range
    )
    for ax, (db, x, y, ylabel, title) in zip(axes[:2], views, strict=True):
        _image(ax, x, y, db, colormap, vmin, vmax)
        log_frequency_axis(ax)
        ax.set(xlabel="Time [s]", ylabel=ylabel, title=title)
        ax.axvline(msg.t[t_idx], color="w", lw=1.2)
    im = _plot_band_rate(msg, axes[2], t_idx, channel, vmin, vmax, colormap)
    fig.colorbar(im, ax=axes, label="Depth [dB]", shrink=0.9)
    return fig


def animate_modulation_spectrogram(
    msg: ModulationSpectrogram,
    *,
    path: str | os.PathLike | None = None,
    sound: Sound | None = None,
    fps: float = 25.0,
    channel: int = 0,
    db_range: float = 30.0,
    cmap: str = "magma",
    figsize: tuple[float, float] = (5, 4),
    dpi: float = 100,
) -> FuncAnimation:
    """The band x rate image moving with time, one video frame every
    ``1/fps`` seconds. Returns a ``matplotlib.animation.FuncAnimation``
    (``anim.to_jshtml()`` shows it in a notebook). With ``path`` it is saved
    with ffmpeg; with ``sound`` too, the sound is added as the audio track."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    times = np.arange(0.0, msg.t[-1] + 1e-9, 1.0 / fps)
    window_index = np.clip(np.round(times / msg.hop).astype(int), 0, len(msg.t) - 1)
    db = _depth_db(msg.depth[channel], msg.valid)
    vmin, vmax = _depth_limits(db, db_range)
    colormap = _depth_cmap(cmap)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    im = _plot_band_rate(msg, ax, window_index[0], channel, vmin, vmax, colormap)
    fig.colorbar(im, ax=ax, label="Depth [dB]")

    def update(j):
        im.set_array(db[:, :, window_index[j]].ravel())
        ax.set_title(f"Band x rate at {times[j]:.2f} s")
        return (im,)

    anim = FuncAnimation(fig, update, frames=len(times), interval=1000.0 / fps, blit=False)
    if path is not None:
        _save_with_audio(anim, str(path), fps, dpi, sound)
    return anim


def _save_with_audio(anim: FuncAnimation, path: str, fps: float, dpi: float, sound: Sound | None) -> None:
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("saving an animation needs ffmpeg on the PATH")
    if sound is None:
        anim.save(path, writer="ffmpeg", fps=fps, dpi=dpi)  # type: ignore[arg-type]  # any rate works
        return
    import soundfile as sf

    with tempfile.TemporaryDirectory() as tmp:
        video, audio = Path(tmp) / "video.mp4", Path(tmp) / "audio.wav"
        anim.save(video, writer="ffmpeg", fps=fps, dpi=dpi)  # type: ignore[arg-type]
        sf.write(audio, sound.data, int(sound.fs))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio)]
        subprocess.run(cmd + ["-c:v", "copy", "-c:a", "aac", "-shortest", path], check=True)


def _band_labels(cfs: np.ndarray, edges: bool) -> list[str]:
    """CF labels; with ``edges`` the first and last filters are the lowpass and
    highpass edge filters, labeled ``< f`` and ``> f``."""
    labels = [f"{cf:.0f}" for cf in cfs]
    if edges:
        labels[0] = f"< {cfs[0]:.0f}"
        labels[-1] = f"> {cfs[-1]:.0f}"
    return labels


def plot_subbands(
    sb: Subbands,
    axes: Sequence[Axes] | None = None,
    *,
    channel: int = 0,
    sharey: bool = True,
    color: Any = None,
    bands: Iterable[int] | None = None,
) -> list[Axes]:
    """One trace per band, lowest at the bottom. With ``sharey=True`` (default)
    all traces share one amplitude scale, so relative band levels are visible.
    When the filterbank has edge filters, the bottom and top traces are its
    lowpass and highpass (labeled ``< f_lo`` and ``> f_hi``).

    ``bands`` selects which bands to show (indices), e.g.
    ``range(1, len(sb) - 1, 5)`` for every fifth band of a fine filterbank.
    For an image of all bands, plot the envelopes: ``sb.envelopes().plot()``.
    """
    import matplotlib.pyplot as plt

    n_samples = sb.data.shape[0]
    band_idx = np.arange(sb.data.shape[1]) if bands is None else np.asarray(list(bands), dtype=np.intp)
    n_shown = len(band_idx)
    t = time_axis(n_samples, sb.fs)
    data = sb.data[:, band_idx, channel]
    labels = [_band_labels(sb.cfs, sb._bank.edges)[int(i)] for i in band_idx]
    if axes is None:
        _, axes = plt.subplots(n_shown, 1, figsize=(8, 0.5 * n_shown + 0.6), sharex=True)
    axes = list(axes)
    if len(axes) != n_shown:
        raise ValueError(f"need {n_shown} axes (one per band shown), got {len(axes)}")
    ylim = 1.05 * np.max(np.abs(data)) or 1.0
    for i, ax in enumerate(axes[::-1]):
        ax.plot(t, data[:, i], lw=0.6, color=color)
        ax.set_yticks([])
        ax.set_xlim(0, n_samples / sb.fs)
        if sharey:
            ax.set_ylim(-ylim, ylim)
        ax.set_ylabel(labels[i], rotation=0, ha="right", va="center", fontsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        if ax is not axes[-1]:
            ax.tick_params(labelbottom=False)
    axes[0].set_title("Subbands [Hz]")
    axes[-1].set_xlabel("Time [s]")
    return axes


def plot_envelope(env: TemporalEnvelope, ax: Axes | None = None, *, db: bool = False, **kwargs) -> Axes:
    """A single :class:`~sonore.views.temporal_envelope.TemporalEnvelope` (no filterbank) over time."""
    ax = _ax(ax)
    ax.plot(env.t, env.db if db else env.data, **kwargs)
    ax.set(
        title="Envelope",
        xlabel="Time [s]",
        ylabel="Envelope [dB]" if db else "Envelope",
        xlim=(0, env.duration),
    )
    ax.grid(ls=":")
    return ax


def plot_envelope_peaks(peaks: EnvelopePeaks, ax: Axes | None = None, **kwargs) -> Axes:
    """An :class:`~sonore.views.envelope_peaks.EnvelopePeaks`: for each
    cutoff, the fraction of bins whose maximum exceeds each value, on log-log
    axes, with the fitted power law as a dashed line over the values it was
    fitted to. A power law is a straight line here, with slope minus the
    exponent."""
    ax = _ax(ax)
    n_bins = len(peaks.maxima)
    survival = np.arange(1, n_bins + 1) / n_bins
    tail_fraction = peaks.n_fitted / n_bins
    for column, cutoff in enumerate(peaks.cutoffs_hz):
        ordered = np.sort(peaks.maxima[:, column])[::-1]
        exponent, uncertainty = peaks.exponent[column], peaks.uncertainty[column]
        label = f"above {cutoff:g} Hz: {exponent:.2f} ± {uncertainty:.2f}"
        (line,) = ax.loglog(ordered, survival, label=label, **kwargs)
        threshold = peaks.threshold[column]
        fitted = np.geomspace(threshold, ordered[0], 50)
        ax.loglog(fitted, tail_fraction * (fitted / threshold) ** -exponent, "--", color=line.get_color())
    ax.set(
        title="Envelope peaks",
        xlabel=f"Largest envelope value in a {round(peaks.bin_seconds * 1000, 1):g} ms bin",
        ylabel="Fraction of bins above",
    )
    ax.legend(loc="lower left")
    ax.grid(ls=":", which="both")
    from matplotlib.ticker import NullFormatter

    # on an axis less than a decade wide, matplotlib would label every minor tick and overlap them
    ax.xaxis.set_minor_formatter(NullFormatter())
    return ax


def plot_envelopes(
    env: TemporalEnvelope,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    db_range: float = 40.0,
    db_max: float | None = None,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
    edges: bool = False,
    align: Literal["peak"] | None = None,
    fscale: Literal["log", "linear"] = "log",
    fmax: float | None = None,
) -> Axes:
    """A filterbank's envelopes (a cochleagram) as an image: time x band, in dB, the colors
    spanning the ``db_range`` dB below ``db_max`` (default: the image's own
    maximum). Give several cochleagrams the same ``db_max`` to draw them on
    one scale, so that equal levels get equal colors.
    The filterbank's edge filters, if it has them, are hidden unless
    ``edges=True``.

    ``align="peak"`` draws each band earlier by its filter's
    ``envelope_peak_delay`` (a causal gammatone bank's latency), so a click
    is a vertical line; only the drawing moves, not the data.
    ``fscale="linear"`` draws frequency linearly, in Hz or kHz as
    :func:`plot_stft` does, with an optional ``fmax`` [Hz].
    """
    ax = _ax(ax)
    sel = slice(None) if edges or not env._bank.edges else slice(1, -1)
    db = env.db[:, sel, channel]
    if fscale not in ("log", "linear"):
        raise ValueError("fscale must be 'log' or 'linear'")
    scale, unit = _frequency_unit(fmax if fmax else float(env.cfs[sel].max()))
    cfs = env.cfs[sel] / (scale if fscale == "linear" else 1)
    if align is None:
        t, f = env.t, cfs
    elif align == "peak":
        delays = env._bank.envelope_peak_delay[sel]
        t = env.t[None, :] - delays[:, None]  # one time axis per band
        f = np.broadcast_to(cfs[:, None], t.shape)
    else:
        raise ValueError("align must be None or 'peak'")
    _image(ax, t, f, db.T, cmap, *_db_limits(db, db_range, db_max), colorbar, "dB")
    if fscale == "log":
        log_frequency_axis(ax)
        ax.set(xlabel="Time [s]", ylabel="Frequency [Hz]", title="Envelopes (cochleagram)")
    else:
        ax.set(xlabel="Time [s]", ylabel=f"Frequency [{unit}]", title="Envelopes (cochleagram)")
        if fmax:
            ax.set_ylim(0, fmax / scale)
    if align == "peak":
        ax.set_xlim(env.t[0], env.t[-1])
    return ax


def plot_decimated_subbands(
    coefs: DecimatedSubbands,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    db_range: float = 60.0,
    db_max: float | None = None,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
    edges: bool = False,
) -> Axes:
    """A decimated filterbank's coefficients as an image, each band drawn with
    its own time cells: long ones for the low bands, which have few
    coefficients, and short ones for the high bands. Each band's row reaches
    halfway (on a log scale) to its neighbors' centers. Levels are the band
    envelopes of :attr:`~sonore.frames.filterbank.DecimatedSubbands.db`, the colors
    spanning the ``db_range`` dB below ``db_max`` (default: the largest level
    inside the sound). The filterbank's edge filters, if it has them, are
    hidden unless ``edges=True``."""
    ax = _ax(ax)
    has_edges = coefs.frame.filterbank.edges
    keep = range(len(coefs)) if edges or not has_edges else range(1, len(coefs) - 1)
    cfs = np.maximum(coefs.cfs, 1.0)  # the lowpass's nominal center can be 0 Hz
    log_cfs = np.log(cfs)
    log_edges = np.concatenate([[1.5 * log_cfs[0] - 0.5 * log_cfs[1]], (log_cfs[1:] + log_cfs[:-1]) / 2])
    log_edges = np.concatenate([log_edges, [1.5 * log_cfs[-1] - 0.5 * log_cfs[-2]]])
    duration = coefs.n_samples / coefs.fs
    rows = []
    for k in keep:
        t, db = coefs.times[k], coefs.db[k][:, channel]
        if not len(t):
            continue
        hop = coefs.n_padded / len(t) / coefs.fs
        inside = (t >= -hop / 2) & (t <= duration + hop / 2)
        rows.append((k, t[inside], db[inside], hop))
    levels = np.concatenate([db for _, _, db, _ in rows])
    vmin, vmax = _db_limits(levels, db_range, db_max)
    image = None
    for k, t, db, hop in rows:
        x = np.concatenate([t - hop / 2, [t[-1] + hop / 2]]) if len(t) else np.zeros(1)
        y = np.exp(log_edges[k : k + 2])
        image = ax.pcolormesh(
            x, y, db[None, :], cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True
        )
    if colorbar and image is not None:
        ax.figure.colorbar(image, ax=ax, label="dB")
    log_frequency_axis(ax)
    ax.set(xlim=(0, duration), xlabel="Time [s]", ylabel="Frequency [Hz]", title="Decimated filterbank")
    return ax


def plot_tf_db(
    db: np.ndarray,
    t: ArrayLike,
    f: ArrayLike,
    ax: Axes | None = None,
    *,
    db_range: float = 60.0,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
    fmax: float | None = None,
    title: str | None = None,
) -> Axes:
    """A time-frequency image from levels ``db`` (shape ``(n_freqs, n_windows)``)
    at window times ``t`` [s] and frequencies ``f`` [Hz], which need not be
    uniform: each cell extends halfway to its neighbors. Frequency is linear,
    in Hz or kHz as in :func:`plot_stft`."""
    ax = _ax(ax)
    _tf_image(ax, db, np.asarray(t), np.asarray(f), cmap, *_db_limits(db, db_range), colorbar, "dB", fmax)
    if title:
        ax.set_title(title)
    return ax


def plot_cepstrum(
    cep: Cepstrum,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    q_range: tuple[float, float] = (1e-3, 15e-3),
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
) -> Axes:
    """A cepstrum as an image: time [s] across, quefrency [ms] up, from
    ``q_range`` [s]. The default, 1 to 15 ms, leaves out the low quefrencies
    (the spectral envelope, which would set the color scale) and covers the
    periods of voices from about 67 Hz up. Negative values are drawn as 0, and
    the color scale tops out at the 99.5th percentile, so that a few isolated
    peaks do not darken the rest."""
    ax = _ax(ax)
    quefrency = cep.q
    in_range = (quefrency >= q_range[0]) & (quefrency <= q_range[1])
    values = np.maximum(cep.data[channel][in_range], 0)
    vmax = np.percentile(values, 99.5) or values.max() or 1.0
    quefrency_ms = quefrency[in_range] * 1e3
    _image(ax, cep.t, quefrency_ms, values, cmap, 0, vmax, colorbar, "Cepstrum")
    ax.set(title="Cepstrum", xlabel="Time [s]", ylabel="Quefrency [ms]")
    return ax


def plot_mfcc(
    mfcc: MFCC,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    kind: Literal["mfcc", "mel"] = "mfcc",
    cmap: str | Colormap | None = None,
    colorbar: bool = True,
    db_range: float = 60.0,
) -> Axes:
    """MFCCs as an image, time [s] across.

    ``kind="mfcc"``: coefficients ``c1`` and up (``c0``, the level, would set
    the color scale), on a diverging color scale symmetric about 0 and
    clipped at the 99th percentile of the magnitudes. ``kind="mel"``: the
    floored mel spectrogram in dB, one row per band, equally spaced so the
    rows read as the mel scale, labeled with their center frequencies, over
    ``db_range`` dB."""
    ax = _ax(ax)
    match kind:
        case "mfcc":
            values = mfcc.data[channel][1:]
            limit = np.percentile(np.abs(values), 99) or 1.0
            rows = np.arange(1, values.shape[0] + 1)
            label = "MFCC (natural log units)"
            _image(ax, mfcc.t, rows, values, cmap or "RdBu_r", -limit, limit, colorbar, label)
            ax.set(title="MFCCs", xlabel="Time [s]", ylabel="Coefficient")
        case "mel":
            values = mfcc.mel_db[channel]
            rows = np.arange(len(mfcc.cfs))
            _image(ax, mfcc.t, rows, values, cmap or "magma", *_db_limits(values, db_range), colorbar, "dB")
            ticks = np.unique(np.linspace(0, len(rows) - 1, 6).round().astype(int))
            ax.set_yticks(ticks, [f"{mfcc.cfs[tick]:.0f}" for tick in ticks])
            ax.set(title="Mel spectrogram", xlabel="Time [s]", ylabel="Band center [Hz]")
        case _:
            raise ValueError(f"kind must be 'mfcc' or 'mel', not {kind!r}")
    return ax


def plot_f0_track(
    track: F0Track,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    candidates: bool = False,
    color: Any = "C0",
    **kwargs,
) -> Axes:
    """An F0 track: F0 [Hz] against time [s], broken where unvoiced. With
    ``candidates=True``, every refined candidate the tracker weighed is drawn
    as a gray dot, darker for a higher periodicity score."""
    ax = _ax(ax)
    if candidates:
        cand_f0, cand_score = track.candidates[channel], track.candidate_scores[channel]
        t = np.broadcast_to(track.t[:, None], cand_f0.shape)
        finite = np.isfinite(cand_f0)
        gray_level = np.clip(cand_score[finite], 0, 1)
        ax.scatter(
            t[finite],
            cand_f0[finite],
            s=4,
            c=1 - gray_level,
            cmap="gray",
            vmin=0,
            vmax=1.4,
            linewidths=0,
            zorder=1,
        )
    f0 = np.where(track.voiced[channel], track.f0[channel], np.nan)
    ax.plot(track.t, f0, color=color, zorder=2, **kwargs)
    ax.set(title="F0", xlabel="Time [s]", ylabel="F0 [Hz]")
    return ax


def plot_partial_tracks(
    tracks: PartialTracks,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    db_range: float = 60.0,
    cmap: str = "Greys",
    **kwargs,
) -> Axes:
    """Partials: one line per partial through its breakpoints, frequency
    against time, shaded by level in dB from ``db_range`` below the loudest
    breakpoint (light) to the loudest (dark)."""
    from matplotlib.collections import LineCollection

    ax = _ax(ax)
    rows = tracks.channel == channel
    partial, time, freq = tracks.partial[rows], tracks.time[rows], tracks.freq[rows]
    with np.errstate(divide="ignore"):
        level = 20 * np.log10(tracks.amp[rows])
    top = level.max() if len(level) else 0.0
    divisor, unit = _frequency_unit(freq.max() if len(freq) else 0.0)
    same = partial[1:] == partial[:-1]  # each segment joins two breakpoints of one partial
    points = np.column_stack([time, freq / divisor])
    segments = np.stack([points[:-1][same], points[1:][same]], axis=1)
    shade = (level[:-1][same] + level[1:][same]) / 2
    lines = LineCollection(list(segments), cmap=cmap, clim=(top - db_range, top), **kwargs)
    lines.set_array(shade)
    ax.add_collection(lines)
    ax.autoscale_view()
    ax.set(title="Partials", xlabel="Time [s]", ylabel=f"Frequency [{unit}]")
    return ax


def plot_lpc(
    lpc: LPC,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    db_range: float = 60.0,
    fmax: float | None = None,
    candidates: bool = True,
    cmap: str | Colormap = "magma",
    colorbar: bool = True,
) -> Axes:
    """An :class:`~sonore.views.lpc.LPC` model: its envelope in dB as a
    time-frequency image, with every candidate resonance
    as a dot, darker for a narrower one."""
    freqs = np.arange(lpc.n_fft // 2 + 1) * lpc.fs / lpc.n_fft
    db = 10 * np.log10(lpc.envelope(freqs)[channel])
    ax = plot_tf_db(db, lpc.t, freqs, ax=ax, db_range=db_range, cmap=cmap, colorbar=colorbar, fmax=fmax)
    if candidates:
        cand_freqs, cand_widths = lpc.candidates()
        _scatter_candidates(ax, lpc.t, cand_freqs[channel], cand_widths[channel])
    ax.set_title("LPC envelope")
    return ax


def _scatter_candidates(ax: Axes, t: np.ndarray, freqs: np.ndarray, bandwidths: np.ndarray) -> None:
    """Resonances as dots in the axis's frequency unit, white for narrow ones fading to gray at
    500 Hz wide."""
    times = np.broadcast_to(t[None, :], freqs.shape)
    finite = np.isfinite(freqs)
    gray_level = np.clip(bandwidths[finite] / 500, 0, 1)
    ax.scatter(
        times[finite],
        freqs[finite] / _axis_frequency_scale(ax),
        s=3,
        c=gray_level,
        cmap="gray_r",
        vmin=-1.5,
        vmax=1,
        linewidths=0,
        zorder=2,
    )


def plot_formant_track(
    track: FormantTrack,
    ax: Axes | None = None,
    *,
    channel: int = 0,
    candidates: bool = False,
    voiced: ArrayLike | None = None,
    colors: Sequence[Any] = ("C0", "C1", "C2"),
    **kwargs,
) -> Axes:
    """A :class:`~sonore.views.lpc.FormantTrack`: F1 to F3 against time
    [s], each broken where missing or, given ``voiced`` (a boolean per time
    window, such as an F0 track's voicing on the same grid), where unvoiced.
    Frequency is in kHz if ``ax`` is already labeled so (a spectrogram drawn
    by :func:`plot_stft` up to 10 kHz or more), otherwise in Hz.
    With ``candidates=True`` every resonance the tracker chose from is a gray
    dot, darker for a narrower one."""
    ax = _ax(ax)
    scale = _axis_frequency_scale(ax)
    if candidates:
        _scatter_candidates(ax, track.t, track.candidates[channel], track.candidate_bandwidths[channel])
    keep = np.ones(len(track.t), bool) if voiced is None else np.asarray(voiced, bool)
    for number, color in enumerate(colors[: track.frequencies.shape[1]]):
        values = np.where(keep, track.frequencies[channel, number], np.nan)
        ax.plot(track.t, values / scale, color=color, zorder=3, label=f"F{number + 1}", **kwargs)
    ax.set(title="Formants", xlabel="Time [s]", ylabel="Frequency [kHz]" if scale > 1 else "Frequency [Hz]")
    return ax


def plot_descriptor_track(
    track: DescriptorTrack, ax: Axes | None = None, *, channel: int = 0, **kwargs
) -> Axes:
    """A :class:`~sonore.views.timbre.DescriptorTrack` against time, one channel."""
    ax = _ax(ax)
    ax.plot(track.t, track.values[channel], **kwargs)
    ylabel = f"{track.name} [{track.unit}]" if track.unit else track.name
    ax.set(xlabel="Time [s]", ylabel=ylabel)
    return ax


def plot_chroma(
    view: Chroma, ax: Axes | None = None, *, channel: int = 0, db_range: float = 40.0, cmap: str = "magma"
) -> Axes:
    """A :class:`~sonore.views.chroma.Chroma`: the 12 pitch classes, C at the
    bottom, against time, in dB, the ``db_range`` dB below the loudest cell."""
    from sonore.core.utils import power_to_db
    from sonore.views.chroma import PITCH_CLASSES

    ax = _ax(ax)
    with np.errstate(divide="ignore"):
        db = power_to_db(view.power[:, :, channel].T)
    vmin, vmax = _db_limits(db[np.isfinite(db)] if np.isfinite(db).any() else np.zeros(1), db_range)
    _image(ax, view.t, np.arange(12), db, cmap, vmin, vmax, True, "Power [dB]")
    ax.set_yticks(np.arange(12), PITCH_CLASSES)
    ax.set(xlabel="Time [s]", ylabel="Pitch class", title="Chroma")
    return ax


def _finite_max(values: np.ndarray) -> float:
    """The largest finite absolute value, 0 if there is none."""
    finite = np.abs(values[np.isfinite(values)])
    return float(finite.max()) if finite.size else 0.0


def plot_interaural_cues(cues: InterauralCues, ax: Axes | None = None, *, show_iac: bool = True) -> Axes:
    """Broadband cues: ITD and ILD on twin axes (plus IAC underneath).
    Per-band cues: ITD as an image, each band labeled by its center frequency.

    A time window in which one ear is silent has an infinite ILD and no ITD;
    it is left out of the lines and the image, and the axis limits come from
    the other windows."""
    import matplotlib.pyplot as plt

    if cues.itd.ndim == 2:
        cfs = cast(np.ndarray, cues.cfs)  # per-band cues have their center frequencies
        ax = _ax(ax)
        itd_lim = _finite_max(cues.itd) * 1e6 or 1
        bands = np.arange(cues.itd.shape[1])
        _image(ax, cues.t, bands, 1e6 * cues.itd.T, "RdBu_r", -itd_lim, itd_lim, True, "ITD [µs]")
        n_bands, step = len(cfs), max(1, len(cfs) // 8)
        ax.set_yticks(np.arange(n_bands)[::step], _band_labels(cfs, edges=False)[::step])
        ax.set(xlabel="Time [s]", ylabel="CF [Hz]", title="ITD per band (+ = right leads)")
        return ax

    if ax is None:
        nrows = 2 if show_iac else 1
        fig, axes_grid = plt.subplots(nrows, 1, figsize=(8, 3 * nrows), sharex=True, squeeze=False)
        ax, iac_ax = axes_grid[0, 0], (axes_grid[1, 0] if show_iac else None)
    else:
        iac_ax = None
    ax.plot(cues.t, 1e6 * cues.itd, color="m", alpha=0.7, label="ITD")
    ax.axhline(0, color="k", alpha=0.25, lw=0.8)
    ax.set(title="Interaural cues (+ = right)", ylabel="ITD [µs]")
    ax.grid(ls=":")
    ild_ax = ax.twinx()
    ild_ax.plot(cues.t, cues.ild, color="g", alpha=0.7, label="ILD")
    ild_ax.set_ylabel("ILD [dB]")
    ild_lim = _finite_max(cues.ild) * 1.1 or 1
    ild_ax.set_ylim(-ild_lim, ild_lim)
    itd_lim = _finite_max(cues.itd) * 1.1e6 or 1
    ax.set_ylim(-itd_lim, itd_lim)
    ax.legend(loc="upper left")
    ild_ax.legend(loc="upper right")
    if iac_ax is not None:
        iac_ax.plot(cues.t, cues.iac, color="k", alpha=0.7, label="coherence (peak)")
        iac_ax.plot(cues.t, cues.corr0, color="tab:orange", alpha=0.7, label="correlation (lag 0)")
        iac_ax.axhline(0, color="k", alpha=0.25, lw=0.8)
        iac_ax.set(ylabel="Interaural corr.", xlabel="Time [s]", ylim=(-1.05, 1.05))
        iac_ax.legend(loc="lower right", fontsize=8)
        iac_ax.grid(ls=":")
    else:
        ax.set_xlabel("Time [s]")
    return ax


def plot_lissajous(
    sound: Sound, ax: Axes | None = None, *, duration: float | None = None, start: float = 0.0, **kwargs
) -> Axes:
    """A Lissajous figure: the left channel of a two-channel ``sound`` against
    the right, over ``duration`` seconds from ``start`` (by default the rest
    of the sound). Two tones whose frequencies are in a small whole-number
    ratio p:q draw a closed figure that stands still; a slightly mistuned
    pair draws a figure that turns, passing through all its shapes once
    every ``1 / |q f_left - p f_right|`` seconds."""
    if sound.n_channels != 2:
        raise ValueError(f"a Lissajous figure needs a two-channel sound, not {sound.n_channels} channel(s)")
    ax = _ax(ax)
    first = int(round(start * sound.fs))
    last = sound.n_samples if duration is None else first + int(round(duration * sound.fs))
    stretch = sound.data[first:last]
    kwargs.setdefault("lw", 0.8)
    ax.plot(stretch[:, 0], stretch[:, 1], **kwargs)
    peak = max(float(np.max(np.abs(stretch))), 1e-12) * 1.05
    ax.set(xlim=(-peak, peak), ylim=(-peak, peak), xlabel="Left", ylabel="Right", xticks=[], yticks=[])
    ax.set_aspect("equal")
    return ax


def plot_ripple_pattern(
    pattern: Pattern,
    ax: Axes | None = None,
    *,
    duration: float = 1.0,
    f_lo: float = 250.0,
    f_hi: float = 8000.0,
    cmap: str | Colormap = "RdBu_r",
    colorbar: bool = True,
    n_t: int | None = None,
    n_x: int = 200,
) -> Axes:
    """Envelope of a ripple pattern (dB re its mean level) over time and
    log-frequency, before any sound is made."""
    from sonore.sources.ripples import _evaluate, _max_rate

    ax = _ax(ax)
    if n_t is None:  # resolve the fastest modulation with ~8 points per cycle
        n_t = int(max(400, np.ceil(duration * 8 * (_max_rate(pattern) or 0))))
    t = np.linspace(0, duration, n_t)
    octaves = np.linspace(0, np.log2(f_hi / f_lo), n_x)
    env = _evaluate(pattern, t, octaves)
    db = 20 * np.log10(np.maximum(env, 1e-6) / np.mean(env))
    db_lim = np.max(np.abs(db)) or 1.0
    _image(ax, t, f_lo * 2**octaves, db, cmap, -db_lim, db_lim, colorbar, "Envelope [dB]")
    log_frequency_axis(ax)
    ax.set(xlabel="Time [s]", ylabel="Frequency [Hz]", title="Ripple pattern")
    return ax


def overview(
    sound: Sound, *, win_dur: float = 20e-3, figsize: tuple[float, float] = (12, 8), fmax: float | None = None
) -> Figure:
    """Waveform, spectrum, spectrogram and modulation spectrum in one figure
    (replaces the old ``display_STFT``). Returns the Figure."""
    import matplotlib.pyplot as plt

    from sonore.frames.gabor import STFT
    from sonore.views.modulation import ModulationSpectrum
    from sonore.views.spectra import long_term_spectrum

    stft = STFT(sound.mono(), win_dur=win_dur)
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained")
    plot_waveform(sound, ax=axes[0, 0])
    plot_spectrum(long_term_spectrum(sound), ax=axes[0, 1])
    plot_stft(stft, ax=axes[1, 0], fmax=fmax)
    plot_modulation_spectrum(ModulationSpectrum(stft), ax=axes[1, 1], wt_max=50, wf_max=10)
    return fig
