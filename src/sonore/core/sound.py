"""The :class:`Sound` container.

A ``Sound`` is an immutable ``(n_samples, n_channels)`` float array plus a
sampling rate. Every operation returns a new ``Sound``; nothing is modified in
place.
"""

from __future__ import annotations

import numbers
import warnings
from os import PathLike
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import fftconvolve, hilbert

from sonore.core.units import Decibels
from sonore.core.utils import (
    Align,
    _check_long_enough,
    _phase_ramp_delay,
    _resample_poly,
    amp_to_db,
    db_to_amp,
    n_samples,
    rms,
    time_axis,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from sonore.views.temporal_envelope import TemporalEnvelope

__all__ = ["Sound", "load"]

_MAX_CHANNELS = 64


def _ramp_up(n_ramp: int, shape: str) -> np.ndarray:
    """A rise from 0 to 1 over ``n_ramp`` samples, sampled at each sample's
    center, so the first and last samples are neither 0 nor 1."""
    phase = np.linspace(0, 1, n_ramp, endpoint=False) + 0.5 / max(n_ramp, 1)
    if shape == "cosine":
        return (1 - np.cos(np.pi * phase)) / 2
    return phase


class Sound:
    """A sampled sound.

    Parameters
    ----------
    data
        Samples, shape ``(n_samples,)`` or ``(n_samples, n_channels)``.
    fs
        Sampling rate [Hz].

    Notes
    -----
    Arithmetic works the way you'd expect for signals: ``a + b`` mixes,
    ``a * b`` multiplies sample-by-sample (e.g. an envelope), ``2 * a`` scales,
    and ``a + 6*dB`` / ``a - 3*dB`` change the level (``from sonore import dB``).
    Mono sounds broadcast against multichannel ones. Use :meth:`pad` or
    :func:`sonore.match_lengths` to match lengths.

    Indexing with a slice selects by *time in seconds*: ``snd[0.1:0.5]``.
    Times round to the nearest sample, and time slices behave like Python
    index slicing: a negative time counts from the end (``snd[-0.1:]`` is the
    last 0.1 s), and a time past either end is clipped to it (``snd[0.5:2.0]``
    of a 1 s sound is its last 0.5 s).
    """

    # Make numpy defer to our operators, so ``np.float64(2) * snd`` calls
    # ``Sound.__rmul__`` instead of trying to iterate over the Sound.
    __array_ufunc__ = None

    def __init__(self, data: ArrayLike, fs: float):
        samples = np.array(data, dtype=float)  # always copy
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2:
            raise ValueError(f"data must be 1-D or 2-D, got shape {samples.shape}")
        if samples.shape[1] > _MAX_CHANNELS:
            raise ValueError(
                f"data has shape {samples.shape}; expected (n_samples, n_channels). "
                "Did you pass channels-first data? Transpose it, or use "
                "Sound.from_channels(left, right, fs=...)."
            )
        if fs <= 0:
            raise ValueError("fs must be positive")
        samples.flags.writeable = False
        self._data = samples
        self._fs = fs

    # ------------------------------------------------------------------ basics
    @classmethod
    def from_channels(cls, *channels: ArrayLike | Sound, fs: float | None = None) -> Sound:
        """Stack 1-D arrays or mono Sounds into a multichannel Sound.

        Channels of different lengths are allowed: the shorter ones are
        zero-padded at the end to the longest."""
        arrays = []
        for channel in channels:
            if isinstance(channel, Sound):
                fs = channel.fs if fs is None else fs
                if channel.fs != fs:
                    raise ValueError("all channels must share a sampling rate")
                channel = channel.mono().data[:, 0]
            arrays.append(np.asarray(channel, dtype=float))
        if fs is None:
            raise ValueError("fs is required when channels are plain arrays")
        n_samples = max(len(array) for array in arrays)
        samples = np.zeros((n_samples, len(arrays)))
        for index, array in enumerate(arrays):
            samples[: len(array), index] = array
        return cls(samples, fs)

    @classmethod
    def load(cls, path: str | PathLike, **kwargs) -> Sound:
        """Read an audio file (anything libsndfile supports)."""
        import soundfile as sf

        data, fs = sf.read(path, always_2d=True, **kwargs)
        return cls(data, fs)

    @property
    def fs(self) -> float:
        """Sampling rate [Hz]. Read-only, like the samples: :meth:`resample`
        gives the sound at another rate."""
        return self._fs

    @property
    def data(self) -> np.ndarray:
        """Read-only ``(n_samples, n_channels)`` array."""
        return self._data

    def __len__(self) -> int:
        return self._data.shape[0]

    @property
    def n_samples(self) -> int:
        """Number of samples per channel (the same as ``len(snd)``)."""
        return self._data.shape[0]

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return self._data.shape[1]

    @property
    def duration(self) -> float:
        """Length [s]: ``n_samples / fs``."""
        return self.n_samples / self.fs

    @property
    def t(self) -> np.ndarray:
        """Sample times [s]."""
        return time_axis(self.n_samples, self.fs)

    @property
    def rms(self) -> float:
        """RMS over all samples and channels."""
        return float(rms(self._data))

    @property
    def peak(self) -> float:
        """Largest absolute sample over all channels (0 for an empty sound)."""
        return float(np.max(np.abs(self._data))) if self.n_samples else 0.0

    def channel(self, i: int) -> Sound:
        """Channel ``i`` as a mono Sound (negative ``i`` counts from the last)."""
        return Sound(self._data[:, i], self.fs)

    @property
    def left(self) -> Sound:
        """The first channel, as a mono Sound."""
        return self.channel(0)

    @property
    def right(self) -> Sound:
        """The second channel, as a mono Sound."""
        if self.n_channels < 2:
            raise ValueError("a mono sound has no right channel; use .to_stereo() to copy it into two")
        return self.channel(1)

    def mono(self) -> Sound:
        """Average of all channels."""
        return Sound(self._data.mean(axis=1), self.fs)

    def to_channels(self, n: int = 2) -> Sound:
        """Copy a mono sound into ``n`` identical channels (diotic)."""
        if self.n_channels == n:
            return self
        if self.n_channels != 1:
            raise ValueError(f"cannot upmix {self.n_channels} channels to {n}")
        return Sound(np.repeat(self._data, n, axis=1), self.fs)

    def to_stereo(self) -> Sound:
        """``to_channels(2)``: a mono sound in both ears (diotic)."""
        return self.to_channels(2)

    def __repr__(self) -> str:
        level = amp_to_db(self.rms)
        return f"Sound({self.duration:.3f} s, {self.fs:g} Hz, {self.n_channels} ch, rms {level:.1f} dB)"

    def _repr_html_(self) -> str | None:
        """Notebook display: an audio player at the sound's true level, so a
        sound 20 dB down plays 20 dB quieter. A player can't go above full
        scale, so a sound peaking above 1 shows a note instead; normalize it
        first."""
        try:
            from IPython.display import Audio
        except ImportError:
            return None
        if self.n_samples == 0 or self.peak == 0:
            return f"<code>{self!r}</code>"
        if self.peak > 1:
            return (
                f"<code>{self!r}</code><br>No player: the peak is {self.peak:.2f}, above full scale (1). "
                "Use <code>snd.normalize(peak=0.9)</code> to listen."
            )
        player = Audio(self._data.T, rate=int(self.fs), normalize=False)
        return f"<code>{self!r}</code><br>{player._repr_html_()}"

    # -------------------------------------------------------------- arithmetic
    def _coerce(self, other) -> np.ndarray:
        match other:
            case Sound():
                if other.fs != self.fs:
                    raise ValueError(
                        f"sampling rates differ ({self.fs} vs {other.fs}); "
                        "use .resample() or sonore.match_fs()"
                    )
                self._check_length(len(other))
                return other._data
            case numbers.Real():
                return np.asarray(float(other))
            case np.ndarray():
                array = other.astype(float)
                if array.ndim == 1:
                    array = array[:, None]
                if array.ndim >= 1 and array.shape[0] != 1:
                    self._check_length(array.shape[0])
                return array
            case _:
                return NotImplemented

    def _check_length(self, n_other: int) -> None:
        if n_other != len(self):
            raise ValueError(
                f"lengths differ ({len(self)} vs {n_other} samples); use sonore.match_lengths() first"
            )

    def _binary(self, other, op, reflected=False):
        other_data = self._coerce(other)
        if other_data is NotImplemented:
            return NotImplemented
        return Sound(op(other_data, self._data) if reflected else op(self._data, other_data), self.fs)

    def __add__(self, other):
        match other:
            case Decibels():
                return self * other.gain
            case numbers.Real() if not isinstance(other, bool):
                if other == 0:  # lets built-in sum() work
                    return self
                raise TypeError(
                    f"adding a bare number to a Sound is ambiguous; write snd + {other!r}*dB "
                    "for a level change (from sonore import dB), or add an array for a DC offset"
                )
            case _:
                return self._binary(other, np.add)

    __radd__ = __add__

    def __sub__(self, other):
        match other:
            case Decibels() | numbers.Real() if not isinstance(other, bool):
                return self + (-other)
            case _:
                return self._binary(other, np.subtract)

    def __rsub__(self, other):
        match other:
            case Decibels():
                raise TypeError("dB - Sound is undefined; did you mean snd - x*dB?")
            case numbers.Real() if not isinstance(other, bool) and other != 0:
                raise TypeError(
                    f"subtracting a Sound from a bare number is ambiguous; write -snd to invert the sound, "
                    f"or {other!r} * np.ones(len(snd)) - snd for a DC offset"
                )
            case _:
                return (-self) + other

    def __neg__(self):
        return Sound(-self._data, self.fs)

    def __mul__(self, other):
        return self._binary(other, np.multiply)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, np.divide)

    def __rtruediv__(self, other):
        return self._binary(other, np.divide, reflected=True)

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step is not None:
            raise TypeError(
                "Sound indexing takes a time slice in seconds, e.g. snd[0.1:0.5]; index snd.data for samples"
            )
        start = None if key.start is None else n_samples(key.start, self.fs)
        stop = None if key.stop is None else n_samples(key.stop, self.fs)
        return Sound(self._data[start:stop], self.fs)

    # ------------------------------------------------------------- operations
    def gain_db(self, db: float | Decibels) -> Sound:
        """Change level by ``db`` decibels. Same as ``snd + db*dB``."""
        value = db.value if isinstance(db, Decibels) else float(db)
        return self * float(db_to_amp(value))

    def normalize(self, *, rms: float = 1.0, peak: float | None = None) -> Sound:
        """Scale to a target RMS (default 1) or, if ``peak`` is given, a target peak."""
        current = self.peak if peak is not None else self.rms
        if current == 0:
            raise ValueError("cannot normalize silence")
        if peak is not None:
            return self * (peak / current)
        return self * (rms / current)

    def zero_mean(self) -> Sound:
        """Remove each channel's own mean (DC offset)."""
        return Sound(self._data - self._data.mean(axis=0), self.fs)

    def ramp(
        self,
        onset: float,
        offset: float | None = None,
        *,
        shape: Literal["cosine", "linear"] = "cosine",
    ) -> Sound:
        """Fade in over ``onset`` seconds and out over ``offset`` seconds.

        With one duration both ends fade by the same amount, so
        ``snd.ramp(10e-3)`` is ``snd.ramp(10e-3, 10e-3)``. Either duration may
        be 0, which leaves that end untouched: ``snd.ramp(0, 50e-3)`` fades
        only the end. The offset ramp is the onset curve played backward.

        ``shape`` is ``"cosine"`` (raised cosine) or ``"linear"``.
        """
        if offset is None:
            offset = onset
        if onset < 0 or offset < 0:
            raise ValueError("ramp durations must be non-negative")
        if shape not in ("cosine", "linear"):
            raise ValueError("shape must be 'cosine' or 'linear'")
        n_onset, n_offset = n_samples(onset, self.fs), n_samples(offset, self.fs)
        if n_onset + n_offset > self.n_samples:
            raise ValueError("ramps are longer than the sound")
        if n_onset == n_offset == 0:
            return self
        gain = np.ones(self.n_samples)
        gain[:n_onset] = _ramp_up(n_onset, shape)
        # Index from the start: gain[-0:] would select the whole sound.
        gain[self.n_samples - n_offset :] = _ramp_up(n_offset, shape)[::-1]
        return self * gain

    def pad(self, before: float = 0.0, after: float = 0.0) -> Sound:
        """Zero-pad by ``before``/``after`` seconds."""
        n_before, n_after = n_samples(before, self.fs), n_samples(after, self.fs)
        return Sound(np.pad(self._data, ((n_before, n_after), (0, 0))), self.fs)

    def pad_to(self, n: int, *, align: Align = "start") -> Sound:
        """Zero-pad to ``n`` samples. ``align`` is ``start``, ``center``, or ``end``."""
        extra = n - self.n_samples
        if extra < 0:
            raise ValueError("sound is already longer than n")
        before = {"start": 0, "center": extra // 2, "end": extra}[align]
        return Sound(np.pad(self._data, ((before, extra - before), (0, 0))), self.fs)

    def delay(self, seconds: float) -> Sound:
        """Delay by ``seconds`` (may be fractional samples); the result is longer.

        Integer-sample delays are exact. Fractional delays use an FFT phase ramp
        (band-limited interpolation); the output is ``ceil(delay)`` samples
        longer, so sinc ringing past the end is cut off. That's inaudible for
        ramped stimuli; for impulse responses use :func:`sonore.simple_bir`.
        """
        if seconds < 0:
            raise ValueError("delay must be non-negative")
        delay_samples = seconds * self.fs
        whole_samples = int(np.floor(delay_samples))
        fraction = delay_samples - whole_samples
        data = np.pad(self._data, ((whole_samples, 0), (0, 0)))
        if fraction > 1e-9:
            guard = data.shape[0]  # sinc tails decay slowly; keep them from wrapping around
            n_fft = data.shape[0] + 1 + guard
            data = _phase_ramp_delay(data.T, fraction, n_fft, data.shape[0] + 1).T
        return Sound(data, self.fs)

    def resample(self, fs: float) -> Sound:
        """Polyphase resampling to a new rate (:func:`scipy.signal.resample_poly`
        with SciPy's default anti-aliasing filter, a Kaiser window with beta
        5). The ratio of rates is approximated by a fraction with denominator
        at most 10000, which is exact for the common rates (8, 16, 22.05,
        44.1, 48, 96 kHz)."""
        if fs == self.fs:
            return self
        return Sound(_resample_poly(self._data, self.fs, fs), fs)

    def convolve(self, ir: Sound | ArrayLike) -> Sound:
        """Convolve with an impulse response (full length).

        A mono IR is applied to every channel; a multichannel IR convolves a
        mono sound into that many channels, or channel-by-channel otherwise.
        """
        impulse_response = ir.data if isinstance(ir, Sound) else np.atleast_1d(np.asarray(ir, float))
        if isinstance(ir, Sound) and ir.fs != self.fs:
            raise ValueError("impulse response has a different sampling rate")
        if impulse_response.ndim == 1:
            impulse_response = impulse_response[:, None]
        return Sound(fftconvolve(self._data, impulse_response, axes=0), self.fs)

    def envelope(self, *, pad: float | str = "auto") -> TemporalEnvelope:
        """Hilbert envelope of each channel, as a :class:`~sonore.views.temporal_envelope.TemporalEnvelope`
        (not a Sound: you apply an envelope to a sound rather than listen to it).
        ``snd / snd.envelope()`` is the fine structure.

        The Hilbert transform is FFT-based. By default the sound is zero-padded
        by its own length on each side first, so a loud start can't leak into
        the end of the envelope (or vice versa). ``pad=0`` is circular;
        a number pads by that many seconds.
        """
        from sonore.views.temporal_envelope import TemporalEnvelope

        _check_long_enough(self.n_samples, 1, "the Hilbert envelope")
        n_pad = self.n_samples if pad == "auto" else int(round(float(pad) * self.fs))
        padded = np.pad(self._data, ((n_pad, n_pad), (0, 0))) if n_pad else self._data
        return TemporalEnvelope(np.abs(hilbert(padded, axis=0))[n_pad : n_pad + self.n_samples], self.fs)

    # ---------------------------------------------------------------- output
    def play(self, *, blocking: bool = False, **kwargs) -> None:
        """Play through the default device (requires the ``sounddevice`` extra)."""
        try:
            import sounddevice as sd
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "playback needs sounddevice and PortAudio: pip install 'sonore[play]'. "
                "In a notebook, just display the Sound instead."
            ) from error
        sd.play(self._data, self.fs, blocking=blocking, **kwargs)

    def save(self, path: str | PathLike, **kwargs) -> None:
        """Write to an audio file (format from the extension; mp3 needs libsndfile>=1.1)."""
        import soundfile as sf

        if self.peak > 1:
            warnings.warn(
                f"peak is {self.peak:.2f}; integer formats will clip. Consider .normalize(peak=0.9) first.",
                stacklevel=2,
            )
        sf.write(path, self._data, int(self.fs), **kwargs)

    def plot(self, ax: Axes | None = None, **kwargs) -> Axes:
        """Waveform plot; returns the matplotlib Axes."""
        from sonore.plotting import plot_waveform

        return plot_waveform(self, ax=ax, **kwargs)


def load(path: str | PathLike, **kwargs) -> Sound:
    """Read an audio file. Alias for :meth:`Sound.load`."""
    return Sound.load(path, **kwargs)
