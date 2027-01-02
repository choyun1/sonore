"""The algebra of sounds: which rules of arithmetic sonore's operations on sounds follow.

This script is the gallery page https://choyun1.github.io/sonore/gallery/algebra.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each cell's code
beside what it made. Run it yourself from the repository root,

    python docs/gallery/seeing/algebra.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext). The claims on the
page are checked by tools/check_sound_algebra.py.
"""

# %% [markdown]
# # The algebra of sounds
#
# sonore writes common ways of changing a sound as arithmetic. `a + b` mixes two sounds,
# `-a` inverts one, `a + 6*dB` raises its level, `a * b` multiplies two sounds sample by
# sample, and `a.convolve(b)` filters one sound by another. This page asks which rules of
# arithmetic these operations follow, for example whether the order of two steps matters and
# whether a step can be undone. Mathematicians have names for the sets of rules that come up,
# such as *vector space*, *ring*, and *group*, and the page gives these names where they apply.
# None of this mathematics is new; it is the standard mathematics of signal processing, as in
# Oppenheim & Schafer's *Discrete-Time Signal Processing* (2010) and Gröchenig's *Foundations of
# Time-Frequency Analysis* (2001). The page shows how it looks in sonore, with sounds to hear.
#
# The page also separates three sources of the rules. Some come from sound itself: pressure
# waves from two sources add, and a room acts on a sound by convolution. Some come from
# representing a sound by a finite list of samples. The rest are choices sonore made about how
# to write an operation and what to refuse. The last section sorts the rules by source. Longer
# derivations are folded away under "Show mathematical detail".
#
# The rules stated on this page are checked numerically by `tools/check_sound_algebra.py`. It
# checks what sonore does by calling sonore, and checks the Fourier and time-frequency facts with
# NumPy alone. Two general facts, that the product of two tones has only the sum and difference
# frequencies and that two nonzero sounds never convolve to silence, follow from the mathematics
# and are only illustrated there, on one example each. The page is about mono sounds. Nothing on
# it measures what a listener hears: the "Listen for" lines say what the arithmetic predicts.

# %% [setup]
import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np

import sonore as so

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 100})


def fetch(path):
    """A file from the sonore repository, by its path there: the local copy when this runs from
    the repository root, otherwise downloaded from GitHub to the same relative path."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/choyun1/sonore/main/" + path, path)
    return path


def finish(snd):
    """How every sound in the gallery is played: 5 ms ramps, RMS 0.1, peak at most 0.95."""
    snd = snd.ramp(5e-3).normalize(rms=0.1)
    return snd.normalize(peak=0.95) if snd.peak > 0.95 else snd


# %% [markdown]
# The inputs on this page are played as every gallery sound is, through `finish`. The results
# of the arithmetic are not passed through `finish`, because normalizing them would hide what
# the arithmetic did to their levels. Where a result could exceed full scale, all the sounds of
# that example are divided by one common factor, which keeps their levels relative to each other.

# %%
from scipy.signal import hilbert

from sonore import dB

speech = finish(so.load(fetch("docs/speech/slt_arctic_a0131.flac")))
fs = speech.fs  # 16 kHz


def same_scale(sounds, peak=0.95):
    """Divide every sound by one factor so that the loudest peak is at most `peak`."""
    largest = max(snd.peak for snd in sounds.values())
    factor = max(largest / peak, 1.0)
    return {label: snd / factor for label, snd in sounds.items()}


def waveforms(sounds, zoom=None):
    """One waveform panel per sound, on one time axis and one amplitude scale."""
    fig, axes = plt.subplots(len(sounds), 1, figsize=(10, 1.5 * len(sounds)), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (label, snd) in zip(axes, sounds.items(), strict=True):
        ax.plot(np.arange(len(snd)) / snd.fs, snd.data[:, 0], lw=0.4, color="0.2")
        ax.set_title(label, loc="left")
        ax.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(0, max(snd.duration for snd in sounds.values()))
    return fig, {label: [ax] for label, ax in zip(sounds, axes, strict=True)}


def spectrograms(sounds, fmax=5000):
    """One spectrogram per sound (20 ms Hann windows), dB re the loudest panel's maximum over 60 dB,
    so that panels can be compared in level."""
    fig, axes = plt.subplots(len(sounds), 1, figsize=(10, 1.9 * len(sounds)), sharex=True,
                             layout="constrained")
    views = {label: so.STFT(snd, win_dur=0.02) for label, snd in sounds.items()}
    top = max(np.abs(view.data).max() for view in views.values())
    for ax, (label, view) in zip(axes, views.items(), strict=True):
        level = 20 * np.log10(np.abs(view.data[0]) / top + 1e-12)
        ax.pcolormesh(view.t, view.f, level, vmin=-60, vmax=0, cmap="magma", shading="auto")
        ax.set_ylim(0, fmax)
        ax.set_ylabel("Frequency [Hz]")
        ax.set_title(label, loc="left")
    axes[-1].set_xlabel("Time [s]")
    return fig, {label: [ax] for label, ax in zip(sounds, axes, strict=True)}


# %% [markdown]
# ## Adding, inverting, and scaling
#
# Two sounds at the same sampling rate and of the same length can be added sample by sample, and
# the result is again such a sound. Adding follows the rules of adding numbers. The order does not
# matter ($a + b = b + a$), grouping does not matter ($(a + b) + c = a + (b + c)$), silence
# changes nothing ($a + 0 = a$), and every sound $a$ has a negative $-a$, with every sample's sign
# flipped, such that $a + (-a)$ is silence. A sound can also be multiplied by a number, and that
# multiplication spreads over a sum: $2(a + b) = 2a + 2b$. A set with an addition and a
# multiplication by numbers that follow these rules is a *vector space*. So the mono sounds of one
# sampling rate and one length form a vector space, with one dimension per sample. One caution
# applies to all the rules on this page: the computer rounds each result to about 16 significant
# digits, so $(a + b) + c$ and $a + (b + c)$ can differ in the last digit. The checker finds a
# difference of about $10^{-16}$ of the peak.
#
# The negative $-a$ is the sound with its polarity inverted, the sound a loudspeaker makes when its
# two wires are swapped. On its own it has the same magnitude spectrum as $a$, but added to $a$
# it cancels it exactly. Cancellation is also what happens, in part, when a sound is added to an
# inverted copy of itself that arrives a little later. The result, $a(t) - a(t - d)$, removes
# every frequency whose period fits a whole number of times into the delay $d$, that is $0, 1/d,
# 2/d, \ldots$ Hz, and passes the frequencies between them at up to twice their amplitude.

# %% [about]
# **Listen for** whether you can tell the first two sounds apart (their magnitude spectra are
# identical), for the third being silent, and for what the fourth has lost: its gain is 0 at
# 0 Hz and at every multiple of 1000 Hz, and falls toward 0 below a few hundred hertz.
#
# The first sound is a sentence from the CMU ARCTIC recordings (talker slt; sources in
# docs/speech/SOURCES.md), and the second is its
# negative, `-speech`. The third is their sum, which is silence in every sample. The fourth
# subtracts from the sentence a copy of itself delayed by 1 ms. That removes 0 Hz, 1000 Hz, 2000
# Hz, and every further multiple of 1000 Hz. At 100 Hz the sound keeps
# {{ f"{abs(1 - np.exp(-2j * np.pi * 100 * 0.001)):.2f}" }} of its amplitude, and at 50 Hz
# {{ f"{abs(1 - np.exp(-2j * np.pi * 50 * 0.001)):.2f}" }}.

# %% [demo al1] A sound and its negative
delayed = speech.delay(0.001)
sounds = same_scale({
    "The sentence": speech,
    "Its negative": -speech,
    "The two added": speech + (-speech),
    "Minus itself 1 ms later": speech.pad(after=0.001) - delayed,
})
fig, playhead = waveforms(sounds)

# %% [markdown]
# ## Raising a level in decibels is a multiplication
#
# sonore writes a level change as an addition, `a + 6*dB`, because a decibel level is a
# logarithm and adding decibels is how levels are usually combined. But the operation itself
# multiplies every sample by $10^{6/20} \approx 2.00$. Writing it with a plus sign does not make it
# an addition of sounds, and the two kinds of plus do not mix as numbers would. Changing the level
# of a mixture changes every sound in it, $(a + b) + 6\,\text{dB} = (a + 6\,\text{dB}) + (b +
# 6\,\text{dB})$, while $(a + 6\,\text{dB}) + b$ raises $a$ alone. Python reads `a + 6*dB + b`
# from left to right, as the second of these.
#
# The levels in decibels form a group under addition: $6\,\text{dB} + 3\,\text{dB} =
# 9\,\text{dB}$, $0\,\text{dB}$ changes nothing, and $-6\,\text{dB}$ undoes $6\,\text{dB}$. Each
# level acts on a sound by multiplying it by the gain $10^{x/20}$, and adding two levels multiplies
# their gains. The gain is always positive, so no level in decibels inverts a sound, and in exact
# arithmetic no finite level silences one (in the computer, the gain of a level of
# $-7000$ dB rounds to 0). Those two changes, multiplying by $-1$ and by $0$, are written `-a` and
# `0 * a`.

# %% [about]
# **Listen for** how much more of the sentence stands out from the noise in the first sound. In
# the first the sentence is 6 dB above the noise in RMS; in the second the two have equal RMS,
# and the whole mixture is 6 dB higher.
#
# The sentence and a white noise start at the same RMS level. The first sound, "Raised, then
# mixed", is `(speech + 6*dB) + noise`, a signal-to-noise ratio of 6 dB. The second, "Mixed, then
# raised", is `(speech + noise) + 6*dB`, a signal-to-noise ratio of 0 dB, made 6 dB louder. Both were divided
# by the same factor to stay below full scale. The difference between the two sounds is the noise
# scaled by $10^{6/20} - 1$, which is within 0.1 dB of the noise itself.

# %% [demo al2] The order of a level change and a mix
noise = finish(so.gaussian_noise(speech.duration, fs, rng=1))
sounds = same_scale({
    "Raised, then mixed": (speech + 6 * dB) + noise,
    "Mixed, then raised": (speech + noise) + 6 * dB,
})
fig, playhead = spectrograms(sounds)

# %% [markdown]
# ## Multiplying sample by sample
#
# `a * b` multiplies two sounds sample by sample, as NumPy multiplies arrays. This product also
# follows familiar rules: order and grouping do not matter, it spreads over addition ($a(b + c) =
# ab + ac$), and the sound whose every sample is 1 changes nothing. With this product the sounds of
# one length and rate form what mathematicians call a commutative *algebra*. Multiplying by a slow,
# positive sound is applying an envelope, and multiplying two tones is ring modulation.
#
# Unlike numbers, two sounds that are not silent can multiply to silence. A tone that stops before
# another starts has a product with it of zero in every sample, because at every moment one of the
# two is zero. So a product cannot in general be divided back out: $a b = a c$ does not imply
# $b = c$. Dividing, `a / b`, works only where $b$ has no zeros.
#
# Multiplying two tones makes frequencies that neither tone had. From the identity
# $\cos x \cos y = \tfrac{1}{2}\cos(x - y) + \tfrac{1}{2}\cos(x + y)$, the product of tones at
# $f_1$ and $f_2$ is a pair of tones at $f_1 - f_2$ and $f_1 + f_2$.

# %% [about]
# **Listen for** two pitches in the product, neither of them the pitch of either tone. The
# product's components are at 700 and 1300 Hz.
#
# The first sound is a 1000 Hz tone, the second a 300 Hz tone, and the third is their product,
# sample by sample.

# %% [demo al3] The product of two tones
high = finish(so.pure_tone(1.0, fs, 1000))
low = finish(so.pure_tone(1.0, fs, 300))
sounds = same_scale({
    "1000 Hz tone": high,
    "300 Hz tone": low,
    "Their product": (high * low).normalize(rms=0.1),
})
fig, playhead = spectrograms(sounds, fmax=2000)

# %% [markdown]
# The product was normalized to the same RMS level as the tones. Without that it would be
# {{ f"{-20 * np.log10((high * low).rms / high.rms):.0f}" }} dB quieter than either tone: each tone
# has RMS 0.1 and a peak of about 0.14, and the product of two such peaks is about 0.02.
#
# ## Convolving: filtering one sound by another
#
# The convolution of $a$ (length $n$) with $h$ (length $m$) is
#
# $$(a * h)[k] = \sum_j a[j]\, h[k - j], \qquad k = 0, 1, \ldots, n + m - 2,$$
#
# the sum of copies of $a$, each delayed by $j$ samples and scaled by $h[j]$. (The star here is
# the mathematician's convolution, not Python's `*`, which sonore uses for the product sample by
# sample.) `a.convolve(h)` returns all $n + m - 1$ samples, so convolution makes a sound longer,
# and the sounds it works on are those of every length, not of one. Convolution is how a linear
# system that does not change over time acts on a sound. A room is close to such a system, and its
# impulse response $h$ is what the room does to a single click.
#
# Convolution follows the rules of a product. Order and grouping do not matter,
# $a * (b + c) = a * b + a * c$, and a one-sample click of amplitude 1 changes nothing. Delaying
# by $j$ whole samples is convolving with a click at sample $j$; `a.delay(25 / fs)` and
# `a.convolve` with such a click agree within rounding.
#
# Two consequences differ from the product sample by sample. Two sounds that are not silent never
# convolve to silence. And a convolution can be undone exactly by another finite convolution only
# when the sound convolved with is a single scaled click at time 0. This is why undoing a room's
# effect exactly with a finite filter is not possible, and inverse filters are approximations.

# %% [math]
# Read the sound $a[0], a[1], \ldots, a[n-1]$ as the polynomial $a[0] + a[1] z + \cdots + a[n-1]
# z^{n-1}$, where $z$ stands for a delay of one sample. (Signal-processing texts, Oppenheim &
# Schafer's among them, write the delay as $z^{-1}$ instead, in the $z$-transform $\sum_n a[n]
# z^{-n}$; the algebra is the same.) Convolving two sounds is then multiplying their polynomials,
# and adding two sounds is adding polynomials, after padding the shorter with silence at the end.
# Sounds of any length, with these two operations, behave as polynomials do (the *ring* of
# polynomials), once sounds that differ only by silence at the end are counted as the same. sonore
# does not count them as the same: a sound with one more sample of silence at the end has a
# different length, and `+` refuses to add sounds of different lengths. Two sounds that are not
# silent never convolve to silence because the product of two nonzero polynomials is nonzero. A
# finite sound has a finite convolution inverse only if its polynomial is a nonzero constant, a
# single scaled click at sample 0. A delayed click cannot be undone either, because undoing a
# delay needs an advance, which would start before time 0. The sound $1, -0.9$ (a click followed
# by a weaker, inverted one) has the inverse $1, 0.9, 0.81, 0.729, \ldots$, which never ends, and
# cutting it off after $K$ samples leaves an error of $0.9^K$.

# %%
room = so.synth_ir(0.8, fs, rng=2)

# %% [about]
# **Listen for** the room's reverberation added to the sentence in the third sound. The second
# sound, the room's impulse response, is what the simulated room does to a single click.
#
# The impulse response is made by `so.synth_ir` with a reverberation time (RT60) of 0.8 s. The
# third sound is `speech.convolve(room)`; `room.convolve(speech)` gives the same samples within
# rounding. It is {{ f"{(len(room) - 1) / fs:.2f}" }} s longer than the sentence.

# %% [demo al4] A sentence convolved with a room
sounds = same_scale({
    "The sentence": speech,
    "Room impulse response": room.normalize(peak=0.9),
    "Sentence convolved with the room": speech.convolve(room).normalize(rms=0.1),
})
longest = sounds["Sentence convolved with the room"].duration
sounds = {label: snd.pad(after=longest - snd.duration) for label, snd in sounds.items()}
fig, playhead = spectrograms(sounds)

# %% [markdown]
# The convolved sentence was normalized to the sentence's RMS level; the room's impulse response
# decides its level otherwise. The shorter sounds were padded with silence so that the three share
# a time axis.
#
# ## The Fourier transform turns one product into the other
#
# The two products are related by the discrete Fourier transform (DFT). The DFT of a convolution
# is the product, frequency by frequency, of the DFTs, and the DFT of a product sample by sample
# is the convolution of the DFTs, divided by the number of samples $N$. Both need one condition.
# The DFT of $N$ samples treats the sound as if it repeated every $N$ samples, so the convolution
# it corresponds to wraps around the end (*circular convolution*). For the DFT of `a.convolve(h)`
# to equal the product of the DFTs, both sounds must first be padded with silence to
# $n + m - 1$ samples, so that nothing wraps around. Without the padding the two results differ;
# the checker finds a difference of 0.42 of the peak on noise. This is why convolution with a long
# impulse response is fast: `a.convolve` pads, multiplies the DFTs, and transforms back
# (SciPy's `fftconvolve`).
#
# The transform explains the earlier examples. The product of the two tones has, as its spectrum,
# the convolution of their spectra, which places copies of one tone's spectrum at the other tone's
# frequencies, $\pm 1000$ Hz around $\pm 300$ Hz. Convolving the sentence with the room multiplied
# the sentence's spectrum by the room's frequency response. And the sentence minus its delayed
# copy was the sentence convolved with the two clicks $1$ and $-1$ (1 ms later), whose frequency
# response is zero at every multiple of 1000 Hz.
#
# ## Joining sounds end to end
#
# `so.concat([a, b])` plays $a$ and then $b$. Joining is associative, and the empty sound (no
# samples) changes nothing, but order matters: $a$ then $b$ is not $b$ then $a$. A set with an
# associative operation and an element that changes nothing is a *monoid*. Joining is not a new
# operation on top of the others: `so.concat([a, b])` equals $a$ padded with silence at the end
# plus $b$ padded with silence at the start, sample for sample. In the polynomial reading,
# $b$ is delayed by $n$ samples (multiplied by $z^n$) and added to $a$.
#
# ## Shifting in time and shifting in frequency
#
# Two more operations move a sound without otherwise changing it. A delay $T_\tau$ moves it later
# in time by $\tau$. A frequency shift $M_f$ moves all its components up by $f$ Hz, multiplying
# the sound by $e^{i 2\pi f t}$. For a real sound the shift is applied to its *analytic signal*
# (the sound with its negative frequencies removed, made by the Hilbert transform), and the real
# part is kept. Unlike changing the pitch, a frequency shift adds the same number of hertz to every
# component, so a harmonic sound becomes inharmonic. sonore has no function for it, so the page
# defines `shift_up` below.
#
# Delaying and shifting in frequency give the same sound in either order, except for a constant
# phase, $e^{-i 2\pi f \tau}$ for a shift of $f$ Hz and a delay of $\tau$ seconds. When $f\tau =
# 1/2$, the phase is $-1$, and the two orders give the same sound with opposite polarity, as the
# example below does. The same rule is what makes a spectrogram of a delayed sound the spectrogram
# of the sound, moved later.

# %% [math]
# For a complex signal $a$, such as an analytic signal, delaying
# and then shifting gives $e^{i 2\pi f t} a(t - \tau)$, and shifting and then delaying gives
# $e^{i 2\pi f (t - \tau)} a(t - \tau)$. The two differ only by the constant phase
# $e^{-i 2\pi f \tau}$:
#
# $$T_\tau M_f = e^{-i 2\pi f \tau}\, M_f T_\tau .$$
#
# For a real sound, the phase multiplies the analytic signal, not the sound. The real parts of the
# two orders are then simple multiples of each other only when the phase is $1$ or $-1$; for a
# phase of $-i$, for example, one is the Hilbert transform of the other. The example below picks
# $f\tau = 1/2$, where the phase is $-1$.
#
# All the operators of the form $c\, T_\tau M_f$, with $|c| = 1$, form a group under composition,
# the *Heisenberg group* (Gröchenig, 2001). The short-time Fourier
# transform is built from it. Its coefficient at time $\tau$ and frequency $f$ is the inner
# product of the sound with one window $w$, shifted by $T_\tau$ and $M_f$:
# $X(\tau, f) = \langle a, M_f T_\tau w \rangle$. sonore's `so.GaborFrame`, which `so.STFT` uses,
# is this family of shifted windows on a grid of times and frequencies. The rule above has a
# consequence that every spectrogram relies on: the STFT of a delayed sound is the STFT of the
# sound moved later in time, with a phase factor that drops out of the magnitude. The checker
# delays noise by three hops and finds the magnitudes moved by three time windows, equal to the
# last bit.

# %% [about]
# **Listen for** whether you can tell the first two sounds apart, and for their sum being silent.
# In both, every component of the sentence is 100 Hz higher, so its harmonics are no longer at
# whole multiples of one fundamental.
#
# The first sound is the sentence shifted up by 100 Hz and then delayed by 5 ms. The second is the
# sentence delayed by 5 ms and then shifted up by 100 Hz. The phase between the two orders is
# $e^{-i 2\pi \cdot 100 \cdot 0.005} = e^{-i\pi} = -1$, so the second sound is the first with its
# polarity inverted, and the third sound, their sum, is silence to within rounding. The lower
# panel shows 10 ms of the first two sounds. The sentence is padded with at least 50 ms of
# silence first, so that almost nothing of it comes back at the start when it is delayed (only the
# small part of the analytic signal that the Hilbert transform spreads into the padding). The
# padded length is a whole number of 10 ms periods of the 100 Hz shift, so that the shift repeats
# with the sound, as the Hilbert transform and the delay assume.

# %% [demo al5] A time shift and a frequency shift in both orders
def shift_up(snd, hz):
    """Every component of `snd` moved up by `hz` Hz, through its analytic signal."""
    time = np.arange(len(snd)) / snd.fs
    return so.Sound(np.real(hilbert(snd.data[:, 0]) * np.exp(2j * np.pi * hz * time)), snd.fs)


def delay(snd, seconds):
    """Delayed by a whole number of samples, keeping the length: what passes the end comes back at
    the start. The Hilbert transform in `shift_up` treats the sound as repeating in the same way,
    so the two operations follow the rule above exactly, to rounding."""
    return so.Sound(np.roll(snd.data, round(seconds * snd.fs), axis=0), snd.fs)


# At least 50 ms of silence after the sentence, to a whole number of 10 ms periods of the shift.
period = round(fs / 100)
padded = speech.pad_to(period * int(np.ceil((len(speech) + round(0.05 * fs)) / period)))
sounds = same_scale({
    "Shifted, then delayed": delay(shift_up(padded, 100), 0.005),
    "Delayed, then shifted": shift_up(delay(padded, 0.005), 100),
})
sounds["Their sum"] = sounds["Shifted, then delayed"] + sounds["Delayed, then shifted"]

fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), layout="constrained", height_ratios=[1, 1])
for label, snd in list(sounds.items())[:2]:
    axes[0].plot(np.arange(len(snd)) / fs, snd.data[:, 0], lw=0.4, label=label)
axes[0].set_xlim(0, padded.duration)
axes[0].set_title("Both orders", loc="left")
axes[0].set_xlabel("Time [s]")
start = 0.6
for label, snd in list(sounds.items())[:2]:
    piece = snd[start : start + 0.01]
    axes[1].plot(1e3 * (start + np.arange(len(piece)) / fs), piece.data[:, 0], label=label)
axes[1].set_xlabel("Time [ms]")
axes[1].set_title("10 ms of the two orders", loc="left")
axes[1].legend(loc="upper right")
for ax in axes:
    ax.set_ylabel("Amplitude")
playhead = {label: [axes[0]] for label in sounds}

# %% [markdown]
# ## What comes from sound and what from sonore
#
# The rules on this page come from three places.
#
# Some come from sound itself. At the levels of everyday listening, the pressure waves of two
# sources add, so the mixture of two sounds is their sum, and turning a source up multiplies its
# pressure. Inverting a sound's polarity is a physical change. A room, to a good approximation,
# responds to a sum of sounds with the sum of its responses and responds the same way at any time,
# and every such system acts by convolution with its impulse response. A distance from a source
# is a delay and, for a small source, a lower level (6 dB per doubling of distance) and some loss
# of high frequencies in air. The
# rule relating a time shift and a frequency shift holds for any signal, continuous or sampled,
# because it is a property of the Fourier transform.
#
# Some come from representing a sound by samples. A sampled sound is a finite list of numbers, so
# the sounds of one length form a vector space of finite dimension, and convolution is the product
# of polynomials. Circular convolution, and the padding needed to avoid it, exist only because the
# DFT treats a finite list as if it repeated. Rounding, which makes grouping matter in the last
# digit, comes from the computer's arithmetic.
#
# The rest are sonore's choices of how to write the operations, and other libraries choose
# differently:
#
# | What sonore does | What the mathematics alone would allow |
# | --- | --- |
# | Refuses to add sounds of different lengths or rates | Pad the shorter with silence, or resample |
# | Writes a level change as `a + 6*dB` | Write it as the multiplication it is, `a * 10**(6/20)` |
# | Refuses `a + 0.5` | Read it as a level change or as a constant offset |
# | Allows `a + 0`, so that `sum()` works | Nothing special about 0 |
# | Uses `*` for the product sample by sample | Use `*` for convolution, as mathematicians do |
# | Returns the full length from `convolve` | Keep the first $n$ samples, or use circular convolution |
# | Makes a sound longer when it is delayed | Keep the length and lose the end, or wrap around |
#
# sonore refuses a mismatched length or rate because such a mismatch is more often a mistake than
# an intent; `so.match_lengths` and `so.match_fs` do the padding and resampling when they are
# meant. It writes levels with `dB` because levels are usually thought of in decibels, and it
# refuses a bare number so that `a + 0.5` cannot be read two ways.
#
# The algebra also leaves things out. Each operation above is linear in each sound taken
# separately: doubling one input doubles the result. A product of two sounds is not linear in the
# pair, so `a * a` squares a sound, and squaring a 1000 Hz tone gives components at 0 and 2000 Hz.
# Clipping at full scale, compression, and distortion are not linear in any of these senses. A
# sound that exceeds full scale is a valid member of the vector space but cannot be played, or
# saved in an integer format such as 16-bit WAV, without clipping (`save` warns when the peak
# exceeds 1). And the rules say nothing about how a sum, a product, or a convolution is heard.
#
# ## References
#
# - Gröchenig (2001). *Foundations of Time-Frequency Analysis*. Birkhäuser.
#   [doi:10.1007/978-1-4612-0003-1](https://doi.org/10.1007/978-1-4612-0003-1). The Heisenberg
#   group and the short-time Fourier transform.
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentence, by speaker slt.
# - Oppenheim & Schafer (2010). *Discrete-Time Signal Processing*, 3rd ed. Pearson.
#   [Pearson](https://www.pearson.com/en-us/subject-catalog/p/Oppenheim-Discrete-Time-Signal-Processing-3rd-Edition/P200000003226).
#   Convolution, the discrete Fourier transform, and the $z$-transform.
