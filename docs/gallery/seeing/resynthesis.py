"""Analysis and resynthesis: taking a sound apart, changing the parts, and putting it back.

This script is the gallery page https://choyun1.github.io/sonore/gallery/resynthesis.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/seeing/resynthesis.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Analysis and resynthesis
#
# Many of sonore's analyses can be run backwards: split a sound into bands or time-frequency
# cells, change what you find there, and synthesize a sound from the result. This page goes from
# doing nothing to removing the noise from a mixture.
#
# - [Perfect reconstruction](#h-perfect-reconstruction): a filterbank whose bands sum back to the
#   original exactly.
# - [Nothing is lost](#h-nothing-is-lost): every short-time Fourier transform and filterbank drawn
#   on [Seeing speech](speech.html) gives the sentence back, and why overlap-add works.
# - [Keeping fewer numbers](#h-keeping-fewer-numbers): a filterbank that keeps each band at its own
#   rate, an exact constant-Q transform with about two numbers per sample.
# - [Masking the spectrogram](#h-masking-the-spectrogram): switching off the cells where noise
#   dominates, the ideal binary mask.
# - [Sharper pictures and the way back](#h-sharper-pictures-and-the-way-back): the synchrosqueezed
#   STFT, which sums back to the sound and holds one component in a narrow band, and partials,
#   which can be stretched and moved.
#
# Three other pages go further: the [Phase vocoder](pv.html) changes a sound's duration, pitch or
# partials, [Hearing through a vocoder](vocoder.html) keeps only band envelopes, and [The source-filter
# model](sourcefilter.html) separates a voice's spectral envelope from its source.
#
# **In short.** Every analysis here is a frame, so synthesis gives the analyzed sound back: the
# figures print the largest difference, which is at the level of floating-point rounding. A
# decimated constant-Q transform keeps about two numbers per sample and still gives the sentence
# back, and keeping only its largest coefficients measures how few of them carry most of the
# sentence. Changed coefficients give the sound whose analysis is closest to them in the
# least-squares sense; the ideal binary mask is the example. The synchrosqueezed STFT is not a
# frame but still sums back to the sound exactly; kept in a narrow band, it holds a tone with its
# error far further below it than the plain STFT does. Partials give a sentence back only
# approximately, but stretched and shifted.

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


# %%
from sonore import dB

FS = 44100

# %% [markdown]
# ## Perfect reconstruction
#
# `so.cosine_filterbank` splits a sound with half-cosine filters equally spaced on the ERB scale, plus a
# lowpass and a highpass filter at the edges. Their squared responses sum to 1 at every
# frequency, so analysis followed by synthesis (each band filtered again, then summed) gives back
# the original, up to floating-point rounding.


# %%
def show_bands(original):
    """The six bands of the sweep beside the original, the reconstruction and their difference.
    Returns the figure and the panels the playhead follows."""
    fig = plt.figure(figsize=(10, 6.2), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.35, 1])
    sb = so.cosine_filterbank(6, 100, 6000).analyze(original)
    band_axes = left.subplots(len(sb), 1, sharex=True)
    sb.plot(band_axes)
    band_axes[0].set_title(
        "so.cosine_filterbank(6, 100, 6000).analyze(sweep)", family="monospace", fontsize=8
    )
    r = right.subplots(3, 1, sharex=True)
    original.plot(r[0], color="k", lw=0.4)
    r[0].set(title="Original sweep, 100 Hz to 6 kHz", xlabel="")
    recon = sb.to_sound()  # recomputed: the played sound has been level-normalized
    recon.plot(r[1], color="tab:blue", lw=0.4)
    r[1].set(title="Reconstruction: sb.to_sound()", xlabel="")
    err = recon - original
    r[2].plot(err.t, 1e15 * err.data[:, 0], color="tab:red", lw=0.5)
    r[2].set(title=f"Difference (max |error| = {err.peak:.1e})", ylabel="× 1e-15", xlabel="Time [s]")
    r[2].grid(ls=":")
    return fig, list(band_axes) + list(r)


# %% [about]
# An exponential sweep split into 6 ERB-spaced bands plus the lowpass and highpass edge filters,
# then summed back. What you hear is the reconstruction; it differs from the original only at
# the level of floating-point rounding.

# %% [demo 26] Perfect reconstruction
sweep = so.exponential_chirp(2.0, FS, 100, 6000).ramp(20e-3)
sound = finish(so.cosine_filterbank(6, 100, 6000).analyze(sweep).to_sound())
fig, playhead = show_bands(sweep)

# %% [markdown]
# ## Nothing is lost
#
# The cosine filterbank is one *frame*: a set of analysis functions whose coefficients determine
# the signal, so that synthesis recovers it. The short-time Fourier transform (STFT) is another.
# For the STFT with window $w$ and hop $H$, overlap-adding the windowed inverse transforms of the
# coefficients gives back the signal multiplied by
#
# $$s(t) = K \sum_q \bigl|w(t - qH)\bigr|^2,$$
#
# with $K$ the FFT length, so synthesis divides by $s(t)$, which works wherever the windows leave
# no gap. A filterbank's analogue is $s(f) = \sum_k |H_k(f)|^2$, divided out in frequency; for the
# cosine filterbank above it is 1. The time-varying windows of a pitch-adaptive frame work the
# same way, each with its own $w_q$.
#
# [Seeing speech](speech.html) draws one sentence through many analyses, with pictures that differ a
# great deal. The cells below load that sentence, read by each of the [two
# talkers](whatisavoice.html#h-the-two-talkers), and take each recording through each of those
# analyses and back.

# %%
# The two talkers, by the CMU ARCTIC speaker names. Sources: docs/speech/SOURCES.md.
SPEAKERS = {"Male talker": "bdl", "Female talker": "slt"}
talkers = {
    label: finish(so.load(fetch(f"docs/speech/{speaker}_arctic_a0131.flac")))
    for label, speaker in SPEAKERS.items()
}
tracks = {label: so.f0_track(snd) for label, snd in talkers.items()}

# %%
frames = {
    "Hann 2 ms": so.GaborFrame(0.002, 0.0005, n_fft=2048),
    "Hann 5 ms": so.GaborFrame(0.005, 0.001, n_fft=1024),
    "Hann 33.3 ms": so.GaborFrame(0.0333, 0.001, n_fft=1024),
    "Hann 100 ms": so.GaborFrame(0.1, 0.0005, n_fft=2048),
    "Morlet, 6 cycles": so.morlet_filterbank(54, 70, 7000, cycles=6),
    "gammatone": so.gammatone_filterbank(60, 70, 7000),
}
for label, snd in talkers.items():
    track = tracks[label]
    f0 = np.where(track.voiced[0], track.f0[0], 0)  # 0 where unvoiced
    frames["pitch-adaptive, 3 periods"] = so.TVGaborFrame.pitch_adaptive(
        track.t, f0, t_end=snd.duration + 0.02, periods=3
    )
    for name, frame in frames.items():
        back = frame.synthesize(frame.analyze(snd))
        error = np.max(np.abs(back.data - snd.data)) / snd.peak
        print(f"{label}, {name}: largest error {error:.1e} of the peak")

# %% [markdown]
# Every frame gives each recording back to within floating-point rounding. However differently
# the pictures on Seeing speech look, no analysis there loses anything: the tradeoff between
# resolution in time and in frequency appears only once the phase is discarded and the magnitudes
# are drawn. Two pictures on that page are not frames, the TANDEM-style power spectrum and the
# reassigned spectrogram: they keep only magnitudes, and have no synthesis.

# %% [markdown]
# ## Keeping fewer numbers
#
# Exact is not the same as economical. A filterbank keeps one number per band for every sample of
# the sound, so a bank of 85 filters turns each second of sound into 85 seconds' worth of numbers.
# A band only a few hertz wide cannot change faster than its width allows, so most of those
# numbers are redundant. A *decimated* filterbank keeps each band at its own rate: band $k$, whose
# filter is zero outside a stretch of $L_k$ frequency bins, is held by $M_k \ge L_k$ complex
# coefficients, taken $N / M_k$ samples apart on a sound of $N$ samples. Because no two of its bins
# fold onto the same coefficient, nothing is aliased and synthesis is still exact. These are the
# nonstationary Gabor frames of Balazs et al. (2011), here in frequency; the pitch-adaptive frame
# above is the same idea in time.
#
# On the semitone bank of [Pitch class and height](chroma.html#h-a-constant-q-filter-bank), 83
# cosines one semitone apart from 55 Hz to 7040 Hz plus the two edge filters, this is an exact
# constant-Q transform. The low bands are a few hertz wide and need a coefficient only every
# hundred milliseconds or so; the high bands are hundreds of hertz wide and need one every
# millisecond or two.

# %%
semitones = so.cosine_filterbank(f_lo=55, f_hi=7040, scale="cents", spacing=100)
constant_q = so.DecimatedFilterbank(semitones)
decimated = {label: constant_q.analyze(snd) for label, snd in talkers.items()}
for label, snd in talkers.items():
    coefs = decimated[label]
    numbers = 2 * sum(len(band) for band in coefs) / coefs.n_padded  # real numbers per sample
    error = np.max(np.abs(coefs.to_sound().data - snd.data)) / snd.peak
    print(
        f"{label}: {semitones.n_filters} numbers per sample undecimated, {numbers:.2f} decimated; "
        f"largest error {error:.1e} of the peak"
    )
hops = [1e3 * (coefs.times[k][1] - coefs.times[k][0]) for k in (1, len(coefs) - 2)]
print(
    f"time between coefficients: {hops[0]:.0f} ms at {semitones.cfs[1]:.0f} Hz, "
    f"{hops[1]:.1f} ms at {semitones.cfs[-2]:.0f} Hz"
)


# %%
def show_decimated(coefs_by_talker, title):
    """Each talker's decimated coefficients. Returns the figure and the panels the playhead follows."""
    fig = plt.figure(figsize=(10, 3.6), layout="constrained")
    panels = {}
    columns = fig.subfigures(1, 2, wspace=0.03)
    for column, (label, coefs) in zip(columns, coefs_by_talker.items(), strict=True):
        ax = column.subplots()
        coefs.plot(ax, colorbar=False, db_range=60)
        ax.set_title(f"{label}: {title}")
        panels[label] = [ax]
    return fig, panels


# %% [about]
# Each band drawn with its own cells: long ones at the bottom, where a band has few coefficients,
# short ones at the top. The harmonics are resolved where the bands are narrower than their spacing,
# and the glottal pulses where the cells are shorter than the period. What you hear is the sentence
# synthesized back from these coefficients, the same to within rounding.

# %% [demo dq1] A decimated constant-Q transform
sounds = {label: finish(coefs.to_sound()) for label, coefs in decimated.items()}
fig, playhead = show_decimated(decimated, "all coefficients")

# %% [markdown]
# The coefficients can be changed and played like any others. Keeping only the largest few, and
# setting the rest to zero, is the simplest test of how much of the sound they concentrate in
# few numbers. Each bandpass coefficient stands for its band's negative frequencies too, so it
# counts twice in the energy.

# %%
KEEP = 0.02  # the share of coefficients kept
weights = [1.0] + [2.0] * (len(semitones.cfs) - 2) + [1.0]  # the edge filters count once
sparse, snrs = {}, {}
for label, coefs in decimated.items():
    energy = np.concatenate([w * np.abs(band[:, 0]) ** 2 for w, band in zip(weights, coefs, strict=True)])
    cutoff = np.quantile(energy, 1 - KEEP)
    kept_bands = [
        np.where(w * np.abs(band) ** 2 >= cutoff, band, 0) for w, band in zip(weights, coefs, strict=True)
    ]
    sparse[label] = so.DecimatedSubbands(kept_bands, coefs.fs, constant_q, coefs.n_padded, pad=coefs.pad)
    snd = talkers[label]
    difference = sparse[label].to_sound() - snd
    snrs[label] = 10 * np.log10(np.sum(snd.data**2) / np.sum(difference.data**2))
    kept = energy[energy >= cutoff].sum() / energy.sum()
    print(
        f"{label}: the largest {KEEP:.0%} keep {kept:.1%} of the energy; "
        f"the error is {snrs[label]:.1f} dB below the sentence"
    )

# %% [about]
# Only the largest {{ f"{KEEP:.0%}" }} of each talker's coefficients, the rest set to zero, synthesized
# back. The difference from the sentence is {{ f"{snrs['Male talker']:.0f}" }} dB below it for the
# male talker and {{ f"{snrs['Female talker']:.0f}" }} dB for the female talker.

# %% [demo dq2] The largest coefficients only
sounds = {label: finish(coefs.to_sound()) for label, coefs in sparse.items()}
fig, playhead = show_decimated(sparse, f"largest {KEEP:.0%}")

# %% [markdown]
# ## Masking the spectrogram
#
# Since the STFT is invertible, a spectrogram with some of its cells switched off is still a
# sound: synthesis gives the sound whose STFT is closest, in the least-squares sense, to the
# masked coefficients. Wang (2005) proposed the *ideal binary mask* as the goal of separating speech from
# noise: keep every cell where the target is louder than the noise, discard the rest. It is
# ideal because computing it needs the target and the noise separately, which a listener never
# has; what a listener hears through it shows how much a perfect separation would leave.


# %%
def gliding_target(dur=2.0):
    """A harmonic complex gliding 150 -> 250 Hz with a 3 Hz level fluctuation: a stand-in for speech."""
    t = np.arange(int(dur * FS)) / FS
    phase = 2 * np.pi * np.cumsum(150 + 50 * t) / FS
    target = so.Sound(sum(np.cos(k * phase) / k for k in range(1, 30)), FS).normalize()
    return (target * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).ramp(20e-3)


def show_mask(snd, target, mask):
    """Waveform, the mask, and spectrograms of this sound and of the target alone.
    Returns the figure and the panels the playhead follows."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, layout="constrained")
    snd.plot(axes[0, 0], lw=0.4)
    axes[0, 0].set_title("Waveform")
    mask.plot(axes[0, 1], fmax=5000)
    axes[0, 1].set_title("Ideal binary mask (target > noise)")
    so.STFT(snd, win_dur=25e-3).plot(axes[1, 0], fmax=5000, colorbar=False)
    axes[1, 0].set_title("Spectrogram of this sound")
    so.STFT(target, win_dur=25e-3).plot(axes[1, 1], fmax=5000, colorbar=False)
    axes[1, 1].set_title("The target alone (not played)")
    return fig, [axes[0, 0], axes[1, 0]]


target = gliding_target()
masker = so.gaussian_noise(target.duration, FS, tilt=-3, rng=0)
mixture = target + (masker + 5 * dB)
S_t, S_m, S_x = (so.STFT(x, win_dur=25e-3) for x in (target, masker, mixture))
mask = so.ideal_binary_mask(S_t, S_m, lc_db=0)
snr = 20 * np.log10(target.rms / (masker + 5 * dB).rms)
print(f"signal-to-noise ratio: {snr:.1f} dB")

# %% [about]
# A gliding harmonic target (a stand-in for a voice) in pink noise, at a signal-to-noise ratio of
# {{ f"{snr:.1f}" }} dB.

# %% [demo 24] Target in noise
sound = finish(mixture)
fig, playhead = show_mask(sound, target, mask)

# %% [about]
# The same mixture with every time-frequency cell where the noise dominates switched off. The
# mask is computed from the separate target and noise, which is what makes it ideal; the
# resynthesis is the least-squares one described above.

# %% [demo 25] Ideal binary mask
sound = finish((S_x * mask).to_sound())
fig, playhead = show_mask(sound, target, mask)

# %% [markdown]
# ## Sharper pictures and the way back
#
# The pictures above blur each component over a band of frequencies as wide as the window's main
# lobe. Reassignment (on [Seeing speech](speech.html)) moves each cell's power to the frequency
# and time its phase points to, which sharpens the picture, but it keeps only power, so there is
# no way back. Two analyses sharpen the picture and still lead back to a sound.
#
# **The synchrosqueezed STFT** (Oberlin, Meignen & Perrier, 2015) takes an STFT with a hop of one
# sample and moves each coefficient, within its own time window, to the bin nearest its
# reassigned frequency $\hat f$. Only the frequency changes, so the coefficients of a time window
# still add up to its center sample:
#
# $$x(t) = \frac{1}{K\,w(0)} \sum_k c_k\, V(t, k),$$
#
# with $V$ the coefficients, $c_k$ the bin weights (2, and 1 at 0 Hz and Nyquist), $K$ the FFT
# length and $w(0)$ the window's middle sample. Summing every bin gives the sound back exactly.
# Summing only the bins of a band gives the part of the sound in that band, and because the
# picture is sharp, a narrow band can hold one component almost alone. It is not a frame: where
# each coefficient goes depends on the sound, so an edited picture goes back as the sum of what is
# left, not as the least-squares sound of the section above. A hop of one sample also costs
# memory: about 66 MB per second of sound at 16 kHz with a 512-sample window.
#
# **Partials** (McAulay & Quatieri, 1986) are the peaks of each time window's spectrum, linked
# to the nearest peak in frequency in the next one, and played back by one sinusoid each. Fitz &
# Haken (2002) read each peak's frequency and time by reassignment, with a Kaiser window whose
# sidelobes are about 90 dB down, and drop peaks whose energy belongs to another time window
# ("cropping"). Partials keep only peaks, so noise is dropped and the sound comes back
# approximately; in exchange they can be stretched in time or moved in frequency one by one.


# %%
SQ_FS = 16000
t = np.arange(int(1.5 * SQ_FS)) / SQ_FS
vibrato_freq = 500 + 40 * np.sin(2 * np.pi * 3 * t)  # 500 Hz, 3 Hz vibrato of +-40 Hz
vibrato = so.Sound(np.cos(2 * np.pi * np.cumsum(vibrato_freq) / SQ_FS), SQ_FS)
chirp = so.Sound(0.5 * np.cos(2 * np.pi * np.cumsum(1200 + 800 * t / t[-1]) / SQ_FS), SQ_FS)
two_tones = vibrato + chirp
one_sample = so.GaborFrame(0.032, 1 / SQ_FS)  # a hop of one sample
squeezed = so.synchrosqueeze(two_tones, one_sample)
plain = so.synchrosqueeze(two_tones, one_sample, threshold_db=0)  # nothing moves: the plain STFT
HALF_WIDTH = 31.0  # Hz either side of the tone's frequency, about one bin
band_snrs = {}
for label, picture in (("squeezed", squeezed), ("plain", plain)):
    kept = picture.around(vibrato_freq, HALF_WIDTH)
    inner = slice(int(0.1 * SQ_FS), -int(0.1 * SQ_FS))  # away from the ends
    difference = kept.data[inner, 0] - vibrato.data[inner, 0]
    band_snrs[label] = 10 * np.log10(np.sum(vibrato.data[inner, 0] ** 2) / np.sum(difference**2))
    print(f"the tone from the {label} picture: {band_snrs[label]:.1f} dB above its error")
back = squeezed.to_sound()
print(f"all bins summed: largest error {np.max(np.abs(back.data - two_tones.data)):.1e}")


# %%
def show_squeezed(pictures, track=None):
    """Each picture to 2.2 kHz, with the band kept drawn over it. Returns the figure and the axes."""
    fig, axes = plt.subplots(1, len(pictures), figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, (title, picture) in zip(axes, pictures.items(), strict=True):
        picture.plot(ax, colorbar=False, fmax=2200, title=title)
        if track is not None:
            for edge in (-HALF_WIDTH, HALF_WIDTH):
                ax.plot(picture.t, track + edge, color="w", lw=0.6, ls="--")
    return fig, list(axes)


# %% [about]
# A 500 Hz tone with vibrato and a chirp rising from 1200 to 2000 Hz at half its amplitude.
# Left, the synchrosqueezed STFT: each component is a thin line. Right, the plain STFT with
# the same window: each is a band. The dashed lines mark {{ f"{HALF_WIDTH:.0f}" }} Hz either
# side of the tone's frequency. Kept from the squeezed picture, that band holds the tone with
# its error {{ f"{band_snrs['squeezed']:.0f}" }} dB below it; kept from the plain STFT, only
# {{ f"{band_snrs['plain']:.0f}" }} dB, because the tone's energy spills past the band.

# %% [demo sy1] One component from a sharp picture
sounds = {
    "The mixture": finish(two_tones),
    "The tone, from the squeezed picture": finish(squeezed.around(vibrato_freq, HALF_WIDTH)),
    "The tone, from the plain STFT": finish(plain.around(vibrato_freq, HALF_WIDTH)),
}
fig, axes = show_squeezed({"Synchrosqueezed STFT": squeezed, "Plain STFT": plain}, track=vibrato_freq)
playhead = {label: axes for label in sounds}

# %% [markdown]
# On two voices at once the gain is small. The cell below mixes the two talkers at equal level
# and keeps, in each picture, bands of ±15% of F0 around each harmonic of the male talker, with
# his own F0 track given (the best case; unvoiced stretches are dropped). Measured over his voiced
# stretches, the error is only about a decibel lower from the squeezed picture than from the plain
# STFT: the two voices' harmonics meet too often for a sharper picture to separate them.

# %%
male, female = talkers["Male talker"], talkers["Female talker"]
n = min(len(male), len(female))
male_part, female_part = (so.Sound(snd.data[:n], snd.fs).normalize(rms=1) for snd in (male, female))
voices = male_part + female_part
f0_track = tracks["Male talker"]
f0 = np.interp(np.arange(n) / voices.fs, f0_track.t, np.where(f0_track.voiced[0], f0_track.f0[0], np.nan))
voiced = np.isfinite(f0)
frame = so.GaborFrame(0.032, 1 / voices.fs)
for label, picture in (
    ("squeezed", so.synchrosqueeze(voices, frame)),
    ("plain", so.synchrosqueeze(voices, frame, threshold_db=0)),
):
    harmonic = np.round(picture.f[:, None] / np.where(voiced, f0, np.inf)[None, :])
    near = np.abs(picture.f[:, None] - harmonic * np.nan_to_num(f0)[None, :]) <= 0.15 * np.nan_to_num(f0)
    kept = (picture * ((harmonic >= 1) & near & voiced)).to_sound().data[voiced, 0]
    target = male_part.data[voiced, 0]
    error_db = 10 * np.log10(np.sum(target**2) / np.sum((kept - target) ** 2))
    print(f"the male talker from the {label} picture: {error_db:.1f} dB above its error")
del picture

# %% [markdown]
# Partials take the other route. A sentence by a third talker, another male voice from CMU ARCTIC
# (`rms`), becomes a few thousand partials, each a list of breakpoints (time, frequency,
# amplitude, phase).

# %%
sentence = finish(so.load(fetch("docs/speech/rms_arctic_a0132.flac")))
partials = so.partial_tracks(sentence)
from_partials = partials.to_sound()
residual = sentence - from_partials
partial_snr = 10 * np.log10(np.sum(sentence.data**2) / np.sum(residual.data**2))
print(
    f"{partials.n_partials} partials, {len(partials.time)} breakpoints; "
    f"played back, the error is {partial_snr:.1f} dB below the sentence"
)


# %%
def show_partials(tracks, title, fmax=5000):
    """Partial tracks to ``fmax``. Returns the figure and its axes."""
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    tracks.plot(ax)
    ax.set(ylim=(0, fmax), xlim=(0, tracks.n_samples / tracks.fs), title=title)
    return fig, [ax]


# %% [about]
# The sentence as {{ f"{partials.n_partials:,}" }} partials, darker where louder. Played back
# with McAulay & Quatieri's cubic phase, which meets every measured phase, it differs from the
# sentence by an error {{ f"{partial_snr:.0f}" }} dB below it. The residual is what the partials
# miss: breath, frication and the clicks of stops. Multiplying every frequency by 1.26 raises
# the voice four semitones, formants included (WORLD's route, on
# [Rebuilding and changing a voice](voice.html), moves the pitch alone).

# %% [demo sy2] A sentence as partials
sounds = {
    "The sentence": sentence,
    "Played from the partials": finish(from_partials),
    "The residual": finish(residual),
    "Four semitones higher": finish(partials.to_sound(freq_map=2 ** (4 / 12))),
}
fig, axes = show_partials(partials, "Partials")
playhead = {label: axes for label in sounds}

# %%
other_sentence = finish(so.load(fetch("docs/speech/rms_arctic_a0133.flac")))
other_partials = so.partial_tracks(other_sentence)

# %% [about]
# Another sentence by the same talker, played 1.5 times slower from its partials (each
# breakpoint's time is scaled and each sinusoid's phase is the running sum of its frequency) and
# by the [phase vocoder](pv.html)'s `time_stretch`. Listen for how each treats the noisy parts:
# the partials stretch short noise partials along with the voice, which is why Fitz & Haken add
# a noise model.

# %% [demo sy3] Slower, from partials and from the phase vocoder
sounds = {
    "Partials, 1.5 times slower": finish(other_partials.to_sound(time_scale=1.5)),
    "Phase vocoder, 1.5 times slower": finish(so.time_stretch(other_sentence, 1.5)),
}
fig, axes = show_partials(other_partials, "Partials (drawn at the original speed)")
playhead = {label: axes for label in sounds}

# %% [markdown]
# Reading the peaks by reassignment matters most at an onset. A window that straddles the onset
# sees the sound only in its later half; a peak placed at the window's center then starts the
# partial up to half a window early, while reassignment places it where the energy is. A Hann
# window's sidelobes, 31 dB down, also become partials of their own beside each loud harmonic.

# %%
t = np.arange(int(1.3 * SQ_FS)) / SQ_FS
phase = 2 * np.pi * np.cumsum(200 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))) / SQ_FS
switched_on = so.Sound(sum(np.cos(k * phase) / k for k in range(1, 11)) * ((t >= 0.3) & (t < 1.0)), SQ_FS)
readings = {
    "Reassigned peaks, Kaiser window": so.partial_tracks(switched_on),
    "Parabolic peaks, Hann window": so.partial_tracks(switched_on, peaks="parabolic", window="hann"),
}
onset = int(0.3 * SQ_FS)
after = switched_on.data[onset : onset + int(0.02 * SQ_FS), 0]
early = {}
for label, tracks in readings.items():
    before = tracks.to_sound().data[onset - int(0.02 * SQ_FS) : onset, 0]
    early[label] = np.sum(before**2) / np.sum(after**2)
    print(
        f"{label}: {tracks.n_partials} partials; energy in the 20 ms before the onset "
        f"{early[label]:.1e} of the 20 ms after"
    )


# %%
def show_readings(readings):
    """Each reading's partials to 2.2 kHz. Returns the figure and the axes."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, (label, tracks) in zip(axes, readings.items(), strict=True):
        tracks.plot(ax)
        ax.set(ylim=(0, 2200), xlim=(0.2, 1.1), title=f"{label}: {tracks.n_partials} partials")
    return fig, list(axes)


# %% [about]
# Ten harmonics of 200 Hz with vibrato, switched on at 0.3 s and off at 1.0 s. Reassigned peaks
# with a Kaiser window give {{ f"{readings['Reassigned peaks, Kaiser window'].n_partials}" }}
# partials and start sharply; parabolic peaks with a Hann window give
# {{ f"{readings['Parabolic peaks, Hann window'].n_partials}" }}, most of them from sidelobes, and
# put {{ f"{early['Parabolic peaks, Hann window']:.0e}" }} of the first 20 ms's energy into the 20 ms
# before the onset, against {{ f"{early['Reassigned peaks, Kaiser window']:.0e}" }}.

# %% [demo sy4] Reading the peaks at an onset
sounds = {label: finish(tracks.to_sound()) for label, tracks in readings.items()}
fig, axes = show_readings(readings)
playhead = dict(zip(sounds, ([ax] for ax in axes), strict=True))

# %% [markdown]
# ## References
#
# - Balazs, Dörfler, Jaillet, Holighaus & Velasco (2011). Theory, implementation and applications of
#   nonstationary Gabor frames. *J. Comput. Appl. Math.* 236, 1481–1496.
#   [doi:10.1016/j.cam.2011.09.011](https://doi.org/10.1016/j.cam.2011.09.011).
#   [`filterbank.DecimatedFilterbank`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/filterbank.py#L1101)
# - Fitz & Haken (2002). On the use of time-frequency reassignment in additive sound modeling.
#   *J. Audio Eng. Soc.* 50(11), 879–893. [AES E-Library](https://www.aes.org/e-lib/browse.cfm?elib=11058).
#   [`partials.partial_tracks`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/partials.py#L177)
# - McAulay & Quatieri (1986). Speech analysis/synthesis based on a sinusoidal representation.
#   *IEEE TASSP* 34.
#   [Internet Archive](https://archive.org/details/SpeechAnalysisSynthesisBasedOnASinusoidalRepresentation).
#   [`partials.partial_tracks`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/partials.py#L177)
# - Oberlin, Meignen & Perrier (2015). Second-order synchrosqueezing transform or invertible
#   reassignment? Towards ideal time-frequency representations. *IEEE Trans. Signal Processing*
#   63(5), 1335–1344. [doi:10.1109/TSP.2015.2391077](https://doi.org/10.1109/TSP.2015.2391077).
#   [`spectra.synchrosqueeze`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py#L517)
# - Wang (2005). On ideal binary mask as the computational goal of auditory scene analysis. In
#   *Speech Separation by Humans and Machines*, 181–197. Springer.
#   [doi:10.1007/0-387-22794-6_12](https://doi.org/10.1007/0-387-22794-6_12).
#   [`mask.ideal_binary_mask`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/mask.py#L145)
