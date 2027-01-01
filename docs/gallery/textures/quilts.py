"""Sound quilts: recordings cut into segments and strung together in a new order.

This script is the gallery page https://choyun1.github.io/sonore/gallery/quilts.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/textures/quilts.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Sound quilts
#
# A *sound quilt* (Overath et al., 2015) cuts a recording into segments of one length and strings
# them together in a new order. It keeps the recording's structure inside each segment and
# scrambles everything longer than a segment.
#
# `so.quilt` cuts a recording into segments of one length, 30 to 960 ms on this page, and strings
# them in a new order chosen so that each join changes the cochleagram about as much as the
# recording itself changes (Overath et al., 2015). On the male reader's passage, the joins of 120
# ms quilts change the cochleagram about as much as the passage's own segment boundaries, and
# joins in a random order change it between two and three times as much. A later section compares
# quilts of two textures, fire and a stream, with their recordings on three of the texture model's
# statistics, and the last one quilts each frequency band in its own order.

# %% [markdown]
# Every example below is the code shown with it, run after these cells. The cells set the level
# the gallery plays sounds at and define how a recording and its quilts are played together.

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
def finish_together(sounds):
    """How a recording and its quilts are played: 5 ms ramps, and one gain for all of them, the
    largest that keeps every RMS at most 0.1 and every peak at most 0.95. A quilt keeps the level
    of its recording, and one gain keeps that visible; scaling each sound on its own would let a
    single loud event in one of them turn that one down."""
    ramped = {label: snd.ramp(5e-3) for label, snd in sounds.items()}
    gain = min(min(0.1 / snd.rms, 0.95 / snd.peak) for snd in ramped.values())
    return {label: so.Sound(snd.data * gain, snd.fs) for label, snd in ramped.items()}


# %% [markdown]
# ## How a quilt is made
#
# Each next segment is the one whose join with the current segment changes the cochleagram by
# about as much as the recording itself changed at that point, and a join the recording already
# had is never used. Overath et al. quilted German speech for listeners who knew no German, at
# segment lengths from 30 to 960 ms, and found a region of the superior temporal sulcus whose
# response grew with segment length up to about 500 ms. `so.quilt` follows the paper's methods.
# `so.splice` is its joining step, which moves each segment by up to 15 ms so that its waveform
# lines up with what came before, then cross-fades over 30 ms. A quilt keeps the level of its
# recording, so each recording and its quilts below are played at one gain.

# %% [markdown]
# ## Quilting speech
#
# The passages here are about 30 s of English read speech from LibriSpeech (Panayotov et al.,
# 2015). For a listener who knows English, words in the long-segment quilts carry meaning, which
# the paper avoided by using a language its listeners did not know. As in the paper, pauses are
# removed first. Without that step, short-segment quilts string silences together, because one
# silent segment changes little into another, and little is also what the passage itself changes
# across a silence. A first build of this page gave a 6 s quilt of 30 ms segments with 4 s of
# silence. The cut uses the thresholds of McDermott's toolbox, and `so.splice` does the cutting.
# The kept 30 ms windows, joined with 10 ms cross-fades and no shifts, give back the passage
# exactly except at the cuts. The paper also band-limited its sources and faded out each quilt,
# and that is not done here.
#
# The [Quilt a sound](https://choyun1.github.io/sonore-sketch/#tab=quilt-a-sound) tab of
# sonore-sketch, a separate browser app built on sonore, quilts a syllable train, a recording of
# your own or a sound drawn on another tab, with segments from 30 to 960 ms.

# %%
# A male and a female LibriSpeech reader (docs/speech/SOURCES.md), at 16 kHz.
READERS = {"Male reader": "3000_15664", "Female reader": "1462_170142"}


def without_pauses(snd, window=0.03, below_db=35, min_windows=8):
    """``snd`` with every run of at least ``min_windows`` windows more than ``below_db`` below the
    loudest window cut out, the rest joined by ``so.splice`` with 10 ms cross-fades."""
    n = int(round(window * snd.fs))
    frames = snd.data[: len(snd) // n * n, 0].reshape(-1, n)
    level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-20)  # dB per window
    quiet = np.concatenate([[False], level < level.max() - below_db, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(int)))  # starts and ends of quiet runs
    keep = np.ones(len(frames), dtype=bool)
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if end - start >= min_windows:
            keep[start:end] = False
    return so.splice(snd, np.flatnonzero(keep) * n / snd.fs, n / snd.fs, crossfade=0.01, max_shift=0)


passages = {
    label: without_pauses(so.load(fetch(f"docs/speech/librispeech_{reader}.flac")))
    for label, reader in READERS.items()
}
SEGMENTS = [0.03, 0.12, 0.48, 0.96]  # s
QUILT_DUR = 6.0  # s
quilt_bank = so.cosine_filterbank(30, 20, 8000)  # the paper's bank, up to Nyquist at 16 kHz


def quilt_demo(passage):
    """The passage's first 6 s and a 6 s quilt at each segment length, with their cochleagrams
    on one color scale."""
    sounds = {"Original": so.Sound(passage.data[: int(QUILT_DUR * passage.fs)], passage.fs)}
    for seg in SEGMENTS:
        sounds[f"{seg * 1000:.0f} ms"] = so.quilt(passage, seg, QUILT_DUR, rng=1)
    sounds = finish_together(sounds)
    fig, axes = plt.subplots(len(sounds), 1, figsize=(7, 5), sharex=True, layout="constrained")
    envelopes = {label: quilt_bank.analyze(snd).envelopes() for label, snd in sounds.items()}
    top = envelopes["Original"].db[:, 1:-1].max()  # all on the original's color scale
    for ax, (label, env) in zip(axes, envelopes.items(), strict=True):
        env.plot(ax, colorbar=False, db_max=top)
        title = label if label == "Original" else f"Quilt, {label} segments"
        ax.set(title=title, xlabel="", ylabel="", xlim=(0, QUILT_DUR))
    axes[-1].set_xlabel("Time [s]")
    fig.supylabel("Frequency [Hz]", fontsize=9)
    return fig, sounds, {label: [ax] for label, ax in zip(sounds, axes, strict=True)}


# %% [markdown]
# Without its pauses, the male reader's passage lasts {{ f"{passages['Male reader'].duration:.1f}" }} s
# and the female reader's {{ f"{passages['Female reader'].duration:.1f}" }} s.

# %% [about]
# This plays the first 6 s of the passage without its pauses, then quilts of the whole passage
# made of 30, 120, 480, and 960 ms segments. A 30 ms segment is shorter than most speech sounds, a
# 120 ms one is about a syllable, and a 960 ms one is a few words. At 30 ms the rule tends to
# chain segments with similar spectra, and the cochleagram shows long, steady stretches that the
# passage does not have.

# %% [demo sq1] Quilts of a male reader
fig, sounds, playhead = quilt_demo(passages["Male reader"])

# %% [about]
# This is the same for the female reader.

# %% [demo sq2] Quilts of a female reader
fig, sounds, playhead = quilt_demo(passages["Female reader"])

# %% [markdown]
# The rule that picks the order is what keeps the joins from standing out. The change across a
# join is measured as the paper does, as the mean squared difference between the last 30 ms before
# it and the first 30 ms after it, in the cochleagram compressed by the power 0.3. Every join of a
# quilt falls at a whole number of segments, since the alignment moves where a segment is read
# from, not where it is written, so the changes can be measured on the quilt itself.

# %% [about]
# The figure shows the changes across 120 ms joins in three cases: between neighboring segments of
# the male reader's passage, at the joins of 30 s of quilts made from it, and at the joins of 30 s
# of the same segments put in a random order with `so.splice`. The quilts' joins change about as
# much as the passage's own boundaries (the medians are in the legend), and the random joins
# change between two and three times as much.

# %% [figure sq3] Change across the joins


def join_changes(snd, segment, border=0.03):
    """The cochleagram change across every boundary at a multiple of ``segment`` [s]."""
    n, nb = int(round(segment * snd.fs)), int(round(border * snd.fs))
    env = quilt_bank.analyze(snd).envelopes().data[:, :, 0] ** 0.3
    joins = np.arange(n, len(env) - nb + 1, n)
    return np.array([np.mean((env[j - nb : j] - env[j : j + nb]) ** 2) for j in joins])


passage, seg = passages["Male reader"], 0.12
n_segments = len(passage) // int(seg * passage.fs)
rng = np.random.default_rng(0)
quilts = [so.quilt(passage, seg, QUILT_DUR, rng=k) for k in range(5)]
shuffled = [so.splice(passage, rng.permutation(n_segments)[:50] * seg, seg) for _ in range(5)]
changes = {
    "Passage": join_changes(passage, seg),
    "Quilts": np.concatenate([join_changes(q, seg) for q in quilts]),
    "Random order": np.concatenate([join_changes(s, seg) for s in shuffled]),
}
fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
bins = np.linspace(0, np.percentile(np.concatenate(list(changes.values())), 99), 40)
for label, values in changes.items():
    legend = f"{label} (median {np.median(values):.4f})"
    ax.hist(values, bins, density=True, histtype="step", lw=1.8, label=legend)
ax.set(xlabel="Change across a 120 ms join (mean squared, compressed cochleagram)", ylabel="Density")
ax.legend()

# %% [markdown]
# ## Quilting a texture
#
# A texture, such as fire or a stream, has little structure longer than a few hundred
# milliseconds, so a quilt of one should sound like more of the same texture even with short
# segments, as McDermott's notes to the quilting toolbox observe. The texture model of
# [Sound textures](textures.html) (McDermott & Simoncelli, 2011) summarizes a texture by a few
# time-averaged statistics of its cochlear envelopes, and the last figure uses three of them to
# check this.

# %%
texture_bank = so.cosine_filterbank(30, 20, 10000)


def texture_quilt_demo(recording, duration, segments=(0.03, 0.12, 0.96)):
    """The recording's first ``duration`` seconds and a quilt of the whole recording at each
    segment length, played at one gain, with their cochleagrams on one color scale."""
    sounds = {"Original": so.Sound(recording.data[: int(duration * recording.fs)], recording.fs)}
    for seg in segments:
        sounds[f"{seg * 1000:.0f} ms"] = so.quilt(recording, seg, duration, rng=1)
    sounds = finish_together(sounds)
    fig, axes = plt.subplots(len(sounds), 1, figsize=(7, 4), sharex=True, layout="constrained")
    envelopes = {label: texture_bank.analyze(snd).envelopes() for label, snd in sounds.items()}
    top = envelopes["Original"].db[:, 1:-1].max()  # all on the original's color scale
    for ax, (label, env) in zip(axes, envelopes.items(), strict=True):
        env.plot(ax, colorbar=False, db_max=top)
        title = label if label == "Original" else f"Quilt, {label} segments"
        ax.set(title=title, xlabel="", ylabel="", xlim=(0, duration))
    axes[-1].set_xlabel("Time [s]")
    fig.supylabel("Frequency [Hz]", fontsize=9)
    return fig, sounds, {label: [ax] for label, ax in zip(sounds, axes, strict=True)}


# %% [about]
# This plays the first 5 s of a 20 s recording of fire, then 5 s quilts of the whole recording
# made of 30, 120, and 960 ms segments. The recording has one crackle, at 10 s, that peaks about
# five times higher than anything in its first 5 s. Each quilt here draws that crackle or another
# large pop from the rest of the recording, and the loudest of them sets the one gain that all
# four are played at, so the quilts' quieter stretches play at the same level as the original's.

# %% [demo sq4] Quilts of a fire
fig, sounds, playhead = texture_quilt_demo(so.load(fetch("docs/textures/fire.flac")), 5.0)

# %% [about]
# This is the same for 7 s of a stream (the recording on [Sound textures](textures.html)), with 4
# s quilts. The recording is short. A quilt of 960 ms segments uses 5 of its 7 segments, so the
# rule has few to choose from, and a quilt of 30 ms segments uses 134 of 233. With 30 ms
# cross-fades on 30 ms segments every sample lies in a cross-fade, and the paper's raised-cosine
# ramps keep only 3/4 of the power of two unrelated stretches of noise, so its 30 ms quilts of a
# stream play about 1 dB quieter. `so.quilt` scales each cross-fade by the correlation it measures
# between the two segments (`fade="adaptive"`, the default), which keeps the level.

# %% [demo sq6] Quilts of a stream
fig, sounds, playhead = texture_quilt_demo(so.load(fetch("docs/textures/stream.flac")), 4.0)

# %% [about]
# The figure shows three of the statistics that the texture model of [Sound
# textures](textures.html) measures, for the whole recording (black) and for each quilt heard
# above (colors), with the level set aside. The left panel is the spectrum, the mean envelope of
# each cochlear band. The middle panel shows how strongly the envelopes fluctuate at each rate
# from 0.5 to 200 Hz, averaged over the bands. The right panel shows how peaky each band's
# envelope is (its kurtosis), which is high where the sound comes in brief pops, like fire's
# crackle above about 150 Hz, and about 3 for steady noise. The quilts follow the recording
# closely in all three, which is what "more of the same texture" means here. They differ most at
# the slowest fluctuations, below a few hertz, where fire's quilts have less power than the
# recording, and in fire's peakiness, which depends on which pops a quilt happens to draw.

# %% [figure sq5] What a texture quilt keeps
from sonore.texture import TextureModel, TextureStats

model = TextureModel()
band_cfs, rate_cfs = model.filterbank.cfs, model.mod_bank.cfs
fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6), layout="constrained")
for row, (name, duration) in enumerate((("fire", 5.0), ("stream", 4.0))):
    recording = so.load(fetch(f"docs/textures/{name}.flac"))
    stats = {"Recording": TextureStats.measure(recording)}
    for seg in (0.03, 0.12, 0.96):  # the quilts heard above: same seed
        stats[f"{seg * 1000:.0f} ms quilt"] = TextureStats.measure(so.quilt(recording, seg, duration, rng=1))
    for label, st in stats.items():
        style = {"color": "k", "lw": 2.2} if label == "Recording" else {"lw": 1.2}
        audible = st.channel_mask()  # bands within 30 dB of the loudest
        axes[row, 0].plot(band_cfs, 20 * np.log10(st.env_mean), label=label, **style)
        axes[row, 1].plot(rate_cfs, np.mean(st.mod_power[audible], axis=0), **style)
        axes[row, 2].plot(band_cfs, st.env_kurt, **style)
    so.plotting.log_frequency_axis(axes[row, 0], "x")
    axes[row, 0].set(ylabel=f"{name.capitalize()}\nMean envelope [dB]")
    so.plotting.log_frequency_axis(axes[row, 1], "x")
    axes[row, 1].set(yscale="log", ylabel="Modulation power (relative)")
    so.plotting.log_frequency_axis(axes[row, 2], "x")
    axes[row, 2].set(yscale="log", ylabel="Envelope kurtosis")
axes[0, 0].set_title("Spectrum")
axes[0, 1].set_title("How fast the envelopes fluctuate")
axes[0, 2].set_title("How peaky the envelopes are")
for ax in axes[1]:
    ax.set_xlabel("Modulation rate [Hz]" if ax is axes[1, 1] else "Band center frequency [Hz]")
axes[0, 0].legend()

# %% [markdown]
# ## Quilting each band separately
#
# The quilts above use one segment order for every frequency, so whatever happens at the same
# moment in different bands stays together. This section, an experiment of sonore's own rather
# than one from a paper, splits a recording into the 32 bands of the texture bank, quilts each band
# in its own order, and filters the quilted bands once more and adds them up. It also tries a
# second way to break the ties between bands that leaves time alone: each band keeps its own fine
# structure and level but takes the envelope of another band, chosen by one random permutation.
# What follows is a set of observations, not a test of any idea about hearing.

# %%


def band_quilt(snd, segment, duration, rng=1):
    """A quilt of every band of ``texture_bank`` in its own order (seeds rng, rng + 1, ...), the
    bands filtered once more and added up. Bands more than 60 dB below the sound (those above the
    Nyquist frequency) are left silent."""
    bands = texture_bank.analyze(snd)
    n_out = int(round(duration * snd.fs))
    stacked = np.zeros((n_out, len(texture_bank.cfs), 1))
    for k, band in enumerate(bands):
        if band.rms > 1e-3 * snd.rms:
            stacked[:, k] = so.quilt(band, segment, duration, rng=rng + k).data
    return texture_bank.synthesize(so.Subbands(stacked, snd.fs, texture_bank))


def permute_envelopes(snd, rng=1):
    """Each band of ``texture_bank`` keeps its fine structure and level but takes the envelope of
    another band, by one random permutation. The lowpass and highpass edge bands, and bands more
    than 60 dB below the loudest (those above the Nyquist frequency), stay put."""
    bands = texture_bank.analyze(snd)
    envelopes, fine = bands.envelopes().data, bands.tfs().data
    level = np.sqrt(np.mean(envelopes**2, axis=0))
    moving = np.flatnonzero(level[1:-1, 0] > 1e-3 * level.max()) + 1
    order = np.arange(envelopes.shape[1])
    order[moving] = np.random.default_rng(rng).permutation(moving)
    moved = envelopes[:, order] * level / (level[order] + 1e-20)
    return texture_bank.synthesize(so.Subbands(moved * fine, snd.fs, texture_bank))


def band_versions(recording, segment, duration):
    """The recording's first ``duration`` seconds, an ordinary quilt, a band quilt, the excerpt
    with its envelopes permuted, and the band quilt with its envelopes permuted."""
    excerpt = so.Sound(recording.data[: int(duration * recording.fs)], recording.fs)
    quilted_bands = band_quilt(recording, segment, duration)
    return {
        "Original": excerpt,
        "Ordinary quilt": so.quilt(recording, segment, duration, rng=1),
        "Each band quilted": quilted_bands,
        "Envelopes permuted": permute_envelopes(excerpt),
        "Each band quilted, envelopes permuted": permute_envelopes(quilted_bands),
    }


def band_demo(versions, duration):
    """The versions played at one gain, with their cochleagrams on the original's color scale."""
    sounds = finish_together(versions)
    fig, axes = plt.subplots(len(sounds), 1, figsize=(7, 5.5), sharex=True, layout="constrained")
    envelopes = {label: texture_bank.analyze(snd).envelopes() for label, snd in sounds.items()}
    top = envelopes["Original"].db[:, 1:-1].max()
    for ax, (label, env) in zip(axes, envelopes.items(), strict=True):
        env.plot(ax, colorbar=False, db_max=top)
        ax.set(title=label, xlabel="", ylabel="", xlim=(0, duration))
    axes[-1].set_xlabel("Time [s]")
    fig.supylabel("Frequency [Hz]", fontsize=9)
    return fig, sounds, {label: [ax] for label, ax in zip(sounds, axes, strict=True)}


fire = so.load(fetch("docs/textures/fire.flac"))
reader = passages["Male reader"]

# %% [about]
# This plays 5 s of the fire recording, an ordinary quilt of 120 ms segments, a quilt of each band
# in its own order with the same segment length, the recording with its envelopes permuted across
# bands, and the band quilt with its envelopes permuted as well. Fire's crackles reach many bands
# at the same moment, and the ordinary quilt keeps them that way. In the band quilt each crackle
# survives only within its own band, so the vertical lines of the original become scattered dots.
# Permuting the envelopes keeps the crackles' timing but moves each band's share of a crackle to
# another frequency.

# %% [demo sq7] Fire, quilted band by band
fire_versions = band_versions(fire, 0.12, 5.0)
fig, sounds, playhead = band_demo(fire_versions, 5.0)

# %% [about]
# This is the same for the male reader's passage without its pauses, at 120 ms, about a
# syllable. The ordinary quilt keeps each syllable whole, with short gaps between syllables across
# all bands at once. The band quilt has no such gaps, because each band's gaps fall at different
# times. Permuting the envelopes keeps the gaps but gives each band the rise and fall of a band
# elsewhere, so the formants no longer move as they did.

# %% [demo sq8] Speech, quilted band by band
reader_versions = band_versions(reader, 0.12, 5.0)
fig, sounds, playhead = band_demo(reader_versions, 5.0)

# %% [markdown]
# A random spectrogram after McDermott, Wrobleski & Oxenham (2011), from `so.gaussian_spectrogram`,
# gives the same kind of sound with the ties between bands set directly. The level of each band
# and time window is drawn from a multivariate Gaussian, and two bands' levels correlate by
# $\exp(-d / \lambda)$, where $d$ is their distance in ERB and $\lambda$ is
# `band_correlation_erb` (8.78 ERB in the paper). The correlation across time is the paper's,
# with a decay of 154 ms.

# %% [about]
# This plays three 2 s random spectrograms drawn with one seed, at $\lambda$ = 0.5 ERB (nearly
# independent bands), 8.78 ERB (the paper's value), and 1000 ERB (every band rising and falling
# together), each on a noise carrier.

# %% [demo sq9] Random spectrograms with set ties between bands
LAMBDAS = {"0.5 ERB": 0.5, "8.78 ERB": 8.78, "1000 ERB": 1000.0}
gauss_fs = 20000
random_spectrograms = {
    label: finish(
        so.gaussian_spectrogram(2.0, gauss_fs, band_correlation_erb=value, rng=1).to_sound(
            carrier=so.gaussian_noise(2.0, gauss_fs, rng=2)
        )
    )
    for label, value in LAMBDAS.items()
}
fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.4), sharey=True, layout="constrained")
for ax, (label, snd) in zip(axes, random_spectrograms.items(), strict=True):
    texture_bank.analyze(snd).envelopes().plot(ax, colorbar=False)
    ax.set(title=f"λ = {label}", xlabel="Time [s]", ylabel="", ylim=(20, 4000))
axes[0].set_ylabel("Frequency [Hz]")
sounds = random_spectrograms
playhead = {label: [ax] for label, ax in zip(sounds, axes, strict=True)}

# %% [about]
# The figure puts all of these on one scale: the correlation between the envelopes of two bands,
# averaged over every pair the same distance apart, against that distance in ERB (neighboring
# bands of the texture bank are about 1.1 ERB apart). Only bands within 50 dB of the loudest
# count. Quilting each band brings the curve down to that of a random spectrogram with nearly
# independent bands, for fire and speech alike. Some correlation remains at one band apart because
# neighboring filters overlap. Permuting the envelopes lowers the curve much less: when many bands
# are correlated with many others, a permutation keeps much of how strongly they are tied and
# changes which band carries which envelope. Permuting the band quilt changes little, since the
# quilting has already removed most of the correlation. Fire's ordinary quilt lies above the
# recording's first 5 s because it drew a crackle larger than any in them (at 2.9 s), and that
# crackle reaches every band. The
# random spectrogram at 1000 ERB levels off near 0.7, not 1, because each band's noise carrier
# adds fluctuations of its own.

# %% [figure sq10] How far the ties between bands reach


def correlation_by_distance(snd, max_bands=10):
    """Mean correlation between band envelopes 1 to ``max_bands`` bands apart, over bands within
    50 dB of the loudest, and those distances in ERB."""
    envelopes = texture_bank.analyze(snd).envelopes().data[:, :, 0]
    power = np.mean(envelopes**2, axis=0)
    loud = power > power.max() * 1e-5
    corr = np.corrcoef(envelopes.T)
    means = []
    for gap in range(1, max_bands + 1):
        pairs = [corr[b, b + gap] for b in range(len(loud) - gap) if loud[b] and loud[b + gap]]
        means.append(np.mean(pairs))
    return np.arange(1, max_bands + 1) * texture_bank.spacing, np.array(means)


fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True, layout="constrained")
short_labels = {"Each band quilted, envelopes permuted": "Both"}
panels = {"Fire": fire_versions, "Male reader": reader_versions}
for ax, (name, versions) in zip(axes[:2], panels.items(), strict=True):
    for label, snd in versions.items():
        style = {"color": "k", "lw": 2.2} if label == "Original" else {"lw": 1.2}
        ax.plot(*correlation_by_distance(snd), label=short_labels.get(label, label), **style)
    ax.set(title=name, xlabel="Distance between bands [ERB]")
for label, snd in random_spectrograms.items():
    axes[2].plot(*correlation_by_distance(snd), label=f"λ = {label}")
axes[2].set(title="Random spectrograms", xlabel="Distance between bands [ERB]")
axes[0].set_ylabel("Envelope correlation")
axes[0].legend(fontsize=7)
axes[2].legend(fontsize=7)

# %% [markdown]
# ## References
#
# - McDermott & Simoncelli (2011). Sound texture perception via statistics of the auditory
#   periphery: evidence from sound synthesis. *Neuron* 71(5), 926–940.
#   [doi:10.1016/j.neuron.2011.06.032](https://doi.org/10.1016/j.neuron.2011.06.032).
#   [`texture`](https://github.com/choyun1/sonore/blob/main/src/sonore/texture/stats.py)
# - McDermott, Wrobleski & Oxenham (2011). Recovering sound sources from embedded repetition.
#   *PNAS* 108(3), 1188–1193. [doi:10.1073/pnas.1004765108](https://doi.org/10.1073/pnas.1004765108).
#   [`gaussian_spectrogram.gaussian_spectrogram`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/gaussian_spectrogram.py#L44)
# - Overath, McDermott, Zarate & Poeppel (2015). The cortical analysis of speech-specific temporal
#   structure revealed by responses to sound quilts. *Nature Neuroscience* 18, 903–911.
#   [doi:10.1038/nn.4021](https://doi.org/10.1038/nn.4021).
#   [`quilting.quilt`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/quilting.py#L33)
#   [`processing.splice`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/processing.py#L118)
# - Panayotov, Chen, Povey & Khudanpur (2015). LibriSpeech: an ASR corpus based on public domain
#   audio books. *Proc. ICASSP 2015*, 5206–5210.
#   [doi:10.1109/ICASSP.2015.7178964](https://doi.org/10.1109/ICASSP.2015.7178964). The two
#   quilted passages (CC BY 4.0; sources in docs/speech/SOURCES.md).
