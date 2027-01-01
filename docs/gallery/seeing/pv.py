"""The phase vocoder: changing duration, pitch and partials independently.

This script is the gallery page https://choyun1.github.io/sonore/gallery/pv.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/seeing/pv.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Phase vocoder
#
# A recording played faster gets shorter and higher at the same time. The phase vocoder (Flanagan
# & Golden, 1966) separates the two changes. It measures the frequency of every partial in every
# short time window, precisely enough to rebuild the sound with its time windows spaced
# differently, or with its partials moved, while everything else stays the same.
#
# On this page the phase vocoder reads each partial's frequency from how fast the phase of each
# STFT bin turns, using 46 ms Hann windows a quarter window apart. With those frequencies the page
# doubles a sound's duration with its pitch unchanged, raises its pitch by a fifth with its
# duration unchanged, trades the two talkers' pitches, and shifts every partial up by 70 Hz. One
# example leaves the phases unlocked, to show the smearing that phase locking (Laroche & Dolson,
# 1999) removes.

# %% [markdown]
# ## How it works
#
# The analysis is a short-time Fourier transform with Hann windows 46 ms long, one every quarter
# window. Each frequency bin of the transform is a bandpass filter, and its output is a slowly
# varying sinusoid with a magnitude and a phase in each time window.
#
# The bins are about 22 Hz apart here, which is far too coarse to say where a partial lies. The
# phase says it precisely. A partial at exactly the bin's center frequency turns the phase by a
# known amount from one time window to the next, and any extra turn tells how far the partial lies
# from the bin center. Every bin near a partial reports that partial's frequency, the
# *instantaneous frequency*, and with magnitudes and instantaneous frequencies the sound can be
# rebuilt differently. `so.pv_analyze` returns all three.

# %% [math]
# The windows are $H_a$ samples apart. Bin $k$ is centered on $\omega_k = 2\pi k / N$ radians per
# sample, and its phase in time window $m$ is $\varphi_k(m)$. The bins are $f_s/N$ apart. A
# partial at exactly $\omega_k$ advances the phase by $\omega_k H_a$ from one time window to the
# next, and any extra advance, wrapped into $(-\pi, \pi]$, is the partial's offset from the bin
# center:
#
# $$\hat\omega_k(m) = \omega_k + \frac{\operatorname{wrap}\bigl(\varphi_k(m) - \varphi_k(m-1) -
# \omega_k H_a\bigr)}{H_a}.$$
#
# The wrap is unambiguous only while the offset stays within $\pm\pi/H_a$, which is why the hop is
# a quarter window, because the bins that a Hann window's main lobe reaches are then all close
# enough.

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
FS = 44100


def vibrato_complex(dur=2.0):
    """A 220 Hz harmonic complex, partials falling as 1/k, with a 5 Hz, ±3% vibrato."""
    t = np.arange(int(dur * FS)) / FS
    phase = 2 * np.pi * np.cumsum(220 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))) / FS
    return so.Sound(sum(np.cos(k * phase) / k for k in range(1, 20)), FS).normalize().ramp(30e-3)


def show(snd, fmax=3000):
    """Waveform, spectrogram (Hann 46 ms) and long-term spectrum.
    Returns the figure and the panels the playhead follows."""
    fig = plt.figure(figsize=(10, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.6], width_ratios=[1.6, 1])
    ax_w, ax_s, ax_f = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    snd.plot(ax_w, lw=0.5)
    so.STFT(snd, win_dur=46e-3).plot(ax_s, fmax=fmax, colorbar=False, db_range=70)
    spec = so.long_term_spectrum(snd, win_dur=0.37)
    ax_f.plot(spec.f, spec.level - spec.level.max(), lw=0.8)
    ax_f.set(
        xlim=(0, fmax),
        ylim=(-70, 3),
        xlabel="Frequency [Hz]",
        ylabel="Level [dB]",
        title="Long-term spectrum",
    )
    ax_f.grid(ls=":")
    return fig, [ax_w, ax_s]


sung = vibrato_complex()
pv = so.pv_analyze(sung)

# The sentence from Seeing speech, read by each of the two talkers, at its native 16 kHz, by the
# CMU ARCTIC speaker names. Sources: docs/speech/SOURCES.md.
SPEAKERS = {"Male talker": "bdl", "Female talker": "slt"}
talkers = {
    label: finish(so.load(fetch(f"docs/speech/{speaker}_arctic_a0131.flac")))
    for label, speaker in SPEAKERS.items()
}


def show_pair(sounds, title, fmax=5000):
    """One column per talker: the waveform and a spectrogram (Hann 46 ms, the phase vocoder's
    window). Returns the figure and, for each talker, the panels the playhead follows."""
    fig = plt.figure(figsize=(10, 4.4), layout="constrained")
    columns = fig.subfigures(1, 2)
    playhead = {}
    for column, (label, snd) in zip(columns, sounds.items(), strict=True):
        top, bottom = column.subplots(2, 1, sharex=True, height_ratios=[0.4, 1])
        snd.plot(top, color="k", lw=0.4)
        top.set(title=f"{label}: {title[label] if isinstance(title, dict) else title}", xlabel="", ylabel="")
        so.STFT(snd, win_dur=46e-3).plot(bottom, fmax=fmax, colorbar=False, db_range=70)
        bottom.set_title("Spectrogram (Hann 46 ms)")
        for ax in (top, bottom):
            ax.set_xlim(0, snd.duration)
        playhead[label] = [top, bottom]
    return fig, playhead

# %% [about]
# The figure shows one time window of the reference tone below, from 0 to 1 kHz. The top panel
# shows the magnitude of each bin, with the partials' main lobes spanning several bins each. The
# bottom panel shows the frequency each bin reports. Across each main lobe the estimates agree on
# one value, the partial's frequency at that moment (orange), which the vibrato has pushed away
# from the bin centers (dotted).

# %% [figure p0] Each bin reports its partial
m = int(np.argmin(np.abs(pv.t - 0.55)))
centers = np.arange(pv.magnitude.shape[1]) * FS / pv.n_win
level = 20 * np.log10(pv.magnitude[0, :, m] / pv.magnitude[0, :, m].max() + 1e-12)
loud = level > -30
f0 = 220 * (1 + 0.03 * np.sin(2 * np.pi * 5 * pv.t[m]))  # the vibrato at this moment
fig, (ax_m, ax_f) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
ax_m.plot(centers, level, ".-", color="k", lw=0.6, ms=3)
ax_m.set(ylim=(-80, 3), ylabel="Magnitude [dB]", title=f"Time window at {pv.t[m]:.2f} s")
ax_f.plot(centers, centers, ":", color="k", lw=0.8, label="bin center")
for k in range(1, 5):
    ax_f.axhline(k * f0, color="tab:orange", lw=0.8, label="true partials" if k == 1 else None)
ax_f.plot(centers[loud], pv.freq[0, loud, m], "o", color="tab:blue", ms=4, label="instantaneous frequency")
ax_f.set(xlim=(0, 1000), ylim=(0, 1000), xlabel="Bin center [Hz]", ylabel="Reported frequency [Hz]")
ax_f.legend(fontsize=8, loc="upper left")
for ax in (ax_m, ax_f):
    ax.grid(ls=":")

# %% [markdown]
# ## Changing duration
#
# To make a sound twice as long, `so.time_stretch` reads time windows a quarter window apart and
# writes them out half a window apart. Magnitudes are copied as they are, but phases cannot be,
# because a partial now has twice as long to get from one time window to the next. Each synthesis
# phase is therefore the previous one advanced by the instantaneous frequency times the new hop.

# %% [math]
# With $H_a$ the analysis hop and $H_s = 2H_a$ the synthesis hop, the synthesis phase of bin $k$
# in time window $m$ is
#
# $$\psi_k(m) = \psi_k(m-1) + \hat\omega_k(m)\, H_s.$$

# %% [markdown]
# Overlap-adding the time windows then gives a sound twice as long whose partials have the same
# frequencies. Every bin advances its own phase independently, though, and the bins that make up
# one partial slowly drift out of step with each other. This smears the sound, a fault known as
# *phasiness*. `so.time_stretch` therefore locks the phases (Laroche & Dolson, 1999). Only the
# bins at spectral peaks are advanced, and each bin around a peak keeps its original phase offset
# from the peak.

# %% [about]
# This is a 220 Hz harmonic complex with a 5 Hz, ±3% vibrato.

# %% [demo 11] Reference
sound = finish(sung)
fig, playhead = show(sound)

# %% [about]
# This version has the same pitch and twice the duration. The vibrato also slows to 2.5 Hz,
# because time stretching stretches every feature in time.

# %% [demo 12] Twice as long
sound = finish(so.time_stretch(sung, 2))
fig, playhead = show(sound)

# %% [about]
# This is the sentence from [Seeing speech](speech.html), read by each of the [two
# talkers](whatisavoice.html#h-the-two-talkers), made twice as long with phase locking. The
# harmonics keep their frequencies, and every syllable and every pitch movement takes twice the
# time.

# %% [demo p1] The sentence, twice as long
sounds = {label: finish(so.time_stretch(snd, 2)) for label, snd in talkers.items()}
fig, playhead = show_pair(sounds, "twice as long")

# %% [about]
# This is the same stretch without phase locking. Each bin's phase runs free, which gives the
# smeared, reverberant quality that Laroche & Dolson (1999) call phasiness.

# %% [demo p2] Twice as long, phases not locked
sounds = {label: finish(so.time_stretch(snd, 2, phase_lock=False)) for label, snd in talkers.items()}
fig, playhead = show_pair(sounds, "twice as long, phases not locked")

# %% [markdown]
# ## Changing pitch
#
# `so.pitch_shift` stretches the sound by the pitch ratio and then resamples it back to the
# original length. The resampling raises every frequency by the ratio and undoes the stretch.
# Raising the pitch by $s$ semitones stretches the sound by $2^{s/12}$. Everything in the spectrum
# moves together, including the formants of a voice.

# %% [about]
# This version is seven semitones higher, with the same duration and the same 5 Hz vibrato.

# %% [demo 13] Up a fifth
sound = finish(so.pitch_shift(sung, 7))
fig, playhead = show(sound)

# %%
def median_f0(snd):
    """Median F0 [Hz] of the voiced time windows, from so.f0_track."""
    track = so.f0_track(snd)
    return np.median(track.f0[0][track.voiced[0]])


medians = {label: median_f0(snd) for label, snd in talkers.items()}
interval = 12 * np.log2(medians["Female talker"] / medians["Male talker"])  # semitones
traded = {
    "Male talker": so.pitch_shift(talkers["Male talker"], interval),
    "Female talker": so.pitch_shift(talkers["Female talker"], -interval),
}
shifted_medians = {label: median_f0(snd) for label, snd in traded.items()}

# %% [about]
# Each talker is shifted by the interval between the two median pitches, {{ f"{interval:.1f}" }}
# semitones, the male talker up and the female talker down, so the two trade pitches. The male
# talker's median F0 moves from {{ f"{medians['Male talker']:.0f}" }} Hz to
# {{ f"{shifted_medians['Male talker']:.0f}" }} Hz, and the female talker's from
# {{ f"{medians['Female talker']:.0f}" }} Hz to {{ f"{shifted_medians['Female talker']:.0f}" }} Hz.
# The formants moved by the same ratio, which is larger than the gap between
# the two talkers' formants measured on [What is a
# voice](whatisavoice.html#h-size-the-spectral-envelopes). The male talker's formants therefore
# now sit above the female talker's, and the female talker's below the male talker's. Each voice
# has the other talker's pitch, with formants beyond the other talker's. [Higher
# pitch](voice.html#d-vc3) on Rebuilding and changing a voice moves the pitch alone and leaves the
# formants where they were.

# %% [demo p3] The two talkers trade pitches
sounds = {label: finish(snd) for label, snd in traded.items()}
title = {"Male talker": f"up {interval:.1f} semitones", "Female talker": f"down {interval:.1f} semitones"}
fig, playhead = show_pair(sounds, title)

# %% [markdown]
# ## Moving the partials
#
# The analysis can also drive a bank of oscillators, one per bin, each following its bin's
# magnitude and instantaneous frequency from time window to time window (Dolson, 1986).
# `pv.to_sound` does this, and its `freq_map` changes every frequency on the way. A ratio scales
# all the frequencies, and a function can map them in any way. Scaling keeps a harmonic sound
# harmonic. Adding a constant keeps the spacing between partials but generally moves them off any
# harmonic series near the original. A shift of half the fundamental is a special case, shown
# below.

# %% [about]
# This is oscillator-bank resynthesis with every partial moved up 70 Hz, to 290, 510, 730 Hz, and
# so on. The partials are still 220 Hz apart but no longer harmonics of anything nearby, so the
# tone sounds metallic and its pitch is less certain.

# %% [demo 14] Partials shifted up 70 Hz
sound = finish(pv.to_sound(freq_map=lambda f: f + 70))
fig, playhead = show(sound)

# %% [about]
# This version uses a shift of half the spacing, so the partials at 330, 550, 770 Hz, and so on are
# exactly the odd harmonics of 110 Hz. The result is harmonic again, a hollow tone with odd
# harmonics only, an octave below the reference.

# %% [demo 14b] Partials shifted up 110 Hz
sound = finish(pv.to_sound(freq_map=lambda f: f + 110))
fig, playhead = show(sound)

# %% [markdown]
# ## References
#
# - Dolson (1986). The phase vocoder: a tutorial. *Computer Music Journal* 10(4), 14–27.
#   [Semantic Scholar](https://www.semanticscholar.org/paper/31d9e1cc5d87c2b84cde2d4527b15b644544380e).
#   [`phasevocoder`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/phasevocoder.py)
# - Flanagan & Golden (1966). Phase vocoder. *Bell System Technical Journal* 45(9), 1493–1509.
#   [doi:10.1002/j.1538-7305.1966.tb01706.x](https://doi.org/10.1002/j.1538-7305.1966.tb01706.x).
#   [`phasevocoder`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/phasevocoder.py)
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentence, by speakers bdl and slt.
# - Laroche & Dolson (1999). Improved phase vocoder time-scale modification of audio. *IEEE Trans.
#   Speech Audio Process.* 7(3), 323–332. [IEEE Xplore](https://ieeexplore.ieee.org/document/759041/).
#   [`phasevocoder.time_stretch`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/phasevocoder.py#L186)
