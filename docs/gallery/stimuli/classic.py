"""Tones and noises: speech-shaped noise, beats, tone sequences and band-limited waveforms.

This script is the gallery page https://choyun1.github.io/sonore/gallery/classic.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/stimuli/classic.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Tones and noises
#
# A few stimuli made from parameters alone that turn up again and again in hearing research,
# each built in a line or two from sonore's generators.
#
# - [Speech-shaped noise](#h-speech-shaped-noise): noise with the long-term spectrum of speech
#   and none of its modulation.
# - [Beats and roughness](#h-beats-and-roughness): two tones close in frequency, from a slow
#   wobble to roughness to two separate tones, and amplitude modulation as the same thing seen
#   another way.
# - [Random tone sequences](#h-random-tone-sequences): concurrent streams of tones at random
#   frequencies.
# - [Band-limited waveforms](#h-band-limited-waveforms): a sawtooth gliding up four octaves,
#   with and without aliasing.
#
# Random spectrograms with the coarse correlations of natural sounds are on
# [Hearing a modulation spectrum](modtargets.html#h-random-spectrograms), beside the other
# envelopes drawn from a modulation spectrum.
#
# **In short.** Each stimulus here is built from a handful of numbers, and each figure shows what
# those numbers make: noise whose third-octave spectrum matches three recorded sentences to within
# 1 dB, two tones whose spacing decides whether they beat, sound rough or separate, tone
# sequences spaced evenly in ERB number, and a sawtooth glide drawn with and without the
# harmonics above half the sampling rate. What a listener hears in each is reported from the
# cited studies, not measured here.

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
from scipy.signal import sawtooth

FS = 44100


def show(snd, fmax=4000, win_dur=50e-3):
    """so.overview: waveform, spectrum, spectrogram and modulation spectrum.
    Returns the figure and the panels the playhead follows."""
    fig = so.overview(snd, win_dur=win_dur, figsize=(10, 6.2), fmax=fmax)
    return fig, [ax for ax in fig.axes if ax.get_title() in ("Waveform", "Spectrogram")]

# %% [markdown]
# ## Speech-shaped noise
#
# A masker with the long-term average spectrum of speech (LTASS) covers the same frequencies as
# a talker without carrying any words. Long-term spectra of speech are much alike from one
# language to another (Byrne et al., 1994). `so.long_term_spectrum` averages Welch power spectra
# over a set of recordings, weighted by duration, and `to_sound` (noise by default) turns it into Gaussian
# noise with that spectrum. Here the recordings are three CMU ARCTIC sentences by two male
# talkers, bdl and rms (Kominek & Black, 2004), each brought to the same RMS first so that
# neither talker dominates by being louder.

# %%
sentences = [
    so.load(fetch(f"docs/speech/{name}.flac")).normalize(rms=0.1)
    for name in ("bdl_arctic_a0131", "rms_arctic_a0132", "rms_arctic_a0133")
]
ltass = so.long_term_spectrum(sentences)
ssn = ltass.to_sound(3, sentences[0].fs, rng=0)

# Both spectra smoothed to a third of an octave and drawn re their own maximum, as in the figure
speech_db = ltass.smooth(1 / 3).relative()
noise_db = so.long_term_spectrum(ssn).smooth(1 / 3).relative()
in_band = (speech_db.f >= 100) & (speech_db.f <= 7000)
largest_gap = np.abs(speech_db.level - noise_db.level)[in_band].max()

# %% [about]
# The long-term spectrum of the three sentences (smoothed to a third of an octave), and the
# measured spectrum of 3 s of noise made from it, each in dB re its own maximum. From 100 Hz to
# 7 kHz the two curves are never more than {{ f"{largest_gap:.1f}" }} dB apart. The level is
# highest from about 100 to 500 Hz, where the talkers' voice pitch and first formants lie, and at
# 1 kHz it is {{ f"{-speech_db.level_at(1000):.0f}" }} dB below the maximum.

# %% [figure k0] Long-term spectra
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
ltass.smooth(1 / 3).plot(ax, label="three sentences (LTASS)")
so.long_term_spectrum(ssn).smooth(1 / 3).plot(ax, label="speech-shaped noise", alpha=0.8)
ax.set_xlim(50, 8000)
ax.legend()
ax.grid(ls=":", which="both")

# %% [about]
# The noise itself. It has the spectrum of speech but none of its modulation: the spectrogram is
# even, and the modulation spectrum is one bright line at zero rate over an even floor, the
# random fluctuation any noise has. A sentence's modulation spectrum spreads over the slow rates
# of syllables and words instead; the two are side by side on [Hearing a modulation
# spectrum](modtargets.html#d-mt1), and [Modulation spectrogram](modspectrogram.html#d-s1)
# follows a sentence into babble and then into this noise.

# %% [demo k1] Speech-shaped noise
sound = finish(ssn)
fig, playhead = show(sound, fmax=8000, win_dur=20e-3)

# %% [markdown]
# Those sentences are all by male talkers. The long-term spectra of the gallery's male and female
# talker, reading the same sentence, are drawn on [The source-filter model](sourcefilter.html#d-tk4),
# each beside a copy of the sentence rebuilt from its pitch and envelope.

# %% [markdown]
# ## Beats and roughness
#
# Two tones of equal amplitude at $f_1$ and $f_2$ add to one tone at their mean frequency whose
# envelope rises and falls $|f_2 - f_1|$ times a second:
#
# $$\cos 2\pi f_1 t + \cos 2\pi f_2 t = 2\cos(\pi (f_2 - f_1) t)\,\cos(\pi (f_1 + f_2) t).$$
#
# When the difference is a few hertz the ear follows the envelope and hears a single tone that
# waxes and wanes. When it is faster, the fluctuation is no longer heard as a wobble but as
# roughness. When the two tones are farther apart than an auditory filter is wide, they are heard
# as two smooth tones again. Plomp & Levelt (1965) found that listeners rated two pure tones most
# dissonant at about a quarter of a critical bandwidth apart. The critical bandwidth is the width
# of one auditory filter, the band of frequencies the ear sums together; one measure of it is the
# equivalent rectangular bandwidth (ERB) of Glasberg & Moore (1990),
# $24.7\,(4.37 f/1000 + 1)$ Hz, which is {{ f"{24.7 * (4.37 * 440 / 1000 + 1):.0f}" }} Hz at
# 440 Hz. Each example pairs 440 Hz with a second tone. The same beating between
# partials is what tells a tuned interval from a mistuned one on [Tuning and
# temperament](temperament.html#d-tt8).


# %%
def beating_pair(df, f=440, dur=3.0):
    """Tones at f and f + df, equal in amplitude."""
    return so.pure_tone(dur, FS, f) + so.pure_tone(dur, FS, f + df)


# %% [about]
# 440 and 444 Hz: one tone whose loudness swells and fades four times a second, as the
# waveform's envelope does. The two tones are too close for the spectrum to separate. With one
# tone in each ear instead, neither ear beats, and what is heard is a binaural beat, on [Binaural
# cues](binaural.html#d-b4).

# %% [demo b1] Slow beats, 4 Hz
sound = finish(beating_pair(4))
fig, playhead = show(sound, fmax=2000, win_dur=50e-3)

# %% [about]
# 440 and 480 Hz: a 40 Hz fluctuation, too fast to see in the waveform at this scale. The 40 Hz
# spacing is a little over half an ERB, near the spacing Plomp & Levelt found most dissonant,
# and is the range usually described as roughness. The spectrum, with a 50 ms window, just
# separates the two tones.

# %% [demo b2] Roughness, 40 Hz
sound = finish(beating_pair(40))
fig, playhead = show(sound, fmax=2000, win_dur=50e-3)

# %% [about]
# 440 and 550 Hz, a major third in just intonation (5:4): 110 Hz apart, more than an ERB. Two
# smooth tones, resolved in the spectrum and the spectrogram. [Tuning and
# temperament](temperament.html#d-tt1) plays just and equal-tempered thirds side by side.

# %% [demo b3] Two tones, 110 Hz apart
sound = finish(beating_pair(110))
fig, playhead = show(sound, fmax=2000, win_dur=50e-3)

# %% [about]
# The same wobble made the other way: a 1 kHz tone, amplitude-modulated at 4 Hz with full depth
# by `so.amplitude_modulate`. Its spectrum is the carrier and two sidebands 4 Hz either side,
# each with half the carrier's amplitude, so 6 dB below it:
# $(1 + \cos 2\pi f_m t)\cos 2\pi f_c t = \cos 2\pi f_c t + \tfrac12\cos 2\pi (f_c - f_m) t
# + \tfrac12\cos 2\pi (f_c + f_m) t$. A fully modulated tone is three beating tones.

# %% [demo a1] Amplitude modulation, 4 Hz
sound = finish(so.amplitude_modulate(so.pure_tone(3, FS, 1000), f_mod=4, depth=1))
fig, playhead = show(sound, fmax=2000, win_dur=50e-3)

# %% [markdown]
# ## Random tone sequences
#
# Sequences of short tones at random frequencies, several at once, are raw material for
# experiments on auditory streaming and on informational masking. Here the frequencies are drawn
# uniformly on the ERB-number scale, which spaces them evenly along the cochlea rather than in
# hertz.

# %%
rng = np.random.default_rng(0)


def tone_sequence(freqs, tone_dur, gap_dur):
    """Tones at `freqs`, each with 10 ms ramps and a random starting phase, separated by gaps."""
    parts = [so.silence(gap_dur, FS)]
    for f in freqs:
        tone = so.pure_tone(tone_dur, FS, f, phase=rng.uniform(-np.pi, np.pi)).ramp(10e-3)
        parts += [tone, so.silence(gap_dur, FS)]
    return so.concat(parts)


# %% [about]
# Three concurrent streams of eight 200 ms tones, each stream at its own rhythm, with
# frequencies drawn between 200 and 4000 Hz on the ERB-number scale.

# %% [demo s1] Three random streams
erb_lo, erb_hi = so.freq_to_erb([200, 4000])
streams = [
    tone_sequence(so.erb_to_freq(rng.uniform(erb_lo, erb_hi, 8)), tone_dur=0.2, gap_dur=gap)
    for gap in (0.05, 0.1, 0.15)
]
sound = finish(sum(so.match_lengths(streams)))
fig, playhead = show(sound, fmax=5000, win_dur=20e-3)

# %% [markdown]
# ## Band-limited waveforms
#
# A square wave or a sawtooth has harmonics up to infinity. Sampled, those above the Nyquist
# frequency (half the sampling rate) fold back to frequencies below it, where they are aliases
# unrelated to the pitch. sonore's `so.square_wave`, `so.sawtooth_wave` and `so.pulse_train` are
# band-limited unless asked otherwise: each is a sum of harmonics, and each harmonic fades out as
# it nears `f_max` (by default 0.45 of the sampling rate). The difference is easiest to hear on a
# glide. A sawtooth rising four octaves, from 110 to 1760 Hz at a 16 kHz sampling rate, has
# {{ int(8000 // 110) }} harmonics below the 8 kHz Nyquist frequency at the start and
# {{ int(8000 // 1760) }} at the end. Band-limited, its harmonics leave one by
# one as they rise. Computed sample by sample from the running phase, every harmonic that crosses
# Nyquist folds back as a tone that falls while the pitch rises.

# %%
glide_fs, glide_dur = 16000, 4.0
glide_times = np.linspace(0, glide_dur, 401)
glide_f0 = 110 * 2 ** (4 * glide_times / glide_dur)  # four octaves, equal steps per second


# %% [about]
# Band-limited: `so.sawtooth_wave` on the F0 contour, given as (times, values).

# %% [demo bw1] A band-limited glide
sound = finish(so.sawtooth_wave(glide_dur, glide_fs, (glide_times, glide_f0)))
fig, playhead = show(sound, fmax=8000, win_dur=25e-3)

# %% [about]
# Naive: `scipy.signal.sawtooth` of the running phase. The aliases are the lines that slope
# down, heard as a whistle falling against the rising buzz.

# %% [demo bw2] A naive glide, aliased
n_samples = int(round(glide_dur * glide_fs))
f0_per_sample = np.interp(np.arange(n_samples) / glide_fs, glide_times, glide_f0)
running_phase = 2 * np.pi * np.cumsum(f0_per_sample) / glide_fs
sound = finish(so.Sound(sawtooth(running_phase), glide_fs))
fig, playhead = show(sound, fmax=8000, win_dur=25e-3)

# %% [markdown]
# ## References
#
# - Byrne et al. (1994). An international comparison of long-term average speech spectra.
#   *J. Acoust. Soc. Am.* 96(4), 2108–2120.
#   [doi:10.1121/1.410152](https://doi.org/10.1121/1.410152).
#   [`spectra.long_term_spectrum`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py#L172)
# - Glasberg & Moore (1990). Derivation of auditory filter shapes from notched-noise data.
#   *Hearing Research* 47(1–2), 103–138.
#   [doi:10.1016/0378-5955(90)90170-T](https://doi.org/10.1016/0378-5955(90)90170-T).
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentences, by speakers bdl and rms.
# - Plomp & Levelt (1965). Tonal consonance and critical bandwidth. *J. Acoust. Soc. Am.* 38(4),
#   548–560. [doi:10.1121/1.1909741](https://doi.org/10.1121/1.1909741).
