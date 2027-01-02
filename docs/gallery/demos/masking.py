"""Levels and masking: sonore's reproductions of the classic demonstrations of level and masking.

This script is the gallery page https://choyun1.github.io/sonore/gallery/masking.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/demos/masking.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Levels and masking: reproducing Houtsma, Rossing & Wagenaars
#
# The sounds on this page are sonore's reproductions of demonstrations from the Acoustical Society
# of America's *Auditory Demonstrations* (Houtsma, Rossing & Wagenaars, 1987), the compact disc
# made at the Institute for Perception Research (IPO) in Eindhoven. The demonstrations, their
# design, and what they show are their authors' work. Their booklet is published by the Eindhoven
# University of Technology
# ([TU/e](https://research.tue.nl/en/publications/auditory-demonstrations)).
#
# One sound can hide, or *mask*, another. A tone can be lost in noise or behind a louder tone, and
# it can even be masked by a noise that comes just before or just after it. How much is masked
# depends on how close the two sounds are in frequency and in time, and the demonstrations use
# this to measure the ear's frequency bands (the *critical bands*) and how long the ear takes to
# integrate sound. Most of them are *staircases*, in which a sound repeats in steps that get
# quieter against a masker that stays the same, and the listener counts the steps they can hear.
# Because the masker is part of the same sound, the count depends on the level of each step
# relative to the masker and not on the playback volume. The page starts with the decibel itself,
# using noise stepped down by 3 dB and by 1 dB, and ends with distortion, which adds frequencies
# that the sound did not have. The [Tones and noises](classic.html) page has the generators on
# their own, and the [Continuity and capture](continuity.html) page has the pulsation threshold
# (Demonstration 11).
#
# The page tests whether sonore's generators can rebuild each stimulus from the description in the
# booklet. Each example names the demonstration it reproduces, gives the frequencies, levels, and
# timing it was built from, and says where it departs from the booklet, for example where the
# booklet leaves a value open, such as the level of a staircase against its masker, or where a
# staircase that the disc plays twice is played once. Each example begins with what to listen for,
# which is what the booklet reports that listeners hear. Nothing on this page measures what a
# listener hears. The script `tools/check_classic_demos.py` measures 35 of the page's numbers
# (frequencies, timing, relative levels, and step sizes) in the sound files and compares them with
# the booklet values the page states.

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
# Levels on this page are in dB relative to a pure tone at RMS 1, which is how `so.pure_tone`
# makes it. `so.gaussian_noise` also makes its noise at RMS 1, so `noise` sets a band's RMS from
# there. `spectrum_noise` instead sets a band's RMS from its *spectrum level*, the power in each 1
# Hz of the band, so that a band B Hz wide at spectrum level N dB has an RMS of N + 10 log10(B)
# dB. The examples of one demonstration are scaled together by `finish_together`, so that steps at
# the same level in two of them play at the same level. The sample rate is 22.05 kHz, so the
# widest noise reaches 11 kHz.

# %%
FS = 22050
BROADBAND = (20, 10000)  # the page's broadband noise


def envelope(n, rise, decay):
    """Linear rise and decay ramps, in seconds, over `n` samples."""
    i = np.arange(n)
    return np.clip(np.minimum(i / max(rise * FS, 1), (n - 1 - i) / max(decay * FS, 1)), 0, 1)


def ramped(snd, ramp=10e-3):
    """`snd` with linear ramps at both ends."""
    return so.Sound(envelope(snd.n_samples, ramp, ramp) * snd.data[:, 0], FS)


def tone(freq, dur, level_db=0.0, ramp=10e-3):
    """A sine tone at `level_db` dB re RMS 1, `dur` seconds long including linear ramps."""
    return ramped(so.pure_tone(dur, FS, freq, phase=-np.pi / 2), ramp).gain_db(level_db)


def noise(dur, band, level_db, rng, ramp=10e-3):
    """Gaussian noise in `band` (Hz, brick-wall) at an RMS of `level_db` dB re a pure tone's."""
    snd = so.gaussian_noise(dur, FS, band=band, rng=rng).gain_db(level_db)
    return ramped(snd, ramp)


def spectrum_noise(dur, band, spectrum_db, rng, ramp=10e-3):
    """Gaussian noise in `band` at a spectrum level of `spectrum_db` dB per Hz."""
    return noise(dur, band, spectrum_db + 10 * np.log10(band[1] - band[0]), rng, ramp)


def place(events, dur=None):
    """Sounds added at their onset times: `events` is a list of (onset in seconds, Sound)."""
    end = max(onset + snd.duration for onset, snd in events)
    out = np.zeros((round((dur or end) * FS), 1))
    for onset, snd in events:
        i = round(onset * FS)
        out[i : i + snd.n_samples] += snd.data[: len(out) - i]
    return so.Sound(out, FS)


def finish_together(sounds):
    """Sounds scaled by one gain, as `finish` would scale the loudest of them, so their levels
    keep their relation from one sound to the next."""
    loudest = max(sounds, key=lambda snd: snd.rms)
    gain = 0.1 / loudest.rms
    gain = min(gain, 0.95 / max(snd.peak for snd in sounds))
    return [(snd * gain).ramp(5e-3) for snd in sounds]


def show(snd, fmin=50, fmax=11000, log=True, win=30e-3):
    """A spectrogram, on a log frequency axis unless `log` is False. Returns the figure and the
    panels the playhead follows."""
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    stft = so.STFT(snd, win_dur=win, hop_dur=5e-3)
    step = stft.f[1] - stft.f[0]
    keep = (stft.f >= fmin - step) & (stft.f <= fmax + step)  # one bin past each edge
    top = stft.db[:, keep].max()
    ax.pcolormesh(stft.t, stft.f[keep], stft.db[0][keep], vmin=top - 70, vmax=top, cmap="magma")
    if log:
        so.plotting.log_frequency_axis(ax)
    ax.set(ylim=(fmin, fmax), ylabel="Frequency [Hz]", title=f"Spectrogram (Hann {win * 1000:g} ms)")
    ax.set(xlabel="Time [s]", xlim=(0, snd.duration))
    return fig, [ax]


# %% [markdown]
# ## Decibels and filtered noise
#
# The decibel measures a ratio. A step of 6 dB halves the amplitude, and a step of 3 dB halves the
# power. The first examples give a sense of how large these steps sound, and the later ones pass
# noise through filters.

# %% [aside] Which decibel?
# A decibel value is always relative to something, and the letters after it say what. dB SPL (sound
# pressure level) is relative to 20 µPa, close to the quietest 1 kHz tone a young listener can hear.
# dB HL (hearing level), used on audiograms, is relative to the average threshold of young listeners
# with normal hearing at each frequency, so 0 dB HL is a different sound pressure level at each
# frequency. dB SL (sensation level) is relative to one listener's own threshold for the sound in
# question. A web page cannot know how loud a reader's headphones are, so the levels on this page
# are relative to the gallery's playback level, and only the differences between them are fixed.

# %% [about]
# **Listen for** a noise getting quieter in thirteen steps of 3 dB each, over about 8 s, and
# notice how large one step is. The booklet offers these steps to give a feeling for the decibel
# scale, and each 3 dB step halves the power.
#
# This is the first part of Houtsma, Rossing & Wagenaars's Demonstration 4, in which broadband
# noise is reduced in steps of 3 dB, as in the booklet. The booklet has 15 steps, and this
# reproduction has 13. Our other choices are noise from 20 Hz to 10 kHz, bursts of 0.4 s with 10
# ms ramps, one every 0.6 s, and a first burst 10 dB below the page's usual playback level. The
# disc also has 10 steps of 6 dB, which are left out here to keep the page shorter.

# %%
decibel_rng = np.random.default_rng(4)


def decibel_steps(step_db, n):
    """`n` bursts of broadband noise, each `step_db` dB below the one before."""
    return place([(0.6 * k, noise(0.4, BROADBAND, -step_db * k, decibel_rng)) for k in range(n)])


decibel_sounds = [snd.gain_db(-10) for snd in finish_together([decibel_steps(3, 13), decibel_steps(1, 13)])]

# %% [demo lm1] Noise in steps of 3 dB
sound = decibel_sounds[0]
fig, playhead = show(sound)

# %% [about]
# **Listen for** thirteen steps of 1 dB each, close to the smallest change in level that can be
# heard.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 4, with broadband noise reduced
# in steps of 1 dB. The booklet has 20 steps, and this reproduction has 13. The other choices are
# as before, and the first burst is at the same level as in the 3 dB steps.

# %% [demo lm1b] Noise in steps of 1 dB
sound = decibel_sounds[1]
fig, playhead = show(sound)

# %% [about]
# **Listen for** one sentence at three distances from a microphone, 25, 50, and 100 cm. Each
# doubling of the distance lowers the level by 6 dB. The booklet says this holds in a room without
# echoes, and that in an ordinary room the reflections keep the level from falling that fast.
#
# This is the second part of Houtsma, Rossing & Wagenaars's Demonstration 4. The disc has a voice
# recorded at 25, 50, 100, and 200 cm in an anechoic room. This reproduction uses a stand-in, a
# recorded sentence by a male talker from the CMU ARCTIC recordings, scaled by the inverse-square
# law with `so.distance_gain_db` by 0, -6, and -12 dB, which changes the level and nothing else.
# Using three of the four distances and 0.6 s between the sentences are our choices.

# %% [demo lm1c] A voice at three distances
speech = so.load(fetch("docs/speech/rms_arctic_a0132.flac")).resample(FS)
gains = so.distance_gain_db(np.array([0.25, 0.5, 1.0]), ref=0.25)
step = speech.duration + 0.6
sound = finish(place([(step * k, speech.gain_db(g)) for k, g in enumerate(gains)]))
fig, playhead = show(sound, fmax=8000)

# %% [about]
# **Listen for** a noise losing its high frequencies. White noise plays first, and then the same
# noise through low-pass filters with cutoffs at 10, 4, 2, 1, and 0.5 kHz.
#
# This is the first part of Houtsma, Rossing & Wagenaars's Demonstration 5, with the booklet's
# cutoff frequencies. The booklet does not give the filters' slopes. Ours are brick-wall filters,
# because the noise is made only within its band. Each band keeps the white noise's spectrum
# level, as a filter would, so a narrower band is quieter. Each band plays for 1 s, with 0.3 s
# between bands, and these timings are ours.

# %%
filter_rng = np.random.default_rng(5)
FULL = (0, FS / 2)


def white_through(bands):
    """White noise, then the same spectrum level in each band of `bands` in turn."""
    level = -10 * np.log10(FULL[1])  # the spectrum level of white noise at RMS 1
    parts = [spectrum_noise(1.0, band, level, filter_rng) for band in [FULL, *bands]]
    return place([(1.3 * k, part) for k, part in enumerate(parts)])


def third_octave(center):
    """The band one third of an octave wide around `center`."""
    return (center * 2 ** (-1 / 6), center * 2 ** (1 / 6))


filter_sounds = finish_together(
    [
        white_through([(0, cutoff) for cutoff in (10000, 4000, 2000, 1000, 500)]),
        white_through([(cutoff, FULL[1]) for cutoff in (500, 1000, 2000, 4000, 10000)]),
        white_through([third_octave(center) for center in (500, 1000, 2000, 4000, 8000)]),
    ]
)

# %% [demo lm2] Noise through low-pass filters
sound = filter_sounds[0]
fig, playhead = show(sound)

# %% [about]
# **Listen for** the opposite change. White noise plays first, and then high-pass filters with
# cutoffs at 0.5, 1, 2, 4, and 10 kHz leave less and less of the top of the spectrum.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 5, with the booklet's cutoffs and
# our choices as before. At this page's sample rate the noise stops at 11 kHz, so the last band
# runs from 10 to 11 kHz.

# %% [demo lm2b] Noise through high-pass filters
sound = filter_sounds[1]
fig, playhead = show(sound)

# %% [about]
# **Listen for** white noise, and then noise bands one third of an octave wide, centered at 0.5,
# 1, 2, 4, and 8 kHz, each higher in pitch than the one before.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 5, with the booklet's center
# frequencies and our choices as before. Each band spans 2^(-1/6) to 2^(1/6) times its center.

# %% [demo lm2c] Third-octave bands of noise
sound = filter_sounds[2]
fig, playhead = show(sound)

# %% [about]
# **Listen for** white noise, then pink noise, then brown noise, all with the same power. White
# noise has the same power in every hertz, so most of its power is at high frequencies. Pink noise
# has the same power in every octave, and the booklet's figures show it falling 3 dB per octave
# relative to white noise. Brown noise falls 6 dB per octave, because its power goes as 1/f^2, and
# it sounds deeper still.
#
# This is the last part of Houtsma, Rossing & Wagenaars's Demonstration 5. As in the booklet,
# white and pink noise have the same power from 50 Hz to 10 kHz. The brown noise is our addition,
# for comparison. All three are made only in that band, the pink and brown noise by
# `so.gaussian_noise(tilt=-3)` and `tilt=-6`, and each plays for 1.5 s with 0.5 s between them.
# These choices are ours.

# %% [demo lm2d] White, pink and brown noise
colors = [
    ramped(so.gaussian_noise(1.5, FS, band=(50, 10000), tilt=tilt, rng=filter_rng)) for tilt in (0, -3, -6)
]
sound = finish(place([(2.0 * k, color) for k, color in enumerate(colors)]))
fig, playhead = show(sound)

# %% [markdown]
# ## Critical bands
#
# The ear analyzes sound in overlapping frequency bands, the critical bands. The booklet reports
# that noise masks a tone only through the band around the tone, and that a noise band sounds
# louder once it spreads over more than one critical band.

# %% [about]
# **Listen for** a 2000 Hz tone, alone, in ten steps, each 5 dB quieter than the one before. Count
# the steps, because the next four examples play the same staircase in noise.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 2, which follows Fletcher (1940).
# As in the booklet, the 2000 Hz tone plays in 10 decreasing steps of 5 dB. Our choices are tone
# bursts of 0.3 s with 10 ms ramps, one every 0.5 s, and one pass where the disc plays two.

# %%
band_rng = np.random.default_rng(2)
NOISE_SPECTRUM_DB = -50  # the noise's spectrum level, dB per Hz re the first tone step


def tone_staircase():
    """The 2000 Hz tone in 10 steps of 5 dB, starting at RMS 1."""
    return place([(0.25 + 0.5 * k, tone(2000, 0.3, -5 * k)) for k in range(10)], dur=5.25)


def in_noise(band):
    """The staircase in noise over `band` at the page's spectrum level."""
    return place([(0, tone_staircase()), (0, spectrum_noise(5.25, band, NOISE_SPECTRUM_DB, band_rng))])


critical_sounds = finish_together(
    [tone_staircase()] + [in_noise(band) for band in (BROADBAND, (1500, 2500), (1875, 2125), (1995, 2005))]
)

# %% [demo lm3] A tone staircase alone
sound = critical_sounds[0]
fig, playhead = show(sound, fmin=500, fmax=8000)

# %% [about]
# **Listen for** the staircase in broadband noise, and count how many steps you hear now. The
# noise masks the quieter steps.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 2 with broadband noise. The booklet does
# not give the levels. Here the noise runs from 20 Hz to 10 kHz at a spectrum level 50 dB below
# the first step of the tone, so that the last step is 5 dB above the noise's spectrum level.
# These values are ours.

# %% [demo lm3b] The staircase in broadband noise
sound = critical_sounds[1]
fig, playhead = show(sound, fmin=500, fmax=8000)

# %% [about]
# **Listen for** the staircase in noise only 1000 Hz wide, centered on the tone. The noise is
# much quieter, since it has the same spectrum level over a narrower band.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 2 with noise 1000 Hz wide at the same
# spectrum level, as in the booklet. The band, from 1500 to 2500 Hz, is our choice.

# %% [demo lm3c] The staircase in noise 1000 Hz wide
sound = critical_sounds[2]
fig, playhead = show(sound, fmin=500, fmax=8000)

# %% [about]
# **Listen for** the staircase in noise 250 Hz wide. The booklet gives the critical band at
# 2000 Hz as about 280 Hz, and expects more steps to be heard once the noise is narrower than
# that.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 2 with a bandwidth of 250 Hz. The band,
# from 1875 to 2125 Hz, is our choice.

# %% [demo lm3d] The staircase in noise 250 Hz wide
sound = critical_sounds[3]
fig, playhead = show(sound, fmin=500, fmax=8000)

# %% [about]
# **Listen for** the staircase in noise only 10 Hz wide. The noise is heard as a wavering tone of
# its own.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 2 with a bandwidth of 10 Hz. The band, from
# 1995 to 2005 Hz, is our choice.

# %% [demo lm3e] The staircase in noise 10 Hz wide
sound = critical_sounds[4]
fig, playhead = show(sound, fmin=500, fmax=8000)

# %% [about]
# **Listen for** eight pairs of noise bands. In each pair a reference band comes first, followed
# by a test band with the same power that is wider each time. Compare their loudness. The booklet
# says the test band begins to sound louder once it is wider than a critical band.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 3. As in the booklet, the reference
# is a noise band centered on 1000 Hz, running from 930 to 1075 Hz, and the first test band is the
# same. The booklet calls this band 1.5% wide, but it is 145 Hz wide, about 15% of its center
# frequency, and the booklet then widens the test band in 7 steps of 15%. Several choices are
# ours. The test bands are 1 to 8 times 145 Hz wide, centered on 1000 Hz on a log scale like the
# reference, and all have the same RMS. Each band lasts 0.5 s with 10 ms ramps. There is 0.2 s
# between the two bands of a pair and 0.6 s between pairs, and the series plays once where the
# disc plays it twice.

# %% [demo lm4] Noise bands of growing width at one power
loudness_rng = np.random.default_rng(3)


def centered_band(width, center=1000.0):
    """The band `width` Hz wide whose edges have `center` as their geometric mean."""
    low = (-width + np.sqrt(width**2 + 4 * center**2)) / 2
    return (low, low + width)


reference = (930, 1075)
pairs = []
for k in range(1, 9):
    onset = 0.2 + 1.8 * (k - 1)
    pairs.append((onset, noise(0.5, reference, 0, loudness_rng)))
    pairs.append((onset + 0.7, noise(0.5, centered_band(145 * k), 0, loudness_rng)))
sound = finish(place(pairs))
fig, playhead = show(sound, fmin=200, fmax=5000)

# %% [markdown]
# ## Masking in time
#
# The booklet reports that a brief sound is harder to hear than a long one at the same level. It
# also reports that a tone can be masked by a noise that is not playing at the same time, if the
# noise ends just before the tone or begins just after it.

# %% [about]
# **Listen for** noise bursts 300 ms long, in eight steps that get quieter, in a steady background
# noise. Count the steps you can hear. The next examples make the bursts shorter.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 8. As in the booklet, broadband
# noise bursts play at 8 decreasing levels, 0, -16, -20, -24, -28, -32, -36, and -40 dB, in a
# broadband masking noise. The booklet does not give the level of the masker. Here it is 45 dB
# below the first step, and both noises run from 20 Hz to 10 kHz. The disc has bursts of 1000,
# 300, 100, 30, 10, 3, and 1 ms, and this reproduction keeps 300, 30, and 3 ms, a factor of ten
# apart. Our other choices are a burst every 0.6 s for the 300 ms bursts and every 0.4 s for the
# others, ramps of 0.5 ms, and one pass where the disc plays two.

# %%
integration_rng = np.random.default_rng(8)
BURST_LEVELS = [0, -16, -20, -24, -28, -32, -36, -40]
MASKER_DB = -45


def burst_staircase(burst):
    """Broadband noise bursts `burst` seconds long at the booklet's 8 levels, in the masker."""
    period = burst + 0.3 if burst >= 0.1 else 0.4
    bursts = [
        (0.5 + period * k, noise(burst, BROADBAND, level, integration_rng, ramp=0.5e-3))
        for k, level in enumerate(BURST_LEVELS)
    ]
    dur = 0.5 + 8 * period + 0.3
    masker = noise(dur, BROADBAND, MASKER_DB, integration_rng, ramp=20e-3)
    return place([(0, place(bursts, dur)), (0, masker)])


DURATIONS = [0.3, 0.03, 0.003]
integration_sounds = finish_together([burst_staircase(burst) for burst in DURATIONS])

# %% [demo lm5] Noise bursts of 300 ms in noise
sound = integration_sounds[0]
fig, playhead = show(sound)

# %% [about]
# **Listen for** bursts of 30 ms at the same levels. The booklet says that hearing averages energy
# over about 200 ms, so bursts shorter than that sound softer at the same level, and fewer steps
# are heard.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 8 with bursts of 30 ms, and our other
# choices as before.

# %% [demo lm5b] Bursts of 30 ms
sound = integration_sounds[1]
fig, playhead = show(sound)

# %% [about]
# **Listen for** bursts of 3 ms, short enough to sound like clicks.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 8 with bursts of 3 ms, and our other
# choices as before.

# %% [demo lm5c] Bursts of 3 ms
sound = integration_sounds[2]
fig, playhead = show(sound)

# %% [about]
# **Listen for** a brief 2000 Hz tone, alone, in ten steps, each 4 dB quieter. The next three
# examples put a noise just after the tone or just before it.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 10. As in the booklet, 10 ms bursts
# of a 2000 Hz tone play in 10 decreasing steps of 4 dB. Our choices are 2 ms ramps within the 10
# ms and one burst every 0.6 s.

# %%
temporal_rng = np.random.default_rng(10)
SIGNAL_LEVELS = [-4 * k for k in range(10)]


def blip(level_db):
    """The 10 ms signal: a 2000 Hz tone with 2 ms ramps."""
    return tone(2000, 0.01, level_db, ramp=2e-3)


def masker_burst():
    """The 250 ms noise burst from 1900 to 2100 Hz, at RMS 1."""
    return noise(0.25, (1900, 2100), 0, temporal_rng, ramp=2e-3)


def masked_staircase(gap, before):
    """Each step: the signal and the noise `gap` seconds apart, the noise after the signal
    (backward masking) or `before` it (forward masking)."""
    events = []
    for k, level in enumerate(SIGNAL_LEVELS):
        onset = 0.2 + 0.6 * k
        if before:
            events += [(onset, masker_burst()), (onset + 0.25 + gap, blip(level))]
        else:
            events += [(onset, blip(level)), (onset + 0.01 + gap, masker_burst())]
    return place(events, dur=6.2)


alone = place([(0.2 + 0.6 * k, blip(level)) for k, level in enumerate(SIGNAL_LEVELS)], dur=6.2)
temporal_sounds = finish_together(
    [
        alone,
        masked_staircase(0.02, before=False),
        masked_staircase(0.02, before=True),
        masked_staircase(0.1, before=True),
    ]
)

# %% [demo lm6] A brief tone staircase alone
sound = temporal_sounds[0]
fig, playhead = show(sound, fmin=200, fmax=8000, win=5e-3)

# %% [about]
# **Listen for** the brief tone followed after 20 ms by a burst of noise. Count the steps in
# which you hear the tone before the noise. The booklet reports that a noise can mask a tone
# that ends up to 10 ms before it begins.
#
# This is the backward masking part of Houtsma, Rossing & Wagenaars's Demonstration 10. As in the
# booklet, the signal is followed, after a gap of 20 ms, by a 250 ms noise burst from 1900 to 2100
# Hz. The booklet does not give the level of the noise relative to the signal. Here the first step
# of the tone is at the noise's RMS. The disc has gaps of 100, 20, and 0 ms in each direction and
# plays the noise alone between steps. This reproduction keeps three of the six gaps and leaves
# out the noise alone, to keep the page shorter. Our other choices are a step every 0.6 s and one
# pass where the disc plays two.

# %% [demo lm6b] Noise 20 ms after the tone
sound = temporal_sounds[1]
fig, playhead = show(sound, fmin=200, fmax=8000, win=5e-3)

# %% [about]
# **Listen for** the noise first and the brief tone 20 ms after the noise ends. Count the steps in
# which you hear the tone after the noise, and compare the count with the one just before.
#
# This is the forward masking part of Houtsma, Rossing & Wagenaars's Demonstration 10, with a gap
# of 20 ms. The booklet reports forward masking up to about 20 or 30 ms after the masker ends. Our
# choices are as before.

# %% [demo lm6c] The tone 20 ms after the noise
sound = temporal_sounds[2]
fig, playhead = show(sound, fmin=200, fmax=8000, win=5e-3)

# %% [about]
# **Listen for** the tone 100 ms after the noise, which is beyond the reach of forward masking.
#
# This is the forward masking part of Houtsma, Rossing & Wagenaars's Demonstration 10, with a gap
# of 100 ms, and our choices as before.

# %% [demo lm6d] The tone 100 ms after the noise
sound = temporal_sounds[3]
fig, playhead = show(sound, fmin=200, fmax=8000, win=5e-3)

# %% [markdown]
# ## Masking in frequency
#
# The booklet reports that a tone masks tones above it in frequency more than tones below it, and
# that masking can also shift the pitch of a tone it partly hides.

# %% [about]
# **Listen for** a steady pulsing 1200 Hz tone. On every other pulse a 2000 Hz tone joins it,
# quieter at each step. Count the steps in which you hear the higher tone. The booklet explains
# that a tone masks tones above it more than tones below it.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 9. As in the booklet, tones of 1200
# and 2000 Hz play in 200 ms bursts separated by 100 ms, with the test tone on every other pulse.
# The test tone decreases in 10 steps of 5 dB, except for the first step, which is 15 dB. The
# booklet does not give the level of the test tone relative to the masker. Here the first test
# pulse is at the masker's level, and the following ones are at -15, -20, and so on down to -55 dB.
# The 10 ms ramps are also ours.

# %%
TEST_LEVELS = [0] + [-15 - 5 * k for k in range(9)]


def pulsed(masker_freq, test_freq):
    """Masker pulses of 200 ms every 300 ms, the test tone added to every other one."""
    events = []
    for k, level in enumerate(TEST_LEVELS):
        events.append((0.6 * k, tone(masker_freq, 0.2)))
        events += [(0.6 * k + 0.3, tone(masker_freq, 0.2)), (0.6 * k + 0.3, tone(test_freq, 0.2, level))]
    return place(events)


asymmetry_sounds = finish_together([pulsed(1200, 2000), pulsed(2000, 1200)])

# %% [demo lm7] A low tone masking a high one
sound = asymmetry_sounds[0]
fig, playhead = show(sound, fmin=500, fmax=5000)

# %% [about]
# **Listen for** the same pattern with the roles swapped, a pulsing 2000 Hz tone with a 1200 Hz
# tone joining every other pulse. Compare the count with the last example.
#
# This is Houtsma, Rossing & Wagenaars's Demonstration 9 with the 2000 Hz masker and the 1200 Hz
# test tone, and our choices as before.

# %% [demo lm7b] A high tone masking a low one
sound = asymmetry_sounds[1]
fig, playhead = show(sound, fmin=500, fmax=5000)

# %% [about]
# **Listen for** a 1000 Hz tone in a noise below it, followed by the same tone alone, three times.
# Then the two tones play with no noise, twice. The booklet reports that the tone in the noise is
# slightly higher in pitch, and asks whether you agree. Without the noise the two tones are the
# same.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 14, which follows Terhardt & Fastl
# (1971). As in the booklet, a 1000 Hz tone of 500 ms, partly masked by noise low-pass filtered at
# 900 Hz, alternates with the same tone without noise. The booklet does not give the noise's level
# or timing. Here the noise runs from 20 to 900 Hz at an RMS 20 dB above the tone, from 0.1 s
# before the tone to 0.1 s after it. The tones are 0.4 s apart with 20 ms ramps. These values are
# ours.

# %% [demo lm8] Pitch in a noise below the tone
shift_rng = np.random.default_rng(14)
events = []
for k in range(5):
    onset = 1.8 * k
    if k < 3:
        events.append((onset, noise(0.7, (20, 900), 20, shift_rng, ramp=20e-3)))
    events += [(onset + 0.1, tone(1000, 0.5, ramp=20e-3)), (onset + 1.0, tone(1000, 0.5, ramp=20e-3))]
sound = finish(place(events))
fig, playhead = show(sound, fmin=100, fmax=4000)

# %% [about]
# **Listen for** pairs of tones at 200, 500, 1000, 3000, and 4000 Hz, in which the second tone is
# 30 dB louder than the first. Compare the pitch within each pair. The booklet reports that for
# most pairs a slight change of pitch is audible, and that the effect is small and varies from
# listener to listener.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 12. As in the booklet, tone bursts
# of 500 ms play at 200, 500, 1000, 3000, and 4000 Hz, with the second tone of each pair 30 dB
# above the first. The disc begins with a 200 Hz tone that the listener sets to be just audible,
# and plays the first tone of each pair 5 dB above it. A web page cannot set your playback level,
# so here the calibration tone is only a reference, 5 dB below the quieter tones. The booklet
# plays six pairs. Our choices are one pair at each of its five frequencies, 0.3 s between the
# tones of a pair, 2 s from one pair to the next, and 20 ms ramps.

# %% [demo lm9] Pitch at two levels
events = [(0, tone(200, 1.0, -35, ramp=20e-3))]
for k, freq in enumerate((200, 500, 1000, 3000, 4000)):
    onset = 1.5 + 2.0 * k
    events += [(onset, tone(freq, 0.5, -30, ramp=20e-3)), (onset + 0.8, tone(freq, 0.5, 0, ramp=20e-3))]
sound = finish(place(events))
fig, playhead = show(sound, fmin=100, fmax=8000)

# %% [markdown]
# ## Distortion
#
# Distortion in a system that the sound passes through adds frequencies that the sound did not
# have. It adds harmonics of each tone, and for two tones it also adds tones at sums and
# differences of their frequencies. The booklet notes that this demonstration repeats one by W. M.
# Hartmann on the Harvard demonstration tapes (1978).

# %% [about]
# **Listen for** a 440 Hz tone through a symmetric compressor, alternating with a pure tone at its
# third harmonic, 1320 Hz, which serves as a pointer. A symmetric compressor adds only odd
# harmonics, and the pointer is there to help you hear the third harmonic in the distorted tone.
#
# This is the first part of Houtsma, Rossing & Wagenaars's Demonstration 33. As in the booklet, a
# 440 Hz tone passes through a symmetric compressor and alternates with its third harmonic. The
# booklet does not describe the compressor. Ours is y = tanh(4x) / tanh(4) for a sine x of peak 1.
# Our other choices are the pointer at the level of the third harmonic in the distorted tone, 1 s
# for each sound, 0.3 s between them, two passes, and 20 ms ramps.


# %%
def compressor(x):
    """A symmetric compressor: an odd function, so it adds only odd harmonics."""
    return np.tanh(4 * x) / np.tanh(4)


def rectifier(x):
    """A half-wave rectifier, its mean removed: it adds even harmonics."""
    y = np.maximum(x, 0)
    return y - y.mean()


def sines(freqs, dur):
    """Sines at `freqs`, added and scaled to a peak of 1."""
    t = np.arange(round(dur * FS)) / FS
    x = sum(np.sin(2 * np.pi * f * t) for f in freqs)
    return x / np.max(np.abs(x))


def level_at(x, freq):
    """The RMS level in dB of the component of `x` at `freq` (a whole number of cycles in `x`)."""
    t = np.arange(len(x)) / FS
    amplitude = 2 * np.abs(np.mean(x * np.exp(-2j * np.pi * freq * t)))
    return 20 * np.log10(amplitude / np.sqrt(2))


def with_pointer(distorted, pointer_freq):
    """The distorted tone (at RMS 1) and a pure tone at the level of its `pointer_freq` component,
    alternating twice."""
    distorted = distorted / np.sqrt(np.mean(distorted**2))
    snd = ramped(so.Sound(distorted, FS), 20e-3)
    pointer = tone(pointer_freq, 1.0, level_at(distorted, pointer_freq), ramp=20e-3)
    return place([(0, snd), (1.3, pointer), (2.6, snd), (3.9, pointer)])


# %% [demo lm10] A tone through a compressor
sound = finish(with_pointer(compressor(sines([440], 1.0)), 1320))
fig, playhead = show(sound, fmin=200, fmax=8000)

# %% [about]
# **Listen for** a 440 Hz tone through a half-wave rectifier, which keeps only its positive
# half-cycles, alternating with a pointer at its second harmonic, 880 Hz. The rectifier is not
# symmetric, and the booklet says it adds strong even harmonics.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 33. As in the booklet, a 440 Hz
# tone passes through a half-wave rectifier and alternates with its second harmonic. Our choices
# are as before.

# %% [demo lm10b] A tone through a rectifier
sound = finish(with_pointer(rectifier(sines([440], 1.0)), 880))
fig, playhead = show(sound, fmin=200, fmax=8000)

# %% [about]
# **Listen for** two tones, 700 and 1000 Hz, through the symmetric compressor, alternating with a
# pointer at 400 Hz, the cubic difference tone 2 x 700 - 1000. Try to hear the low tone in the
# distorted pair.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 33. As in the booklet, tones of
# 700 and 1000 Hz pass through a symmetric compressor and alternate with a 400 Hz pointer. Our
# choices are as before, with the two tones at equal amplitudes and their sum scaled to a peak of
# 1 before the compressor.

# %% [demo lm10c] Two tones through a compressor
sound = finish(with_pointer(compressor(sines([700, 1000], 1.0)), 400))
fig, playhead = show(sound, fmin=200, fmax=8000)

# %% [about]
# **Listen for** a 440 Hz tone and its second harmonic, with the phase of the harmonic moving
# slowly from -90 to +90 degrees. The booklet says the ear is rather insensitive to the phases
# of low harmonics, so the tone should change little.
#
# This is the last part of Houtsma, Rossing & Wagenaars's Demonstration 33. As in the booklet, a
# 440 Hz tone is added to its 880 Hz second harmonic, with the phase of the harmonic varying from
# -90 to +90 degrees. Our choices are equal amplitudes, a phase that moves at a steady rate over 5
# s (which shifts the harmonic's frequency by 1/10 Hz), and 20 ms ramps.


# %%
def phase_sweep(dur=5.0):
    """440 Hz plus 880 Hz, the phase of the 880 Hz going from -90 to +90 degrees over `dur`."""
    t = np.arange(round(dur * FS)) / FS
    phase = np.pi * (t / dur - 0.5)
    return np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 880 * t + phase)


sweep = phase_sweep()

# %% [demo lm10d] The phase of a harmonic moving
sound = finish(ramped(so.Sound(sweep, FS), 20e-3))
fig, playhead = show(sound, fmin=200, fmax=8000)

# %% [about]
# **Listen for** the same tone and harmonic through a square law. This time the booklet says that
# the quality of the tone changes as the phase moves. The distortion adds a component at 440 Hz
# (880 - 440), and the sum of this component and the 440 Hz tone depends on the phase.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 33, with the same tones passed
# through a square-law device, as in the booklet. The booklet does not describe the device. Ours
# is y = x + x^2 / 2 for the sum x of the two sines, with its mean removed.

# %% [demo lm10e] The phase moving through a square law
squared = sweep + sweep**2 / 2
sound = finish(ramped(so.Sound(squared - squared.mean(), FS), 20e-3))
fig, playhead = show(sound, fmin=200, fmax=8000)

# %% [markdown]
# ## References
#
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Fletcher (1940). Auditory patterns. *Rev. Mod. Phys.* 12(1), 47–65.
#   [doi:10.1103/RevModPhys.12.47](https://doi.org/10.1103/RevModPhys.12.47).
# - Terhardt & Fastl (1971). Zum Einfluß von Störtönen und Störgeräuschen auf die Tonhöhe von
#   Sinustönen. *Acustica* 25, 53–61 (as the booklet cites it; it has no DOI).
#
# The papers were checked for their publication details only; the parameters on this page come
# from the booklet, and those marked as ours are choices made for this page.
