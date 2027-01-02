"""Two ears: sonore's reproductions of the classic demonstrations of hearing with two ears.

This script is the gallery page https://choyun1.github.io/sonore/gallery/twoears.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/demos/twoears.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Two ears: reproducing Houtsma, Rossing & Wagenaars and Bregman & Ahad
#
# The sounds on this page are sonore's reproductions of published demonstrations. Most come from
# the Acoustical Society of America's *Auditory Demonstrations* (Houtsma, Rossing & Wagenaars,
# 1987), the compact disc made at the Institute for Perception Research (IPO) in Eindhoven, whose
# booklet is published by the Eindhoven University of Technology
# ([TU/e](https://research.tue.nl/en/publications/auditory-demonstrations)). The last one comes
# from Albert Bregman and Pierre Ahad's *Demonstrations of Auditory Scene Analysis* (1996), whose
# recordings and booklet Bregman's laboratory publishes
# ([McGill](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm)). The
# demonstrations, their design, and what they show are their authors' work, and the original
# recordings are the ones to listen to.
#
# With two ears, the brain compares what each ear receives. A sound from one side reaches the
# nearer ear a fraction of a millisecond earlier, and louder, so the differences in time and in
# level between the ears tell where the sound is. The same comparison helps a listener hear a tone
# in noise when the tone and the noise differ between the ears, and it helps decide whether what
# the two ears hear is one sound or two. Each ear receives its own signal on this page, so
# **listen over headphones**. Over loudspeakers both ears hear both channels, and most of these
# effects fade. The [Binaural cues](binaural.html) page has Demonstration 36, binaural beats
# ([b4](binaural.html#d-b4)), and sounds moved by timing alone ([Timing
# alone](binaural.html#h-timing-alone)). The [Rooms](reverb.html) page has echoes and a reversed
# room ([18](reverb.html#d-18)), which relate to Demonstration 35.
#
# The page tests whether sonore's generators can rebuild each stimulus from the description in its
# booklet. Each example names the demonstration it reproduces, gives the frequencies, levels, and
# timing it was built from, and says where it departs from the booklet, for example where the
# booklet leaves a value open, such as the level of a masker, or where its numbers do not agree
# with each other. Each example begins with what to listen for, which is what the booklet reports
# that listeners hear. Nothing on this page measures what a listener hears. The script
# `tools/check_classic_demos.py` measures 21 of the page's numbers (frequencies, timing, relative
# levels, interaural phase, and correlation) in the sound files and compares them with the booklet
# values the page states.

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
# Every sound here has two channels, with the left ear first. Levels are in dB relative to a pure
# tone at RMS 1, which is how `so.pure_tone` makes it, and `so.gaussian_noise` also makes its
# noise at RMS 1. The examples of one demonstration are scaled together by `finish_together`, so
# that steps at the same level in two of them play at the same level. There are two kinds of
# figure. One shows a spectrogram for each ear. The other shows the waveforms together with the
# interaural cues that `so.interaural_cues` measures from them in short windows, which are the
# time difference (ITD, positive when the right ear leads), the level difference (ILD, positive
# when the right ear is louder) and the correlation between the ears. The sample rate is 44.1 kHz,
# so that delays between the ears can be set finely.

# %%
FS = 44100


def envelope(n, ramp):
    """Linear ramps of `ramp` seconds at both ends of `n` samples."""
    i = np.arange(n)
    return np.clip(np.minimum(i, n - 1 - i) / max(ramp * FS, 1), 0, 1)


def sine(freq, dur, phase=0.0, ramp=10e-3):
    """A sine at RMS 1, `dur` seconds long including linear ramps, starting at `phase` radians."""
    t = np.arange(round(dur * FS)) / FS
    return envelope(len(t), ramp) * np.sqrt(2) * np.sin(2 * np.pi * freq * t + phase)


def ears(left, right):
    """A two-channel Sound from the left and right ears' samples."""
    return so.Sound(np.column_stack([left, right]), FS)


def place(events, dur=None):
    """Two-channel sounds added at their onset times: `events` is a list of (onset, Sound)."""
    end = max(onset + snd.duration for onset, snd in events)
    out = np.zeros((round((dur or end) * FS), 2))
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


def show_ears(snd, fmin=100, fmax=5000, win=30e-3):
    """A spectrogram of each ear on a log frequency axis. Returns the figure and the panels the
    playhead follows."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, layout="constrained")
    stft = so.STFT(snd, win_dur=win, hop_dur=5e-3)
    step = stft.f[1] - stft.f[0]
    keep = (stft.f >= fmin - step) & (stft.f <= fmax + step)
    top = stft.db[:, keep].max()
    for ch, ax in enumerate(axes):
        ax.pcolormesh(stft.t, stft.f[keep], stft.db[ch][keep], vmin=top - 70, vmax=top, cmap="magma")
        so.plotting.log_frequency_axis(ax)
        ear = ("left", "right")[ch]
        ax.set(
            ylim=(fmin, fmax),
            ylabel="Frequency [Hz]",
            title=f"Spectrogram (Hann {win * 1000:g} ms), {ear} ear",
        )
    axes[1].set(xlabel="Time [s]", xlim=(0, snd.duration))
    return fig, list(axes)


def show_cues(snd, win=10e-3, max_itd=1e-3, show="both"):
    """The two ears' waveforms, then the cues measured in windows of `win` seconds: the ITD and
    ILD and the correlation between the ears (`show` "both"), the ILD and the correlation ("ild"),
    the correlation alone ("corr"), or the ITD alone ("itd", for clicks, whose windows hold too
    little for a correlation). Returns the figure and the panels the playhead follows."""
    rows = 2 if show in ("corr", "itd") else 3
    fig, axes = plt.subplots(rows, 1, figsize=(10, 2.2 * rows), sharex=True, layout="constrained")
    snd.plot(axes[0], lw=0.4)
    axes[0].set_title("Waveform, left and right")
    cues = so.interaural_cues(snd, win_dur=win, max_itd=max_itd)
    if show == "both":
        cues.plot(axes[1])
        axes[1].set_xlabel("")
    elif show == "itd":  # dots, since only the windows holding a click have a value
        axes[1].plot(cues.t, cues.itd * 1e6, ".", color="tab:purple")
        axes[1].set(ylabel="ITD [µs] (+ = right leads)", title="Interaural time difference")
        axes[1].set(xlabel="Time [s]", xlim=(0, snd.duration))
        axes[1].grid(ls=":")
        return fig, list(axes)
    elif show == "ild":
        axes[1].plot(cues.t, cues.ild, color="tab:green")
        axes[1].set(ylabel="ILD [dB] (+ = right louder)", title="Interaural level difference")
        axes[1].grid(ls=":")
    ax = axes[-1]
    ax.plot(cues.t, cues.corr0, color="tab:orange", lw=1, label="correlation at zero lag")
    ax.plot(cues.t, cues.iac, color="k", alpha=0.6, lw=1, label="coherence (peak over lags)")
    ax.axhline(0, color="k", alpha=0.25, lw=0.8)
    ax.set(ylim=(-1.05, 1.05), ylabel="Interaural corr.", xlabel="Time [s]", xlim=(0, snd.duration))
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(ls=":")
    return fig, list(axes)


# %% [markdown]
# ## Differences in time and level between the ears
#
# The booklet credits Lord Rayleigh (1907) with seeing that low sounds are located mainly by the
# difference in their time of arrival at the two ears, and high sounds mainly by the difference in
# their level, because the head casts a sound shadow only for wavelengths shorter than itself.

# %% [about]
# **Listen for** a 500 Hz tone jumping from one side of your head to the other. In every burst the
# two ears get the same tone, but its phase differs between them by 45 degrees, with the left ear
# ahead in one burst and the right ear ahead in the next.
#
# This is the first part of Houtsma, Rossing & Wagenaars's Demonstration 37. As in the booklet, a
# 500 Hz tone has interaural phases alternating between +45 and -45 degrees. At 500 Hz, 45 degrees
# is a time difference of 0.25 ms. The booklet gives this time difference as 14 ms at 500 Hz and
# 3.6 ms at 2000 Hz, but these figures do not follow from its own formula, which gives 0.25 and
# 0.0625 ms, and this reproduction follows the phases. Our other choices are bursts of 0.4 s with
# 20 ms ramps, one every 0.6 s, eight in all.


# %%
def phase_bursts(freq, phase_deg=45, n=8):
    """Bursts of a tone whose phase leads in the left ear by `phase_deg` degrees, then in the
    right, alternately."""
    events = []
    for k in range(n):
        half = np.deg2rad(phase_deg) / 2 * (1 if k % 2 == 0 else -1)
        burst = ears(sine(freq, 0.4, half, ramp=20e-3), sine(freq, 0.4, -half, ramp=20e-3))
        events.append((0.1 + 0.6 * k, burst))
    return place(events, dur=0.1 + 0.6 * n)


phase_sounds = finish_together([phase_bursts(500), phase_bursts(2000)])

# %% [demo te1] A 500 Hz tone with its phase ahead in one ear
sound = phase_sounds[0]
fig, playhead = show_cues(sound, max_itd=1e-3)

# %% [about]
# **Listen for** the same pattern at 2000 Hz. The booklet says this tone does not move, because at
# this frequency the ear no longer follows the phase of the waveform.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 37. A 2000 Hz tone has interaural
# phases of +45 and -45 degrees, which is a time difference of 0.0625 ms. Our choices are as
# before. The measured ITD is searched within a quarter of the tone's period, where the
# cross-correlation has one peak.

# %% [demo te1b] A 2000 Hz tone with its phase ahead in one ear
sound = phase_sounds[1]
fig, playhead = show_cues(sound, max_itd=0.125e-3)

# %% [about]
# **Listen for** a click moving back and forth between your ears as the time difference between
# the ears swings from the left ear first to the right ear first and back.
#
# This is the second part of Houtsma, Rossing & Wagenaars's Demonstration 37, a 100 µs pulse whose
# interaural time difference cycles. The booklet gives a range of 5 ms to -5 ms. That is several
# times the largest time difference a head produces (under 1 ms), and two clicks that far apart
# tend to be heard as a click and its echo. This reproduction therefore cycles between 0.5 ms and
# -0.5 ms, on the assumption that the booklet's figure lost a decimal point. Our other choices are
# a click every 0.1 s, with the time difference moving in straight lines from the left ear 0.5 ms
# first to the right ear 0.5 ms first and back, every 2 s, for 6 s. Each click's fractional delay
# is applied by `so.apply_itd_ild`.

# %% [demo te2] A click moving between the ears
click = so.Sound(np.r_[np.ones(round(100e-6 * FS)), np.zeros(round(5e-3 * FS))], FS)
onsets = 0.1 + 0.1 * np.arange(59)
swing = 4 * np.abs(((onsets - 0.1) / 2) % 1 - 0.5) - 1  # +1 to -1 and back every 2 s
# A positive ITD in apply_itd_ild delays the left ear, so the left ear first is a negative one.
clicks = [(t, so.apply_itd_ild(click, itd=-0.5e-3 * s)) for t, s in zip(onsets, swing, strict=True)]
sound = finish(place(clicks, dur=6.1))
fig, playhead = show_cues(sound, win=0.1, show="itd")

# %% [about]
# **Listen for** a 250 Hz tone moving from the left ear to the right and back as the level
# difference between the ears swings. The booklet notes that a real head casts little shadow at
# such a low frequency, so a level difference this large hardly occurs for a real source. Through
# headphones it still moves the tone.
#
# This is the third part of Houtsma, Rossing & Wagenaars's Demonstration 37. As in the booklet, a
# 250 Hz tone has an interaural level difference that changes from 32 dB to -32 dB in 1.25 s. Our
# choices are a level difference that moves in straight lines (in dB) from 32 dB in favor of the
# left ear to 32 dB in favor of the right and back, four sweeps in 5 s, with the difference split
# equally between the ears.


# %%
def level_sweep(freq, dur=5.0, sweep=1.25, ild_db=32):
    """A tone whose level difference swings from `ild_db` dB louder in the left ear to `ild_db`
    dB louder in the right and back, one sweep every `sweep` seconds."""
    tone = sine(freq, dur, ramp=20e-3)
    t = np.arange(len(tone)) / FS
    # +1 (left louder) to -1 (right louder) over one sweep, then back.
    side = 4 * np.abs((t / (2 * sweep)) % 1 - 0.5) - 1
    ild = ild_db * side
    return ears(tone * 10 ** (ild / 40), tone * 10 ** (-ild / 40))


level_sounds = finish_together([level_sweep(250), level_sweep(4000)])

# %% [demo te3] A 250 Hz tone moved by level
sound = level_sounds[0]
fig, playhead = show_cues(sound, win=20e-3, show="ild")

# %% [about]
# **Listen for** the same sweep at 4000 Hz. The booklet says that the tone moves from side to side
# in both examples.
#
# This is also from Houtsma, Rossing & Wagenaars's Demonstration 37, a 4000 Hz tone with the same
# level sweep and our choices as before.

# %% [demo te3b] A 4000 Hz tone moved by level
sound = level_sounds[1]
fig, playhead = show_cues(sound, win=20e-3, show="ild")

# %% [markdown]
# ## Masking level differences
#
# The booklet reports that a tone in noise is easier to hear when the tone and the noise differ
# between the ears, for instance when the noise is the same in both ears and the tone is inverted
# in one of them. It credits Licklider (1948) with finding this for speech and Hirsh (1948) for
# tones. Each example is a staircase, a 500 Hz tone in ten steps that get quieter, against a noise
# that stays the same. Count the steps you hear in each example.

# %% [aside] Reading N0Sπ
# Papers on masking level differences name each condition by what the noise (N) and the signal (S)
# do at the two ears. A subscript 0 means the same in both ears, π means inverted in one ear, and m
# means in one ear only. The first example below is the signal alone. The next four are NmSm (noise
# and signal in the left ear), N0Sm (noise in both ears, signal in the left), N0S0 (both the same
# in both ears), and N0Sπ (noise the same in both ears, signal inverted in the right), which is the
# condition the booklet describes.

# %% [about]
# **Listen for** the staircase in the left ear alone, with no noise. Every step is audible here,
# for comparison.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 38. As in the booklet, a 500 Hz
# signal of 100 ms plays in the left ear in ten steps, the first at -10 dB and each of the other
# nine 3 dB below the one before. The booklet does not describe the noise or give its level. Here
# the noise runs from 20 Hz to 10 kHz, stays the same throughout, and has a spectrum level 26 dB
# below the first step. That level is an estimate, chosen to leave about half the steps audible
# when signal and noise are the same in both ears. Our other choices are 10 ms ramps within the
# 100 ms, one step every 0.5 s, and one pass where the disc plays two.

# %%
mld_rng = np.random.default_rng(38)
MLD_BAND = (20, 10000)
NOISE_SPECTRUM_DB = -36  # dB per Hz re a tone at RMS 1, 26 dB below the first step


def staircase():
    """The 500 Hz signal in 10 steps: -10 dB, then 3 dB lower each time."""
    signal = np.zeros(round(5.25 * FS))
    for k in range(10):
        i = round((0.25 + 0.5 * k) * FS)
        burst = sine(500, 0.1) * 10 ** ((-10 - 3 * k) / 20)
        signal[i : i + len(burst)] += burst
    return signal


band_level = NOISE_SPECTRUM_DB + 10 * np.log10(MLD_BAND[1] - MLD_BAND[0])
masker = so.gaussian_noise(5.25, FS, band=MLD_BAND, rng=mld_rng).gain_db(band_level).data[:, 0]
signal, silent = staircase(), np.zeros(round(5.25 * FS))
mld_sounds = finish_together(
    [
        ears(signal, silent),  # signal left
        ears(signal + masker, silent),  # signal and noise left
        ears(signal + masker, masker),  # signal left, noise both
        ears(signal + masker, signal + masker),  # signal and noise both
        ears(signal + masker, -signal + masker),  # noise both, signal inverted on the right
    ]
)

# %% [demo te4] The staircase in the left ear
sound = mld_sounds[0]
fig, playhead = show_ears(sound, fmin=100, fmax=5000)

# %% [about]
# **Listen for** the staircase with noise added in the same ear, and count the steps. The noise
# hides the quieter ones.
#
# This is the second example of Houtsma, Rossing & Wagenaars's Demonstration 38, with signal and
# noise in the left ear and our choices as before.

# %% [demo te4b] Signal and noise in the left ear
sound = mld_sounds[1]
fig, playhead = show_ears(sound, fmin=100, fmax=5000)

# %% [about]
# **Listen for** the same staircase with the noise also in the right ear, and count again. The
# booklet says the noise now seems to come from a different place in the head than the tone, and
# that the tone is much easier to hear.
#
# This is the third example of Houtsma, Rossing & Wagenaars's Demonstration 38, with the signal in
# the left ear, the same noise in both ears, and our choices as before.

# %% [demo te4c] Noise in both ears, signal in the left
sound = mld_sounds[2]
fig, playhead = show_ears(sound, fmin=100, fmax=5000)

# %% [about]
# **Listen for** the signal added to the right ear too, so that both ears get the same mixture.
# The booklet says tone and noise again seem to come from the same place, and the tone is again
# hard to hear.
#
# This is the fourth example of Houtsma, Rossing & Wagenaars's Demonstration 38, with signal and
# noise the same in both ears and our choices as before.

# %% [demo te4d] Signal and noise in both ears
sound = mld_sounds[3]
fig, playhead = show_ears(sound, fmin=100, fmax=5000)

# %% [about]
# **Listen for** the same staircase, but with the signal turned upside down (its phase inverted)
# in the right ear. The two ears' spectrograms look the same as before, because the difference is
# only in the sign of the tone. The booklet says that signal and noise now seem to be in different
# places and that the signal is easy to hear.
#
# This is the fifth example of Houtsma, Rossing & Wagenaars's Demonstration 38. The same noise is
# in both ears, and the signal is in both but inverted in the right ear. Our choices are as
# before. The booklet notes that the Harvard tapes repeat the demonstration at 2000 Hz, where the
# effect is smaller, and this reproduction does not.

# %% [demo te4e] Signal inverted in the right ear
sound = mld_sounds[4]
fig, playhead = show_ears(sound, fmin=100, fmax=5000)

# %% [markdown]
# ## Deutsch's octave illusion
#
# Diana Deutsch (1974) found that two tones an octave apart, played to the two ears and swapped
# back and forth between them, are heard in a way that matches neither ear's signal.

# %% [about]
# **Listen for** what you hear in each ear. Each ear gets a tone that alternates between 400 and
# 800 Hz, and the two ears always get opposite tones. The booklet reports that almost all
# listeners hear one low tone in one ear alternating with one high tone in the other, and that
# reversing the headphones does not swap them. Try reversing them, and then look at the figure.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 39, which follows Deutsch (1974).
# As in the booklet, tones of 400 and 800 Hz alternate in the two ears in opposite phase. The
# booklet does not give the tone durations. Ours are 250 ms each, as in Deutsch's paper, with no
# gaps and 10 ms ramps, which gives 24 tones in 6 s.

# %% [demo te5] Two tones an octave apart, swapping ears
low, high = sine(400, 0.25, ramp=10e-3), sine(800, 0.25, ramp=10e-3)
tones = [(0.25 * k, ears(low, high) if k % 2 == 0 else ears(high, low)) for k in range(24)]
sound = finish(place(tones))
fig, playhead = show_ears(sound, fmin=100, fmax=2000)

# %% [markdown]
# ## Correlation between the ears and fusion
#
# Bregman & Ahad's booklet suggests that one way the brain decides whether the two ears hear one
# sound or two is to compare how the signals at the two ears change. If the two are highly
# correlated they are combined into one sound with one position, and if they are not, they are
# heard as two sounds.

# %% [about]
# **Listen for** a noise in the middle of your head, followed by two noises, one at each ear. The
# first sound is the same noise in both ears. The second has a different noise in each ear, with
# the same spectrum and level. The booklet adds that a softer noise may still be heard in the
# middle.
#
# This is the first part of Bregman & Ahad's Demonstration 40. As in the booklet, white noise
# bursts of 2 s with a 10 ms rise and decay are identical in the two channels ("mono") and then
# independent ("stereo"). Our choices are to play each once, 0.5 s apart, where the disc plays the
# pair twice.

# %%
fusion_rng = np.random.default_rng(40)


def white(dur):
    """White noise at RMS 1 with 10 ms ramps."""
    return so.gaussian_noise(dur, FS, rng=fusion_rng).data[:, 0] * envelope(round(dur * FS), 10e-3)


one = white(2.0)
mono = ears(one, one)
stereo = ears(white(2.0), white(2.0))


def joined(same):
    """Noise in the left ear for 4 s, joined after 2 s by the right ear's noise: the same noise
    as the left's if `same`, otherwise an independent one."""
    left = so.gaussian_noise(4.0, FS, rng=fusion_rng).data[:, 0]
    right = left.copy() if same else so.gaussian_noise(4.0, FS, rng=fusion_rng).data[:, 0].copy()
    right[: round(2.0 * FS)] = 0
    right[round(2.0 * FS) :] *= envelope(round(2.0 * FS), 10e-3)
    return ears(left * envelope(len(left), 10e-3), right)


fusion_sounds = finish_together([place([(0, mono), (2.5, stereo)]), joined(True), joined(False)])

# %% [demo te6] The same noise in both ears, then different noises
sound = fusion_sounds[0]
fig, playhead = show_cues(sound, win=20e-3, show="corr")

# %% [about]
# **Listen for** a noise in the left ear, joined after 2 s by the same noise in the right ear.
# The booklet says that as soon as the right ear's noise starts, the two fuse into one noise in
# the middle, and the noise on the left soon disappears.
#
# This is the second part of Bregman & Ahad's Demonstration 40. As in the booklet, the left
# channel is on for 4 s and is joined after 2 s by the right, both with a 10 ms rise and decay,
# and here the two are identical ("mono"). This version plays once, where the disc alternates it
# with the next example twice.

# %% [demo te6b] Left noise joined by the same noise on the right
sound = fusion_sounds[1]
fig, playhead = show_cues(sound, win=20e-3, show="corr")

# %% [about]
# **Listen for** the same pattern, but with a different noise in the right ear. The booklet says
# the two noises fuse less, and the noise on the left goes on being heard to the end, beside a
# separate noise on the right. Its explanation is that the noise that started first in the left
# ear has captured what follows in that ear.
#
# This is the second part of Bregman & Ahad's Demonstration 40 with independent noises ("stereo"),
# and our choices as before.

# %% [demo te6c] Left noise joined by a different noise on the right
sound = fusion_sounds[2]
fig, playhead = show_cues(sound, win=20e-3, show="corr")

# %% [markdown]
# ## References
#
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Bregman & Ahad (1996). *Demonstrations of Auditory Scene Analysis: The Perceptual
#   Organization of Sound* (compact disc and booklet). Auditory Perception Laboratory, McGill
#   University; MIT Press. [Recordings and booklet](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm).
# - Deutsch (1974). An auditory illusion. *Nature* 251(5473), 307–309.
#   [doi:10.1038/251307a0](https://doi.org/10.1038/251307a0).
# - Hirsh (1948). The influence of interaural phase on interaural summation and inhibition. *JASA*
#   20(4), 536–544. [doi:10.1121/1.1906407](https://doi.org/10.1121/1.1906407).
# - Licklider (1948). The influence of interaural phase relations upon the masking of speech by
#   white noise. *JASA* 20(2), 150–159.
#   [doi:10.1121/1.1906358](https://doi.org/10.1121/1.1906358).
# - Rayleigh (1907). On our perception of sound direction. *Philosophical Magazine* 13(74),
#   214–232. [doi:10.1080/14786440709463595](https://doi.org/10.1080/14786440709463595).
#
# The papers were checked for their publication details only; the parameters on this page come
# from the booklets, and those marked as ours are choices made for this page.
