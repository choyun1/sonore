"""Seeing speech: one sentence, read by two talkers, through every time-frequency analysis in sonore.

This script is the gallery page https://choyun1.github.io/sonore/gallery/speech.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/seeing/speech.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Seeing speech
#
# This page draws one sentence, "Providence had delivered him through the maelstrom," with each
# time-frequency analysis in sonore. The sentence is read by the male and the female talker of
# [What is a voice](whatisavoice.html) (CMU ARCTIC speakers bdl and slt, 16 kHz; Kominek & Black,
# 2004), and every picture is made for both talkers side by side, because the female talker's
# higher pitch changes which picture works best.
#
# Every spectrogram looks at the sound through a window of some length. A short window shows each
# puff of air from the vocal folds as a separate vertical stripe but blurs the harmonics together.
# A long window separates the harmonics into horizontal lines but blurs the puffs. The page shows
# why no fixed window does both, and why the female talker's higher pitch moves the boundary
# between the two. It then draws the sentence with windows whose length changes with frequency,
# with windows that follow the pitch, and with reassignment, which sharpens what a window already
# shows. The longer definitions are folded away under "Show mathematical detail".

# %% [markdown]
# ## Why the choice of picture matters
#
# A spectrogram is not only something to look at. Most of what speech analysis and synthesis
# measure is measured from a time-frequency representation, and a measurement inherits whatever
# the representation smears. Here are a few examples, all from this sentence.
#
# - **Pitch.** An F0 estimator finds the spacing of the harmonics or the interval between glottal
#   pulses, so it needs one or the other resolved. Its errors grow with harmonic number: if $F_0$ is
#   off by 2%, the $k$-th harmonic is off by $2k$% of $F_0$, so the 20th harmonic is off by 40% of
#   the gap to its neighbor, whatever the pitch. A vocoder that splits the voice into harmonics and
#   noise on that grid counts the misplaced harmonic energy as noise ([A richer
#   source-filter model](richer.html)). An *octave error* is an estimate half or twice the true
#   $F_0$, as when a tracker takes two periods for one or the second harmonic for the first;
#   [Measuring the source: pitch](sourcefilter.html#h-measuring-the-source-pitch) compares trackers
#   and the errors they make.
# - **Spectral envelope.** The formants are the envelope of the harmonics, and a vocoder needs that
#   envelope without the excitation in it. A long window leaves a ripple at the harmonics; a short
#   one flickers as pulses enter and leave it. Both come from the vocal folds, not the vocal tract,
#   yet a synthesizer would reproduce them as if they were part of the voice's timbre. This is why
#   STRAIGHT (Kawahara et al., 1999) and WORLD's CheapTrick (Morise, 2015) tie the analysis to the
#   pitch period. The higher the pitch, the farther apart the harmonics, and the fewer points the
#   envelope is seen at ([Harmonics sample the
#   envelope](sourcefilter.html#h-harmonics-sample-the-envelope)).
# - **Glottal pulses.** Pitch-synchronous processing, such as changing pitch or duration by
#   moving whole periods, and voice-quality measures such as jitter, the cycle-to-cycle change in
#   period, need the instant each pulse arrives. Only short windows, or reassignment, show it
#   sharply, and the higher the pitch, the closer together the pulses and the shorter the window
#   has to be.
# - **Change.** Each talker's pitch moves throughout the sentence (the ranges are given below
#   and compared on [What is a voice](whatisavoice.html#h-pitch)), and the formants sweep at every boundary
#   between consonant and vowel. A fixed window long enough to resolve the harmonics at the lowest
#   pitch smears them wherever the pitch moves, and a window that suits one talker does not suit
#   the other as well.
#
# No single fixed window serves all of these purposes at once. The rest of the page shows why, and
# what each analysis in sonore does about it.

# %% [markdown]
# Every example below is the code shown with it, run after these cells. The cells load the two
# recordings, set the level the gallery plays sounds at, and define the plotting conventions that
# all images share. Each talker has two pitch tracks. One is `tracks`, from sonore's
# `so.f0_track`, which every speech page loads. The other is the track of WORLD's Harvest (Morise,
# 2017), stored with each recording, which this page draws and uses to set its pitch-adaptive
# windows.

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
# The two talkers, by the CMU ARCTIC speaker names. Sources: docs/speech/SOURCES.md.
SPEAKERS = {"Male talker": "bdl", "Female talker": "slt"}
talkers = {
    label: finish(so.load(fetch(f"docs/speech/{speaker}_arctic_a0131.flac")))
    for label, speaker in SPEAKERS.items()
}
tracks = {label: so.f0_track(snd) for label, snd in talkers.items()}

# %%
import matplotlib
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

# Each talker's Harvest F0 track: times [s] and F0 [Hz], 0 where unvoiced.
harvest = {
    label: np.loadtxt(fetch(f"docs/speech/{speaker}_arctic_a0131_f0.csv"), delimiter=",", skiprows=2).T
    for label, speaker in SPEAKERS.items()
}
fs = talkers["Male talker"].fs  # both recordings are at 16 kHz
median_f0 = {label: float(np.median(f0[f0 > 0])) for label, (_, f0) in harvest.items()}
# the range of the middle 90% of each talker's voiced F0 values [Hz]
f0_range = {label: np.percentile(f0[f0 > 0], [5, 95]) for label, (_, f0) in harvest.items()}

# Every image on the page: dB re its own maximum over 60 dB, on a linear 0 to 5 kHz axis.
FMAX, DB = 5000, 60


def pair(n, height_ratios=None, height=7.4):
    """One column per talker, each n panels with a shared time axis.
    Returns the figure and each talker's panels."""
    fig = plt.figure(figsize=(10, height), layout="constrained")
    axes = {}
    for column, label in zip(fig.subfigures(1, 2, wspace=0.03), talkers, strict=True):
        column.suptitle(label, fontweight="bold")
        axes[label] = column.subplots(n, 1, sharex=True, height_ratios=height_ratios)
    return fig, axes


def image(ax, rep, title, **kwargs):
    rep.plot(ax, db_range=DB, colorbar=False, fmax=FMAX, **kwargs)
    ax.set_title(title)


def shared_time(axes, images_from=0):
    """Each talker's own time axis on its panels, y labels on the left column only, and a
    colorbar beside each column's images (its panels from images_from on).
    Returns each talker's panels, for the playhead to follow."""
    sm = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-DB, 0), "magma")
    for column, (label, panels) in enumerate(axes.items()):
        for ax in panels:
            ax.set_xlim(0, talkers[label].duration)
            ax.set_xlabel("")
            if column:
                ax.set_ylabel("")
        panels[-1].set_xlabel("Time [s]")
        panels[0].figure.colorbar(
            sm, ax=list(panels[images_from:]), label="dB re panel maximum", shrink=0.9, aspect=40, pad=0.01
        )
    return {label: list(panels) for label, panels in axes.items()}


# %% [markdown]
# ## The short-time Fourier transform and its tradeoff
#
# The short-time Fourier transform (STFT) looks at the sound through a short window slid along it,
# and measures how much of each frequency is in what the window sees at each moment. A spectrogram
# draws the result. Two sounds can be told apart in time only if they are farther apart than the
# window is long, and in frequency only if they are farther apart than the window's bandwidth, the
# range of frequencies it smears together.
#
# Duration and bandwidth trade against each other. With $\sigma_t$ the window's spread in time, in
# seconds, and $\sigma_f$ its spread in frequency, in hertz, every window obeys
#
# $$\sigma_t\, \sigma_f \;\ge\; \frac{1}{4\pi},$$
#
# with equality only for a Gaussian window (Gabor, 1946). Making a window twice as long halves its
# bandwidth, and making it half as long doubles it. The windows here are Hann windows. A Hann
# window $L$ seconds long passes as much noise as an ideal bandpass filter $1.5/L$ Hz wide, which is
# called its equivalent noise bandwidth: 300 Hz for a 5 ms window and 45 Hz for a 33.3 ms window.
# The cell below measures $\sigma_t$, $\sigma_f$, and the noise bandwidth of the four windows this
# page uses.

# %% [math]
# The STFT looks at the signal $x$ through a window $w$ slid to time $t$:
#
# $$X(t, f) = \int x(\tau)\, w(\tau - t)\, e^{-i 2\pi f \tau}\, d\tau$$
#
# Each coefficient is the inner product of $x$ with one *atom*, the window shifted to $t$ and
# modulated to $f$. The atom has a duration, the window's, and a bandwidth, that of the window's
# spectrum $W$. The spreads are standard deviations: $\sigma_t$ of the energy $|w(\tau)|^2$ over
# time and $\sigma_f$ of $|W(f)|^2$ over frequency. Stretching a window by a factor $k$ multiplies
# $\sigma_t$ by $k$ and divides $\sigma_f$ by $k$: the product, and the area of the atom's
# footprint in the time-frequency plane, stay the same. The Hann window of length $L$ is
# $w(\tau) = \sin^2(\pi \tau / L)$ for $0 \le \tau \le L$.

# %%
short = so.GaborFrame(0.002, 0.0005, n_fft=2048)  # Hann 2 ms, 0.5 ms hop
long = so.GaborFrame(0.1, 0.0005, n_fft=2048)  # Hann 100 ms
wide = so.GaborFrame(0.005, 0.001, n_fft=1024)  # Hann 5 ms, 1 ms hop
narrow = so.GaborFrame(0.0333, 0.001, n_fft=1024)  # Hann 33.3 ms


def spread(w, fs):
    """Standard deviations [s, Hz] of a window's energy in time, |w|², and in frequency, |W|²."""
    t = np.arange(len(w)) / fs
    p = w**2 / np.sum(w**2)
    sd_t = np.sqrt(np.sum(p * t**2) - np.sum(p * t) ** 2)
    W2 = np.abs(np.fft.fft(w, 256 * len(w))) ** 2  # finely interpolated spectrum
    f = np.fft.fftfreq(len(W2), 1 / fs)
    return sd_t, np.sqrt(np.sum(W2 * f**2) / np.sum(W2))


window_rows = []  # window length [ms], σt [ms], σf [Hz], σt·σf, noise bandwidth [Hz]
for frame in (short, wide, narrow, long):
    w = frame.window_samples(fs)
    sd_t, sd_f = spread(w, fs)
    enbw = fs * np.sum(w**2) / np.sum(w) ** 2
    window_rows.append([1e3 * frame.win_dur, 1e3 * sd_t, sd_f, sd_t * sd_f, enbw])
bound = 1 / (4 * np.pi)

# %% [markdown]
# For every Hann window the product $\sigma_t \sigma_f$ is {{ f"{window_rows[0][3]:.4f}" }},
# {{ f"{100 * (window_rows[0][3] / bound - 1):.0f}" }}% above the bound $1/(4\pi)$ =
# {{ f"{bound:.4f}" }}, while $\sigma_t$ and $\sigma_f$ change in opposite directions with the
# window's length.
#
# {{ markdown_table(
#     ["Hann window [ms]", "σt [ms]", "σf [Hz]", "σt·σf", "Noise bandwidth [Hz]"],
#     window_rows,
#     digits=[1, 3, 1, 4, 0],
# ) }}

# %% [about]
# These are two Hann windows whose lengths differ by a factor of fifty, 2 ms and 100 ms, chosen to
# exaggerate the tradeoff. The left panels show the windows in time, and the right panels show
# their power spectra. The short window is over very quickly and smears every frequency across
# about 750 Hz. The long one lasts a tenth of a second and is only 15 Hz wide. The shaded bands
# are $\pm\sigma_t$ and $\pm\sigma_f$.

# %% [figure w1] Short and long windows
fig, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
for frame, color in ((short, "tab:red"), (long, "tab:blue")):
    w = frame.window_samples(fs)
    sd_t, sd_f = spread(w, fs)
    t = (np.arange(len(w)) - len(w) / 2) / fs
    label = f"Hann {1e3 * frame.win_dur:.0f} ms"
    ax_t.plot(1e3 * t, w, color=color, lw=1.2, label=label)
    ax_t.axvspan(-1e3 * sd_t, 1e3 * sd_t, color=color, alpha=0.15)
    W2 = np.abs(np.fft.fftshift(np.fft.fft(w, 2**17))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(2**17, 1 / fs))
    ax_f.plot(f, 10 * np.log10(np.maximum(W2 / W2.max(), 1e-12)), color=color, lw=1.2, label=label)
    ax_f.axvspan(-sd_f, sd_f, color=color, alpha=0.15)
ax_t.set(
    xlim=(-60, 60), xlabel="Time [ms]", ylabel="w", title="In time: the long window lasts 50 times longer"
)
ax_f.set(
    xlim=(-1500, 1500),
    ylim=(-60, 3),
    xlabel="Frequency [Hz]",
    ylabel="|W|² [dB]",
    title="In frequency: the short window is 50 times wider",
)
for ax in (ax_t, ax_f):
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(ls=":")

# %% [about]
# These are the same two windows applied to the sentence, for each talker. Through the 2 ms
# window, which is shorter than one glottal period of either talker, each pulse of the voice is
# its own vertical line, sharp in time, but the harmonics are gone and even the formants blur into
# broad smudges. Through the 100 ms window, which is longer than the steady stretch of a syllable,
# the harmonics are thin lines wherever the pitch holds still. They smear wherever the pitch
# moves, and onsets and stops spread over a tenth of a second.

# %% [demo w2] Too short and too long
fig, axes = pair(3, [0.55, 1, 1])
for label, snd in talkers.items():
    top, middle, bottom = axes[label]
    snd.plot(top, color="k", lw=0.4)
    top.set_title("Waveform")
    image(middle, short.analyze(snd), "Hann 2 ms (about 750 Hz): every pulse, no harmonics")
    image(bottom, long.analyze(snd), "Hann 100 ms (about 15 Hz): harmonics, smeared in time")
playhead = shared_time(axes, images_from=1)
sounds = talkers

# %% [markdown]
# ## Wideband and narrowband spectrograms
#
# Speech is made of two things at two time scales. The vocal folds snap shut once per period, $T_0
# = 1/F_0$, and each pulse excites the vocal tract, whose resonances, the formants, shape the
# spectrum. The periodic pulses put energy at the harmonics $kF_0$, and the formants decide which
# harmonics are loud. The male talker's median $F_0$ in the Harvest track is
# {{ f"{median_f0['Male talker']:.0f}" }} Hz, and nine tenths of the voiced values lie between
# {{ "{:.0f} and {:.0f}".format(*f0_range["Male talker"]) }} Hz. The female talker's median is
# {{ f"{median_f0['Female talker']:.0f}" }} Hz, and nine tenths lie between
# {{ "{:.0f} and {:.0f}".format(*f0_range["Female talker"]) }} Hz. At the median pitch, $T_0$ is about
# {{ f"{1e3 / median_f0['Male talker']:.1f}" }} ms for the male talker and
# {{ f"{1e3 / median_f0['Female talker']:.1f}" }} ms for the female talker.
#
# A window much shorter than $T_0$ sees the pulses one at a time. A window longer than a few
# periods has a bandwidth narrower than $F_0$ and resolves the harmonics. Both limits move with
# the pitch. The female talker's pulses are closer together, so a window has to be shorter to
# separate them. The female talker's harmonics are farther apart, so they are easier to resolve,
# and a shorter window resolves them. The two classic settings are one of each kind, between the
# extremes above.

# %% [aside] Why "wideband" and "narrowband"
# The names describe the analysis, not the sound. The sound spectrograph built at Bell Telephone
# Laboratories passed a recording through an analyzing filter either 300 Hz wide or 45 Hz wide, and
# its two kinds of picture were named after the filter (Koenig, Dunn & Lacy, 1946). The two windows
# below are chosen to have those bandwidths. A spectrogram of a pure tone, the narrowest sound
# there is, made with the 300 Hz filter is still a wideband spectrogram.

# %% [about]
# Both spectrograms use Hann windows with a 1 ms hop. The 5 ms window, about 300 Hz wide, makes a
# wideband spectrogram, in which each glottal pulse is a vertical striation and the formants are
# broad bands. The window is shorter than either talker's period, but only just shorter than the
# female talker's, whose striations are closer together. At a still higher pitch it would begin to
# take in two pulses at once. The 33.3 ms window, about 45 Hz wide, makes a narrowband
# spectrogram, in which the harmonics are horizontal lines and the pulses are smeared out. The
# female talker's harmonics, being farther apart, stand out more clearly. Neither window shows
# both, and you can zoom in to see single striations. The pulses that the wideband picture shows
# are also what a channel vocoder keeps when its envelopes are allowed to follow them ([Hearing
# through a vocoder](vocoder.html#d-cp8)).

# %% [demo 27] Two classic spectrograms
fig, axes = pair(3, [0.55, 1, 1])
for label, snd in talkers.items():
    top, middle, bottom = axes[label]
    snd.plot(top, color="k", lw=0.4)
    top.set_title("Waveform")
    image(middle, wide.analyze(snd), "Wideband: Hann 5 ms (about 300 Hz)")
    image(bottom, narrow.analyze(snd), "Narrowband: Hann 33.3 ms (about 45 Hz)")
playhead = shared_time(axes, images_from=1)
sounds = talkers

# %% [markdown]
# ## Letting the window scale with frequency
#
# Harmonics are evenly spaced, $F_0$ apart, but what matters to a listener is their spacing
# relative to their frequency. In this sense the 2nd and 3rd harmonics are far apart, while the
# 30th and 31st are nearly the same. A *constant-Q* analysis makes each filter's bandwidth
# proportional to its center frequency $f_c$, so its duration is inversely proportional to $f_c$.
# It uses long windows for low frequencies, which resolve the first few harmonics, and short ones
# for high frequencies, which catch each pulse. The $k$-th harmonic's distance to its neighbor
# relative to its frequency, $1/k$, does not depend on $F_0$, so a constant-Q analysis resolves
# the same number of harmonics at any pitch. For the female talker those harmonics reach higher in
# frequency.
#
# The page uses two such analyses. A Morlet wavelet is a tone under a bell-shaped envelope that is
# always about six cycles long, so it is short at high frequencies and long at low ones. The
# cochlea is roughly constant-Q too, but its filters are causal: they cannot respond before the
# sound arrives. A gammatone filter is a standard model of one place on the basilar membrane, and
# its response to a click peaks later for lower, narrower filters.

# %% [math]
# A Morlet wavelet with $c$ cycles is a Gaussian in frequency whose width grows with $f_c$:
#
# $$\Psi(f) \propto \exp\!\left(-\frac{(f - f_c)^2}{2\,(f_c / c)^2}\right),$$
#
# minus a small correction that makes it zero at 0 Hz. In time it is a tone at $f_c$ under a
# Gaussian envelope with a standard deviation of $c / (2\pi f_c)$, so it is always about $c$
# cycles long, and $c$ is 6 here. A gammatone filter has the impulse response
#
# $$g(t) = t^{3}\, e^{-2\pi b t} \cos(2\pi f_c t), \qquad t \ge 0,$$
#
# with $b = 1.019\,\mathrm{ERB}(f_c)$ and $\mathrm{ERB}(f) = 24.7\,(4.37 f / 1000 + 1)$ Hz, the
# equivalent rectangular bandwidth of the human auditory filter (Glasberg & Moore, 1990). Its
# envelope peaks at $t = 3 / (2\pi b)$ after a click, later for lower, narrower filters.

# %%
morlet = so.morlet_filterbank(54, 70, 7000, cycles=6)  # 54 wavelets, 70 Hz to 7 kHz, zero-phase
gammatone = so.gammatone_filterbank(60, 70, 7000)  # 60 filters, 2 per ERB, causal
latency = gammatone.envelope_peak_delay[1:-1]  # without the two edge filters

# %% [markdown]
# After a click, the envelope of the lowest of these gammatone filters, at
# {{ f"{gammatone.cfs[1]:.0f}" }} Hz, peaks {{ f"{1e3 * latency[0]:.1f}" }} ms later, and that of
# the highest, at {{ f"{gammatone.cfs[-2]:.0f}" }} Hz, {{ f"{1e3 * latency[-1]:.2f}" }} ms later.

# %% [about]
# In these pictures the bandwidth grows with frequency, so the low bands resolve single harmonics
# while the high bands are short enough to show each pulse. The top panel uses 54 Morlet wavelets
# of 6 cycles, which are zero-phase. The middle panel uses 60 causal gammatone filters, 2 per ERB.
# Its low bands respond later, and their envelopes peak up to {{ f"{1e3 * latency.max():.0f}" }}
# ms after those of the high bands, so each pulse is drawn as a sweep. The bottom panel shows the
# same envelopes, with each band drawn earlier by its envelope-peak latency. Only the drawing
# moves, and the data are unchanged.

# %% [demo 28] Constant-Q and the cochlea
fig, axes = pair(3)
kw = {"db_range": DB, "colorbar": False, "fscale": "linear", "fmax": FMAX}
for label, snd in talkers.items():
    top, middle, bottom = axes[label]
    morlet.analyze(snd).envelopes(fs=1000).plot(top, **kw)
    top.set_title("Morlet wavelets, 6 cycles")
    env = gammatone.analyze(snd).envelopes(fs=1000)
    env.plot(middle, **kw)
    middle.set_title("Gammatone, causal: low bands respond later")
    env.plot(bottom, align="peak", **kw)
    bottom.set_title("Gammatone, each band drawn earlier by its latency")
playhead = shared_time(axes)
sounds = talkers

# %% [markdown]
# ## Following the pitch
#
# The voice's own time scale is its period, and that changes as the pitch moves. A window that
# is always 3 periods long,
#
# $$L(t) = \frac{3}{F_0(t)},$$
#
# has a noise bandwidth of $1.5 / L = F_0 / 2$, so neighboring harmonics, $F_0$ apart, are always
# two bandwidths apart. They are separated equally well at every pitch, with the shortest window
# that does so. sonore's time-varying Gabor frame steps these windows along with a hop of $L/4$.
# Through unvoiced stretches $F_0$ is bridged log-linearly between its voiced neighbors, so the
# window length never jumps. The same rule gives each talker a window of its own. The female
# talker's harmonics are farther apart and are resolved by shorter windows, which also follow
# changes more closely.
#
# Any window a few periods long still flickers, because the power it collects rises and falls with
# period $T_0$ as pulses enter and leave it. TANDEM-STRAIGHT (Kawahara et al., 2011) cancels the
# flicker by averaging two spectrograms half a period apart, where the flicker is in opposite phase.
# The result is only a power spectrum, because an average of the magnitudes of two frames has no
# synthesis.

# %% [math]
# With $X$ the STFT, the two spectrograms half a period apart are averaged as
#
# $$P(t, f) = \tfrac12\left(\,\bigl|X(t - T_0/4,\, f)\bigr|^2 + \bigl|X(t + T_0/4,\, f)\bigr|^2\right),$$
#
# with Blackman windows 2.5 periods long.

# %%
# t_end runs half a longest window past the end, so the last sample is covered evenly.
adaptive = {
    label: so.TVGaborFrame.pitch_adaptive(times, f0, t_end=talkers[label].duration + 0.02, periods=3)
    for label, (times, f0) in harvest.items()
}
window_lengths = {label: 1e3 * np.asarray(frame.win_durs) for label, frame in adaptive.items()}  # [ms]

# %% [markdown]
# The male talker's frame has {{ len(window_lengths["Male talker"]) }} windows, from
# {{ f"{window_lengths['Male talker'].min():.1f}" }} to
# {{ f"{window_lengths['Male talker'].max():.1f}" }} ms long, and
# {{ f"{3e3 / median_f0['Male talker']:.1f}" }} ms long at the median pitch. The female talker's
# has {{ len(window_lengths["Female talker"]) }}, from
# {{ f"{window_lengths['Female talker'].min():.1f}" }} to
# {{ f"{window_lengths['Female talker'].max():.1f}" }} ms long, and
# {{ f"{3e3 / median_f0['Female talker']:.1f}" }} ms long at the median pitch.

# %% [about]
# The top panel is the narrowband spectrogram with ten times the Harvest F0 track drawn where the
# sentence is voiced, so the line should lie on the tenth harmonic. The middle panel is the
# time-varying frame whose Hann windows are 3 pitch periods long, so that neighboring harmonics
# are separated equally well at every F0, for each talker. The bottom panel is the
# TANDEM-STRAIGHT-style power spectrum. It is only the power spectrum and not TANDEM-STRAIGHT
# itself, with no smoothing, no aperiodicity, and no synthesis. Near 0.2, 0.7 and 2.5 s the female
# talker's Harvest track jumps well above its neighbors, at the edges of voicing. There the dashed
# line leaves the tenth harmonic, and the pitch-adaptive windows are too short. Errors like these
# are the subject of [Measuring the source:
# pitch](sourcefilter.html#h-measuring-the-source-pitch).

# %% [demo 29] Following the pitch
fig, axes = pair(3)
for label, snd in talkers.items():
    top, middle, bottom = axes[label]
    times, f0 = harvest[label]
    image(top, narrow.analyze(snd), "Narrowband, Hann 33.3 ms, with 10 × F0 (dashed)")
    top.plot(times, np.where(f0 > 0, 10 * f0, np.nan), color="w", ls="--", lw=0.9)
    image(middle, adaptive[label].analyze(snd), "Pitch-adaptive: Hann, 3 periods")
    image(bottom, so.tandem_power(snd, times, f0), "TANDEM-style: Blackman pair, 2.5 periods")
playhead = shared_time(axes)
sounds = talkers

# %% [markdown]
# ## How each analysis tiles the time-frequency plane
#
# Each analysis divides the time-frequency plane into cells of about the same area. The analyses
# differ only in the shape of the cells and in how that shape changes across the plane. The figure
# draws one box per cell, $2\sigma_t$ wide and $2\sigma_f$ tall, over the same tenth of a second
# of each talker's sentence, with the harmonics $kF_0(t)$ drawn over them in black. A harmonic is
# resolved where the boxes are shorter than the gap between harmonics, and a pulse is resolved
# where they are narrower than the period. sonore's Morlet bank is undecimated and keeps every
# sample of every band. A decimated filterbank instead keeps each band at its own rate, with long
# steps for the low bands and short ones for the high bands, as these boxes are drawn. It is
# described in [Keeping fewer numbers](resynthesis.html#h-keeping-fewer-numbers).

# %% [about]
# Fixed windows tile the plane with identical boxes, flat ones for 5 ms and tall ones for 33.3 ms.
# The 33.3 ms boxes are a smaller share of the female talker's harmonic spacing than of the male
# talker's, and the 5 ms boxes are a larger share of the female talker's period. Morlet boxes are
# tall and narrow at high frequencies and wide and flat at low ones, so only the lowest harmonics
# are resolved, and they are the same few for both talkers. Pitch-adaptive boxes are always about
# 0.4 of the harmonic spacing tall, and they widen and narrow as the pitch falls and rises, so
# they are narrower for the female talker.

# %% [figure t1] Four tilings
t_lo, t_hi, f_hi = 1.05, 1.15, 1000
sd_t, sd_f = spread(long.window_samples(fs), fs)
hann_t, hann_f = sd_t / long.win_dur, sd_f * long.win_dur  # σt = 0.141 L and σf = 0.577 / L for any L


def f0_function(times, f0):
    """F0 at any time, bridged across unvoiced stretches as the pitch-adaptive frame does."""
    is_voiced = f0 > 0
    return lambda t: np.exp(np.interp(t, times[is_voiced], np.log(f0[is_voiced])))


# Each box is (time, frequency, width, height, column, row); column + row picks its shade.
def grid(L):  # boxes of a fixed Hann window of length L
    dt, df = 2 * hann_t * L, 2 * hann_f / L
    times, freqs = np.arange(t_lo + dt / 2, t_hi + dt, dt), np.arange(df / 2, f_hi + df, df)
    return [(t, f, dt, df, i, j) for i, t in enumerate(times) for j, f in enumerate(freqs)]


def wavelet_boxes(c=6):  # sd c/(2π fc) of the amplitude envelope; energy sds are 1/√2 of those
    boxes, a, fc, j = [], 1 / (c * np.sqrt(2)), 60.0, 0
    while fc < f_hi + fc * a:
        dt, df = 2 * c / (2 * np.pi * fc * np.sqrt(2)), 2 * a * fc
        boxes += [(t, fc, dt, df, i, j) for i, t in enumerate(np.arange(t_lo + dt / 2, t_hi + dt, dt))]
        fc, j = fc * (1 + a) / (1 - a), j + 1  # the next box starts where this one ends
    return boxes


def pitch_boxes(f0_at, periods=3):
    boxes, t, i = [], t_lo, 0
    while t < t_hi:
        L = periods / f0_at(t)
        dt, df = 2 * hann_t * L, 2 * hann_f / L
        boxes += [(t + dt / 2, f, dt, df, i, j) for j, f in enumerate(np.arange(df / 2, f_hi + df, df))]
        t, i = t + dt, i + 1
    return boxes


fig = plt.figure(figsize=(10, 6.2), layout="constrained")
tt = np.linspace(t_lo, t_hi, 200)
for column, (label, (times, f0)) in zip(fig.subfigures(1, 2, wspace=0.03), harvest.items(), strict=True):
    column.suptitle(label, fontweight="bold")
    f0_at = f0_function(times, f0)
    axes = column.subplots(2, 2, sharex=True, sharey=True)
    tilings = [
        (grid(0.005), "Hann 5 ms"),
        (grid(0.0333), "Hann 33.3 ms"),
        (wavelet_boxes(), "Morlet, 6 cycles"),
        (pitch_boxes(f0_at), "Pitch-adaptive, 3 periods"),
    ]
    for ax, (boxes, title) in zip(axes.flat, tilings, strict=True):
        for k in range(1, int(f_hi / 80)):
            ax.plot(tt, k * f0_at(tt), color="k", lw=0.8)
        rects = [Rectangle((t - dt / 2, f - df / 2), dt, df) for t, f, dt, df, _, _ in boxes]
        shade = [0.35 if (i + j) % 2 else 0.12 for *_, i, j in boxes]  # a checkerboard
        ax.add_collection(PatchCollection(rects, facecolor=[(0.12, 0.47, 0.71, a) for a in shade], lw=0))
        ax.set(title=title, xlim=(t_lo, t_hi), ylim=(0, f_hi), xticks=[1.06, 1.1, 1.14])
    for ax in axes[1]:
        ax.set_xlabel("Time [s]")
    if label == "Male talker":
        for ax in axes[:, 0]:
            ax.set_ylabel("Frequency [Hz]")

# %% [markdown]
# ## Reassignment
#
# A spectrogram cell reports energy at its own center $(t, f)$, even when that energy comes from
# a pulse near the edge of the window or a harmonic between two bins. Reassignment moves each cell
# to the center of gravity of its energy (Kodera et al., 1978; Auger & Flandrin, 1995). A pure tone
# lands on its frequency, an impulse on its time, and a linear chirp on its instantaneous
# frequency, whatever the window. The moved energy is then summed into display bins.

# %% [math]
# Each cell at $(t, f)$ moves to
#
# $$\hat t = t + \mathrm{Re}\,\frac{X_{\tau w}\, X_w^*}{|X_w|^2}, \qquad
#   \hat f = f - \frac{1}{2\pi}\,\mathrm{Im}\,\frac{X_{w'}\, X_w^*}{|X_w|^2},$$
#
# where $X_w$ is the STFT with the window $w$, $X_{\tau w}$ with the time-weighted window
# $\tau w(\tau)$, and $X_{w'}$ with its derivative.

# %% [about]
# The figure shows the 5 ms and 33.3 ms spectrograms, each followed by the same spectrogram with
# each cell's energy moved to its center of gravity in time and frequency and then summed into
# bins of about one pixel, 5 ms by 20 Hz. Cells more than 60 dB below the maximum are dropped.
# Reassignment sharpens what the window already resolves, the pulses with the short window and the
# harmonics with the long one, but it does not remove the need to choose a window. It is not a
# frame and has no synthesis.

# %% [demo 30] Reassignment
fig, axes = pair(4, height=8.8)
for label, snd in talkers.items():
    # Bins of about one pixel of these panels (5 ms by 20 Hz): finer bins would be drawn by
    # skipping cells, coarser ones would blur what reassignment sharpened.
    t_edges = np.arange(0, snd.duration + 5e-3, 5e-3)
    f_edges = np.arange(0, FMAX + 20, 20)
    for row, (frame, name) in enumerate(((wide, "5 ms"), (narrow, "33.3 ms"))):
        image(axes[label][2 * row], frame.analyze(snd), f"Hann {name}")
        rs = so.reassigned_spectrogram(snd, frame).binned(t_edges, f_edges)
        image(axes[label][2 * row + 1], rs, f"Hann {name}, reassigned")
playhead = shared_time(axes)
sounds = talkers

# %% [markdown]
# Every analysis on this page except the TANDEM-style power and reassignment is a *frame*, which
# means that its coefficients determine the sound and `synthesize` gives the sound back. The
# time-frequency tradeoff appears only once the phase is discarded and the magnitudes are drawn.
# The [Analysis and resynthesis](resynthesis.html#h-resynthesis-from-every-frame) page
# resynthesizes this sentence from each of these frames.

# %% [markdown]
# ## References
#
# - Auger & Flandrin (1995). Improving the readability of time-frequency and time-scale
#   representations by the reassignment method. *IEEE Trans. Signal Processing* 43(5).
#   [doi:10.1109/78.382394](https://doi.org/10.1109/78.382394).
#   [`spectra.reassigned_spectrogram`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py#L316)
# - Gabor (1946). Theory of communication. Part 1: The analysis of information. *J. IEE* 93(26).
#   [doi:10.1049/ji-3-2.1946.0074](https://doi.org/10.1049/ji-3-2.1946.0074).
#   [`gabor.GaborFrame`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/gabor.py#L70)
# - Glasberg & Moore (1990). Derivation of auditory filter shapes from notched-noise data. *Hearing
#   Research* 47.
#   [doi:10.1016/0378-5955(90)90170-T](https://doi.org/10.1016/0378-5955%2890%2990170-T).
#   [`filterbank.Gammatone`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/filterbank.py#L254)
# - Kawahara, Masuda-Katsuse & de Cheveigné (1999). Restructuring speech representations using a
#   pitch-adaptive time-frequency smoothing and an instantaneous-frequency-based F0 extraction.
#   *Speech Communication* 27.
#   [doi:10.1016/S0167-6393(98)00085-5](https://doi.org/10.1016/S0167-6393%2898%2900085-5).
#   STRAIGHT.
# - Kawahara et al. (2011). Technical foundations of TANDEM-STRAIGHT, a speech analysis,
#   modification and synthesis framework. *Sādhanā* 36(5).
#   [doi:10.1007/s12046-011-0043-3](https://doi.org/10.1007/s12046-011-0043-3).
#   [`spectra.tandem_power`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py#L234)
# - Kodera, Gendrin & de Villedary (1978). Analysis of time-varying signals with small BT values.
#   *IEEE Trans. ASSP* 26(1).
#   [doi:10.1109/TASSP.1978.1163047](https://doi.org/10.1109/TASSP.1978.1163047).
#   [`spectra.reassigned_spectrogram`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py#L316)
# - Koenig, Dunn & Lacy (1946). The sound spectrograph. *JASA* 18(1), 19–49.
#   [doi:10.1121/1.1916342](https://doi.org/10.1121/1.1916342).
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentence, by speakers bdl and slt.
# - Morise (2015). CheapTrick, a spectral envelope estimator for high-quality speech synthesis.
#   *Speech Communication* 67.
#   [doi:10.1016/j.specom.2014.09.003](https://doi.org/10.1016/j.specom.2014.09.003).
# - Morise (2017). Harvest: a high-performance fundamental frequency estimator from speech
#   signals. *Proc. Interspeech 2017*.
#   [doi:10.21437/Interspeech.2017-68](https://doi.org/10.21437/Interspeech.2017-68).
#   The pitch tracks drawn on this page.
