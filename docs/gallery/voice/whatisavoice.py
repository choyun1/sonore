"""What is a voice: what makes one, how voices differ, and the two talkers every speech page uses.

This script is the gallery page https://choyun1.github.io/sonore/gallery/whatisavoice.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/voice/whatisavoice.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # What is a voice
#
# A voice begins as a buzz made by the vocal folds in the larynx, and the throat and mouth shape
# that buzz into the vowels and consonants of speech. This page describes the ways two voices can
# differ: in pitch, in how steady each cycle of the buzz is, in how much breath noise it carries,
# in how pressed or relaxed it sounds, and in the size of the speaker's vocal tract. Each section
# plays the difference, on short vowels or on a recorded sentence, describes it in words, and then
# defines the number that measures it. The longer definitions are folded away under "Show
# mathematical detail" and open with a click. The other three voice pages build on the terms introduced here:
# [The source-filter model](sourcefilter.html) builds the model, [A richer source-filter
# model](richer.html) refines it, and [Rebuilding and changing a voice](voice.html) uses it to
# change a voice.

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
# ## The two talkers
#
# Every page about speech in this gallery uses one sentence, "Providence had delivered him
# through the maelstrom," read by two talkers from the CMU ARCTIC corpus (Kominek and Black,
# 2004): a male talker (speaker bdl) and a female talker (speaker slt), both recorded at 16 kHz.
# Each analysis is shown on both, because what an analysis gets right on one voice it can get
# wrong on another, and the most common reason is pitch. Each talker is one person: the numbers
# on this page describe these two recordings, not men and women in general. Where a page needs
# averages over many talkers, it cites them.
#
# The code every speech page starts from: the two recordings, each with the pitch track that
# `so.f0_track` measures (see [Measuring the source:
# pitch](sourcefilter.html#h-measuring-the-source-pitch)), and a figure with one column per talker.

# %%
# The two talkers, by the CMU ARCTIC speaker names. Sources: docs/speech/SOURCES.md.
SPEAKERS = {"Male talker": "bdl", "Female talker": "slt"}
talkers = {
    label: finish(so.load(fetch(f"docs/speech/{speaker}_arctic_a0131.flac")))
    for label, speaker in SPEAKERS.items()
}
tracks = {label: so.f0_track(snd) for label, snd in talkers.items()}


def show_pair(sounds, title, contours=None, fmax=5000):
    """One column per talker: the waveform, and a narrowband spectrogram (Hann 33 ms, which
    resolves the harmonics of both voices) with the pitch track over it if one is given.
    Returns the figure and, for each talker, the panels the playhead follows."""
    fig = plt.figure(figsize=(10, 4.4), layout="constrained")
    columns = fig.subfigures(1, 2)
    playhead = {}
    for column, (label, snd) in zip(columns, sounds.items(), strict=True):
        top, bottom = column.subplots(2, 1, sharex=True, height_ratios=[0.4, 1])
        snd.plot(top, color="k", lw=0.4)
        top.set(title=f"{label}: {title}", xlabel="", ylabel="")
        so.STFT(snd, win_dur=0.0333, hop_dur=0.002).plot(bottom, db_range=70, colorbar=False, fmax=fmax)
        bottom.set_title("Spectrogram (Hann 33 ms)")
        if contours is not None:
            track = contours[label]
            bottom.plot(track.t, np.where(track.voiced[0], track.f0[0], np.nan), color="c", lw=1.2)
        for ax in (top, bottom):
            ax.set_xlim(0, snd.duration)
        playhead[label] = [top, bottom]
    return fig, playhead


# %% [about]
# Here each talker reads the sentence. The words line up closely, and the female talker's reading
# is 0.1 s longer. The female talker's harmonics, the horizontal lines, are visibly farther apart.

# %% [demo tk1] The sentence, read by each talker
sounds = talkers
fig, playhead = show_pair(sounds, "the sentence")

# %% [markdown]
# ## What makes a voice
#
# Air from the lungs flows up the windpipe and through the larynx, where the two vocal folds
# sit across the airway. Held together under the right tension, they open and close in a
# regular cycle, letting air through in puffs: a buzz at the **fundamental frequency** $F_0$, the
# rate of the puffs, with harmonics at every multiple of it. Held apart, the air rushes through
# as turbulence, a hiss. Either way the larynx is the **source**. Above it, the throat, mouth,
# and (when the velum is open) the nose form a tube from the larynx to the lips, the **vocal
# tract**, which resonates at a few frequencies set by its shape, the **formants**, and so passes
# some frequencies of the source more than others. The tract is the **filter**. At the lips the
# sound radiates into the air, which favors high frequencies by about 6 dB per octave.
#
# The diagram below draws this chain for one vowel: the harmonics of the buzz, the gain of the
# vocal tract, and their product, which is what reaches a listener.

# %%
FS = 16000
# The vowel of "hod" as five formants (frequency, bandwidth) in Hz: Peterson and Barney's (1952)
# male and female F1 to F3, with F4 and F5 as on the source-filter page.
HOD = {
    "Male talker": [(730, 60), (1090, 90), (2440, 150), (3500, 200), (4500, 250)],
    "Female talker": [(850, 60), (1220, 90), (2810, 150), (4100, 200), (4900, 250)],
}


def resonator_gain(freq, bandwidth, f):
    """The gain of Klatt's digital resonator at frequencies f (the formula behind so.resonator)."""
    c = -np.exp(-2 * np.pi * bandwidth / FS)
    b = 2 * np.exp(-np.pi * bandwidth / FS) * np.cos(2 * np.pi * freq / FS)
    z = np.exp(-2j * np.pi * f / FS)
    return np.abs((1 - b - c) / (1 - b * z - c * z**2))


def tract_gain_db(f, table):
    return 20 * np.log10(np.prod([resonator_gain(freq, bandwidth, f) for freq, bandwidth in table], axis=0))


# %% [about]
# The left panel shows the source, the harmonics of a modal glottal pulse (the LF model at Rd 1)
# at 120 Hz, whose levels fall off with frequency. The middle panel shows the filter, the gain of
# the vocal tract shaped for "hod" with the male formants, plus the radiation from the lips. The
# right panel shows the product, the vowel as it reaches a listener. Each harmonic lands on the
# source's level plus the filter's gain at its frequency, so the harmonics sample the formants
# rather than drawing them.

# %% [figure vd1] Source, filter, and the vowel that reaches a listener
F0_DIAGRAM = 120.0
harmonic_numbers = np.arange(1, int(5000 / F0_DIAGRAM) + 1)
harmonic_freqs = harmonic_numbers * F0_DIAGRAM
source_db = 20 * np.log10(np.abs(so.lf_harmonics(harmonic_numbers, 1.0)))
source_db -= source_db[0]
fine = np.linspace(50, 5000, 2000)
radiation_db = 20 * np.log10(np.abs(1 - np.exp(-2j * np.pi * fine / FS)))
filter_db = tract_gain_db(fine, HOD["Male talker"]) + radiation_db
output_db = source_db + np.interp(harmonic_freqs, fine, filter_db)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0), layout="constrained")
axes[0].stem(harmonic_freqs, source_db, linefmt="C3-", markerfmt="C3o", basefmt=" ")
axes[0].set(title="Source: the vocal folds (LF pulse, Rd 1, 120 Hz)", ylabel="Level [dB]", ylim=(-60, 5))
axes[1].plot(fine, filter_db, color="c", lw=1.5)
axes[1].set(title='Filter: the vocal tract shaped for "hod", and the lips', ylim=(-30, 35))
axes[2].plot(fine, filter_db + np.interp(fine, harmonic_freqs, source_db), color="0.7", lw=0.8)
axes[2].stem(harmonic_freqs, output_db, linefmt="k-", markerfmt="ko", basefmt=" ")
axes[2].set(title="Radiated: source + filter at each harmonic", ylim=(-60, 25))
for ax in axes:
    ax.set(xlim=(0, 5000), xlabel="Frequency [Hz]")
    ax.grid(ls=":")
for x in (0.345, 0.675):
    fig.text(x, 0.5, "→", fontsize=22, ha="center", va="center")

# %% [markdown]
# In symbols, the spectrum $S(f)$ that reaches a listener is the spectrum of the source, $E(f)$,
# multiplied by the gain of the vocal tract, $H(f)$, and by the gain of the radiation from the
# lips, $R(f)$:
#
# $$S(f) = E(f)\,H(f)\,R(f).$$
#
# On a decibel scale the product becomes a sum, and that is what the diagram shows: each
# harmonic's level is the source's level plus the two gains at its frequency. Everything that
# follows on the voice pages is about measuring the source and the filter from their product,
# changing one, and putting them back together.

# %% [math]
# The vocal folds open once every period $T_0$, so the source repeats with the fundamental
# frequency $F_0 = 1/T_0$, and its spectrum has a line at every harmonic $kF_0$, with complex
# amplitude $E_k$:
#
# $$E(f) = \sum_{k \ge 1} E_k\, \delta(f - kF_0).$$
#
# [The source-filter model](sourcefilter.html) writes the same product as $S = EH$, with the
# radiation folded into the other two. In decibels the product becomes a sum, so the level of
# harmonic $k$ is the source's level plus the two gains at its frequency:
#
# $$L_k = 20\log_{10}|E_k| + 20\log_{10}|H(kF_0)| + 20\log_{10}|R(kF_0)|.$$
#
# The tract in the diagram is five formants in cascade, each the second-order resonator of Klatt's (1980)
# synthesizer. For a formant at $F_i$ Hz with bandwidth $b_i$ Hz, sampled at $f_s$,
#
# $$H(f) = \prod_{i=1}^{5} \left|\frac{A_i}{1 - B_i z^{-1} - C_i z^{-2}}\right|_{z = e^{j 2\pi f / f_s}},$$
#
# with $C_i = -e^{-2\pi b_i / f_s}$, $B_i = 2 e^{-\pi b_i / f_s} \cos(2\pi F_i / f_s)$, and
# $A_i = 1 - B_i - C_i$, which makes the gain 1 at 0 Hz. Each formant is a pair of poles of $H$ at
# $z = e^{-\pi b_i / f_s}\, e^{\pm j 2\pi F_i / f_s}$: the angle sets the frequency, and the
# closer the poles lie to the unit circle, the narrower the bandwidth and the sharper the peak.
# The lips act as a first difference,
#
# $$R(f) = \left|1 - e^{-j 2\pi f / f_s}\right| = 2 \sin(\pi f / f_s),$$
#
# which doubles, that is rises by 6 dB, with every octave well below $f_s / 2$.

# %% [markdown]
# ## How voices differ
#
# Two voices saying the same words differ in the source, in the filter, or in both. For each
# difference below, the page says whether it lies in the source or the filter, and how it is
# measured. Where sonore computes the measure, the page that does so is linked, and where it does
# not, that is said. Clinical voice reports also rate voices by ear, on scales such as GRBAS
# (Hirano, 1981: grade, roughness, breathiness, asthenia, strain) and CAPE-V (Kempster et al.,
# 2009). The measures below are the acoustic quantities those ratings are usually compared with.
# This page makes no claim about how its sounds would be rated.

# %% [markdown]
# ### Pitch
#
# Pitch is a property of the source. It is the rate at which the vocal folds open and close,
# $F_0$, which is set by their length, mass, and tension. Longer and heavier folds vibrate more
# slowly, which is most of why adult male voices are lower (Titze, 1989). A voice has a level
# (where $F_0$ sits), a range (how far it moves), and a variability (how much it moves from moment
# to moment). All three are **measured** from an F0 track, the pitch measured every few
# milliseconds over the voiced parts of the sound.

# %% [aside] Pitch and F0
# Hearing science keeps two words apart here. $F_0$ is a physical quantity, the rate at which the
# waveform repeats, measured in hertz. Pitch is what a listener hears: the American standard on
# acoustical terms defines it as the attribute of auditory sensation by which sounds can be ordered
# on a scale from low to high (ANSI, 1994). For a voice the two go together, so voice science often
# says pitch for $F_0$, and so does this page. For other sounds they can part. A tone whose
# fundamental has been taken out is still heard at the fundamental's pitch ([Pitch of complex
# tones](complexpitch.html#h-pitch-without-a-fundamental)). [The singing voice](singing.html) has a
# note on how the symbol $F_0$ itself is written.

# %% [markdown]
# Voice science measures the distance between two pitches in semitones, as musicians do, because
# a semitone is the same ratio of frequencies wherever it lies. The interval from $f_1$ to $f_2$ is
#
# $$\Delta(f_1, f_2) = 12 \log_2 \frac{f_2}{f_1}$$
#
# semitones, so an octave (a doubling of frequency) is 12 semitones and a fifth (a ratio of 3/2)
# about 7. The level in the table below is the median of the track, the range is the middle 90%
# of it, and the variability is its standard deviation in semitones, the typical distance of the
# pitch from its median.

# %% [math]
# The track gives $F_0[n]$ at its $N$ voiced time windows. The level is the median $\tilde F_0$.
# The range runs from the 5th percentile $P_5$ to the 95th $P_{95}$ and is $\Delta(P_5, P_{95})$
# semitones wide. The variability is the standard deviation of the track in semitones,
#
# $$\sigma = \sqrt{\frac{1}{N} \sum_{n=1}^{N} \left(s_n - \bar s\right)^2}, \qquad
# s_n = 12 \log_2 \frac{F_0[n]}{\tilde F_0},$$
#
# with $\bar s$ the mean of the $s_n$. The reference $\tilde F_0$ only sets where zero is, so it
# does not change $\sigma$.

# %%
voiced_f0 = {label: track.f0[0][track.voiced[0]] for label, track in tracks.items()}
pitch_stats = {}
for label, f0 in voiced_f0.items():
    low, middle, high = np.percentile(f0, [5, 50, 95])
    pitch_stats[label] = dict(median=middle, low=low, high=high, sd=np.std(12 * np.log2(f0 / middle)))
ratio = pitch_stats["Female talker"]["median"] / pitch_stats["Male talker"]["median"]


NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def note_name(frequency):
    """The nearest note of the equal-tempered scale with A4 at 440 Hz, and how many cents (hundredths
    of a semitone) the frequency lies above (+) or below (-) it."""
    semitones_above_c0 = 12 * np.log2(frequency / 440) + 57  # A4 is 57 semitones above C0
    nearest = round(semitones_above_c0)
    return f"{NOTE_NAMES[nearest % 12]}{nearest // 12}, {100 * (semitones_above_c0 - nearest):+.0f} cents"


# %% [markdown]
# {{ markdown_table(
#     ["Talker", "Median [Hz]", "Median as a note", "Middle 90% [Hz]", "Middle 90% [semitones]",
#      "SD [semitones]"],
#     [[label, s["median"], note_name(s["median"]), f"{s['low']:.0f} to {s['high']:.0f}",
#       12 * np.log2(s["high"] / s["low"]), s["sd"]]
#      for label, s in pitch_stats.items()],
#     digits=[0, 0, 0, 0, 1, 1],
# ) }}
#
# The female talker's voice is about half as high again as the male talker's. The ratio is
# {{ f"{ratio:.2f}" }}, or {{ f"{12 * np.log2(ratio):.1f}" }} semitones, a little more than a fifth
# (seven semitones, 1.50) and well short of an octave. The male talker's pitch also moves more:
# {{ f"{pitch_stats['Male talker']['sd']:.1f}" }} semitones of standard deviation against
# {{ f"{pitch_stats['Female talker']['sd']:.1f}" }}.

# %% [about]
# The figure shows both pitch tracks against time, on a logarithmic frequency axis, where equal
# intervals are equal distances, and the share of voiced time windows at each pitch. The dashed
# lines are the medians.

# %% [figure tk2] The two pitch tracks
fig, (left, right) = plt.subplots(
    1, 2, figsize=(10, 3.2), layout="constrained", width_ratios=[3, 1], sharey=True
)
bins = np.geomspace(70, 300, 41)
for color, (label, track) in zip(("C0", "C3"), tracks.items(), strict=True):
    left.plot(track.t, np.where(track.voiced[0], track.f0[0], np.nan), color=color, lw=1.2, label=label)
    right.hist(voiced_f0[label], bins=bins, orientation="horizontal", color=color, alpha=0.6, density=True)
    for ax in (left, right):
        ax.axhline(np.median(voiced_f0[label]), color=color, ls="--", lw=0.8)
so.plotting.log_frequency_axis(left)
left.set(xlabel="Time (s)", ylabel="F0 (Hz)", title="so.f0_track, voiced time windows")
left.set_yticks([80, 100, 125, 160, 200, 250], ["80", "100", "125", "160", "200", "250"])
left.set_yticks([], minor=True)
left.legend(loc="upper right", fontsize=8)
right.set(xlabel="Share of voiced windows", title="Distribution")
right.set_xticks([])

# %% [markdown]
# ### Cycle-to-cycle irregularity
#
# Cycle-to-cycle irregularity is also a property of the source. No two cycles of the vocal folds
# are exactly the same length or the same strength. **Jitter** measures how much the length of a
# cycle changes from one cycle to the next, and **shimmer** how much its peak amplitude changes.
# Both are usually given in percent: a local jitter of 1% means that neighboring cycles differ in
# length by 1% of the average cycle, on average. With $T_i$ the length of the $i$-th of $N$
# consecutive periods and $A_i$ its peak amplitude, the local jitter and shimmer that Praat's voice
# report gives (Boersma & Weenink, manual pages "Voice 2. Jitter" and "Voice 3. Shimmer") are the
# mean absolute difference between neighbors over the mean,
#
# $$J = \frac{\frac{1}{N-1} \sum_{i=2}^{N} |T_i - T_{i-1}|}{\frac{1}{N} \sum_{i=1}^{N} T_i},
# \qquad
# S = \frac{\frac{1}{N-1} \sum_{i=2}^{N} |A_i - A_{i-1}|}{\frac{1}{N} \sum_{i=1}^{N} A_i}.$$
#
# Clinical reports give them for a sustained vowel, where the voice is meant to be steady.
#
# The vowel of "hod" below is held for a second at a steady pitch, three times, with the cycle
# lengths drawn at random so that the local jitter is about 0.3%, 1%, and 3%.

# %% [math]
# Shimmer is also given in decibels, as the mean of $|20 \log_{10}(A_i / A_{i-1})|$. Both
# are read from marks on each individual cycle of the waveform. The other variants in Praat's
# report average over more neighbors: RAP over three periods and PPQ5 over five for jitter, APQ3,
# APQ5, and APQ11 for shimmer.
#
# In sonore, `so.period_marks` puts one mark on each glottal cycle along the voiced stretches of a
# `so.f0_track` track. From each mark it steps one tracked period ahead and moves the next mark to
# where the period's waveform best matches the one before it (waveform matching, Titze & Liang,
# 1993). `PeriodMarks.jitter` and `PeriodMarks.shimmer` then give the variants above, written from
# the Praat manual's definitions and with its rules for which periods count. A period's amplitude
# is read over one period centered on its mark, as the peak or, with `amplitude="rms"`, as the
# RMS. The checks against Praat and against synthetic vowels whose cycles are known are in the
# design note
# [voice-measures.md](https://github.com/choyun1/sonore/blob/main/docs/design/views/voice-measures.md).
# Elsewhere in the gallery, what jitter and shimmer do to an analysis is read as noise ([Fit the
# harmonics, keep the rest](richer.html#h-fit-the-harmonics-keep-the-rest)).
#
# The vowels below use an LF pulse at $R_d = 1$ (`so.glottal_source`), each cycle stretched to its
# own length, through the five formant resonators of "hod". A stretched pulse closes at the same
# fraction $t_e$ of its length, so the interval between two closures, which is what a mark on the
# waveform sees, is $(1 - t_e) T_i + t_e T_{i+1}$; the jitter set below is the jitter of those
# intervals.

# %%
JITTERS = (0.003, 0.01, 0.03)
VOWEL_PITCH = {"Male talker": 110, "Female talker": 200}
pulse_phase = np.linspace(0, 1, 100_001)[:-1]
CLOSURE = pulse_phase[np.argmin(so.lf_pulse(pulse_phase, 1.0))]  # t_e of the Rd 1 pulse, 0.65


def local_jitter(periods):
    """Local jitter: mean absolute difference between neighboring periods, over the mean period."""
    return np.mean(np.abs(np.diff(periods))) / np.mean(periods)


def jittered_vowel(label, jitter, seed, duration=1.0, formants=None):
    """The vowel of "hod" at a talker's formants (or the given (frequency, bandwidth) pairs) and a
    steady pitch whose closure-to-closure intervals have about the given local jitter. Returns the
    sound and the jitter of those intervals as set."""
    rng = np.random.default_rng(seed)
    f0 = VOWEL_PITCH[label]
    # Independent Gaussian cycle lengths with standard deviation sd have a local jitter of
    # 2 sd / sqrt(pi). Mixing neighbors into closure intervals shrinks it by this factor.
    mixing = np.sqrt(CLOSURE**2 + (1 - 2 * CLOSURE) ** 2 + (1 - CLOSURE) ** 2) / np.sqrt(2)
    spread = jitter * np.sqrt(np.pi) / 2 / mixing
    cycle_lengths = (1 + spread * rng.standard_normal(int(1.2 * duration * f0))) / f0
    starts = np.concatenate([[0.0], np.cumsum(cycle_lengths)])
    starts = starts[starts < duration - 1e-3]
    # An F0 contour that holds each cycle's own F0 from its start to the next one's.
    times = np.concatenate([[0.0], np.repeat(starts[1:], 2), [duration]])
    times[1::2] -= 1e-6
    contour = (times, np.repeat(1 / cycle_lengths[: len(starts)], 2))
    snd = so.glottal_source(duration, FS, contour, rd=1.0)
    for frequency, bandwidth in formants or HOD[label]:
        snd = so.resonator(snd, frequency, bandwidth)
    closures = starts[:-1] + CLOSURE * np.diff(starts)
    return snd.ramp(0.02), local_jitter(np.diff(closures))


vowels = {
    label: [jittered_vowel(label, jitter, seed) for seed, jitter in enumerate(JITTERS)] for label in talkers
}
vowel_jitter = {}  # label -> (jitter set, jitter measured) per level, in percent
jitter_rows = []  # vowel, jitter set, measured, shimmer [%], HNR [dB], voiced [%]
for label, made in vowels.items():
    vowel_jitter[label] = []
    for snd, jitter_set in made:
        vowel_track = so.f0_track(snd)
        marks = so.period_marks(snd, vowel_track)
        vowel_jitter[label].append((100 * jitter_set, 100 * marks.jitter()[0]))
        jitter_rows.append(
            [f"{label}'s", 100 * jitter_set, 100 * marks.jitter()[0], 100 * marks.shimmer()[0],
             np.nanmedian(vowel_track.hnr[0]), 100 * vowel_track.voiced[0].mean()]
        )  # fmt: skip

# The 3% vowel at 200 Hz again, with the first two formants' bandwidths widened so that they ring
# for a shorter time than a period.
BROAD = [(850, 250), (1220, 375)] + HOD["Female talker"][2:]
broad, broad_set = jittered_vowel("Female talker", JITTERS[2], 2, formants=BROAD)
broad_track = so.f0_track(broad)
broad_measured = 100 * so.period_marks(broad, broad_track).jitter()[0]
broad_voiced = 100 * broad_track.voiced[0].mean()
jitter_rows.append(
    ["Female talker's, F1 and F2 broad", 100 * broad_set, broad_measured, np.nan, np.nan, broad_voiced]
)
(male_set, male_measured), (female_set, female_measured) = (vowel_jitter[label][2] for label in talkers)

# %% [about]
# Here the vowel of "hod" is held for a second, three times, with the cycle lengths jittered by
# about 0.3%, 1%, and 3%. Nothing else changes: the pulse shape is the same, every cycle has the
# same strength, and no noise is added.
#
# **Listen for:** the buzz growing rougher from the first vowel to the third, at the same pitch
# and the same vowel.

# %% [demo jt1] One vowel, three jitters
sounds = {
    label: finish(so.concat([part for snd, _ in made for part in (snd, so.silence(0.2, FS))][:-1]))
    for label, made in vowels.items()
}
fig, playhead = show_pair(sounds, "jitter 0.3%, 1%, 3%")

# %% [markdown]
# The table gives, for each vowel, the jitter set and the jitter `so.period_marks` measures, with
# the shimmer, the median HNR, and the share of the vowel the tracker calls voiced. The last row is
# the 3% vowel at the female pitch with its first two formants broadened.
#
# {{ markdown_table(
#     ["Pitch and formants", "Jitter set [%]", "Jitter measured [%]", "Shimmer [%]", "HNR [dB]",
#      "Voiced [%]"],
#     jitter_rows,
#     digits=[0, 2, 2, 2, 1, 0],
# ) }}
#
# At the lowest level the measured jitter is within a few hundredths of a percent of the jitter set
# for both pitches. It reads lower than the jitter set as the jitter grows, a little at the male
# pitch, 110 Hz ({{ f"{male_measured:.2f}" }}% for {{ f"{male_set:.2f}" }}% set), and by about a third at
# the female pitch, 200 Hz ({{ f"{female_measured:.2f}" }}% for {{ f"{female_set:.2f}" }}% set).
# At that level the tracker also calls fewer time windows voiced ("voiced" column), so fewer periods
# are marked. The formants' ringing is the cause: the first formant's 60 Hz bandwidth decays by a
# factor of $e$ in about 5 ms, as long as a period at 200 Hz, so each period's waveform carries the
# cycles before it. With the first two bandwidths widened
# to 250 and 375 Hz (last row), the same vowel reads {{ f"{broad_measured:.2f}" }}% for
# {{ f"{100 * broad_set:.2f}" }}% set. The shimmer is not
# zero although every cycle is equally strong: each cycle's peak sits on the formants' ringing from the
# cycles before it, which a cycle of a different length catches at a different phase. The design note
# measures this: no way of reading a cycle's amplitude, Praat's included, returns the shimmer that was put
# in. The harmonics-to-noise ratio, defined next, counts all of the jitter as noise.
#
# The reading also moves with the pitch. On the design note's vowel with 1% jitter, swept from 90 to
# 250 Hz, `so.period_marks` reads between 0.49 and 1.23 times the jitter set and Praat between 0.53
# and 1.09 times, the two rising and falling together (claim C8 there). So a jitter reading on one
# vowel is good to within a few tens of percent, from either program.
#
# Shimmer can be heard the same way. The vowel below keeps every cycle the same length and instead
# scales each cycle's pulse by a random gain, so that the local shimmer of the gains is about 2%, 6%,
# and 15%.

# %%
SHIMMERS = (0.02, 0.06, 0.15)


def local_shimmer(amplitudes):
    """Local shimmer: mean absolute difference between neighboring amplitudes, over the mean."""
    return np.mean(np.abs(np.diff(amplitudes))) / np.mean(amplitudes)


def shimmered_vowel(label, shimmer, seed, duration=1.0):
    """The vowel of "hod" at a talker's formants and a steady pitch, each cycle's pulse scaled by
    its own gain so that the gains have about the given local shimmer. Returns the sound and the
    shimmer of the gains as set."""
    rng = np.random.default_rng(seed)
    f0 = VOWEL_PITCH[label]
    n_cycles = int(duration * f0)
    # Log-normal gains stay positive; for small spreads their local shimmer is 2 sd / sqrt(pi).
    gains = np.exp(shimmer * np.sqrt(np.pi) / 2 * rng.standard_normal(n_cycles + 1))
    source = so.glottal_source(duration, FS, f0, rd=1.0)
    # Cycle k runs from k / f0 to (k + 1) / f0; its gain holds over the whole cycle.
    cycle = np.floor(np.arange(source.data.shape[0]) / FS * f0).astype(int)
    snd = so.Sound(source.data * gains[cycle][:, None], FS)
    for frequency, bandwidth in HOD[label]:
        snd = so.resonator(snd, frequency, bandwidth)
    return snd.ramp(0.02), local_shimmer(gains[:n_cycles])


loud_vowels = {
    label: [shimmered_vowel(label, shimmer, seed) for seed, shimmer in enumerate(SHIMMERS)]
    for label in talkers
}
vowel_shimmer = {}  # label -> (shimmer set, peak shimmer measured, RMS shimmer measured), in percent
shimmer_rows = []  # vowel, shimmer set, peak and RMS shimmer measured, jitter [%], HNR [dB]
for label, made in loud_vowels.items():
    vowel_shimmer[label] = []
    for snd, shimmer_set in made:
        vowel_track = so.f0_track(snd)
        marks = so.period_marks(snd, vowel_track)
        peak, rms = 100 * marks.shimmer()[0], 100 * marks.shimmer(amplitude="rms")[0]
        vowel_shimmer[label].append((100 * shimmer_set, peak, rms))
        shimmer_rows.append(
            [f"{label}'s", 100 * shimmer_set, peak, rms,
             100 * marks.jitter()[0], np.nanmedian(vowel_track.hnr[0])]
        )  # fmt: skip
(_, male_peak, male_rms), (_, female_peak, female_rms) = (vowel_shimmer[label][2] for label in talkers)
male_high_set, female_high_set = (vowel_shimmer[label][2][0] for label in talkers)

# %% [about]
# Here the vowel of "hod" is held for a second, three times, with each glottal cycle's strength
# scaled at random by about 2%, 6%, and 15% from one cycle to the next. Nothing else changes: every
# cycle has the same length and the same pulse shape, and no noise is added.
#
# **Listen for:** the level flickering from cycle to cycle, from not at all in the first vowel to
# a rough, uneven buzz in the third, at the same pitch and the same vowel.

# %% [demo sh1] One vowel, three shimmers
sounds = {
    label: finish(so.concat([part for snd, _ in made for part in (snd, so.silence(0.2, FS))][:-1]))
    for label, made in loud_vowels.items()
}
fig, playhead = show_pair(sounds, "shimmer 2%, 6%, 15%")

# %% [markdown]
# The table gives, for each vowel, the shimmer set and the shimmer `so.period_marks` measures from
# each cycle's peak and from its RMS, with the jitter and the median HNR.
#
# {{ markdown_table(
#     ["Pitch and formants", "Shimmer set [%]", "Peak shimmer [%]", "RMS shimmer [%]", "Jitter [%]",
#      "HNR [dB]"],
#     shimmer_rows,
#     digits=[0, 2, 2, 2, 2, 1],
# ) }}
#
# Here the peak shimmer follows the shimmer set within about 7% at the male pitch
# ({{ f"{male_peak:.1f}" }}% for {{ f"{male_high_set:.1f}" }}% set at the highest level) and reads lower at
# the female pitch ({{ f"{female_peak:.1f}" }}% for {{ f"{female_high_set:.1f}" }}%), probably for the same
# reason as the jitter above, the ringing of the cycles before [not measured]. The RMS reading is lower again
# ({{ f"{male_rms:.1f}" }}% and {{ f"{female_rms:.1f}" }}%). The jitter measured stays below 0.4%, though
# every cycle has the same length.
#
# ### Noise in the voice
#
# Noise in the voice is also a property of the source. Turbulence at the glottis adds a hiss to
# the buzz, which is heard as breathiness, and irregular vibration adds a rougher kind of noise,
# heard as hoarseness. Two measures are common.
#
# The **harmonics-to-noise ratio** (HNR; Yumoto, Gould & Baer, 1982) compares the power of the
# periodic part of the voice, $P_H$, with the power of the rest, $P_N$, in decibels:
#
# $$\mathrm{HNR} = 10 \log_{10} \frac{P_H}{P_N} \ \text{dB}.$$
#
# An HNR of 20 dB means that the periodic part carries 100 times the power of the noise. The
# measure depends on how the periodic part is separated from the rest; the fold below gives three
# ways of doing it, and the last is the one sonore uses.

# %% [math]
# Yumoto et al. took $n$ consecutive periods $x_i(t)$, $0 \le t < T_0$, of a sustained vowel,
# called their average $\bar x(t) = \frac{1}{n} \sum_i x_i(t)$ the harmonic part and the
# differences from it the noise:
#
# $$\mathrm{HNR} = 10 \log_{10} \frac{n \int_0^{T_0} \bar x(t)^2 \, dt}
# {\sum_{i=1}^{n} \int_0^{T_0} \left(x_i(t) - \bar x(t)\right)^2 dt} \ \text{dB}.$$
#
# [A source that is partly noise](richer.html#h-a-source-that-is-partly-noise) separates the two
# frequency by frequency instead, as an aperiodicity: at each time and frequency, the share of the
# power that is noise, $a^2 = P_N / (P_H + P_N)$ for harmonic power $P_H$ and noise power $P_N$.
# Where the share is $a^2$, the HNR is
#
# $$\mathrm{HNR} = 10 \log_{10} \frac{1 - a^2}{a^2} \ \text{dB},$$
#
# so a noise share of -20 dB (1% of the power) is an HNR of about 20 dB.
#
# `F0Track.hnr` reads a broadband HNR in every time window from the score $r$ that `so.f0_track`
# already computes, the correlation between a stretch of the sound and the same stretch one
# period later. For a periodic sound plus independent noise, $r$ is the periodic part's share of
# the power, $P_H / (P_H + P_N)$, so (Boersma, 1993)
#
# $$\mathrm{HNR} = 10 \log_{10} \frac{r}{1 - r} \ \text{dB}.$$

# %% [markdown]
# **Cepstral peak prominence** (CPP; Hillenbrand, Cleveland & Erickson, 1994) needs no pitch
# track. The cepstrum is, loosely, the spectrum of the log spectrum: the evenly spaced harmonics of
# a voice make a ripple in the log spectrum, and the ripple makes a peak in the cepstrum at the
# period of the voice ([Pitch from the cepstrum](sourcefilter.html#h-pitch-from-the-cepstrum)).
# CPP is the height of that peak above the trend of the rest of the cepstrum, in dB. A regular
# voice with strong harmonics has a tall peak, and noise and irregularity both flatten it. It is
# among the acoustic measures clinical studies most often report against ratings of breathiness
# and overall dysphonia. `Cepstrum.peak_prominence` computes it in every time window, and both
# measures are in the table at the end of the page.

# %% [math]
# With the cepstrum of a time window $c(q) = \mathcal{F}^{-1}\{\ln |X(f)|\}(q)$, taken in
# decibels, $C(q) = 20 \log_{10} |c(q)|$, and $\hat C(q) = \alpha q + \beta$ the straight line
# fitted to $C$ by least squares,
#
# $$\mathrm{CPP} = C(q^*) - \hat C(q^*), \qquad
# q^* = \arg\max_{1/F_{\max} \,\le\, q \,\le\, 1/F_{\min}} C(q),$$
#
# in dB, the peak searched for among the periods a voice can have.

# %% [markdown]
# ### Phonation type
#
# Phonation type is a property of the source too. How the vocal folds are held changes the shape
# of each glottal pulse. Pressed together, they close abruptly, and the sharp closure makes strong
# high harmonics. Held loosely, they close gradually, leaving little but the fundamental and
# letting air leak through as noise. Voice scientists describe the range from pressed (or tense,
# strained) through modal to breathy (lax). The LF model of the glottal pulse sums up the shape of
# the pulse in one number, $R_d$, which runs from about 0.3 for a pressed voice to 2.7 for a
# breathy one (Fant, 1995).

# %%
VOWEL_DUR = 1.0
RDS = {0.5: "tense, Rd 0.5", 1.0: "modal, Rd 1", 2.5: "lax, Rd 2.5"}
PITCHES = {"Male talker": ([0, VOWEL_DUR], [130, 100]), "Female talker": ([0, VOWEL_DUR], [230, 200])}


def onoff(dur, level=60, on=0.02, off=0.05):
    """An amplitude track: up over `on` seconds, down over the last `off` seconds."""
    return ([0, on, dur - off, dur], [0, level, level, 0])


def hod_vowels(label):
    """The vowel of "hod" with a talker's formants and pitch, three times with a tense, a modal and
    a lax LF pulse (so.klatt_synthesize's SS=3 source with RD), with a gap between."""
    formants = {f"F{i}": freq for i, (freq, _) in enumerate(HOD[label], start=1)}
    parts = []
    for rd in RDS:
        snd = so.klatt_synthesize(
            VOWEL_DUR, FS, F0=PITCHES[label], AV=onoff(VOWEL_DUR), SS=3, RD=rd, **formants
        )
        parts += [snd, so.silence(0.2, FS)]
    return finish(so.concat(parts[:-1]))


# %% [about]
# Here the vowel of "hod" is played three times with everything the same except the pulse, which
# is tense (Rd 0.5), modal (Rd 1) and lax (Rd 2.5), with the male formants and pitch and with the
# female ones. The vowel stays the same, and the voice goes from pressed and bright to soft and
# muffled. Since the pulse sets the level of each harmonic by its number, the same Rd at the
# higher pitch spreads the same levels over a wider range of frequencies. A lax pulse alone sounds
# soft rather than breathy. Klatt & Klatt (1990) found aspiration noise the most important cue to
# breathiness, which is why [A breathy vowel](sourcefilter.html#d-fn3) adds it.

# %% [demo fq3] One vowel, three voices
sounds = {label: hod_vowels(label) for label in talkers}
fig, playhead = show_pair(sounds, "Rd 0.5, 1, 2.5")

# %% [markdown]
# Phonation type is **measured** on the tilt of the source spectrum. The most common measure is
# **H1–H2**, the level of the first harmonic minus the level of the second, in dB,
#
# $$\mathrm{H1{-}H2} = L_1 - L_2,$$
#
# which rises as the voice gets breathier. A second measure, **H1–A3**, compares the first
# harmonic with the strongest harmonic near the third formant (Hanson, 1997). [Voice
# quality](sourcefilter.html#h-voice-quality) draws the pulses and their spectra.

# %% [math]
# With $L(f)$ the spectrum of a time window in dB and $L_k$ the level of harmonic $k$, taken as
# the largest value of $L$ within $F_0/4$ of $kF_0$,
#
# $$L_k = \max_{|f - kF_0| < F_0/4} L(f), \qquad \mathrm{H1{-}H2} = L_1 - L_2, \qquad
# \mathrm{H1{-}A3} = L_1 - \max_{k \in \mathcal{K}_3} L_k,$$
#
# with $\mathcal{K}_3$ the harmonics under the third formant. The LF model's single number for
# the shape of the pulse is (Fant, 1995)
#
# $$R_d = \frac{U_0}{0.11\, E_e T_0},$$
#
# with $U_0$ the peak glottal flow, $E_e$ the strength of the closure (the negative peak of the
# flow's derivative) and $T_0$ the period. Fant fitted H1–H2 to it as
#
# $$\mathrm{H1{-}H2} \approx -7.6 + 11.1\, R_d \ \text{dB}.$$

# %% [markdown]
# ### Vocal effort
#
# Vocal effort changes both the source and the filter. A voice raised to be heard over noise or
# distance is not only louder. The glottal pulses close more sharply, so the spectrum flattens and
# the high harmonics gain more than the low ones. $F_0$ rises, and the mouth opens wider and the
# first formant rises with it (Traunmüller & Eriksson, 2000). So effort is read from the spectral
# tilt, the pitch, and F1 together, relative to the same talker speaking normally. The **tilt** is
# the slope, in dB per octave, of the straight line that best fits a spectrum's level against
# log frequency.
#
# A single recording with no quiet or loud counterpart gives no effort measure, so effort is **not
# measured** here.

# %% [math]
# Over a band of frequencies $\Phi$, with $L(f)$ the level in dB, the tilt is the slope $b$ of
#
# $$(a, b) = \arg\min_{a, b} \sum_{f \in \Phi} \left(L(f) - a - b \log_2 f\right)^2.$$

# %% [markdown]
# ### Size: the spectral envelopes
#
# Size is a property of the filter. A longer vocal tract resonates lower. The simplest tract, a
# uniform tube of length $\ell$ closed at the glottis and open at the lips, resonates where a
# quarter wavelength, or an odd multiple of one, fits in it (Fant, 1960):
#
# $$F_k = \frac{(2k - 1)\, c}{4 \ell}, \qquad k = 1, 2, 3, \dots,$$
#
# with $c \approx 350$ m/s the speed of sound in warm, humid air, which gives 500, 1500, and 2500
# Hz for a tract 17.5 cm long. Every formant is inversely proportional to the length, so on a
# logarithmic frequency axis the whole spectral envelope of a shorter tract of the same shape is
# the longer tract's, slid up without changing shape. Real tracts are not uniform, so this holds
# to a first approximation (Fitch & Giedd, 1999). Adult men have tracts
# about 15 to 20% longer than adult women's, and children's are shorter again, which is why a
# child's vowels sit higher even at the same pitch. Size is **measured** two ways here: as the
# ratio that best moves one talker's average spectral envelope onto the other's, and in the table
# at the end of the page as the ratio of their median formant frequencies.
#
# The formants are the peaks of the spectral envelope, the shape the vocal tract gives the
# harmonics. The envelope used here is CheapTrick's (Morise, 2015; [An envelope measured to the
# pitch period](richer.html#h-an-envelope-measured-to-the-pitch-period)), averaged over each
# talker's voiced time windows.

# %% [math]
# Two tracts of the same shape, lengths $\ell_1$ and $\ell_2$, have every formant in the same
# ratio, $F_k^{(2)} / F_k^{(1)} = \ell_1 / \ell_2$, so the envelope slides along a logarithmic
# frequency axis by $\log(\ell_1 / \ell_2)$.
#
# CheapTrick's envelope is measured every 5 ms, as a power $P(t, f)$; averaging it in dB over each
# talker's voiced time windows $V$ gives one curve per talker,
#
# $$\bar L(f) = \frac{1}{|V|} \sum_{n \in V} 10 \log_{10} P(t_n, f).$$
#
# The cell reads the male average at $f/r$ and finds the $r$ that brings it closest to the
# female one over the bins $\Phi$ from 100 to 5000 Hz, in RMS dB, with the level $a$ and the tilt
# $b$ left free:
#
# $$r^* = \arg\min_{r} \min_{a, b} \sqrt{\frac{1}{|\Phi|} \sum_{f \in \Phi}
# \left(\bar L_{\mathrm{F}}(f) - \bar L_{\mathrm{M}}(f / r) - a - b \log_2 f\right)^2},$$
#
# and again with only the level free ($b = 0$).

# %%
envelopes = {label: so.pitch_adaptive_envelope(talkers[label], tracks[label]) for label in talkers}
frequencies = envelopes["Male talker"].f
scored = (frequencies >= 100) & (frequencies <= 5000)
average_db = {
    label: np.mean(10 * np.log10(env(tracks[label].t[tracks[label].voiced[0]], frequencies)[0]), axis=1)
    for label, env in envelopes.items()
}


def misfit(ratio, tilt=False):
    """RMS dB between the female average and the male one read at f / ratio, 100 to 5000 Hz,
    with the level (and, if tilt is True, a tilt) left free."""
    male_read = np.interp(frequencies[scored] / ratio, frequencies, average_db["Male talker"])
    difference = average_db["Female talker"][scored] - male_read
    columns = [np.ones(scored.sum())] + ([np.log2(frequencies[scored])] if tilt else [])
    basis = np.column_stack(columns)
    return np.sqrt(np.mean((difference - basis @ np.linalg.lstsq(basis, difference, rcond=None)[0]) ** 2))


ratios = np.arange(0.80, 2.00, 0.005)
fits = {}  # (best ratio, its RMS dB misfit), with only the level free and with the tilt free too
for tilt in (False, True):
    errors = [misfit(r, tilt) for r in ratios]
    fits[tilt] = (ratios[np.argmin(errors)], min(errors))
warp = fits[True][0]

# %% [markdown]
# With only the level free, the best ratio is large, {{ f"{fits[False][0]:.2f}" }} with
# {{ f"{fits[False][1]:.1f}" }} dB RMS left over, because the female talker's average envelope is
# also tilted differently, and moving formants is the only thing the fit can do about it. With the
# tilt free too, the ratio falls to {{ f"{warp:.2f}" }}, with {{ f"{fits[True][1]:.1f}" }} dB RMS
# left over. Changing a voice toward the other
# ([Rebuilding and changing a voice](voice.html#h-toward-another-talker)) has to move the formants
# and the tilt separately, because size and phonation type are separate differences.

# %% [about]
# The figure shows the two average envelopes, and the male one read at f / r, with the r just
# fitted with the tilt free and its level and tilt then matched to the female one over 100 to 5000
# Hz.

# %% [figure tk3] The two average envelopes
fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
male_read = np.interp(frequencies / warp, frequencies, average_db["Male talker"])
basis = np.column_stack([np.ones(scored.sum()), np.log2(frequencies[scored])])
level, tilt = np.linalg.lstsq(basis, average_db["Female talker"][scored] - male_read[scored], rcond=None)[0]
male_level = np.mean(average_db["Female talker"][scored] - average_db["Male talker"][scored])
ax.plot(frequencies, average_db["Male talker"] + male_level, color="C0", label="Male talker")
ax.plot(frequencies, average_db["Female talker"], color="C3", label="Female talker")
ax.plot(
    frequencies[1:],
    male_read[1:] + level + tilt * np.log2(frequencies[1:]),
    color="C0",
    ls="--",
    label=f"Male talker at f / {warp:.2f}, tilt matched",
)
ax.set(xlabel="Frequency (Hz)", ylabel="Level (dB)", xlim=(0, 6000))
ax.set_title("CheapTrick envelope, mean over voiced time windows")
ax.legend(loc="upper right", fontsize=8)

# %% [markdown]
# ## Eight measures on both talkers
#
# The table below gives eight measures for both recordings, each taken over the voiced parts of
# the sentence by the code that follows. How each measure was taken, and what each leaves out, is
# in the fold below.

# %% [math] How each measure was taken
# Each is defined in the code, over the voiced time windows or the marked periods of the
# `so.f0_track` track, and each leaves something out:
#
# - **F0**: the median $\tilde F_0$ and the middle 90% range, $P_5$ to $P_{95}$, from above.
# - **Jitter and shimmer**: local, as defined above, from `so.period_marks` over the whole sentence,
#   shimmer from peak amplitudes. Praat's rules leave out a period that is shorter than 0.1 ms,
#   longer than 20 ms, or more than 1.3 times longer or shorter than its neighbor, and a pair of
#   amplitudes more than 1.6 times apart. Clinical values are for a sustained vowel; on a read
#   sentence the onsets and ends of voicing and any creaky stretches add to both.
# - **HNR**: `F0Track.hnr`, the median over voiced time windows.
# - **H1–H2**: $L_1 - L_2$ as defined above, in each 40 ms Hann time window; the median over time windows.
#   Uncorrected for the vocal tract: a first formant near either harmonic raises it (Hanson, 1997, corrects
#   for that), so on running speech this is the raw difference, not the source's.
# - **CPP**: $C(q^*) - \hat C(q^*)$ as defined above, by `Cepstrum.peak_prominence` on the cepstrum of
#   the same time windows, with the line $\hat C$ fitted from 1 ms up to the largest quefrency, as
#   Hillenbrand et al. (1994) did, and the peak searched for from 2.5 to 16.7 ms ($F_{\min} = 60$ Hz,
#   $F_{\max} = 400$ Hz); the median over voiced time windows. Their cepstrum is of the log power
#   spectrum and sonore's of the log magnitude, which differ by a constant factor and so give the same
#   prominence; but they measured sustained vowels, so these values compare the two talkers with each
#   other, not with clinical software's.
# - **Noise share**: the share $a^2(t, f)$ from `so.harmonic_aperiodicity`, averaged over each of
#   four bands $B$ with the envelope's power as weight, $\sum_{f \in B} a^2 P \big/ \sum_{f \in B}
#   P$, which is the band's noise power over its total power; the median over time windows, in dB
#   (0 dB is all noise). Jitter and shimmer count as noise here; D4C's measure, which [What D4C
#   reports](richer.html#h-what-d4c-reports) explains, would give different numbers below 3 kHz.
# - **Formant scaling**: `so.formant_track`'s median F1, F2, and F3 (ceiling 5000 Hz for the male
#   talker, 5500 Hz for the female one, as Praat advises), their ratios, and the geometric mean of
#   the three,
#   $s = \bigl(\prod_{k=1}^{3} \tilde F_k^{\mathrm{F}} / \tilde F_k^{\mathrm{M}}\bigr)^{1/3}$,
#   to set beside the envelope warp above. In the uniform tube, $s$ is the ratio of the tract lengths,
#   $\ell_{\mathrm{M}} / \ell_{\mathrm{F}}$.

# %%
band_edges = [0, 1000, 2000, 4000, 8000]
CEILINGS = {"Male talker": 5000, "Female talker": 5500}
indicators = {}
for label, snd in talkers.items():
    track = tracks[label]
    stft = so.STFT(snd, win_dur=0.040, hop_dur=0.005)
    cepstrum = so.Cepstrum(stft)
    voiced = np.interp(stft.t, track.t, track.voiced[0].astype(float)) > 0.5
    f0_at = np.interp(stft.t, track.t, track.f0[0])
    magnitude_db = 20 * np.log10(np.abs(stft.data[0]) + 1e-12)

    # The largest spectral peak within F0 / 4 of each harmonic, per voiced time window.
    harmonic_levels = [
        np.array(
            [
                magnitude_db[np.abs(stft.f - number * f0_at[j]) < f0_at[j] / 4, j].max()
                for j in np.nonzero(voiced)[0]
            ]
        )
        for number in (1, 2)
    ]
    h1_h2 = harmonic_levels[0] - harmonic_levels[1]

    cpp = cepstrum.peak_prominence(f_lo=60, f_hi=400)[0][voiced]
    marks = so.period_marks(snd, track)

    aperiodicity = so.harmonic_aperiodicity(snd, track)
    voiced_windows = np.interp(aperiodicity.t, track.t, track.voiced[0].astype(float)) > 0.5
    shares = aperiodicity.bands(band_edges, envelope=envelopes[label])[0][:, voiced_windows]

    formant_tracks = so.formant_track(snd, ceiling=CEILINGS[label])
    voiced_formants = np.interp(formant_tracks.t, track.t, track.voiced[0].astype(float)) > 0.5
    formants = np.nanmedian(formant_tracks.frequencies[0][:, voiced_formants], axis=1)

    indicators[label] = dict(
        jitter=100 * marks.jitter()[0],
        shimmer=100 * marks.shimmer()[0],
        hnr=np.nanmedian(track.hnr[0]),
        h1_h2=np.median(h1_h2),
        cpp=np.nanmedian(cpp),
        shares=10 * np.log10(np.median(shares, axis=1)),
        formants=formants,
    )

formant_ratios = indicators["Female talker"]["formants"] / indicators["Male talker"]["formants"]
scaling = float(np.exp(np.mean(np.log(formant_ratios))))
h1_h2_difference = indicators["Female talker"]["h1_h2"] - indicators["Male talker"]["h1_h2"]
male, female = indicators["Male talker"], indicators["Female talker"]

# %% [markdown]
# The table gives each measure for each talker, the noise share in four bands, and the medians of
# the first three formant tracks over the voiced time windows.
#
# {{ markdown_table(
#     ["Measure", "Male talker", "Female talker"],
#     [["F0 median [Hz]"] + [f"{pitch_stats[label]['median']:.0f}" for label in talkers],
#      ["F0 middle 90% [Hz]"] + [f"{pitch_stats[label]['low']:.0f} to {pitch_stats[label]['high']:.0f}"
#                                for label in talkers],
#      ["Jitter, local [%]"] + [f"{indicators[label]['jitter']:.1f}" for label in talkers],
#      ["Shimmer, local [%]"] + [f"{indicators[label]['shimmer']:.1f}" for label in talkers],
#      ["HNR [dB]"] + [f"{indicators[label]['hnr']:.1f}" for label in talkers],
#      ["H1–H2 [dB]"] + [f"{indicators[label]['h1_h2']:.1f}" for label in talkers],
#      ["CPP [dB]"] + [f"{indicators[label]['cpp']:.1f}" for label in talkers]]
#     + [[f"Noise share, {low} to {high} Hz [dB]"]
#        + [f"{indicators[label]['shares'][k]:.1f}" for label in talkers]
#        for k, (low, high) in enumerate(zip(band_edges[:-1], band_edges[1:]))]
#     + [["Median F1, F2, F3 [Hz]"] + [", ".join(f"{f:.0f}" for f in indicators[label]["formants"])
#                                      for label in talkers]],
# ) }}
#
# The pitch tells the two talkers apart, as above. The female talker's formants are higher by
# factors of {{ ", ".join(f"{r:.2f}" for r in formant_ratios) }} for F1, F2, and F3, so they scale
# by {{ f"{scaling:.2f}" }} on average (the geometric mean) on the median tracks, close to the
# {{ f"{warp:.2f}" }} that moved the whole envelope. In the first
# approximation that is a male tract {{ f"{100 * (scaling - 1):.0f}" }}% longer than the female
# one, or a female tract {{ f"{100 * (1 - 1 / scaling):.0f}" }}% shorter, within the range the
# literature gives for adult men against adult women. H1–H2 differs by
# {{ f"{h1_h2_difference:.0f}" }} dB in the direction of a breathier female voice, but uncorrected
# for the vocal tract that number is not the source's alone. The CPPs are within a decibel of each
# other, and the noise shares within a few decibels in every band. By the measures that average
# over many cycles, the two recordings are about equally regular and equally clean.
#
# The cycle-to-cycle measures disagree. The male talker's jitter is {{ f"{male['jitter']:.1f}" }}%
# against {{ f"{female['jitter']:.1f}" }}%, the shimmer {{ f"{male['shimmer']:.1f}" }}% against
# {{ f"{female['shimmer']:.1f}" }}%, and the HNR {{ f"{female['hnr'] - male['hnr']:.0f}" }} dB
# lower. On a read sentence these numbers come mostly from the cycles where voicing starts and
# stops and from stretches of irregular voicing, not from the steady voice. On sentences recorded
# with a laryngograph, the design note found that the jitter of a male talker's normal voice reads
# 2 to 3% from the speech, from Praat, and from the laryngograph alike. So the difference says more
# about how the two read this sentence than about their voices.

# %% [markdown]
# ## What this page leaves out
#
# - **Jitter, shimmer, and HNR on a sustained vowel**, which is where clinics measure them: the
#   recordings contain none.
# - **A corrected H1–H2.** The correction for the first formant's boost (Hanson, 1997; Iseli,
#   Shue & Alwan, 2007) needs F1 and its bandwidth in each time window.
# - **Vocal effort**, which needs the same talker at two levels.
# - **Vocal tract length itself.** The formant ratio is its first approximation; the tract is a
#   tube of varying shape, and the formants of a vowel depend on that shape as much as on length.
# - **The anatomy.** The diagram is of spectra, not of the larynx and tract; the folds' tissue
#   layers, the registers (modal, falsetto, fry) and the nasal branch are named nowhere here.
# - **Children's voices**, and anyone but these two talkers.

# %% [markdown]
# ## References
#
# - ANSI (1994). *American National Standard Acoustical Terminology*, ANSI S1.1-1994 (R2004).
#   Acoustical Society of America, New York.
# - Boersma & Weenink. Praat: doing phonetics by computer (computer program). Manual pages
#   [Voice 2. Jitter](https://www.fon.hum.uva.nl/praat/manual/Voice_2__Jitter.html) and
#   [Voice 3. Shimmer](https://www.fon.hum.uva.nl/praat/manual/Voice_3__Shimmer.html). Local jitter
#   and shimmer.
# - Boersma (1993). Accurate short-term analysis of the fundamental frequency and the
#   harmonics-to-noise ratio of a sampled sound. *IFA Proceedings* 17, 97–110.
#   [Institute of Phonetic Sciences, Amsterdam](https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf).
#   The HNR from the periodicity score.
#   [`f0.F0Track.hnr`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/f0.py#L130)
# - Fant (1960). *Acoustic Theory of Speech Production*. Mouton, The Hague. The quarter-wave tube.
# - Fant (1995). The LF-model revisited. Transformations and frequency domain analysis. *STL-QPSR*
#   36(2–3), 119–156. The Rd parameter and its fit to H1–H2.
#   [`waveforms.glottal_source`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/waveforms.py#L1015)
# - Fitch & Giedd (1999). Morphology and development of the human vocal tract: a study using
#   magnetic resonance imaging. *J. Acoust. Soc. Am.* 106(3), 1511–1522.
#   [doi:10.1121/1.427148](https://doi.org/10.1121/1.427148).
# - Hanson (1997). Glottal characteristics of female speakers: acoustic correlates. *J. Acoust.
#   Soc. Am.* 101(1), 466–481. [doi:10.1121/1.417991](https://doi.org/10.1121/1.417991). H1–H2
#   and H1–A3, and their correction for the formants.
# - Hillenbrand, Cleveland & Erickson (1994). Acoustic correlates of breathy vocal quality.
#   *J. Speech Hear. Res.* 37(4), 769–778.
#   [doi:10.1044/jshr.3704.769](https://doi.org/10.1044/jshr.3704.769). Cepstral peak prominence.
#   [`cepstrum.Cepstrum.peak_prominence`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/cepstrum.py#L265)
# - Hirano (1981). *Clinical Examination of Voice*. Springer. The GRBAS scale.
# - Iseli, Shue & Alwan (2007). Age, sex, and vowel dependencies of acoustic measures related to
#   the voice source. *J. Acoust. Soc. Am.* 121(4), 2283–2295.
#   [doi:10.1121/1.2697522](https://doi.org/10.1121/1.2697522).
# - Kempster, Gerratt, Verdolini Abbott, Barkmeier-Kraemer & Hillman (2009). Consensus
#   auditory-perceptual evaluation of voice: development of a standardized clinical protocol.
#   *Am. J. Speech-Lang. Pathol.* 18(2), 124–132.
#   [doi:10.1044/1058-0360(2008/08-0017)](https://doi.org/10.1044/1058-0360(2008/08-0017)). CAPE-V.
# - Klatt (1980). Software for a cascade/parallel formant synthesizer. *J. Acoust. Soc. Am.*
#   67(3), 971–995. [doi:10.1121/1.383940](https://doi.org/10.1121/1.383940). The resonator.
# - Klatt & Klatt (1990). Analysis, synthesis, and perception of voice quality variations among
#   female and male talkers. *J. Acoust. Soc. Am.* 87(2), 820–857.
#   [doi:10.1121/1.398894](https://doi.org/10.1121/1.398894).
#   [`klatt.klatt_synthesize`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/klatt.py#L109)
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentence, by speakers bdl and slt.
# - Morise (2015). CheapTrick, a spectral envelope estimator for high-quality speech synthesis.
#   *Speech Communication* 67, 1–7.
#   [doi:10.1016/j.specom.2014.09.003](https://doi.org/10.1016/j.specom.2014.09.003).
#   [`spectral_envelope.pitch_adaptive_envelope`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectral_envelope.py#L353)
# - Peterson & Barney (1952). Control methods used in a study of the vowels. *J. Acoust. Soc. Am.*
#   24(2), 175–184.
#   [ASA](https://pubs.aip.org/asa/jasa/article/24/2/175/722376/Control-Methods-Used-in-a-Study-of-the-Vowels).
#   The formants of "hod".
# - Titze & Liang (1993). Comparison of F0 extraction methods for high-precision voice
#   perturbation measurements. *J. Speech Hear. Res.* 36(6), 1120–1133.
#   [doi:10.1044/jshr.3606.1120](https://doi.org/10.1044/jshr.3606.1120). Waveform matching.
#   [`periods.period_marks`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/periods.py#L247)
# - Titze (1989). Physiologic and acoustic differences between male and female voices. *J. Acoust.
#   Soc. Am.* 85(4), 1699–1707. [doi:10.1121/1.397959](https://doi.org/10.1121/1.397959).
# - Traunmüller & Eriksson (2000). Acoustic effects of variation in vocal effort by men, women, and
#   children. *J. Acoust. Soc. Am.* 107(6), 3438–3451.
#   [doi:10.1121/1.429414](https://doi.org/10.1121/1.429414).
# - Yumoto, Gould & Baer (1982). Harmonics-to-noise ratio as an index of the degree of hoarseness.
#   *J. Acoust. Soc. Am.* 71(6), 1544–1550. [doi:10.1121/1.387808](https://doi.org/10.1121/1.387808).
