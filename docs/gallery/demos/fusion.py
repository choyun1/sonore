"""Fusion: sonore's reproductions of the classic demonstrations of simultaneous grouping.

This script is the gallery page https://choyun1.github.io/sonore/gallery/fusion.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/demos/fusion.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Fusion: reproducing Bregman & Ahad
#
# The sounds on this page are sonore's reproductions of published demonstrations and of one
# classic stimulus. Most come from Albert Bregman and Pierre Ahad's *Demonstrations of Auditory
# Scene Analysis* (1996), the compact disc that accompanies Bregman's book *Auditory Scene
# Analysis* (1990). One comes from the Acoustical Society of America's *Auditory Demonstrations*
# (Houtsma, Rossing & Wagenaars, 1987). The comodulation masking release example follows Hall,
# Haggard & Fernandes (1984), whose stimulus is on neither disc. The demonstrations, their design,
# and what they show are their authors' work. Bregman's laboratory publishes the original
# recordings and booklet
# ([McGill](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm)), and those
# recordings are the ones to listen to.
#
# At any moment the ear receives one mixture, the sum of every sound around the listener. Hearing
# splits that mixture into separate sounds. To decide which frequency components belong together,
# it uses properties that the components of one source tend to share: they are harmonics of one
# fundamental, they start at the same time, and they change together in pitch and level.
# Components that share these properties *fuse* into one sound, heard with one pitch and one
# timbre, and a component that does not share them is heard on its own. The
# [Streams](streams.html) page is about sounds grouped one after another, and this page is about
# sounds grouped at the same time. Each section below changes one of these properties.
#
# The page tests whether sonore's generators can rebuild each stimulus from the description in its
# booklet or paper. Each example names the demonstration it reproduces, gives the frequencies,
# levels, and timing it was built from, and says where it departs from the source, for example
# where the source leaves a value open, where a recording is replaced by a stand-in, or where a
# long track is shortened. Each example begins with what to listen for, which is what the source
# reports that listeners hear. Nothing on this page measures what a listener hears. The script
# `tools/check_classic_demos.py` measures 8 of the page's numbers (frequencies, timing, and
# relative levels) in the sound files and compares them with the values the page states.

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
# ## Code the examples share
#
# Most sounds on this page are made by one call to `so.harmonic_complex`. Its `amplitudes`
# argument can be a function of time, frequency, and harmonic number, and its F0 can be a contour.
# The other sounds are tones placed at their onset times, as on the [Streams](streams.html) page.
# The booklets give each level relative to the other sounds in the same demonstration, and
# `finish` keeps those relations because it scales only the whole sound. Like every sonore
# generator, `so.harmonic_complex` scales its output to RMS 1, so where two of its sounds are
# added, `partials` first scales each one back to the level its partials should have. The sample
# rate is 22.05 kHz, except for the speech, which keeps its recording's 16 kHz.

# %%
FS = 22050


def envelope(n, rise, decay):
    """Linear rise and decay ramps, in seconds, over `n` samples."""
    i = np.arange(n)
    return np.clip(np.minimum(i / (rise * FS), (n - 1 - i) / (decay * FS)), 0, 1)


def tone(freq, dur, rise=10e-3, decay=10e-3, db=0.0):
    """A sine tone `dur` seconds long including linear rise and decay ramps, `db` re the others."""
    snd = so.pure_tone(dur, FS, freq, phase=-np.pi / 2)
    return so.Sound(envelope(snd.n_samples, rise, decay) * snd.data[:, 0], FS).gain_db(db)


def place(events, dur=None):
    """Sounds added at their onset times: `events` is a list of (onset in seconds, Sound)."""
    end = max(onset + snd.duration for onset, snd in events)
    out = np.zeros((round((dur or end) * FS) + 1, 1))
    for onset, snd in events:
        i = round(onset * FS)
        out[i : i + snd.n_samples] += snd.data[: len(out) - i]
    return so.Sound(out, FS)


def partials(snd, n):
    """A sound of `n` steady partials of equal amplitude, as `so.harmonic_complex` makes it (at RMS
    1), scaled so that each partial has RMS 1, as one `tone` does."""
    return snd * np.sqrt(n)


def gate(times, levels, start=1.0, ramp=10e-3):
    """A level, as a function of time, that starts at `start` and moves to `levels[k]` at
    `times[k]` along a straight `ramp` seconds long: for an `amplitudes` function."""
    knots, values = [0.0], [start]
    for time, level in zip(times, levels, strict=True):
        knots += [time, time + ramp]
        values += [values[-1], level]
    return lambda t: np.interp(t, knots, values)


def show(snd, fmin=100, fmax=5000, title="Spectrogram (Hann 30 ms)", log=True):
    """A spectrogram, on a log frequency axis unless `log` is False. Returns the figure and the
    panels the playhead follows."""
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    stft = so.STFT(snd, win_dur=30e-3, hop_dur=5e-3)
    keep = (stft.f >= fmin) & (stft.f <= fmax)
    top = stft.db[:, keep].max()
    ax.pcolormesh(stft.t, stft.f[keep], stft.db[0][keep], vmin=top - 60, vmax=top, cmap="magma")
    if log:
        so.plotting.log_frequency_axis(ax)
    ax.set(ylim=(fmin, fmax), ylabel="Frequency [Hz]", title=title)
    ax.set(xlabel="Time [s]", xlim=(0, snd.duration))
    return fig, [ax]


# %% [markdown]
# ## Harmonics of one fundamental
#
# The sources report that components that are harmonics of one fundamental fuse into one tone with
# one pitch, and that a harmonic that changes on its own, or does not fit the series, is heard as
# a separate tone.

# %% [about]
# **Listen for** one rich tone at first, and then for the harmonic that goes off and on. Each time
# it comes back, it stands out for a moment as a pure tone of its own before it fuses again. The
# demonstration does this for each of the first ten harmonics in turn, so the tone that stands out
# rises in steps of 200 Hz.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 1, which follows Plomp (1964). A
# complex tone of 20 harmonics of 200 Hz plays first. Then each of harmonics 1 to 10 in turn is
# switched off and on again. Their booklet reports that while the harmonics stay steady the tone
# is heard as a whole, and that a harmonic turned off and on stands out clearly. The booklet gives
# neither the harmonics' levels nor the timing. Here the harmonics are equal in amplitude, and
# each harmonic gets 1 s with every harmonic on, followed by two cycles of 0.5 s off and 0.5 s on,
# with 10 ms ramps.

# %% [demo fu1] A harmonic switched off and on
PER_HARMONIC = 3.0
steps = np.array([1.0, 1.5, 2.0, 2.5])
switches = {n: gate(PER_HARMONIC * (n - 1) + steps, [0, 1, 0, 1]) for n in range(1, 11)}


def cancelled(t, f, n):
    return switches[n](t) if n in switches else np.ones_like(t)


sound = so.harmonic_complex(10 * PER_HARMONIC, FS, 200, harmonics=np.arange(1, 21), amplitudes=cancelled)
sound = finish(sound)
fig, playhead = show(sound, fmin=150, fmax=4500, log=False)

# %% [about]
# **Listen for** a thin pure tone that begins to stand apart from the rich tone after a few steps
# of the first series, and fuses back into it during the last few steps of the second. Counting
# the steps it takes gives the mistuning, in percent, at which you start to hear it.
#
# This reproduces Bregman & Ahad's Demonstration 18, which follows Moore, Glasberg & Peters
# (1986). The tone is made of the first eight harmonics at equal amplitude in sine phase. It is
# 250 ms long with a 10 ms rise and a 9 ms decay, and 1 s of silence separates presentations, as
# in the booklet. The third harmonic is the target. It stays at its frequency while the other
# seven, called the harmonic frame, move. In the first series the target plays alone twice, then
# the full tone plays in tune, and then the frame drops by 1 % of its starting frequency at each
# presentation for 15 steps. In the second series the target plays alone twice, and then the frame
# starts 15 % low and rises 1 % at a time back into tune. The booklet reports that the target is
# heard as a separate pure tone after a few steps of mistuning. It also explains that the target
# is held still while the frame moves so that a changing frequency does not draw attention to it.
# The booklet's text does not give the fundamental, so the 200 Hz used here, which puts the target
# at 600 Hz, is ours.

# %% [demo fu2] One harmonic mistuned
F0 = 200


def presentation(frame_f0):
    """The eight-harmonic tone with the frame on `frame_f0` and the target fixed at 3 * F0."""
    frame_harmonics = [1, 2, 4, 5, 6, 7, 8]
    frame = so.harmonic_complex(0.25, FS, frame_f0, harmonics=frame_harmonics, phases="sine")
    frame = partials(frame, len(frame_harmonics))
    target = so.pure_tone(0.25, FS, 3 * F0)
    mix = frame.data[:, 0] + target.data[:, 0]
    return so.Sound(envelope(len(mix), 10e-3, 9e-3) * mix, FS)


alone = tone(3 * F0, 0.25, 10e-3, 9e-3)
descending = [1 - k / 100 for k in range(16)]
series = [alone, alone] + [presentation(F0 * s) for s in descending]
series += [alone, alone] + [presentation(F0 * s) for s in descending[::-1]]
sound = finish(place([(1.25 * k, snd) for k, snd in enumerate(series)]))
fig, playhead = show(sound, fmin=100, fmax=2000)

# %% [markdown]
# ## Harmonics that change frequency together
#
# The booklet reports that harmonics whose frequencies change together, by the same proportion,
# fuse into one sound. Two sets of harmonics that change in different ways split into two sounds,
# even when each set on its own is harmonic.

# %% [about]
# **Listen for** one steady tone that becomes two sounds while some of its harmonics rise and
# fall. One of the two is a steady tone, a little thinner than before, and the other warbles. When
# the harmonics come back together they are heard as one tone again.
#
# This reproduces Bregman & Ahad's Demonstration 19. The sound is harmonics 1 to 8 of 400 Hz at
# equal amplitude in sine phase, 6.2 s long with a 40 ms rise and decay. After 2 s at a steady
# pitch, harmonics 2, 4, and 8 follow a fundamental that moves in straight lines up to 600 Hz and
# down to 300 Hz four times, with 0.25 s for each rise and each fall, and then returns to 400 Hz.
# Meanwhile harmonics 1, 3, 5, 6, and 7 stay where they are. All of these values are the booklet's.
# The booklet reports that the two sets are heard as separate sounds while they move apart, and as
# one tone again when they come back together. The booklet plays the pattern twice, and here it
# plays once.

# %% [demo fu3] Some harmonics rising and falling
corners = [400] + [600, 300] * 4 + [400]
moving_f0 = (np.concatenate([[0], 2.0 + 0.25 * np.arange(len(corners)), [6.2]]), [400] + corners + [400])
steady = partials(so.harmonic_complex(6.2, FS, 400, harmonics=[1, 3, 5, 6, 7], phases="sine", ramp=0), 5)
moving = partials(so.harmonic_complex(6.2, FS, moving_f0, harmonics=[2, 4, 8], phases="sine", ramp=0), 3)
once = so.Sound(envelope(steady.n_samples, 40e-3, 40e-3) * (steady.data[:, 0] + moving.data[:, 0]), FS)
sound = finish(once)
fig, playhead = show(sound, fmin=200, fmax=6000)

# %% [about]
# **Listen for** one tone sliding up and down, quickly and then slowly. In the third and fourth
# sounds the two sets move at different rates, and the booklet reports two distinct tones, one
# moving slowly and one quickly. In the fourth the rates are swapped between the sets, so the tone
# that sounded pure now moves slowly and the rich one quickly.
#
# This reproduces Bregman & Ahad's Demonstration 20. It uses two sets of partials, equal in level
# and starting in sine phase. Set 1 has three partials in the ratio 3:4:5, and set 2 has a single
# partial at the fundamental itself. The slow pattern rises from 400 to 800 Hz in 1.25 s and falls
# back in 1.25 s. The fast pattern moves between 400 and 660 Hz five times, with 0.25 s for each
# rise and each fall. Each sound lasts 2.5 s with a 40 ms rise and decay. In the first sound both
# sets follow the fast pattern, and in the second both follow the slow one, so that together they
# are harmonics 1, 3, 4, and 5 of one moving fundamental. In the third sound set 1 follows the slow
# pattern and set 2 the fast one, as in the booklet's technical details. The booklet plays that
# third sound twice. This reproduction plays it once and then adds a fourth sound with the rates
# swapped, so that set 1 moves fast and set 2 slowly. The booklet's text describes the slow tone
# as pure and the fast one as rich, which matches the fourth sound here, while its technical
# details describe the third. The 0.5 s pauses between sounds are ours.

# %% [demo fu4] Two sets moving at two rates
slow = (np.array([0, 1.25, 2.5]), np.array([400, 800, 400]))
fast = (0.25 * np.arange(11), np.array([400, 660] * 5 + [400]))


def two_sets(set1, set2):
    first = partials(so.harmonic_complex(2.5, FS, set1, harmonics=[3, 4, 5], phases="sine", ramp=0), 3)
    second = so.harmonic_complex(2.5, FS, set2, harmonics=[1], phases="sine", ramp=0)
    mix = first.data[:, 0] + second.data[:, 0]
    return so.Sound(envelope(len(mix), 40e-3, 40e-3) * mix, FS)


parts = [two_sets(fast, fast), two_sets(slow, slow), two_sets(slow, fast), two_sets(fast, slow)]
sound = finish(place([(3.0 * k, snd) for k, snd in enumerate(parts)]))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [markdown]
# Speech and singing are never steady in pitch, and every harmonic of a voice follows the same
# small wobble. The next demonstration adds that wobble to a steady spectrum.

# %% [about]
# **Listen for** a pure tone that seems to carry on when a steady rich tone joins it. When every
# harmonic starts to wobble together, the pure tone disappears into the sound and a singing voice
# on a vowel emerges. There are three examples, for three vowels on three pitches, and this first
# one is "oh" on 400 Hz.
#
# This follows Bregman & Ahad's Demonstration 24, which plays examples that John Chowning made
# with FM synthesis. Each example has three stages. A pure tone plays first. Then the same tone is
# joined by its harmonics at the levels they would have in a vowel. Finally all of the harmonics
# are modulated by one pattern of vibrato and random micromodulation. As in the booklet, the pure
# tones are 400, 500, and 600 Hz and the vowels are "oh" (as in more), "ah" (bomb) and "e" (bed).
# The booklet reports that the pure tone is heard continuing into the steady rich tone, which is
# the old-plus-new principle that the demonstrations on capture are about. Once the harmonics
# start to move together, the booklet reports, the tone can no longer be heard on its own and a
# voice emerges. These are not Chowning's tones, and the following choices are ours. The harmonic
# levels come from three resonances at Peterson & Barney's (1952) average formants for women, for
# "aw" (the closest vowel to "oh" as in more), "ah", and "eh", with bandwidths of 80, 90, and 150
# Hz. The source falls 6 dB per octave, and the fundamental is kept at the pure tone's level. The
# vibrato has a rate of 5 to 6 Hz and a depth of ±2 %, and the random micromodulation is 0.5 % RMS
# below 8 Hz. The booklet's timing is 5 s of pure tone, 5 s of steady spectrum and 10 s of
# modulation, and here it is 3, 3, and 6 s.

# %% [demo fu5] A voice emerging from a 400 Hz tone
VOWELS = {  # pure tone and fundamental, formant frequencies (Peterson & Barney, women)
    "oh": (400, (610, 920, 2710)),
    "ah": (500, (850, 1220, 2810)),
    "e": (600, (610, 2330, 2990)),
}
BANDWIDTHS = (80, 90, 150)
PURE, STEADY, MODULATED = 3.0, 3.0, 6.0


def vowel_level(f, formants):
    """Resonances at `formants` (each 1 at 0 Hz) on a source falling 6 dB an octave."""
    gain = 1 / np.maximum(f, 1.0)
    for formant, bw in zip(formants, BANDWIDTHS, strict=True):
        half = bw / 2
        below, above = (f - formant) ** 2 + half**2, (f + formant) ** 2 + half**2
        gain = gain * (formant**2 + half**2) / np.sqrt(below * above)
    return gain


def sung(f0, formants, vibrato_rate, rng, modulated=MODULATED):
    """The three parts of one example: pure tone, steady vowel, vowel with vibrato."""
    dur = PURE + STEADY + modulated
    t = np.arange(0, dur, 0.005)
    drift = so.gaussian_noise(dur, 200, band=(0, 8), rng=rng).data[: len(t), 0]
    drift = 0.005 * drift / drift.std()
    onset = np.clip((t - PURE - STEADY) / 0.3, 0, 1)
    contour = (t, f0 * (1 + onset * (0.02 * np.sin(2 * np.pi * vibrato_rate * t) + drift)))
    harmonics_on = gate([PURE], [1], start=0, ramp=0.05)
    reference = vowel_level(f0, formants)

    def levels(t, f, n):
        return np.ones_like(t) if n == 1 else harmonics_on(t) * vowel_level(f, formants) / reference

    return so.harmonic_complex(dur, FS, contour, amplitudes=levels, f_max=5000, phases="sine")


RATES, SEEDS = (5.0, 5.6, 6.1), (1, 2, 3)  # one vibrato rate and noise seed per vowel


def example(vowel, modulated=MODULATED):
    k = list(VOWELS).index(vowel)
    f0, formants = VOWELS[vowel]
    return sung(f0, formants, RATES[k], np.random.default_rng(SEEDS[k]), modulated)


sound = finish(example("oh"))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [about]
# **Listen for** the same three stages, a pure tone, then the tone joined by a steady rich tone,
# then a voice. This one is "ah" on 500 Hz.
#
# This is the second example of Bregman & Ahad's Demonstration 24, built in the same way as the
# first.

# %% [demo fu5b] A voice emerging from a 500 Hz tone
sound = finish(example("ah"))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [about]
# **Listen for** the same three stages again, now "e" (as in bed) on 600 Hz.
#
# This is the third example of Bregman & Ahad's Demonstration 24, built in the same way as the
# first.

# %% [demo fu5c] A voice emerging from a 600 Hz tone
sound = finish(example("e"))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [about]
# **Listen for** a chord of three pure tones, then a chord of three steady rich tones, then three
# voices singing three vowels on three pitches. The booklet expects most listeners to tell at
# least two of the vowels apart.
#
# This is the fourth part of Bregman & Ahad's Demonstration 24, in which the three examples above
# play at the same time, each with its own pattern of vibrato and micromodulation, as in the
# booklet. Here the voices sing for 4 s rather than 6 s.

# %% [demo fu6] Three voices at once
voices = [example(vowel, modulated=4.0) for vowel in VOWELS]
sound = finish(so.Sound(sum(snd.data for snd in voices), FS))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [markdown]
# ## Tones that start at the same time
#
# The booklet reports that components that start at the same moment tend to fuse, and that a
# component that starts abruptly tends to stand out from the sounds already playing.

# %% [about]
# **Listen for** the order of the two middle notes in each pair of clusters, and decide whether it
# is the same in both clusters or different. The booklet reports that as the notes start more
# abruptly they sound clearer and more bell-like, and their order gets easier to hear. In this
# reproduction the answers for the four pairs are different, same, different, and different.
#
# This reproduces Bregman & Ahad's Demonstration 21, which follows Bregman, Ahad & Kim (1994).
# Each cluster has four pure tones. Each tone starts 120 ms after the one before, and all of them
# end together. The notes are L = 700, M = 800 and H = 900 Hz, in the order MHLM or MLHM, so that
# both clusters start and end on M, the positions that are easiest to hear. Each tone's envelope
# rises in a straight line and then falls in a straight line with no pause, and the whole of the
# first tone takes 1 s. The later tones rise at the same rate, but each stops rising where it
# meets the first tone's falling line and then follows that line down, so no later tone is ever
# louder than an earlier one. With a 125 ms rise, their peaks are 0.88, 0.76 and 0.64 of the first
# tone's, as in the booklet. The first tone's rise is 250, 125, 50, and 10 ms in successive pairs.
# The choice of which pairs are the same is ours, and so are the silences, 0.5 s within a pair and
# 1.5 s between pairs.

# %% [demo fu7] Clusters with faster and faster onsets
L, M, H = 700, 800, 900


def cluster(order, rise):
    t = np.arange(round(1.0 * FS)) / FS
    first = np.minimum(t / rise, (1 - t) / (1 - rise))
    total = np.zeros_like(t)
    for k, freq in enumerate(order):
        rising = (t - 0.12 * k) / rise
        total += np.clip(np.minimum(rising, first), 0, None) * np.sin(2 * np.pi * freq * t)
    return so.Sound(total, FS)


PAIRS = [(250e-3, "different"), (125e-3, "same"), (50e-3, "different"), (10e-3, "different")]
events, start = [], 0.0
for rise, answer in PAIRS:
    second = (M, L, H, M) if answer == "different" else (M, H, L, M)
    events += [(start, cluster((M, H, L, M), rise)), (start + 1.5, cluster(second, rise))]
    start += 4.0
sound = finish(place(events))
fig, playhead = show(sound, fmin=500, fmax=1200, log=False)

# %% [markdown]
# ## Grouping that makes a masked tone easier to hear
#
# A sound can mask another sound at the same frequency, which means that it makes the other sound
# hard to hear. In the two examples below, adding sounds far away in frequency makes the masked
# sound easier to hear. The sources explain this as the added sounds fusing with the masker into a
# separate sound.

# %% [about]
# **Listen for** an even beat of soft tones, twice a second. When irregular tones of the same
# pitch are mixed in, the beat is hard to follow. When each irregular tone gets four partners an
# octave or two away, the booklet reports that they fuse into rich tones and the even beat of
# pure tones can be heard again; when the partners start and stop slightly late, the fusion
# fails and the beat is lost again.
#
# This reproduces Bregman & Ahad's Demonstration 22, called rhythmic masking release. The targets
# and the maskers are 1000 Hz tones with a 5 ms rise and decay and equal amplitude. The targets
# are 50 ms long, with a regular 0.5 s from one onset to the next. The flankers are the maskers'
# partners, tones at 250, 500, 2000, and 4000 Hz, each 12 dB below the masker. All of these values
# are the booklet's. The sound has four parts. Ten targets play alone, then with the maskers, then
# with the maskers and flankers, and finally with the flankers delayed. Several choices are ours.
# There is one masker in each gap between targets, at a random time (seed 22), and each masker is
# 30 to 60 ms long, the range the booklet gives for the flankers. The flankers are delayed by 30
# ms at onset and offset. Each part plays once, where the booklet plays the middle two twice.

# %% [demo fu8] A rhythm hidden and released
rng = np.random.default_rng(22)
targets = [(0.5 * k, tone(1000, 0.05, 5e-3, 5e-3)) for k in range(10)]
gaps = [(0.5 * k + 0.08 + rng.uniform(0, 0.3), rng.uniform(0.03, 0.06)) for k in range(10)]


def masked(flankers=False, delay=0.0):
    events = list(targets)
    for onset, length in gaps:
        events.append((onset, tone(1000, length, 5e-3, 5e-3)))
        if flankers:
            partners = [tone(f, length, 5e-3, 5e-3, db=-12) for f in (250, 500, 2000, 4000)]
            events += [(onset + delay, partner) for partner in partners]
    return place(events, dur=5.2)


parts = [place(targets, dur=5.2), masked(), masked(flankers=True), masked(flankers=True, delay=0.03)]
sound = finish(place([(6.0 * k, snd) for k, snd in enumerate(parts)]))
fig, playhead = show(sound, fmin=150, fmax=5000)

# %% [about]
# **Listen for** a steady tone that comes and goes in a fluctuating hum, getting softer at every
# beep. Count how many beeps you hear in each of the three parts. Hall, Haggard & Fernandes
# (1984) found the tone detectable at lower levels when the noise's fluctuations were shared by
# bands far from the tone, and Bregman's booklet explains the effect as the shared fluctuation
# telling hearing that the bands are one sound, which leaves the steady tone apart.
#
# This is comodulation masking release, which follows Hall, Haggard & Fernandes (1984). It uses
# the form with separate flanking bands that later work made common (see Moore, 1990). It is on
# neither disc, and every number here is ours. A 1000 Hz tone, 300 ms long with 20 ms ramps, plays
# every 0.8 s. It starts at the level of the noise band it sits in and steps down 3 dB at each
# beep. The noise is a 1000 Hz carrier multiplied by a slowly fluctuating envelope (low-pass
# Gaussian noise below 25 Hz), which makes a band about 50 Hz wide. In the first part this band
# plays alone. In the second part, four more bands at 500, 700, 1400, and 2000 Hz are added, all
# with the same envelope, which is what comodulated means. In the third part the same four bands
# each have an envelope of their own.

# %% [demo fu9] A tone in fluctuating noise
PART = 8.0
rng = np.random.default_rng(1984)


def fluctuation():
    snd = so.gaussian_noise(PART, FS, band=(0, 25), rng=rng)
    return snd.data[:, 0] / snd.data[:, 0].std()


t = np.arange(round(PART * FS)) / FS
beeps = place([(0.25 + 0.8 * k, tone(1000, 0.3, 20e-3, 20e-3, db=-3 * k)) for k in range(10)], dur=PART)
beeps = np.sqrt(0.5) * beeps.data[: len(t), 0]  # RMS 1/sqrt(2) at the first beep, the noise band's RMS


def noise(flankers):
    shared = fluctuation()
    total = shared * np.cos(2 * np.pi * 1000 * t)
    for f in (500, 700, 1400, 2000) if flankers else ():
        total += (shared if flankers == "comodulated" else fluctuation()) * np.cos(2 * np.pi * f * t)
    return total


parts = [
    so.Sound(noise(flankers) + beeps, FS).ramp(20e-3) for flankers in (None, "comodulated", "independent")
]
sound = finish(place([(0.5 + (PART + 1.0) * k, snd) for k, snd in enumerate(parts)]))
fig, playhead = show(sound, fmin=300, fmax=3000)

# %% [markdown]
# ## Sine-wave speech
#
# In sine-wave speech, each of the first three formants of a sentence is replaced by one pure tone
# that glides along it. This removes most of the properties that group the components of a voice.

# %% [about]
# **Listen for** words in the three gliding whistles, and try to tell what the speaker is saying.
# The booklet reports that after a little practice listeners can understand sine-wave speech, and
# understand sentences more easily than single words, although the three tones share no
# fundamental and do not start or move together the way the harmonics of a voice do. The answer is
# folded away below, under "Show the answer".
#
# This is a stand-in for Bregman & Ahad's Demonstration 23, which follows Remez, Rubin, Pisoni &
# Carrell (1981). The disc plays sine-wave speech made from parameters supplied by Robert Remez
# and Philip Rubin, and we do not have the rights to use them. This reproduction makes the
# sine-wave speech from the male talker's recorded sentence (CMU ARCTIC, speaker bdl).
# `so.formant_track` follows the first three formants, and each formant becomes a pure tone that
# glides along it. The tones' levels follow the sentence's short-time RMS, at 0, -6, and -12 dB,
# and these levels are ours. The tones are switched off where `so.f0_track` finds no voicing or a
# formant track has a gap. The booklet's examples put steady tones in noisy stretches such as "s"
# instead, so this version has gaps there.

# %% [demo fu10] A sentence as three whistles
speech = finish(so.load(fetch("docs/speech/bdl_arctic_a0131.flac")))
formants = so.formant_track(speech, ceiling=5000)
pitch = so.f0_track(speech)
voiced = np.interp(formants.t, pitch.t, pitch.voiced[0].astype(float)) > 0.5
heard = voiced & np.isfinite(formants.frequencies[0, :3]).all(axis=0)
window = np.hanning(round(0.025 * speech.fs))
power = np.convolve(speech.data[:, 0] ** 2, window / window.sum(), mode="same")
rms = np.sqrt(power)

# Each whistle is switched on and off at the same times, so the three come out of
# `so.harmonic_complex` (at RMS 1) at one level, and the sentence's RMS and the -6 and -12 dB are
# applied afterward.
whistles = 0
for k, db in enumerate((0, -6, -12)):
    contour = (formants.t, np.where(heard, formants.frequencies[0, k], 0))
    whistle = so.harmonic_complex(speech.duration, speech.fs, contour, harmonics=[1])
    whistles = whistles + 10 ** (db / 20) * rms * whistle.data[:, 0]
sound = finish(so.Sound(whistles, speech.fs))
fig, playhead = show(sound, fmin=100, fmax=5000, log=False)

# %% [about]
# **Listen for** the recorded sentence that the whistles were made from, "Providence had delivered
# him through the maelstrom," read by the male talker. Then try the whistles again.

# %% [demo fu11] The sentence as recorded
sound = speech
fig, playhead = show(sound, fmin=100, fmax=5000, log=False)
reveal = "Show the answer"  # the gallery folds this example away under that label

# %% [markdown]
# ## References
#
# - Bregman & Ahad (1996). *Demonstrations of Auditory Scene Analysis: The Perceptual
#   Organization of Sound* (compact disc and booklet). Auditory Perception Laboratory, McGill
#   University; MIT Press. [Recordings and booklet](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm).
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Bregman (1990). *Auditory Scene Analysis: The Perceptual Organization of Sound*. MIT Press.
#   [doi:10.7551/mitpress/1486.001.0001](https://doi.org/10.7551/mitpress/1486.001.0001).
# - Bregman, Ahad & Kim (1994). Resetting the pitch-analysis system. 2. Role of sudden onsets and
#   offsets in the perception of individual components in a cluster of overlapping tones.
#   *JASA* 96(5), 2694–2703. [doi:10.1121/1.411277](https://doi.org/10.1121/1.411277).
# - Hall, Haggard & Fernandes (1984). Detection in noise by spectro-temporal pattern analysis.
#   *JASA* 76(1), 50–56. [doi:10.1121/1.391005](https://doi.org/10.1121/1.391005).
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop (SSW5)*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
# - Moore (1990). Co-modulation masking release: spectro-temporal pattern analysis in hearing.
#   *British Journal of Audiology* 24(2), 131–137.
#   [doi:10.3109/03005369009077854](https://doi.org/10.3109/03005369009077854).
# - Moore, Glasberg & Peters (1986). Thresholds for hearing mistuned partials as separate tones in
#   harmonic complexes. *JASA* 80(2), 479–483. [doi:10.1121/1.394043](https://doi.org/10.1121/1.394043).
# - Peterson & Barney (1952). Control methods used in a study of the vowels. *JASA* 24(2), 175–184.
#   [ASA](https://pubs.aip.org/asa/jasa/article/24/2/175/722376/Control-Methods-Used-in-a-Study-of-the-Vowels).
# - Plomp (1964). The ear as a frequency analyzer. *JASA* 36(9), 1628–1636.
#   [doi:10.1121/1.1919256](https://doi.org/10.1121/1.1919256).
# - Remez, Rubin, Pisoni & Carrell (1981). Speech perception without traditional speech cues.
#   *Science* 212(4497), 947–950. [doi:10.1126/science.7233191](https://doi.org/10.1126/science.7233191).
#
# The papers were checked for their publication details only; the parameters on this page come
# from the booklets, and those marked as ours are choices made for this page.
