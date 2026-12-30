"""Streams: sonore's reproductions of the classic demonstrations of sequential grouping.

This script is the gallery page https://choyun1.github.io/sonore/gallery/streams.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/demos/streams.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Streams: reproducing Bregman & Ahad
#
# The sounds on this page are sonore's reproductions of published demonstrations of auditory
# streaming. Nineteen of the twenty come from Albert Bregman and Pierre Ahad's *Demonstrations of
# Auditory Scene Analysis* (1996), a compact disc made to accompany Bregman's book *Auditory Scene
# Analysis* (1990). The other one comes from the Acoustical Society of America's *Auditory
# Demonstrations* (Houtsma, Rossing & Wagenaars, 1987). The demonstrations, their design, and what
# they show are their authors' work. Bregman's laboratory publishes the original recordings and
# booklet ([McGill](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm)), and
# those recordings are the ones to listen to.
#
# When sounds follow one another quickly, hearing sorts them into *streams*. A stream is a
# sequence of sounds heard as coming from one source, such as one voice or one instrument. Sounds
# that are close in pitch, timbre, or location tend to be heard in one stream. Sounds that are far
# apart and played quickly tend to split into separate streams, so that the listener hears two
# sequences at the same time. Once a sequence has split, it becomes hard to hear how the sounds in
# one stream relate to those in the other, for example which tone came before which, or the
# rhythm that the tones make together. Bregman called this *auditory stream segregation*. Each
# section below changes one property that makes a sequence split or hold together.
#
# The page tests whether sonore's generators can rebuild each stimulus from the description in its
# booklet. Each example names the demonstration it reproduces, gives the frequencies, levels, and
# timing it was built from, and says where it departs from the booklet, for example where the
# booklet leaves a value open, where a recording is replaced by a stand-in, or where a long track
# is shortened. Each example begins with what to listen for, which is what the booklet reports
# that listeners hear. Nothing on this page measures what a listener hears. The script
# `tools/check_classic_demos.py` measures 11 of the page's numbers (frequencies, timing, and
# relative levels) in the sound files and compares them with the booklet values the page states.
#
# Use headphones for the last two sections, which send different sounds to the two ears.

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
# Every sound on the page is a list of events, each a tone or a noise burst placed at its onset
# time. The booklets give each level relative to the other sounds in the same demonstration, and
# `finish` keeps those relations because it scales only the whole sound. The sample rate is
# 22.05 kHz. Nothing on the page goes above 4 kHz except the white noise in the last section.

# %%
FS = 22050


def tone(freq, dur, rise=10e-3, decay=10e-3, db=0.0):
    """A sine tone `dur` seconds long including linear rise and decay ramps, `db` re the others."""
    n = round(dur * FS)
    env = np.minimum(1, np.minimum(np.arange(n) / (rise * FS), np.arange(n)[::-1] / (decay * FS)))
    return so.Sound(env * so.pure_tone(dur, FS, freq).data[:, 0], FS).gain_db(db)


def place(events, dur=None):
    """Sounds added at their onset times: `events` is a list of (onset in seconds, Sound)."""
    end = max(onset + snd.duration for onset, snd in events)
    n_channels = max(snd.n_channels for _, snd in events)
    out = np.zeros((round((dur or end) * FS) + 1, n_channels))
    for onset, snd in events:
        i = round(onset * FS)
        out[i : i + snd.n_samples] += snd.data[: len(out) - i]
    return so.Sound(out, FS)


def gallop(high, low, onsets):
    """HLH- triplets: `onsets` is every unit's onset; a unit is a tone or the silence after a triplet."""
    return [(t, (high, low, high, None)[i % 4]) for i, t in enumerate(onsets) if i % 4 != 3]


def accelerating(n_units, first, last):
    """Onsets of `n_units` units whose length shrinks geometrically from `first` to `last` seconds."""
    lengths = np.geomspace(first, last, n_units)
    return np.concatenate([[0], np.cumsum(lengths[:-1])]), lengths


def show(snd, fmin=100, fmax=5000, title="Spectrogram (Hann 30 ms)"):
    """A spectrogram on a log frequency axis, one panel per channel. Returns the figure and the
    panels the playhead follows."""
    n = snd.n_channels
    fig, axes = plt.subplots(
        n, 1, figsize=(10, 2.6 + 1.6 * n), sharex=True, layout="constrained", squeeze=False
    )
    stft = so.STFT(snd, win_dur=30e-3, hop_dur=5e-3)
    keep = (stft.f >= fmin) & (stft.f <= fmax)
    top = stft.db[:, keep].max()
    for ch, ax in enumerate(axes[:, 0]):
        ax.pcolormesh(stft.t, stft.f[keep], stft.db[ch][keep], vmin=top - 60, vmax=top, cmap="magma")
        side = f", {('left', 'right')[ch]} ear" if n == 2 else ""
        so.plotting.log_frequency_axis(ax)
        ax.set(ylim=(fmin, fmax), ylabel="Frequency [Hz]", title=title + side)
    axes[-1, 0].set(xlabel="Time [s]", xlim=(0, snd.duration))
    return fig, list(axes[:, 0])

# %% [markdown]
# ## Splitting by frequency and speed
#
# Bregman & Ahad's first demonstration, after an experiment by Bregman & Campbell (1971), is a
# repeating cycle of three high and three low tones in strict alternation. Their booklet reports
# that when the cycle is played slowly it is heard as one six-note melody. When it is played
# fast, it splits into a high stream and a low stream, each with its own three-note melody, and
# listeners find it hard to report the order of the high and low tones.

# %% [about]
# **Listen for** the slow cycle as one six-note tune, and the fast one splitting into two
# three-note tunes, one high and one low, heard at once. Try to say which low tone follows which
# high one.
#
# This reproduces Bregman & Ahad's Demonstration 1. High tones of 2500, 2000, and 1600 Hz
# alternate with low tones of 350, 430, and 550 Hz in the order H1 L1 H2 L2 H3 L3. There are no
# silences between tones, the onsets and offsets last 10 ms, and the low tones are 6 dB stronger,
# as in the booklet. The sound plays three cycles with 400 ms from one onset to the next, then a
# second of silence, then twelve cycles with 100 ms between onsets. The booklet does not say how
# many cycles to play, so these counts are ours.

# %% [demo sg1] A six-tone cycle, slow then fast
HIGHS, LOWS = (2500, 2000, 1600), (350, 430, 550)


def six_tone_cycle(period, n_cycles, start=0.0, low_db=6.0):
    pairs = zip(HIGHS, LOWS, strict=True)
    cycle = [tone(f, period, db=low_db * (i % 2)) for pair in pairs for i, f in enumerate(pair)]
    return [(start + period * (6 * c + k), cycle[k]) for c in range(n_cycles) for k in range(6)]


sound = finish(place(six_tone_cycle(0.4, 3) + six_tone_cycle(0.1, 12, start=8.2)))
fig, playhead = show(sound, fmin=200, fmax=4000)

# %% [about]
# **Listen for** the three-tone standard inside the fast cycle. The first standard is made of
# three high tones and should be easy to find. The second goes high, low, high, and should be very
# hard to find.
#
# This reproduces Bregman & Ahad's Demonstration 2. A standard is the fast cycle with three of its
# tones replaced by silence. The listener hears the standard first, then the full cycle, and tries
# to keep hearing the standard inside it. In this demonstration the booklet makes the low tones
# 1.5 dB stronger. The first standard is the three high tones, which lie in one stream. The second
# is two high tones and the low tone between them (H1 L1 H2), which crosses the two streams. The
# booklet reports that the first standard is easy to hear in the cycle and the second is very
# hard. The booklet also changes the full pattern so that its across-stream standard is evenly
# spaced in time. This reproduction keeps the strict alternation, so its across-stream standard is
# not evenly spaced.

# %% [demo sg2] Standards within and across streams
def standard(keep, n_cycles, start):
    events = six_tone_cycle(0.1, n_cycles, start, low_db=1.5)
    return [event for i, event in enumerate(events) if i % 6 in keep]


events = []
for start, keep in ((0.0, {0, 2, 4}), (6.4, {0, 1, 2})):
    events += standard(keep, 4, start) + six_tone_cycle(0.1, 6, start + 2.6, low_db=1.5)
sound = finish(place(events))
fig, playhead = show(sound, fmin=200, fmax=4000)

# %% [about]
# **Listen for** the first gallop's da-da-dum rhythm breaking apart as it speeds up, into a fast
# high beat and a slow low one. The second gallop, its tones close in pitch, keeps galloping.
#
# This reproduces Bregman & Ahad's Demonstration 3, which follows van Noorden (1975). The sound is
# a series of HLH triplets, each followed by a silence as long as one tone. A unit, meaning one
# tone or the silence, shortens from 287 to 88 ms as the gallop speeds up. Each tone fills its
# unit, with a 10 ms rise and a 20 ms decay. In the first gallop H and L are 17.8 semitones apart
# (1400 and 500 Hz), and in the second they are one semitone apart (1400 and 1320 Hz). The
# booklet reports that the first gallop loses its rhythm as it speeds up and splits into a fast
# high stream and a slow low one, while the second keeps galloping. The booklet does not say how
# quickly the gallop speeds up. Here it speeds up over 20 triplets and then stays at the fastest
# rate for 6 more.

# %% [demo sg3] A gallop that speeds up
def speeding_gallop(high_hz, low_hz, start):
    onsets, lengths = accelerating(4 * 20, 0.287, 0.088)
    onsets = np.concatenate([onsets, onsets[-1] + 0.088 * np.arange(1, 4 * 6 + 1)])
    lengths = np.concatenate([lengths, np.full(4 * 6, 0.088)])
    events = []
    for i, (t, length) in enumerate(zip(onsets, lengths, strict=True)):
        if i % 4 != 3:
            events.append((start + t, tone((high_hz, low_hz, high_hz)[i % 4], length, decay=20e-3)))
    return events, start + onsets[-1] + 0.088


first, end = speeding_gallop(1400, 500, 0.0)
second, _ = speeding_gallop(1400, 1320, end + 1.0)
sound = finish(place(first + second))
fig, playhead = show(sound, fmin=300, fmax=3000)

# %% [about]
# **Listen for** a gallop while B is near A in pitch, in the middle of the sound, and two
# separate, evenly beating sequences while B is far above or below.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 19, which follows van Noorden
# (1975), whose thesis introduced the gallop. Tone A stays at 2000 Hz, and tone B steps from
# 1000 Hz up to 4000 Hz and back, in the ABA- rhythm. Their booklet reports a galloping rhythm
# while B is near A and two separate sequences while they are far apart. The booklet gives neither
# the tone length nor the rate. Here the tones are 50 ms long with 5 ms ramps, their onsets are
# 100 ms apart, and B moves by one semitone per triplet.

# %% [demo sg4] B sweeps past A
steps = np.concatenate([np.arange(0, 24), np.arange(24, -1, -1)])
events = []
for k, semitones in enumerate(steps):
    b = tone(1000 * 2 ** (semitones / 12), 0.05, 5e-3, 5e-3)
    a = tone(2000, 0.05, 5e-3, 5e-3)
    events += [(0.4 * k, a), (0.4 * k + 0.1, b), (0.4 * k + 0.2, a)]
sound = finish(place(events))
fig, playhead = show(sound, fmin=500, fmax=6000)

# %% [markdown]
# ## Splitting builds up over several seconds
#
# Bregman and others report that a sequence often starts out as one stream and splits only after
# a few seconds of listening.

# %% [about]
# **Listen for** the gallop holding together in the short runs and splitting into a high and a low
# beat during the long ones.
#
# This reproduces Bregman & Ahad's Demonstration 4. The gallop uses a 2000 Hz H and a 700 Hz L.
# Each tone has a 12.5 ms rise, 88 ms at full level and a 12.5 ms decay, followed by 12 ms of
# silence, so one unit lasts 125 ms. The low tone is 6 dB stronger. The gallop plays in runs of
# 2, 4, 8, 16, and 32 triplets with 4 s of silence between runs. All of these values are the
# booklet's. The booklet's reasoning is that if the tendency to split builds up while the gallop
# plays and fades during silence, the longer runs should split more often. At 47 s this is the
# longest sound on the page, because the long runs are needed to show the build-up.

# %% [demo sg5] Runs of 2 to 32 gallops
h, l = tone(2000, 0.113, 12.5e-3, 12.5e-3), tone(700, 0.113, 12.5e-3, 12.5e-3, db=6)
events, start = [], 0.0
for run in (2, 4, 8, 16, 32):
    events += [(start + t, snd) for t, snd in gallop(h, l, 0.125 * np.arange(4 * run))]
    start += 0.5 * run + 4.0
sound = finish(place(events, dur=start - 4.0))
fig, playhead = show(sound, fmin=300, fmax=4000)

# %% [markdown]
# ## A melody hidden among other tones
#
# When a tune's notes are interleaved with other notes in the same range, the tune is hard to
# hear. When the tune moves away from the other notes in pitch, it forms a stream of its own.

# %% [about]
# **Listen for** a familiar tune hidden among the notes. In the first presentation it is lost
# among the other notes, and by the last presentation it stands out above them.
#
# This reproduces Bregman & Ahad's Demonstration 5, which follows Dowling (1973). The notes of a
# familiar tune alternate with random distractor notes, at 7 tones a second. Each tone has a 3 ms
# rise, 97 ms at full level and a 20 ms decay, followed by 23 ms of silence, and each long note of
# the tune is broken into quarter notes. The melody starts between C4 and G4, with C4 at 256 Hz as
# in the booklet, and moves up four semitones on each of three presentations. The booklet has five
# presentations two semitones apart, ending at the same place. Each distractor is drawn within
# four semitones of the previous note of the *untransposed* melody, so the distractors stay where
# they were while the melody moves. The booklet reports that the tune is hidden at first and gets
# easier to hear as it moves away. The booklet names the tune only on its last page, but the code
# below names it. The booklet gives its choices only in part, so the tune and the random seed for
# the distractors are ours.

# %% [demo sg6] A melody pulling away from its distractors
# Mary Had a Little Lamb, in semitones above C4, long notes broken into quarter notes.
melody = [4, 2, 0, 2, 4, 4, 4, 4, 2, 2, 2, 2, 4, 7, 7, 7, 4, 2, 0, 2, 4, 4, 4, 4, 2, 2, 4, 2, 0, 0, 0, 0]
rng = np.random.default_rng(5)
distractors = [m + rng.integers(-4, 5) for m in melody]
events, t = [], 0.0
for shift in (0, 4, 8):
    for note, other in zip(melody, distractors, strict=True):
        for semitones in (note + shift, other):
            events.append((t, tone(256 * 2 ** (semitones / 12), 0.12, rise=3e-3, decay=20e-3)))
            t += 0.143
    t += 1.0
sound = finish(place(events))
fig, playhead = show(sound, fmin=150, fmax=800)

# %% [markdown]
# ## Splitting by spectrum at one pitch
#
# The examples in this section keep the pitch fixed or nearly fixed and change the spectrum, so
# that the sounds differ in timbre.

# %% [about]
# **Listen for** tones of one pitch splitting into a bright stream and a dull one as the gallop
# speeds up.
#
# This reproduces Bregman & Ahad's Demonstration 10. Both tones have the same 300 Hz fundamental
# and are made of 30 equal harmonics passed through a resonance 80 Hz wide. The bright tone H has
# its resonance at 2000 Hz and the dull tone L at 300 Hz. Each tone is 65 ms long with 20 ms rises
# and decays, and the dull tones are 3 dB stronger at their peaks. They play in an HLH- gallop with
# a 65 ms silence in place of the missing L, and the silences between sounds shrink from 140 to
# 10 ms, which takes the rate from about 5 to about 13 tones a second. The booklet reports that the
# bright and dull tones separate as the gallop speeds up. The booklet does not name its formant
# filter. Here the filter is `so.resonator`, which is Klatt's second-order resonator, and the
# number of triplets (40) is ours.

# %% [demo sg7] One pitch, two spectral peaks
def peaked(center):
    buzz = so.harmonic_complex(0.065, FS, 300, harmonics=np.arange(1, 31), phases="sine")
    snd = so.resonator(buzz, center, 80)
    n = snd.n_samples
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (20e-3 * FS))
    return so.Sound(ramp * snd.data[:, 0] / np.abs(snd.data).max(), FS)


bright, dull = peaked(2000), peaked(300).gain_db(3)
silences = np.geomspace(0.140, 0.010, 4 * 40)
onsets = np.concatenate([[0], np.cumsum(0.065 + silences[:-1])])
sound = finish(place(gallop(bright, dull, onsets)))
fig, playhead = show(sound, fmin=150, fmax=5000)

# %% [about]
# **Listen for** the alternating vowels splitting into two streams, each repeating one vowel.
#
# This reproduces Bregman & Ahad's Demonstration 11. Short vowels alternate in pairs: "ay" (as in
# hay) with "o" (hoe), "a" (had) with "ee" (he), and "aw" (haw) with "ee", all at a steady 112 Hz.
# A last pair, "a" with "ee", has a pitch that falls from 118 to 92 Hz. The booklet used Peterson
# & Barney's (1952) formant frequencies and an envelope with a 20 ms rise, an 80 ms decline and an
# exponential decay with a 10 ms time constant. It reports that the vowels split into streams
# whether or not the pitch moves. Here the vowels come from `so.klatt_synthesize`, with Peterson &
# Barney's averages for men. Peterson & Barney measured no diphthongs, so we made each of the two
# diphthongs glide between two of their vowels. Each vowel lasts 150 ms, the decline falls to half
# amplitude, and each pair alternates 16 times instead of the booklet's 32.

# %% [demo sg8] Vowels in alternation
VOWELS = {  # F1, F2, F3 [Hz], Peterson & Barney (1952), men
    "ee": (270, 2290, 3010), "eh": (530, 1840, 2480), "a": (660, 1720, 2410),
    "aw": (570, 840, 2410), "oo": (300, 870, 2240),
}
DIPHTHONGS = {"ay": ("eh", "ee"), "o": ("aw", "oo")}


def vowel(name, f0):
    start, end = (VOWELS[v] for v in DIPHTHONGS.get(name, (name, name)))
    times = np.array([0.0, 0.15])
    tracks = {f"F{k + 1}": (times, [start[k], end[k]]) for k in range(3)}
    snd = so.klatt_synthesize(0.15, FS, F0=(times, f0), **tracks)
    t = snd.t
    decay = np.where(t < 0.1, 1 - 0.5 * (t - 0.02) / 0.08, 0.5 * np.exp(-(t - 0.1) / 0.01))
    env = np.where(t < 0.02, t / 0.02, decay)
    return so.Sound(env * snd.data[:, 0], FS).normalize(rms=0.1)


events, t = [], 0.0
pairs = [(("ay", "o"), [112, 112]), (("a", "ee"), [112, 112]), (("aw", "ee"), [112, 112])]
for pair, f0 in pairs + [(("a", "ee"), [118, 92])]:
    two_vowels = [vowel(name, f0) for name in pair]
    for k in range(32):
        events.append((t, two_vowels[k % 2]))
        t += 0.15
    t += 1.0
sound = finish(place(events))
fig, playhead = show(sound, fmin=80, fmax=5000)

# %% [about]
# **Listen for** the noise gallop splitting into a high hiss and a low hiss as it speeds up, as
# tones do.
#
# This reproduces Bregman & Ahad's Demonstration 14, which follows Dannenbring & Bregman (1976).
# Bursts of noise play in a gallop. The low band runs from 500 to 1000 Hz and the high band from
# 2000 to 4000 Hz, and each burst is 50 ms long with 5 ms rises and decays. As in the booklet, each
# burst is a sum of equal tones in random phase, 2 Hz apart in the low band and 3 Hz apart in the
# high one. This gives flat bands with sharp edges, and both bands have the same spectrum level.
# The silences between elements (a burst, or the 50 ms gap after a triplet) shrink from 140 to
# 10 ms over 52 triplets. The booklet reports that the bands split in the same way as tones.

# %% [demo sg9] High and low bands of noise
rng = np.random.default_rng(14)


def band(lo, hi, step):
    """Equal tones `step` Hz apart in random phase from `lo` to `hi`, at a spectrum level that
    does not depend on `step`: a burst of noise with sharp edges."""
    harmonics = np.arange(round(lo / step), round(hi / step) + 1)
    phases = rng.uniform(0, 2 * np.pi, len(harmonics))
    snd = so.harmonic_complex(0.05, FS, step, harmonics=harmonics, phases=phases, ramp=0)
    # It comes out at RMS 1, as every sonore generator's sound does; scaled so that each tone has
    # power `step`, the band has power 1 per Hz.
    snd = snd * np.sqrt(len(harmonics) * step)
    n = snd.n_samples
    ramp = np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / (5e-3 * FS))
    return so.Sound(ramp * snd.data[:, 0], FS)


silences = np.geomspace(0.140, 0.010, 4 * 52)
onsets = np.concatenate([[0], np.cumsum(0.05 + silences[:-1])])
high_band, low_band = (2000, 4000, 3), (500, 1000, 2)
events = [(t, band(*(low_band if i % 4 == 1 else high_band))) for i, t in enumerate(onsets) if i % 4 != 3]
sound = finish(place(events))
fig, playhead = show(sound, fmin=300, fmax=5000)

# %% [markdown]
# ## Glides between tones, and timing across streams
#
# The first example joins the tones of a cycle with glides, which the booklet reports holds the
# sequence together. The second asks the listener to judge the timing of a tone relative to tones
# that may be in another stream.

# %% [about]
# **Listen for** the joined version as one wavy line, and the tones without glides splitting into
# high and low streams sooner.
#
# This reproduces Bregman & Ahad's Demonstration 12, which follows Bregman & Dannenbring (1973).
# The cycle 2000, 614, 1600, 400 Hz plays ten times (the booklet plays it twenty times). In the
# first half each tone is joined to the next by a glide: the tone holds for 100 ms and then glides
# for 100 ms along a straight line on a log-frequency axis. In the second half the glides are left
# out, so each 200 ms slot holds a 100 ms tone with 10 ms rises and decays, and the rest of the
# slot is silent. The booklet reports that the joined sequence is heard as more coherent, and that
# streaming builds up faster without the glides.

# %% [demo sg10] Tones joined by glides, then not
FREQS = [2000, 614, 1600, 400]
times = np.linspace(0, 8, 8 * 400 + 1)
slot, within = np.divmod(times, 0.2)
f_from = np.take(FREQS, slot.astype(int) % 4)
f_to = np.take(FREQS, (slot.astype(int) + 1) % 4)
glide = np.clip((within - 0.1) / 0.1, 0, 1)
contour = f_from * (f_to / f_from) ** glide
joined = so.harmonic_complex(8, FS, (times, contour), harmonics=[1], ramp=0)
apart = place([(0.2 * k, tone(FREQS[k % 4], 0.12)) for k in range(40)], dur=8)
sound = finish(so.concat([joined.ramp(0.01), so.silence(1.0, FS), apart]))
fig, playhead = show(sound, fmin=200, fmax=4000)

# %% [about]
# **Listen for** the low tone sitting off center in the gap. It should be easy to hear when it is
# close in pitch to the repeating tone (the first two sets) and hard when it is far below (the
# last two).
#
# This reproduces Bregman & Ahad's Demonstration 13, which follows van Noorden (1975). A 1400 Hz
# tone H repeats throughout, as 60 ms tones with 20 ms rises and decays and 180 ms between them.
# Four times, a low tone L is added in every other gap for ten ABA triplets. L is at 1350 Hz and
# centered in the gap the first time, and at 1350 Hz and 30 ms late the second time (90 ms of
# silence before it and 30 ms after). The third time it is at 600 Hz and 30 ms early, and the
# fourth time at 600 Hz and centered. The booklet reports that the off-center L is easy to hear at
# 1350 Hz, where it is in the same stream as H, and hard to hear at 600 Hz, where it is in a stream
# of its own. The booklet does not say how long H plays alone between the sets, so the five
# triplets used here are ours.

# %% [demo sg11] Where the low tone falls
h = tone(1400, 0.06, 20e-3, 20e-3)
events, t = [], 0.0
for low_hz, offset in [(1350, 0.0), (1350, 0.03), (600, -0.03), (600, 0.0)]:
    l_tone = tone(low_hz, 0.06, 20e-3, 20e-3)
    for k in range(15):
        events += [(t, h), (t + 0.24, h)]
        if k >= 5:
            events.append((t + 0.06 + 0.06 + offset, l_tone))
        t += 0.48
sound = finish(place(events))
fig, playhead = show(sound, fmin=300, fmax=3000)

# %% [markdown]
# ## How other tones change which tones group
#
# Bregman's booklet reports that whether two tones are heard in one stream depends on the other
# tones that are playing, as well as on how far apart the two tones are. Bregman calls this
# *competition* between possible groupings. A tone that pulls another tone into its own stream is
# said to *capture* it.

# %% [about]
# **Listen for** the standard, A then B, inside the cycle. It should be easy to hear in the first
# cycle and hard in the second, where other tones near their pitches pull A and B away.
#
# This reproduces Bregman & Ahad's Demonstration 15, which follows Bregman (1978). A two-tone
# standard, A (3400 Hz) and B (1525 Hz) followed by two silences, plays first. Then comes the
# four-tone cycle ABXY, made of 45 ms tones with 10 ms rises and decays and 30 ms silences, so that
# one cycle lasts 300 ms. The cycle repeats thirty times, fading in over three cycles and out over
# ten. The first time, X and Y are low (246 and 455 Hz). The second time, X is near A and Y is
# near B (2760 and 1860 Hz). The booklet reports that the standard is easy to hear in the first
# version, where A and B form a stream of their own, and hard in the second, where A goes with X and
# B goes with Y. The booklet does not say how many times the standard plays first, so the six
# repetitions used here are ours.

# %% [demo sg12] A and B, isolated or absorbed
def cycle_of(freqs, n_cycles, start, fade=False):
    """`n_cycles` cycles of 45 ms tones 75 ms apart; with `fade`, a three-cycle fade-in and a
    ten-cycle fade-out."""
    gain = np.ones(n_cycles)
    if fade:
        gain = np.minimum(1, np.minimum((np.arange(n_cycles) + 1) / 3, (n_cycles - np.arange(n_cycles)) / 10))
    return [
        (start + 0.3 * c + 0.075 * k, so.Sound(gain[c] * tone(f, 0.045).data, FS))
        for c in range(n_cycles)
        for k, f in enumerate(freqs)
        if f
    ]


events = []
for start, (x, y) in ((0.0, (246, 455)), (12.0, (2760, 1860))):
    events += cycle_of((3400, 1525, None, None), 6, start)
    events += cycle_of((3400, 1525, x, y), 30, start + 2.0, fade=True)
sound = finish(place(events))
fig, playhead = show(sound, fmin=150, fmax=5000)

# %% [about]
# **Listen for** the order of the two high tones. It should be clear when they play alone and hard
# to hear when they sit between the lower X tones. It should become clear again when a run of
# captor tones pulls the X tones into a stream of their own.
#
# This reproduces Bregman & Ahad's Demonstration 16, which follows Bregman & Rudnicky (1975). The
# listener's task is to say whether A (2200 Hz) comes before B (2400 Hz) or after it. The tones are
# 57 ms long with a 7 ms rise and a 5 ms decay, and 9 ms of silence separates them. As in the
# booklet, the 2400 and 1460 Hz tones are scaled by 0.5 and 0.4. The sound has three parts. The
# first plays the pair alone, as BA and then AB. The second plays a standard AB, then the pair
# between two 1460 Hz tones X (XABX), and the booklet reports that the order of A and B is hard
# to hear there. The third plays a standard BA, then XABX inside a run of captor tones C, which
# have the same frequency as X and the same spacing (C--C--C--C--XABX--C--C). The booklet reports
# that the captors make the order of A and B easy to hear again. The 0.8 s silence between the
# parts is ours.

# %% [demo sg13] A two-tone order, hidden and freed
UNIT = 0.066
A = tone(2200, 0.057, 7e-3, 5e-3)
B = so.Sound(0.5 * tone(2400, 0.057, 7e-3, 5e-3).data, FS)
X = so.Sound(0.4 * tone(1460, 0.057, 7e-3, 5e-3).data, FS)
parts = ["BA  AB", "AB  XABX", "BA  C  C  C  C  XABX  C  C"]
events, t = [], 0.0
for part in parts:
    for symbol in part:
        if symbol != " ":
            events.append((t, {"A": A, "B": B, "X": X, "C": X}[symbol]))
        t += UNIT
    t += 0.8
sound = finish(place(events))
fig, playhead = show(sound, fmin=800, fmax=4000)

# %% [about]
# **Listen for** the path you follow through the X. With pure tones it tends to fall and then
# bounce back up, or rise and bounce down, rather than cross; once the rising tones are richer in
# timbre, the crossing line is easy to follow.
#
# This reproduces Bregman & Ahad's Demonstration 17, which follows Tougas & Bregman (1985). A
# sequence rising from 400 to 1600 Hz in seven equal log steps is interleaved with the same
# sequence falling. The tones are 100 ms long with 10 ms rises and decays and no silences, and on a
# spectrogram the two sequences form an X. The booklet reports that listeners follow a path that
# bounces off the crossing (down then up, or up then down) rather than one that crosses. Once the
# rising tones get a richer timbre (harmonics 1, 2, 4, and 8, each 20 dB below the pure tone),
# listeners can follow the crossing line. The disc then tests four standards against the X, before
# and after the change of timbre. This reproduction keeps two of them, each as three cycles of the
# standard followed by three cycles of the X. Before the change of timbre it uses the upper V (the
# falling tones above the crossing, then the rising ones) and the whole rising line, and after the
# change it uses only the rising line. At this page's sample rate the eighth harmonic of the two
# highest rising tones does not fit, so it is left out.

# %% [demo sg14] An X that bounces, and one that crosses
rising = 400 * 4 ** (np.arange(7) / 6)
falling = rising[::-1]


def pure(f):
    return tone(f, 0.1)


def rich(f):
    """Harmonics 1, 2, 4 and 8, each 20 dB below the pure tone; those above 11 kHz, which this
    sample rate cannot hold, are left out."""
    return so.Sound(sum(0.1 * tone(n * f, 0.1).data for n in (1, 2, 4, 8) if n * f < FS / 2), FS)


def x_pattern(rising_tone, keep, n_cycles, start):
    """`n_cycles` of the X, falling and rising tones in alternation, keeping those `keep` allows."""
    events = []
    for c in range(n_cycles):
        for k in range(7):
            for j, (f, make) in enumerate(((falling[k], pure), (rising[k], rising_tone))):
                if keep(f, j):
                    events.append((start + 1.4 * c + 0.2 * k + 0.1 * j, make(f)))
    return events


standards = {"upper V": lambda f, j: f >= 800, "rising line": lambda f, j: j == 1}
events, t = [], 0.0
for rising_tone, tests in ((pure, standards.values()), (rich, [standards["rising line"]])):
    events += x_pattern(rising_tone, lambda f, j: True, 3, t)
    t += 4.2 + 0.6
    for keep in tests:
        events += x_pattern(rising_tone, keep, 3, t) + x_pattern(rising_tone, lambda f, j: True, 3, t + 4.2)
        t += 8.4 + 0.6
    t += 0.6
sound = finish(place(events))
fig, playhead = show(sound, fmin=300, fmax=11000)

# %% [markdown]
# ## Two interleaved musical parts
#
# On the disc, Demonstrations 7 to 9 and 41 use a recording of East African xylophone (amadinda)
# music from Buganda, provided by Ulrich Wegner. Two players each play an evenly spaced cycle of
# notes, and the two cycles interleave, so that the listener hears a high and a low stream with
# rhythms that neither player plays. We do not have the rights to the recording or to the piece's
# notation, so this section uses a stand-in. It has two cycles of twelve notes, drawn at random
# (seed 7) from a scale of five equal steps (240 cents each) over two octaves starting at 220 Hz.
# Each part plays 4.2 tones a second, as in the booklet. The notes are played by a synthetic struck
# tone, a fundamental with partials at 2.76 and 5.40 times its frequency, which are the first modes
# of a free bar. The tone decays with a half-life of 25 ms, within the booklet's range of 15 to
# 30 ms. The stand-in is not an amadinda, and its cycles are not the piece on the disc.

# %% [about]
# **Listen for** each part, when it plays alone, as an even beat with a simple tune. When the two
# parts play together, neither tune can be heard, and new rhythms appear.
#
# This follows Bregman & Ahad's Demonstration 7, using the stand-in described above. The first
# part plays alone, then the second part joins it, then the second part plays alone, and then both
# play again, for two cycles each. The booklet reports that when the parts play together, neither
# player's melody or even rhythm can be heard.

# %% [demo sg15] Two interleaved parts
SCALE = 220 * 2 ** (np.arange(11) * 240 / 1200)
rng = np.random.default_rng(7)
parts = [rng.integers(0, 11, 12), rng.integers(0, 11, 12)]
PERIOD = 1 / 4.2


def struck(freq, partials=(1, 2.76, 5.40), amps=(1, 0.3, 0.15), half_life=0.025):
    t = np.arange(round(0.2 * FS)) / FS
    env = np.minimum(1, t / 2e-3) * 0.5 ** (t / half_life)
    waves = sum(a * np.sin(2 * np.pi * p * freq * t) for p, a in zip(partials, amps, strict=True))
    return so.Sound(env * waves, FS)


def interlocking(plan, timbres=(struck, struck), octave=(0, 0), start=0.0, n_cycles=2):
    """`plan` lists which parts play in each block of `n_cycles` cycles."""
    events, t = [], start
    for playing in plan:
        for c in range(n_cycles):
            for k in range(12):
                for p in playing:
                    onset = t + (12 * c + k) * PERIOD + p * PERIOD / 2
                    events.append((onset, timbres[p](SCALE[parts[p][k]] * 2 ** octave[p])))
        t += 12 * n_cycles * PERIOD
    return events, t


events, _ = interlocking([(0,), (0, 1), (1,), (0, 1)])
sound = finish(place(events))
fig, playhead = show(sound, fmin=150, fmax=3000)

# %% [about]
# **Listen for** each part's own tune and even rhythm staying audible when they play together, now
# that the second part is an octave up.
#
# This follows Bregman & Ahad's Demonstration 8. It is the same as the previous example, except
# that the second part is an octave higher. The booklet reports that each player's part can now be
# heard with its own even rhythm when the two play together.

# %% [demo sg16] The second part an octave up
events, _ = interlocking([(0,), (0, 1), (1,), (0, 1)], octave=(0, 1))
sound = finish(place(events))
fig, playhead = show(sound, fmin=150, fmax=5000)

# %% [about]
# **Listen for** the two parts, in the same range again, separating by their timbres.
#
# This follows Bregman & Ahad's Demonstration 9. The two parts are in the same range again, but
# they now differ in timbre. As the booklet describes them, the first part is muffled (a
# fundamental and second harmonic) and the second is brittle (strong high inharmonic partials and
# a weak fundamental). The booklet reports that the two parts split by timbre. The partials of
# both timbres are our choice.

# %% [demo sg17] The two parts in two timbres
def muffled(f):
    return struck(f, partials=(1, 2), amps=(1, 0.5))


def brittle(f):
    return struck(f, partials=(1, 4.7, 7.3, 10.9), amps=(0.3, 1, 0.8, 0.6), half_life=0.015)


events, _ = interlocking([(0,), (0, 1), (1,), (0, 1)], timbres=(muffled, brittle))
sound = finish(place(events))
fig, playhead = show(sound, fmin=150, fmax=8000)

# %% [markdown]
# ## Splitting by the side a sound comes from
#
# The examples in this section send sounds to different ears. The booklet reports that sounds
# from different sides split into streams in the same way as sounds of different pitch.

# %% [about]
# **Listen for** the gallop splitting into a fast beat on the left and a slow one on the right as
# the bursts move apart, and coming back when they return to the center.
#
# This reproduces Bregman & Ahad's Demonstration 38. Bursts of white noise play in an ABA-
# gallop. Each burst is 50 ms long with 1 ms onsets and offsets and is followed by 50 ms of
# silence, so A repeats every 200 ms and B every 400 ms. All bursts start in the center, equally
# loud in both ears. A then moves gradually until it is only in the left ear, B moves until it is
# only in the right ear, and both move back. The booklet reports that the gallop splits into a
# fast stream on the left and a slow one on the right, and comes back when the bursts return to
# the center. The booklet moves the bursts by changing their level only. The speed of the move
# (over ten triplets, then holding for ten) and the constant-power pan are our choices, and the
# sequence plays once instead of twice.

# %% [demo sg18] Noise bursts that move apart
rng = np.random.default_rng(38)
pan = np.concatenate([np.zeros(5), np.linspace(0, 1, 10), np.ones(10), np.linspace(1, 0, 10), np.zeros(5)])
events = []
for k, p in enumerate(pan):
    for j, side in enumerate((-1, 1, -1)):
        burst = so.gaussian_noise(0.05, FS, rng=rng).ramp(1e-3, shape="linear").data[:, 0]
        angle = np.pi / 4 * (1 + side * p)
        pair = np.column_stack([np.cos(angle) * burst, np.sin(angle) * burst])
        events.append((0.4 * k + 0.1 * j, so.Sound(pair, FS)))
sound = finish(place(events))
fig, playhead = show(sound, fmin=100, fmax=8000)

# %% [about]
# **Listen for** whether the middle burst is late. This should be easy to hear when everything is
# in one ear and harder when B is in the other ear.
#
# This reproduces Bregman & Ahad's Demonstration 39. Bursts of white noise 40 ms long play as A,
# then B, then A, with 200 ms from the end of one A to the start of the next. B either sits in the
# middle, with 80 ms of silence on each side, or is late, with 130 ms before it and 30 ms after.
# Each gallop starts and ends with A bursts alone. In the first half everything is in the left ear,
# with B first in the middle and then late. In the second half A is in the left ear and B in the
# right, with B first late and then in the middle, which is the order the booklet's answer gives.
# The booklet reports that a late B is harder to notice when it comes from the other side. The
# number of bursts (six A bursts alone before and after, and eight triplets) is ours.

# %% [demo sg19] A middle burst on time or late
rng = np.random.default_rng(39)


def burst(ear):
    data = so.gaussian_noise(0.04, FS, rng=rng).ramp(1e-3, shape="linear").data[:, 0]
    return so.Sound(np.column_stack([data * (ear == "left"), data * (ear == "right")]), FS)


events, t = [], 0.0
for b_ear, delays in (("left", (0.08, 0.13)), ("right", (0.13, 0.08))):
    for delay in delays:
        for k in range(6 + 8 + 6):
            events.append((t, burst("left")))
            if 6 <= k < 14 and (k - 6) % 2 == 0:
                events.append((t + 0.04 + delay, burst(b_ear)))
            t += 0.24
        t += 1.0
sound = finish(place(events))
fig, playhead = show(sound, fmin=100, fmax=8000)

# %% [about]
# **Listen for** the two parts, once in opposite ears, each heard with its own even rhythm.
#
# This follows Bregman & Ahad's Demonstration 41, using the interleaved parts of the stand-in
# above. Both parts are sent equally to both ears for two cycles. Over the next three cycles the
# first part moves to the left ear and the second to the right, and they stay apart for two more
# cycles. The booklet reports that once the parts are apart, each is heard with its own even
# rhythm.

# %% [demo sg20] The two parts moving apart
events, end = interlocking([(0, 1)], n_cycles=7)
stereo = []
for onset, snd in events:
    first_part = round(onset / (PERIOD / 2)) % 2 == 0
    p = np.clip((onset - 2 * 12 * PERIOD) / (3 * 12 * PERIOD), 0, 1)
    angle = np.pi / 4 * (1 + (-1 if first_part else 1) * p)
    pair = np.column_stack([np.cos(angle) * snd.data[:, 0], np.sin(angle) * snd.data[:, 0]])
    stereo.append((onset, so.Sound(pair, FS)))
sound = finish(place(stereo))
fig, playhead = show(sound, fmin=150, fmax=3000)

# %% [markdown]
# ## References
#
# - Bregman & Ahad (1996). *Demonstrations of Auditory Scene Analysis: The Perceptual
#   Organization of Sound* (compact disc and booklet). Auditory Perception Laboratory, McGill
#   University; MIT Press. [Recordings and booklet](https://webpages.mcgill.ca/staff/Group2/abregm1/web/downloadsdl.htm).
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Bregman (1978). Auditory streaming: competition among alternative organizations.
#   *Perception & Psychophysics* 23, 391–398. [doi:10.3758/BF03204141](https://doi.org/10.3758/BF03204141).
# - Bregman (1990). *Auditory Scene Analysis: The Perceptual Organization of Sound*. MIT Press.
#   [doi:10.7551/mitpress/1486.001.0001](https://doi.org/10.7551/mitpress/1486.001.0001).
# - Bregman & Campbell (1971). Primary auditory stream segregation and perception of order in
#   rapid sequences of tones. *J. Exp. Psychol.* 89(2), 244–249.
#   [doi:10.1037/h0031163](https://doi.org/10.1037/h0031163).
# - Bregman & Dannenbring (1973). The effect of continuity on auditory stream segregation.
#   *Perception & Psychophysics* 13, 308–312. [doi:10.3758/BF03214144](https://doi.org/10.3758/BF03214144).
# - Bregman & Rudnicky (1975). Auditory segregation: stream or streams? *J. Exp. Psychol.: Human
#   Perception and Performance* 1(3), 263–267.
#   [doi:10.1037/0096-1523.1.3.263](https://doi.org/10.1037/0096-1523.1.3.263).
# - Dannenbring & Bregman (1976). Stream segregation and the illusion of overlap. *J. Exp.
#   Psychol.: Human Perception and Performance* 2(4), 544–555.
#   [doi:10.1037/0096-1523.2.4.544](https://doi.org/10.1037/0096-1523.2.4.544).
# - Dowling (1973). The perception of interleaved melodies. *Cognitive Psychology* 5(3),
#   322–337. [doi:10.1016/0010-0285(73)90040-6](https://doi.org/10.1016/0010-0285(73)90040-6).
# - Peterson & Barney (1952). Control methods used in a study of the vowels. *J. Acoust. Soc.
#   Am.* 24(2), 175–184.
# - Tougas & Bregman (1985). Crossing of auditory streams. *J. Exp. Psychol.: Human Perception
#   and Performance* 11(6), 788–798.
#   [doi:10.1037/0096-1523.11.6.788](https://doi.org/10.1037/0096-1523.11.6.788).
# - van Noorden (1975). *Temporal Coherence in the Perception of Tone Sequences*. Doctoral
#   thesis, Eindhoven University of Technology.
#   [TU/e](https://research.tue.nl/en/publications/temporal-coherence-in-the-perception-of-tone-sequences).
#
# The original papers were checked for their titles and publication details; the stimulus
# parameters on this page come from Bregman & Ahad's and Houtsma et al.'s booklets, not from
# the papers.
