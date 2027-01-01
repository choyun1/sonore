"""Scales and tuning: sonore's reproductions of the ASA demonstrations of musical scales.

This script is the gallery page https://choyun1.github.io/sonore/gallery/scales.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/demos/scales.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Scales and tuning: reproducing Houtsma, Rossing & Wagenaars
#
# The sounds on this page are sonore's reproductions of demonstrations from the Acoustical Society
# of America's *Auditory Demonstrations* (Houtsma, Rossing & Wagenaars, 1987), the compact disc
# made at the Institute for Perception Research (IPO) in Eindhoven. The demonstrations, their
# design, and what they show are their authors' work. Their booklet is published by the Eindhoven
# University of Technology
# ([TU/e](https://research.tue.nl/en/publications/auditory-demonstrations)).
#
# A musical scale is a set of notes, and the way its notes are placed in frequency is its tuning.
# Western music places them by frequency ratio: every octave doubles the frequency, and an
# equal-tempered semitone multiplies it by $2^{1/12}$. The demonstrations on this page ask how
# strictly hearing holds to that. The first plays a melody high above its bass, tuned to the same
# key, a semitone too low, and a semitone too high, and the booklet reports that many listeners
# accept the version a semitone too high. The second plays scales whose steps are equal in frequency
# ratio and scales whose steps are equal in hertz. The third plays a chorale with tones whose
# partials are not harmonic, on an ordinary scale and on one stretched to match them. The [Tuning
# and temperament](temperament.html) page explains the tunings of keyboards, and the [Pitch of
# complex tones](complexpitch.html#d-pk2) page has the octave-matching demonstration (Demonstration
# 15).
#
# The page tests whether sonore's generators can rebuild each stimulus from the description in the
# booklet. Each example names the demonstration it reproduces, gives the notes and timing it was
# built from, and says where it departs from the booklet, for example where the booklet leaves a
# value open. Each example begins with what to listen for, which is what the booklet reports that
# listeners hear. Nothing on this page measures what a listener hears.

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
# The booklet does not describe the tones of the first two demonstrations beyond their notes. The
# page uses for them the steady tone of the [Tuning and temperament](temperament.html) page: eight
# harmonics with amplitudes falling as $1/n^{1.5}$, fading in over 60 ms and out over 120 ms. Every
# note is placed by its number of equal-tempered semitones from a reference note, as a frequency
# (`so.note_to_freq`, with A4 = 440 Hz). An interval is measured in cents, 1200 to the octave: $1200
# \log_2 r$ for a frequency ratio $r$ (`so.ratio_to_cents`). The sample rate is 44.1 kHz, and every
# sound starts with half a second of silence.

# %%
FS = 44100
LEAD = 0.5  # silence before every sound [s]
PARTIALS = np.arange(1, 9)


def tone(f0, duration, attack=60e-3, release=120e-3):
    """One note: eight harmonics with amplitudes falling as 1/n^1.5, fading in over ``attack``
    and out over ``release`` seconds (raised-cosine ramps), so that notes start and stop softly."""
    note = so.harmonic_complex(duration, FS, f0, harmonics=PARTIALS, amplitudes=PARTIALS**-1.5, ramp=0)
    n_attack, n_release = int(attack * FS), int(release * FS)
    envelope = np.ones(note.n_samples)
    envelope[:n_attack] = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_attack) / n_attack)
    envelope[note.n_samples - n_release :] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n_release) / n_release)
    return note * envelope[:, None]


def play(events, total):
    """Mix ``events``, rows of (start [s], duration [s], frequency [Hz]), into one sound,
    after LEAD seconds of silence. A row may end with a function ``note(f0, duration)`` that
    makes its note in place of ``tone``."""
    data = np.zeros(int(round((LEAD + total) * FS)))
    for start, duration, f0, *how in events:
        note = (how[0] if how else tone)(f0, duration).data[:, 0]
        first = int(round((LEAD + start) * FS))
        data[first : first + len(note)] += note
    return so.Sound(data, FS)


def spectrogram(ax, snd, fmin, fmax):
    """A spectrogram of ``snd`` on a log frequency axis from ``fmin`` to ``fmax`` Hz."""
    stft = so.STFT(snd, win_dur=80e-3, hop_dur=10e-3)
    keep = (stft.f >= fmin) & (stft.f <= fmax)
    level = stft.db[0][keep]
    ax.pcolormesh(stft.t, stft.f[keep], level, vmin=level.max() - 70, vmax=level.max(), cmap="magma")
    so.plotting.log_frequency_axis(ax)
    ax.set(ylim=(fmin, fmax), ylabel="Frequency [Hz]", title="Spectrogram (Hann 80 ms)")


def show(snd, events, written, fmin=200, fmax=3000, ylim=(-10, 120)):
    """A spectrogram, and under it each note's distance in cents from ``written``, the
    frequency [Hz] of the same note in equal temperament, one for each row of ``events``.
    Returns the figure and the panels the playhead follows."""
    fig, (ax, ax_cents) = plt.subplots(
        2, 1, figsize=(10, 4.8), sharex=True, height_ratios=[1.7, 1], layout="constrained"
    )
    spectrogram(ax, snd, fmin, fmax)
    for (start, duration, f0, *_), reference in zip(events, written, strict=True):
        cents = so.ratio_to_cents(f0 / reference)
        span = [LEAD + start, LEAD + start + duration]
        ax_cents.plot(span, [cents, cents], color="C0", lw=3, solid_capstyle="butt")
    ax_cents.axhline(0, color="0.5", lw=0.8)
    ax_cents.set(xlim=(0, snd.duration), ylim=ylim, xlabel="Time [s]", ylabel="Cents")
    ax_cents.set_title("Each note against equal temperament, A4 = 440 Hz")
    ax_cents.grid(ls=":")
    return fig, [ax, ax_cents]


# %% [markdown]
# ## A melody a semitone away from its bass
#
# The booklet reports that a melody played high above its bass can be a semitone sharp of the
# bass's key and still be accepted by many listeners, while a melody a semitone flat is not.

# %% [markdown]
# Demonstration 16 was provided by Terhardt, after Terhardt & Zick (1975), and the disc plays a
# German drinking song, "In München steht ein Hofbräuhaus", written in 1935 and perhaps still
# under copyright. This page plays instead the first half of "O du lieber Augustin", a Viennese
# folk song first printed around 1800, which has the same kind of accompaniment: a bass that
# alternates between the keynote and the fifth. The melody is in C, from G4 to A5 (392 to 880 Hz),
# in 3/4 time at 0.4 s a beat. The bass plays one note a bar, C3 (131 Hz) under the tonic chord and
# G3 (196 Hz) under the dominant, one and a half to two and a half octaves below the melody. A
# bass an octave lower, on C2 (65 Hz), was hard to hear on laptop speakers, and a melody an octave
# higher sounded shrill. The cell writes the tune down as rows of
# (note, beats).

# %%
BEAT = 0.4  # one quarter note [s]
AUGUSTIN = [  # the first half of the tune, eight bars of 3/4
    ("G5", 0.75), ("A5", 0.25), ("G5", 1), ("F5", 1),
    ("E5", 1), ("C5", 1), ("C5", 1),
    ("D5", 1), ("G4", 1), ("G4", 1),
    ("E5", 1), ("C5", 1), ("C5", 1),
    ("G5", 0.75), ("A5", 0.25), ("G5", 1), ("F5", 1),
    ("E5", 1), ("C5", 1), ("C5", 1),
    ("D5", 1), ("G4", 1), ("G4", 1),
    ("C5", 3),
]
BASS = ["C3", "C3", "G3", "C3", "C3", "C3", "G3", "C3"]  # one note a bar: keynote or fifth
LEGATO = 0.1  # how long a melody note runs on into the next [s]


def melody_and_bass(shift):
    """The tune's events with the melody moved ``shift`` semitones from the bass's key."""
    events, beat = [], 0.0
    for note, beats in AUGUSTIN:
        events.append((beat * BEAT, beats * BEAT + LEGATO, so.note_to_freq(note) * 2 ** (shift / 12)))
        beat += beats
    for bar, note in enumerate(BASS):
        events.append((3 * bar * BEAT, 3 * BEAT + LEGATO, so.note_to_freq(note)))
    return events, beat * BEAT + LEGATO


# %% [about]
# **Listen for** which of the three versions sounds best in tune, the question the booklet asks.
# Each plays the same tune, with the melody high and the bass low. How each version was tuned,
# and what the booklet reports, are in the figure folded away under this example.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 16. As in the booklet, the three
# versions come in its order, and in each the bass stays in C while the melody is either a
# semitone lower, a semitone higher, or in the same key. The tune, its registers, the tempo, and
# the tone are this page's choices, as the paragraphs above say.

# %% [demo sc1] A melody over its bass, three times
choices = {}
for label, shift in (("first", -1), ("second", 1), ("third", 0)):
    events, total = melody_and_bass(shift)
    sound = finish(play(events, total + 0.2))
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    spectrogram(ax, sound, 100, 5000)
    ax.set(xlabel="Time [s]", xlim=(0, sound.duration))
    choices[label] = {"sound": sound, "fig": fig, "playhead": [ax]}
menu = "Version"

# %% [about]
# The first version has the melody in B over a bass in C, compressed by a semitone. The second
# has it in C-sharp, stretched by a semitone. The third has both in C, as written. Each panel
# shows the notes played, as their fundamentals, with the melody as written in C drawn in gray.
# The booklet reports that Terhardt found about 40% of a large audience to prefer the stretched
# version to the other two, and that to many listeners the stretched version is acceptable while
# the compressed one is not. The booklet calls the stretched version over-stretched. The abstract
# of Terhardt & Zick (1975), whose full text this page has not read, reports that stretched
# intonation was rated best for a high melody over a low accompaniment, and that no one
# intonation was best for every kind of musical sound.

# %% [figure sc2] How the three versions were tuned
fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True, layout="constrained")
titles = ["First: melody in B (compressed)", "Second: melody in C-sharp (stretched)", "Third: both in C"]
for ax, shift, title in zip(axes, (-1, 1, 0), titles, strict=True):
    for start, duration, f0, *_ in melody_and_bass(0)[0][: len(AUGUSTIN)]:
        ax.plot([start, start + duration - LEGATO], [f0, f0], color="0.75", lw=4, solid_capstyle="butt")
    for start, duration, f0, *_ in melody_and_bass(shift)[0]:
        ax.plot([start, start + duration - LEGATO], [f0, f0], color="C0", lw=2, solid_capstyle="butt")
    ax.set(title=title, xlabel="Time [s]", ylim=(100, 1200))
    so.plotting.log_frequency_axis(ax)
axes[0].set_ylabel("Fundamental [Hz]")
reveal = "Show the answer"  # the gallery folds this figure away under that label

# %% [markdown]
# ## Scales with equal ratios and with equal differences
#
# The booklet reports that most music builds its scales from steps of equal frequency ratio,
# which are equal steps on a logarithmic frequency axis, rather than from steps of equal
# frequency difference, equal steps on a linear axis.

# %% [markdown]
# Demonstration 18 plays each scale both ways. The booklet says only that the diatonic scales
# have eight notes and span one octave, and that the chromatic scales have thirteen; it does not
# give the starting note, the note lengths, or how a diatonic scale with "linear steps" is built.
# This page starts every scale on middle C, C4 (261.6 Hz), and ends it on C5, twice that. The
# logarithmic scale is the equal-tempered one: a note $s$ semitones above C4 is at
# $f_{\mathrm{C4}} \, 2^{s/12}$. The linear scale keeps the same steps, counted in semitones
# (2, 2, 1, 2, 2, 2, 1 for the major scale), but makes each semitone the same number of hertz, a
# twelfth of C4's frequency: the note is at $f_{\mathrm{C4}} (1 + s/12)$. Both scales meet at C4
# and C5. On the linear scale the low steps are wider than an equal-tempered step and the high
# ones narrower: the first semitone is
# {{ f"{so.ratio_to_cents(13 / 12):.0f}" }} cents and the last
# {{ f"{so.ratio_to_cents(24 / 23):.0f}" }} cents.

# %%
C4 = so.note_to_freq("C4")
SCALES = {"diatonic": [0, 2, 4, 5, 7, 9, 11, 12], "chromatic": list(range(13))}
NOTE_LENGTH = {"diatonic": 0.45, "chromatic": 0.3}  # one note [s]


def scale(semitones, linear):
    """Frequencies of a scale's notes, ``semitones`` above C4, on equal ratios or, if
    ``linear``, on equal differences."""
    steps = np.asarray(semitones, dtype=float)
    return C4 * (1 + steps / 12) if linear else C4 * 2 ** (steps / 12)


# %% [about]
# **Listen for** how the second scale in each sound differs from the first. Each sound plays the
# scale first with equal ratios, then, after a pause, with equal differences, whose low steps are
# wider and high steps narrower. The booklet does not
# report what listeners hear; it says only that few musical cultures have based their music on
# linear scales.
#
# This reproduces Houtsma, Rossing & Wagenaars's Demonstration 18, with the choices described
# above. The disc alternates the two kinds of scale and plays each pair twice; each sound here
# plays the pair once, logarithmic first. The lower panel of the figure shows each note's
# distance in cents from the same note of the equal-tempered scale.

# %% [demo sc3] Scales with logarithmic and linear steps
choices = {}
for kind, semitones in SCALES.items():
    length, gap = NOTE_LENGTH[kind], 1.0
    events, written = [], []
    for part, linear in enumerate((False, True)):
        offset = part * (len(semitones) * length + gap)
        for k, f0 in enumerate(scale(semitones, linear)):
            events.append((offset + k * length, length, f0))
            written.append(scale(semitones, False)[k])
    total = 2 * len(semitones) * length + gap
    sound = finish(play(events, total + 0.2))
    fig, playhead = show(sound, events, written)
    choices[kind] = {"sound": sound, "fig": fig, "playhead": playhead}
menu = "Scale"

# %% [markdown]
# ## Stretched partials and a stretched scale
#
# The booklet reports that chords of tones whose partials are not harmonic can be made free of
# beats again by tuning their scale to match the partials, and that the result still does not
# sound like ordinary harmony.

# %% [markdown]
# Demonstration 31, "Tones and tuning with stretched partials", follows Slaymaker (1970) and Mathews
# & Pierce (1980). It plays a Bach chorale. Two notes played together beat where a partial of one
# nearly, but not exactly, meets a partial of the other ([Beats and
# roughness](classic.html#h-beats-and-roughness) on Tones and noises plays this with two pure
# tones), and a chord of harmonic tones tuned just, with frequency ratios of small whole numbers,
# has none of these near misses. The demonstration separates the two things that decide whether they
# meet: the partials of each tone and the scale the notes are tuned to. A tone's partials are
# *stretched* when each one is placed as a harmonic would be on a logarithmic frequency axis that
# has been stretched about the fundamental: partial $n$ of a tone with fundamental $f_0$ is at $f_0
# \, n^{\log_2 s}$, where $s$ is the frequency ratio of the stretched "octave". With $s = 2$ the
# partials are harmonics. With $s = 2.1$, as on the disc, the second partial is at 2.1 times the
# fundamental, the fourth at $2.1^2 = 4.41$ times, and the ninth at 10.5 times instead of 9. A scale
# is stretched in the same way when each of its twelve steps is a ratio of $s^{1/12}$ instead of
# $2^{1/12}$. When the tones and the scale are stretched alike, the partials of notes a stretched
# octave or fifth apart fall on one another again.
#
# The demonstration plays one chorale four times: with harmonic tones on an ordinary
# equal-tempered scale, with both stretched to $s = 2.1$, with only the scale stretched, and with
# only the partials stretched. The booklet reports that the second version has no beats but may
# sound less consonant than the first, and that its voices are hard to count; that the third
# beats but its four voices can be heard again, as on an out-of-tune instrument; and that the
# fourth beats and its voices are again hard to count. This section tests whether sonore can
# rebuild the four versions from the booklet's description. It does not measure what a listener
# hears.
#
# As in the booklet, each note has 9 partials with amplitudes falling as $1/n$ and dies away
# exponentially, like a struck string. That is brighter than the rounder tone of the rest of this
# page, whose ninth partial is 9.5 dB weaker, and it is kept here because the demonstration is
# about where the upper partials fall. The reproduction departs from the disc in three ways. The
# disc played Bach's chorale "Als der gütige Gott". This page plays instead the four-part chorale
# no. 10 from Bach's St. Matthew Passion (1727), "Ich bin's, ich sollte büßen", in F major, as The
# Hymnal 1982 prints the same setting (no. 309, "O Food to pilgrims given"). The [Tuning and
# temperament](temperament.html#h-a-bach-chorale-in-four-tunings) page plays it in five tunings,
# with the same tempo and phrasing, which the next cell sets out. The booklet does
# not give how fast a note dies away; here its amplitude falls by a factor of $e$ every 1.5 s,
# about 6 dB a second, slowly enough that the long chords at the ends of lines still sound. It is
# a value chosen for the page. The booklet also does not say which note a
# stretched scale keeps in place; here it is F3, the F below middle C, which lies near the middle
# of the chorale's range, so the soprano rises by up to 134 cents and the bass falls by up to 84.


# %%
# The chorale's notes and phrasing. This cell is the same on the Tuning and temperament page and
# the Scales and tuning page, and tests/test_docs.py checks that the two copies match.
from fractions import Fraction

BEAT = 0.85  # one quarter note [s]
LINE_END_STRETCH = 1.05  # the last chord of a line, dying away, fills this times its written length
MIDDLE_CHORD = 2.8 * 1.1  # beats the three-beat chord ending the middle line fills
FINAL_CHORD = 3.5  # beats the last chord fills
LEGATO = 120e-3  # how long a note within a line runs on into the next [s], the tone's fade-out
SIGH = 0.45  # how long the last chord of a line takes to die away, at the end of its time [s]
FINAL_SIGH = SIGH + 0.75 * BEAT  # the last chord starts to die away 0.75 beat earlier [s]


def last_sigh(f0, duration):
    """The last chord of the chorale, dying away more slowly, over FINAL_SIGH seconds."""
    return sigh(f0, duration, fall=FINAL_SIGH)


def sigh(f0, duration, fall=SIGH):
    """The last chord of a line: the page's tone, dying away over its last ``fall`` seconds
    as a sound dies away in a room, by 45 dB. The level in dB follows a smoothstep, so the fall
    starts and ends gently."""
    note = tone(f0, duration, release=10e-3)
    n_tail = int(fall * FS)
    position = np.arange(n_tail) / n_tail
    envelope = np.ones(note.n_samples)
    envelope[note.n_samples - n_tail :] = 10 ** (-45 * position**2 * (3 - 2 * position) / 20)
    return note * envelope[:, None]


# Bach, St. Matthew Passion BWV 244, no. 10, transposed from A-flat to F major. The notes are
# those of Alfred Dörffel's edition of the 371 chorales (Breitkopf & Härtel), as encoded in the
# music21 corpus and in Craig Sapp's Humdrum chorales, which agree note for note, and they match
# The Hymnal 1982's print of the setting wherever the two were compared. Each voice is a
# list of notes, each a name, then its length in quarter notes after a colon when it is not one
# (A4:1/2 is an eighth note), and "!" for a fermata. Bars are marked "|" for reading; the
# chorale starts on a one-beat pickup.
ICH_BINS = {
    "soprano": """A4 | F4 G4 A4:1/2 Bb4:1/2 C5 | Bb4:2 A4! A4:1/2 Bb4:1/2 | C5 C5 G4 A4 | F4:2 E4! C4
        | F4 G4 A4 A4 | G4:3! A4 | F4 G4 A4:1/2 Bb4:1/2 C5 | Bb4:2 A4! A4:1/2 Bb4:1/2 | C5 C5 G4 A4
        | F4:2 E4! C4 | F4 G4 A4 Bb4 | A4 G4 F4!""",
    "alto": """F4 | D4 E4 F4:1/2 G4:1/2 A4 | A4 G4 F4 F4 | F4:1/2 E4:1/2 F4:1/2 D4:1/2 E4:1/2 D4:1/2 C4
        | C4 B3 C4 G3 | C4 Bb3 A3:1/2 Bb3:1/2 C4 | C4:3 E4 | D4 C4 C4 D4
        | D4:1/2 C4:1/2 D4:1/2 E4:1/2 F#4 F4 | G4 F4:1/2 E4:1/2 D4 E4 | E4 D4 C#4 C4
        | C4:1/2 D4:1/2 C4:1/2 Bb3:1/2 A3:1/2 C4:1/2 D4:1/2 E4:1/2 | F4 E4 C4""",
    "tenor": """C4 | Bb3 Bb3 C4:1/2 Bb3:1/2 A3:1/2 G3:1/2 | F3 C4 C4 D4 | C4 C4 C4 E3
        | F3:1/2 E3:1/2 F3 G3 E3:1/2 D3:1/2 | C3 D3:1/2 E3:1/2 F3 F3 | E3:3 A3
        | A3:1/2 Bb3:1/2 A3:1/2 G3:1/2 F3:1/2 G3:1/2 A3 | G3:1/2 A3:1/2 Bb3:1/2 C4:1/2 D4 D4
        | C4:1/2 Bb3:1/2 A3 B3 E3 | A3:2 A3 A3 | A3:1/2 Bb3:1/2 A3:1/2 G3:1/2 F3 F3
        | D4 G3:1/2 A3:1/4 Bb3:1/4 A3""",
    "bass": """F3 | Bb3:1/2 A3:1/2 G3 F3:3/2 E3:1/2 | D3 E3 F3 D3
        | A2:1/2 G2:1/2 A2:1/2 Bb2:1/2 C3:1/2 Bb2:1/2 A2 | D3:2 C3 Bb2
        | A2 G2 F2:1/2 G2:1/2 A2:1/2 Bb2:1/2 | C3:3 C#3 | D3 E3 F3 F#3 | G3 G2 D3 D3
        | E3 F3 F3:1/2 E3:1/2 D3:1/2 C#3:1/2 | D3:1/2 E3:1/2 F3:1/2 G3:1/2 A3 A2
        | D3 E3 F3:1/2 E3:1/2 D3:1/2 C3:1/2 | Bb2 C3 F2""",
}

def read_voice(text):
    """The notes of one voice as (name, length in beats, fermata) from the notation above."""
    notes = []
    for token in text.replace("|", " ").split():
        name, _, length = token.rstrip("!").partition(":")
        notes.append((name, float(Fraction(length or 1)), token.endswith("!")))
    return notes


def line_end_holds(parts):
    """For each beat at which a line ends (a fermata in the soprano), how many beats its last
    chord sounds beyond its written end: the chord fills LINE_END_STRETCH times its written
    length, a three-beat one MIDDLE_CHORD beats, and the last chord FINAL_CHORD beats."""
    holds, onset = {}, 0.0
    for _, length, fermata in parts["soprano"]:
        onset += length
        if fermata:
            fills = MIDDLE_CHORD if length == 3 else LINE_END_STRETCH * length
            holds[onset] = fills - length
    holds[max(holds)] = FINAL_CHORD - length
    return holds


def beat_seconds(beat, holds, starting=True):
    """Where a written beat falls [s], after the stretches of the line ends before it: a note
    that starts on a line end starts after that line's stretch, one that ends there before."""
    margin = 1e-9 if starting else -1e-9
    return BEAT * (beat + sum(hold for end, hold in holds.items() if end < beat + margin))


def chord_onsets(parts):
    """The beats on which any voice starts a note, counted from the first note."""
    onsets = set()
    for notes in parts.values():
        onset = 0.0
        for _, length, _ in notes:
            onsets.add(onset)
            onset += length
    return sorted(onsets)


def chorale_timeline(voices):
    """Rows (time in the sound [s], beat) at every beat on which a note starts, and at the
    end. The marker on the score moves between them at an even pace, so it slows down over a
    line end as the music does."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    holds = line_end_holds(parts)
    end = max(holds)
    rows = [(LEAD + beat_seconds(beat, holds), beat) for beat in chord_onsets(parts)]
    return rows + [(LEAD + beat_seconds(end, holds, starting=False) + BEAT * holds[end], end)]


def chorale_events(parts, frequencies, beats=None):
    """Events (start [s], duration [s], frequency [Hz], note maker) of a chorale whose voices
    ``parts`` (from ``read_voice``) sound at ``frequencies``, lists by voice [Hz], and each
    voice's notes as rows (start [s], stop [s], frequency [Hz]). Within a line every note runs
    on for LEGATO seconds into the next, so the line is joined. A line ends at a fermata: the
    chord there fills LINE_END_STRETCH times the soprano's last note (a three-beat one
    MIDDLE_CHORD beats, the last chord FINAL_CHORD), dying away over the end of that time
    (``sigh``, ``last_sigh`` for the last chord), and the next line starts as it ends, so each
    line end stretches time a little. ``beats`` keeps only the notes that start in the first
    ``beats`` beats."""
    holds = line_end_holds(parts)
    last_end = max(holds)
    events, lines = [], {}
    for name, notes in parts.items():
        onset, line = 0.0, []
        for (_, length, _), frequency in zip(notes, frequencies[name], strict=True):
            end = onset + length
            if beats is None or onset < beats - 1e-9:
                start = beat_seconds(onset, holds)
                line_end = next((line_end for line_end in holds if abs(end - line_end) < 1e-9), None)
                if line_end is None:
                    stop = beat_seconds(end, holds, starting=False)
                    events.append((start, stop - start + LEGATO, frequency))
                else:
                    stop = beat_seconds(end, holds, starting=False) + BEAT * holds[line_end]
                    events.append((start, stop - start, frequency, last_sigh if end == last_end else sigh))
                line.append((start, stop, frequency))
            onset = end
        lines[name] = line
    return events, lines


# %% [markdown]
# The figure below shows the partials of two tones an octave apart, F3 and F4. With harmonic tones
# on the ordinary scale, and with stretched tones on the stretched scale, every partial of the
# upper tone lies on a partial of the lower one. With harmonic tones on the stretched scale, the
# upper tone's partials miss the lower tone's by 17 Hz at the lowest and by more the higher they
# are.

# %%
OCTAVE_STRETCHED = 2.1  # the stretched "octave": frequency ratio of the second partial, and of 12 scale steps
STRETCH_CENTER = so.note_to_freq("F3")  # the one note a stretched scale keeps in place [Hz]
BOOKLET_PARTIALS = np.arange(1, 10)
DECAY = 1.5  # time for a note's amplitude to fall by a factor of e [s], the page's own choice


def partial_frequencies(f0, octave):
    """The nine partials of a tone on ``f0``, stretched so that the second is ``octave`` times f0."""
    return f0 * BOOKLET_PARTIALS ** np.log2(octave)


def stretched_scale(frequency, octave):
    """A note of the equal-tempered scale moved onto a scale whose twelve steps make ``octave``:
    its number of equal-tempered steps from STRETCH_CENTER is kept, and each step becomes
    ``octave``**(1/12)."""
    steps = 12 * np.log2(frequency / STRETCH_CENTER)
    return STRETCH_CENTER * octave ** (steps / 12)


def struck(f0, duration, octave, fall=LEGATO):
    """One note as in the booklet: nine partials stretched to ``octave``, with amplitudes falling
    as 1/n, starting over 10 ms and dying away exponentially (by a factor of e every DECAY
    seconds). Its last ``fall`` seconds fade out, as the page's notes do: quickly within a line,
    more slowly at a line's end."""
    partials = BOOKLET_PARTIALS ** np.log2(octave)
    note = so.harmonic_complex(duration, FS, f0, harmonics=partials, amplitudes=1 / BOOKLET_PARTIALS, ramp=0)
    times = np.arange(note.n_samples) / FS
    envelope = np.exp(-times / DECAY)
    n_attack, n_tail = int(10e-3 * FS), int(fall * FS)
    envelope[:n_attack] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n_attack) / n_attack)
    position = np.arange(n_tail) / n_tail
    if fall == LEGATO:
        envelope[note.n_samples - n_tail :] *= 0.5 + 0.5 * np.cos(np.pi * position)
    else:
        envelope[note.n_samples - n_tail :] *= 10 ** (-45 * position**2 * (3 - 2 * position) / 20)
    return note * envelope[:, None]


def stretched_chorale(voices, scale_octave, partial_octave):
    """The chorale in equal temperament with the booklet's tone, on a scale stretched to ``scale_octave`` and
    with partials stretched to ``partial_octave`` (2.0 for either means not stretched)."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    equal = {name: [so.note_to_freq(note) for note, _, _ in notes] for name, notes in parts.items()}
    events, _ = chorale_events(parts, equal)
    falls = {sigh: SIGH, last_sigh: FINAL_SIGH}
    stretched, written = [], []
    for start, duration, f0, *how in events:
        fall = falls[how[0]] if how else LEGATO

        def note(f0, duration, fall=fall):
            return struck(f0, duration, partial_octave, fall)

        stretched.append((start, duration, stretched_scale(f0, scale_octave), note))
        written.append(f0)
    total = max(start + duration for start, duration, *_ in stretched)
    sound = finish(play(stretched, total + 0.3))
    fig, playhead = show(sound, stretched, written, fmin=80, fmax=6000, ylim=(-100, 150))
    return sound, fig, playhead


# %% [figure sc4] The partials of F3 and F4, harmonic and stretched
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True, layout="constrained")
cases = [
    ("Harmonic tones, ordinary scale", 2.0, 2.0),
    ("Stretched tones, stretched scale", OCTAVE_STRETCHED, OCTAVE_STRETCHED),
    ("Harmonic tones, stretched scale", 2.0, OCTAVE_STRETCHED),
]
for ax, (title, partial_octave, scale_octave) in zip(axes, cases, strict=True):
    low = stretched_scale(so.note_to_freq("F3"), scale_octave)
    high = stretched_scale(so.note_to_freq("F4"), scale_octave)
    ax.vlines(partial_frequencies(low, partial_octave), 0, 1, color="C0", lw=2)
    ax.vlines(partial_frequencies(high, partial_octave), 1.2, 2.2, color="C1", lw=2)
    ax.set(xlim=(150, 4500), ylim=(-0.1, 2.3), yticks=[0.5, 1.7], yticklabels=["F3", "F4"], title=title)
    ax.set_xlabel("Frequency [Hz]")
    so.plotting.log_frequency_axis(ax, axis="x")

# %% [about]
# Choose a version from the menu. The marker on the score follows the sound. The lower panel of
# the figure shows each note's distance in cents from the same written note in equal temperament.
# The Lissajous figure is left out of this section, because the ratio of two fundamentals no
# longer tells whether the partials meet.
#
# **Neither stretched.** **Listen for** how the chords sound and how many voices you hear, to
# compare with the three other versions. The tones are harmonic and the scale is the ordinary
# equal-tempered one: the same tuning as the equal-temperament chorale on the Tuning page, played with the
# booklet's brighter, dying tone. Every note in the lower panel sits on the zero line.
#
# **Both stretched.** **Listen for** whether the chords beat, and whether you can still hear four
# separate voices. The booklet reports no beats in this version, but harmonies that may sound
# less consonant than with neither stretched, and voices that are hard to count. Both the partials
# and the scale are stretched to an "octave" of 2.1. In the lower panel the notes fan out from F3:
# the higher a note, the sharper it is than equal temperament, and the lower, the flatter. On the
# spectrogram the partials of each note are spaced a little wider at the top than a harmonic
# tone's.
#
# **Only the scale stretched.** **Listen for** beats, and for four voices that are easier to tell
# apart than with both stretched. The booklet reports disturbing beats here, as on an out-of-tune
# instrument, with the four voices heard again. The tones are harmonic, and only the scale is
# stretched, so the lower panel is the same as with both stretched.
#
# **Only the partials stretched.** **Listen for** beats, and for voices that are hard to count
# again. The booklet reports both in this version. The scale is the ordinary one, so every note in
# the lower panel is back on the zero line.

# %% [demo sc5] The chorale with stretched partials and scale
versions = {
    "neither stretched": (2.0, 2.0),
    "both stretched": (OCTAVE_STRETCHED, OCTAVE_STRETCHED),
    "only the scale stretched": (OCTAVE_STRETCHED, 2.0),
    "only the partials stretched": (2.0, OCTAVE_STRETCHED),
}
choices = {}
for label, (scale_octave, partial_octave) in versions.items():
    sound, fig, playhead = stretched_chorale(ICH_BINS, scale_octave, partial_octave)
    choices[label] = {"sound": sound, "fig": fig, "playhead": playhead}
menu = "Stretched"
score = {"svg": "docs/gallery/scores/ich-bins.svg", "timeline": chorale_timeline(ICH_BINS)}


# %% [markdown]
# ## References
#
# - Bach (1727). *Matthäus-Passion*, BWV 244. Chorale no. 10, "Ich bin's, ich sollte büßen".
#   [IMSLP](https://imslp.org/wiki/St._Matthew_Passion,_BWV_244_%28Bach,_Johann_Sebastian%29).
# - Episcopal Church (1985). *The Hymnal 1982*. Church Hymnal Corporation. No. 309, "O Food to
#   pilgrims given". [Hymnary.org](https://hymnary.org/hymn/EH1982/309).
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Mathews & Pierce (1980). Harmony and nonharmonic partials. *JASA* 68(5), 1252–1257.
#   [doi:10.1121/1.385116](https://doi.org/10.1121/1.385116).
# - Slaymaker (1970). Chords from tones having stretched partials. *JASA* 47(6B), 1569–1571.
#   [doi:10.1121/1.1912089](https://doi.org/10.1121/1.1912089).
# - Terhardt & Zick (1975). Evaluation of the tempered tone scale in normal, stretched, and
#   contracted intonation. *Acustica* 32, 268–274.
#   [Abstract](https://terhardt.userweb.mwn.de/ter/ab/028.html).
