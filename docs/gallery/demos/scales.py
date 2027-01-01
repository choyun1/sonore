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
# accept the version a semitone too high. The second plays scales whose steps are equal in
# frequency ratio and scales whose steps are equal in hertz. The [Tuning and
# temperament](temperament.html) page explains the tunings of keyboards, and the [Pitch of complex
# tones](complexpitch.html#d-pk2) page has the octave-matching demonstration (Demonstration 15).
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
# The booklet does not describe the tones of either demonstration beyond their notes. The page
# uses the steady tone of the [Tuning and temperament](temperament.html) page: eight harmonics with
# amplitudes falling as $1/n^{1.5}$, fading in over 60 ms and out over 120 ms. Every note is placed
# by its number of equal-tempered semitones from a reference note, as a frequency
# (`so.note_to_freq`, with A4 = 440 Hz). An interval is measured in cents, 1200 to the octave:
# $1200 \log_2 r$ for a frequency ratio $r$ (`so.ratio_to_cents`). The sample rate is 22.05 kHz,
# and every sound starts with half a second of silence.

# %%
FS = 22050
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
    """Mix ``events``, rows of (start [s], duration [s], frequency [Hz]), into one sound, after
    LEAD seconds of silence. A row may end with a gain in dB for that note."""
    data = np.zeros(int(round((LEAD + total) * FS)))
    for start, duration, f0, *gain in events:
        note = tone(f0, duration).gain_db(gain[0] if gain else 0).data[:, 0]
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
# in 3/4 time at 0.4 s a beat. The bass plays one note a bar, C2 (65 Hz) under the tonic chord and
# G2 (98 Hz) under the dominant, two to three octaves below the melody, and 6 dB softer than the
# melody, so that its low harmonics do not cover the tune. The cell writes the tune down as rows
# of (note, beats).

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
BASS = ["C2", "C2", "G2", "C2", "C2", "C2", "G2", "C2"]  # one note a bar: keynote or fifth
LEGATO = 0.1  # how long a melody note runs on into the next [s]
BASS_GAIN = -6  # the bass's level re the melody's [dB], the page's choice


def melody_and_bass(shift):
    """The tune's events with the melody moved ``shift`` semitones from the bass's key."""
    events, beat = [], 0.0
    for note, beats in AUGUSTIN:
        events.append((beat * BEAT, beats * BEAT + LEGATO, so.note_to_freq(note) * 2 ** (shift / 12)))
        beat += beats
    for bar, note in enumerate(BASS):
        events.append((3 * bar * BEAT, 3 * BEAT + LEGATO, so.note_to_freq(note), BASS_GAIN))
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
    spectrogram(ax, sound, 50, 4000)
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
    ax.set(title=title, xlabel="Time [s]", ylim=(50, 1200))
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
    fig, (ax, ax_cents) = plt.subplots(
        2, 1, figsize=(10, 4.8), sharex=True, height_ratios=[1.7, 1], layout="constrained"
    )
    spectrogram(ax, sound, 200, 3000)
    for (start, duration, f0), reference in zip(events, written, strict=True):
        cents = so.ratio_to_cents(f0 / reference)
        span = [LEAD + start, LEAD + start + duration]
        ax_cents.plot(span, [cents, cents], color="C0", lw=3, solid_capstyle="butt")
    ax_cents.axhline(0, color="0.5", lw=0.8)
    ax_cents.set(xlim=(0, sound.duration), ylim=(-10, 120), xlabel="Time [s]", ylabel="Cents")
    ax_cents.set_title("Each note against the equal-tempered scale")
    ax_cents.grid(ls=":")
    choices[kind] = {"sound": sound, "fig": fig, "playhead": [ax, ax_cents]}
menu = "Scale"

# %% [markdown]
# ## References
#
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - Terhardt & Zick (1975). Evaluation of the tempered tone scale in normal, stretched, and
#   contracted intonation. *Acustica* 32, 268–274.
#   [Abstract](https://terhardt.userweb.mwn.de/ter/ab/028.html).
