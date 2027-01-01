"""Tuning and temperament: reference pitch, just intervals, commas, and a tune and a chorale in many tunings.

This script is the gallery page https://choyun1.github.io/sonore/gallery/temperament.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/music/temperament.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Tuning and temperament
#
# The partials of two notes fall on one another when the notes' frequencies stand in a ratio of
# small whole numbers, and when they nearly do, they beat ([Beats and
# roughness](classic.html#h-beats-and-roughness) on Tones and noises). Twelve notes to the octave
# cannot all do that at once, so every keyboard tuning is a compromise, and several of these
# compromises have names.
#
# This page shows why twelve notes cannot keep every fifth and third just, plays one tune and then
# a Bach chorale in equal temperament, just intonation, Pythagorean tuning, and quarter-comma
# meantone, plays the chorale tuned as singers can tune it, each note just above the bass, plays
# it again with stretched partials and a stretched scale, and plays the tune at A4 = 440 Hz and at
# 432 Hz. It draws each pair of notes as a Lissajous figure, which stands still when the ratio is
# exact and turns when it is not.

# %% [markdown]
# Every note is a harmonic complex tone of eight partials with amplitudes falling as $1/n^{1.5}$, a
# round tone whose partials are still strong enough for two notes' partials to meet and beat
# (the section on stretched partials uses the brighter tone of the demonstration it reproduces). It
# fades in over 60 ms and out over 120 ms, so notes start and stop softly. The sounds are at 22.05
# kHz. An interval is measured in cents, 1200 to the octave: $1200 \log_2 r$ for a frequency ratio
# $r$ (`so.ratio_to_cents`). A tuning here is a keyboard: a table of its twelve notes as ratios to
# its keynote. Every tuning keeps the keynote where equal temperament with A4 = 440 Hz puts it
# (`so.note_to_freq`), so that the tunings differ only in the other notes. The keynote is C, except
# for the chorale, which is in F.
#
# Each sound is drawn as a spectrogram on a logarithmic frequency axis, and under it each note
# as its distance in cents from the same note in equal temperament with A4 = 440 Hz. Every
# sound starts with half a second of silence.
#
# A Lissajous figure (or Lissajous curve) is the path of a point that moves back and forth along
# two perpendicular axes at once, sinusoidally on each: across as $x = \sin(2\pi f_x t)$ and up as
# $y = \sin(2\pi f_y t)$. Its shape depends only on the ratio $f_y / f_x$ and on how the two
# phases line up. When the ratio is a fraction of small whole numbers, such as 3/2, the point
# comes back to where it started and retraces one closed curve. Otherwise the curve never quite
# closes, and the figure slowly changes. The square figure beside each sound is the Lissajous
# figure of the lowest note (across) against the highest (up), using their fundamentals, drawn
# over the last few hundredths of a second as the sound plays. Inner notes of a chord are heard
# but not drawn.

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
from sonore.plotting import plot_lissajous

FS = 22050
LEAD = 0.5  # silence before every sound [s]
PARTIALS = np.arange(1, 9)

# A keyboard's twelve notes as frequency ratios to its keynote, indexed by semitones above it, in
# four tunings. Pythagorean tuning and quarter-comma meantone build every note from a chain of
# fifths running from three fifths below the keynote to eight above (on C: E-flat, B-flat, F, C,
# G, ... G-sharp), which gives the black keys of a meantone keyboard. Quarter-comma meantone
# narrows every fifth by a quarter of the syntonic comma, so that four fifths make a just major
# third: its fifth is the fourth root of 5. 5-limit just intonation takes the major triads on the
# keynote, its fifth and its fourth just, tunes each sharp as the just major third of the chord
# it leads into (on C: F-sharp over D, G-sharp over E, C-sharp over A), and each flat as a just
# minor third (E-flat over C, B-flat over G).
MEANTONE_FIFTH = 5**0.25


def chain_of_fifths(fifth):
    """Ratios to the keynote, by semitone, of a keyboard tuned as fifths of size ``fifth``."""
    table = [0.0] * 12
    for steps in range(-3, 9):
        ratio = fifth**steps
        table[(7 * steps) % 12] = ratio / 2 ** np.floor(np.log2(ratio))  # into the octave above
    return table


TUNINGS = {
    "equal temperament": [2 ** (steps / 12) for steps in range(12)],
    "just intonation": [
        *(1, 25 / 24, 9 / 8, 6 / 5, 5 / 4, 4 / 3),  # C, C#, D, Eb, E, F on C
        *(45 / 32, 3 / 2, 25 / 16, 5 / 3, 9 / 5, 15 / 8),  # F#, G, G#, A, Bb, B
    ],
    "Pythagorean": chain_of_fifths(3 / 2),
    "quarter-comma meantone": chain_of_fifths(MEANTONE_FIFTH),
}
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}  # white keys above C


def pitch(note, tuning, keynote="C4", a4=440.0):
    """Frequency of a note name such as "G4" or "F#3" on a keyboard in one of TUNINGS. The
    keynote sits where equal temperament with A4 at ``a4`` puts it, and the other notes are
    placed from it by the tuning's ratios."""
    semitones = round(12 * np.log2(so.note_to_freq(note) / so.note_to_freq(keynote)))
    octaves, step = divmod(semitones, 12)
    return so.note_to_freq(keynote, a4=a4) * TUNINGS[tuning][step] * 2.0**octaves


def tone(f0, duration, attack=60e-3, release=120e-3):
    """One note: eight harmonics with amplitudes falling as 1/n^1.5, a round tone, fading in
    over ``attack`` and out over ``release`` seconds (raised-cosine ramps), so that notes start
    and stop softly."""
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


def figure_notes(chords, label=None):
    """Lissajous rows (start, end, lowest, highest, label) for chords given as
    (start, duration, frequencies)."""
    rows = []
    for start, duration, freqs in chords:
        low, high = min(freqs), max(freqs)
        text = label(low, high) if label else f"{high / low:.3f} : 1"
        rows.append((LEAD + start, LEAD + start + duration, low, high, text))
    return rows


def show(snd, events, fmin=80, fmax=3000, reference=440.0, ylim=(-36, 26), written=None):
    """Spectrogram on a log frequency axis, and each note's distance in cents from equal
    temperament at A4 = ``reference``: from the nearest equal-tempered note, or, given
    ``written``, from each event's written note's frequency in equal temperament [Hz]. Returns the
    figure and the panels the playhead follows."""
    fig, (ax_s, ax_c) = plt.subplots(
        2, 1, figsize=(10, 5.4), sharex=True, height_ratios=[1.7, 1], layout="constrained"
    )
    stft = so.STFT(snd, win_dur=80e-3, hop_dur=10e-3)
    keep = (stft.f >= fmin) & (stft.f <= fmax)
    level = stft.db[0][keep]
    ax_s.pcolormesh(stft.t, stft.f[keep], level, vmin=level.max() - 70, vmax=level.max(), cmap="magma")
    so.plotting.log_frequency_axis(ax_s)
    ax_s.set(ylabel="Frequency [Hz]", title="Spectrogram (Hann 80 ms)")
    for index, (start, duration, f0, *_) in enumerate(events):
        steps = 12 * np.log2(f0 / reference) + 69  # MIDI note number, equal temperament at A4 = 440
        offset = 100 * (steps - np.round(steps)) if written is None else 1200 * np.log2(f0 / written[index])
        span = [LEAD + start, LEAD + start + duration]
        ax_c.plot(span, [offset, offset], lw=3, solid_capstyle="butt", color="C0")
    ax_c.axhline(0, color="0.5", lw=0.8)
    ax_c.set(
        xlim=(0, snd.duration),
        ylim=ylim,
        xlabel="Time [s]",
        ylabel="Cents",
        title="Each note against equal temperament, A4 = 440 Hz",
    )
    ax_c.grid(ls=":")
    return fig, [ax_s, ax_c]

# %% [markdown]
# ## Intervals as frequency ratios
#
# The partials of a note at $f$ lie at $f, 2f, 3f, \ldots$ Raise a second note a fifth, to
# $\tfrac{3}{2}f$, and its second partial lands exactly on the first note's third. Raise it a
# major third, to $\tfrac{5}{4}f$, and its fourth partial lands on the first note's fifth. These
# are just intervals, in which the shared partials coincide and nothing beats. Equal temperament
# makes every semitone the twelfth root of two, 100 cents, so its fifth is
# {{ f"{so.ratio_to_cents(3 / 2) - 700:.2f}" }} cents narrower than 3:2, and its major third
# {{ f"{400 - so.ratio_to_cents(5 / 4):.2f}" }} cents wider than 5:4. Near-coinciding partials
# beat at the difference of their frequencies ([Beats and
# roughness](classic.html#h-beats-and-roughness) plays this with two pure tones). Two pure tones a
# just major third apart have no partials to beat and sound smooth, as on the [Tones and
# noises](classic.html#d-b3) page. The cell works out the beat rates of the two tempered intervals
# above A3 = 220 Hz.

# %%
A3 = 220.0
equal_fifth = A3 * 2 ** (7 / 12)  # E4
equal_third = A3 * 2 ** (4 / 12)  # C#4
fifth_beat = abs(2 * equal_fifth - 3 * A3)  # partial 2 of E4 against partial 3 of A3
third_beat = abs(4 * equal_third - 5 * A3)  # partial 4 of C#4 against partial 5 of A3

# %% [markdown]
# The equal-tempered fifth above A3 is E4, at {{ f"{equal_fifth:.2f}" }} Hz. Its second partial,
# at {{ f"{2 * equal_fifth:.2f}" }} Hz, sits just below the third partial of A3, at 660 Hz, so the
# two beat {{ f"{fifth_beat:.2f}" }} times a second. The equal-tempered major third above A3 is
# C♯4, at {{ f"{equal_third:.2f}" }} Hz. Its fourth partial, at {{ f"{4 * equal_third:.2f}" }} Hz,
# sits above the fifth partial of A3, at 1100 Hz, so those two beat
# {{ f"{third_beat:.2f}" }} times a second.

# %% [markdown]
# Drawn as a Lissajous figure, a pair of notes shows the same thing. When the frequencies stand at
# exactly 3:2 the curve closes on itself and stays put. When they are slightly off, the figure
# slowly turns through every shape it can take and starts again. For two frequencies near 3:2 that
# takes $1/|2f_{upper} - 3f_{lower}|$ seconds, the reciprocal of the beat rate of the nearest
# shared partials, so the figure turns once per beat. The still figures below (half a second of
# two pure tones, `plot_lissajous`) show the same thing as a smear.

# %% [figure tt0] Lissajous figures, half a second each
pairs = [
    ("just fifth, 3:2", A3 * 3 / 2),
    ("equal fifth", A3 * 2 ** (7 / 12)),
    ("just major third, 5:4", A3 * 5 / 4),
    ("equal major third", A3 * 2 ** (4 / 12)),
]
fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
for ax, (name, upper) in zip(axes, pairs, strict=True):
    t = np.arange(int(0.5 * FS)) / FS
    stereo = so.Sound(np.stack([np.sin(2 * np.pi * A3 * t), np.sin(2 * np.pi * upper * t)], axis=1), FS)
    plot_lissajous(stereo, ax, lw=0.3)
    ax.set(title=name, xlabel="A3, 220 Hz", ylabel=f"{upper:.2f} Hz")

# %% [about]
# This plays A3 with a fifth above it, just and then equal-tempered, then with a major third above
# it, just and then equal-tempered, for three seconds each. The just intervals are smooth. The
# tempered fifth beats slowly, under once a second, and the tempered third flutters at almost 9
# beats a second. The figure stands still for the just intervals and turns at the beat rate for
# the tempered ones.

# %% [demo tt1] Just and tempered intervals over A3
names = [name for name, _ in pairs]
uppers = [upper for _, upper in pairs]
chords = [(3.2 * i, 3.0, (A3, upper)) for i, upper in enumerate(uppers)]
events = [(start, duration, f) for start, duration, freqs in chords for f in freqs]
sound = finish(play(events, 12.6))
fig, playhead = show(sound, events)
lissajous = {
    "notes": [(*row[:4], name) for row, name in zip(figure_notes(chords), names, strict=True)],
    "window": 0.02,
    "xlabel": "A3",
    "ylabel": "upper note",
    "title": "Lowest note against highest",
    "start": LEAD + 4.0,
}

# %% [markdown]
# ## Why twelve notes cannot keep every fifth and third just
#
# Fifths and thirds can each be tuned just, but twelve notes cannot hold all of them just at once.
# Twelve just fifths stacked from C come back to a C that overshoots seven octaves by the
# Pythagorean comma, $3^{12}/2^{19}$, or {{ f"{so.ratio_to_cents(3**12 / 2**19):.2f}" }} cents.
# Four just fifths stacked as C–G–D–A–E give an E that overshoots a just major third two octaves
# up by the syntonic comma, 81:80, or {{ f"{so.ratio_to_cents(81 / 80):.2f}" }} cents. Each tuning
# decides where those commas go. The cell measures, in each of the four tunings of this page, the
# fifths C–G, F–C, and G–D and the major thirds C–E, F–A, and G–B of C major's three main chords,
# and the fifth D–A and the minor third D–F of D minor.

# %%
intervals = [("C", "G"), ("F", "C"), ("G", "D"), ("D", "A"), ("C", "E"), ("F", "A"), ("G", "B"), ("D", "F")]
sizes = {}  # cents of each interval, by tuning
for tuning, table in TUNINGS.items():
    ratios = [table[STEPS[high]] / table[STEPS[low]] for low, high in intervals]
    ratios = [ratio * 2 if ratio < 1 else ratio for ratio in ratios]  # upward, within the octave
    sizes[tuning] = so.ratio_to_cents(ratios)
just_sizes = so.ratio_to_cents([3 / 2] * 4 + [5 / 4] * 3 + [6 / 5])

# %% [markdown]
# The table gives each interval's size in cents, one tuning to a row, and its last row gives the
# size of the just interval for comparison. Wherever a tuning's size differs from the last row,
# that interval is tempered, and its nearest partials beat.
#
# {{ markdown_table(
#     ["Tuning"] + [f"{low}–{high}" for low, high in intervals],
#     [[tuning, *row] for tuning, row in sizes.items()] + [["just interval", *just_sizes]],
# ) }}

# %% [markdown]
# Equal temperament spreads the Pythagorean comma evenly, so every fifth is 700 cents and every
# key is alike, but its thirds are wide. Pythagorean tuning keeps the fifths pure, and its major
# thirds are 408 cents, a syntonic comma wide. Quarter-comma meantone narrows each fifth by a
# quarter of the syntonic comma, to {{ f"{so.ratio_to_cents(MEANTONE_FIFTH):.2f}" }} cents, so
# that four of them make a just third. The comma left over goes into one unusable "wolf" fifth of
# {{ f"{8400 - 11 * so.ratio_to_cents(MEANTONE_FIFTH):.1f}" }} cents (usually G♯–E♭), which this
# page's tune and chorale never play but the two sounds below do. Just intonation on C has pure thirds and
# fifths in its three main chords, but one fifth among its white notes, D–A, is a syntonic comma
# narrow.

# %% [markdown]
# The next two sounds play the wolf. A keyboard in quarter-comma meantone usually has C♯, E♭, F♯,
# G♯, and B♭ as its black keys, each reached by meantone fifths from C (up for the sharps, down for
# the flats). Eleven of its twelve fifths are then the narrow meantone fifth, and the twelfth,
# from G♯ up to E♭, takes up what is left of the seven octaves. It is wider than a just fifth by
# more than a third of a semitone. The cell works out how fast the nearest partials of each fifth
# beat, the third partial of the lower note against the second of the upper.

# %%
def meantone(note):
    """Frequency of a note name such as "G#3" or "Eb4" on a quarter-comma meantone keyboard on C."""
    return pitch(note, "quarter-comma meantone")


meantone_fifth_beat = abs(2 * meantone("G4") - 3 * meantone("C4"))
wolf_beat = abs(2 * meantone("Eb4") - 3 * meantone("G#3"))

# %% [markdown]
# The partials of the meantone fifth C4–G4 beat {{ f"{meantone_fifth_beat:.2f}" }} times a second,
# and those of the wolf G♯3–E♭4 beat {{ f"{wolf_beat:.2f}" }} times a second.

# %% [about]
# This plays three fifths: C4–G4 in meantone, then G♯3–E♭4 on the same meantone keyboard, which is
# the wolf, then G♯3–E♭4 in equal temperament. The meantone fifth beats gently, about twice a
# second. The wolf beats so fast that it sounds rough and sour, and its figure never settles. The
# equal fifth on the same two keys is smooth again.

# %% [demo tt8] The meantone wolf fifth
wolf_pairs = [
    ("meantone C-G", (meantone("C4"), meantone("G4"))),
    ("wolf G#-Eb", (meantone("G#3"), meantone("Eb4"))),
    ("equal G#-Eb", (so.note_to_freq("G#3"), so.note_to_freq("Eb4"))),
]
chords = [(3.2 * i, 3.0, freqs) for i, (_, freqs) in enumerate(wolf_pairs)]
events = [(start, duration, f) for start, duration, freqs in chords for f in freqs]
sound = finish(play(events, 9.6))
fig, playhead = show(sound, events)
lissajous = {
    "notes": [(*row[:4], name) for row, (name, _) in zip(figure_notes(chords), wolf_pairs, strict=True)],
    "window": 0.02,
    "xlabel": "lower note",
    "ylabel": "upper note",
    "title": "Lower note against upper",
    "start": LEAD + 4.0,
}

# %% [markdown]
# In a piece the wolf turns up as a chord. A♭ major needs A♭, C, and E♭, but the keyboard has G♯
# where A♭ should be, so the chord is G♯–C–E♭. Its fifth is the wolf, and its "major third" G♯–C
# is {{ f"{so.ratio_to_cents(meantone('C4') / meantone('G#3')):.1f}" }} cents, a diminished
# fourth, wider even than a Pythagorean third. This is why music for meantone keyboards keeps to
# keys near C, and why some old organs and harpsichords had split black keys, with separate G♯ and
# A♭ (or D♯ and E♭).

# %% [about]
# This plays C major, then A♭ major on the same meantone keyboard, then A♭ major in equal
# temperament. The C major chord is calm. The meantone A♭ chord howls, with its third and fifth
# both beating fast, and equal temperament makes it an ordinary major chord again.

# %% [demo tt9] C major and A-flat major in meantone
VOICINGS = {"C major": ["C3", "G3", "E4", "G4"], "A-flat major": ["G#2", "Eb3", "C4", "Eb4"]}
wolf_chords = [
    ("C major, meantone", [meantone(n) for n in VOICINGS["C major"]]),
    ("A-flat major, meantone", [meantone(n) for n in VOICINGS["A-flat major"]]),
    ("A-flat major, equal", [so.note_to_freq(n) for n in VOICINGS["A-flat major"]]),
]
chords = [(2.6 * i, 2.4, freqs) for i, (_, freqs) in enumerate(wolf_chords)]
events = [(start, duration, f) for start, duration, freqs in chords for f in freqs]
sound = finish(play(events, 7.8))
fig, playhead = show(sound, events)
lissajous = {
    "notes": [(*row[:4], name) for row, (name, _) in zip(figure_notes(chords), wolf_chords, strict=True)],
    "window": 0.016,
    "xlabel": "bass",
    "ylabel": "top voice",
    "title": "Bass against top voice",
    "start": LEAD + 3.0,
}

# %% [markdown]
# ## One tune in four tunings
#
# The examples play the first line of Twinkle, Twinkle, Little Star in four parts, with the tune
# in the soprano range (the fifth octave) and, below it, three-note chords in open position (C
# major, F major, G major) changing every two beats. The tune only uses those three chords, which
# just intonation on C keeps exactly just, so this is just intonation at its best. The next
# section shows where it fails.

# %%
TWINKLE_BEAT = 0.45
MELODY = ["C5", "C5", "G5", "G5", "A5", "A5", "G5", None, "F5", "F5", "E5", "E5", "D5", "D5", "C5", None]
CHORDS = {"I": ["C3", "G3", "E4"], "IV": ["F3", "C4", "A4"], "V": ["G2", "D4", "B4"]}  # open voicing
HARMONY = ["I", "I", "IV", "I", "IV", "I", "V", "I"]  # one chord per two beats


def twinkle(tuning, a4=440.0, beats=16):
    """Events and Lissajous rows for the first ``beats`` beats of the tune in one tuning."""
    events, chords = [], []
    for beat in range(0, beats, 2):
        chord = [pitch(note, tuning, "C4", a4) for note in CHORDS[HARMONY[beat // 2]]]
        events += [(beat * TWINKLE_BEAT, 2 * TWINKLE_BEAT, f) for f in chord]
    for beat, note in enumerate(MELODY[:beats]):
        if note is None:  # the note before holds for two beats
            continue
        length = 2 if beat + 1 < beats and MELODY[beat + 1] is None else 1
        melody = pitch(note, tuning, "C4", a4)
        events.append((beat * TWINKLE_BEAT, length * TWINKLE_BEAT, melody))
        bass = pitch(CHORDS[HARMONY[beat // 2]][0], tuning, "C4", a4)
        chords.append((beat * TWINKLE_BEAT, length * TWINKLE_BEAT, (bass, melody)))
    return events, figure_notes(chords)


def twinkle_demo(tuning):
    """The tune in one tuning: sound, figure, playhead and Lissajous data."""
    events, notes = twinkle(tuning)
    sound = finish(play(events, len(MELODY) * TWINKLE_BEAT + 0.3))
    fig, playhead = show(sound, events)
    lissajous = {
        "notes": notes,
        "window": 0.016,
        "xlabel": "bass",
        "ylabel": "tune",
        "title": "Bass against tune",
        "start": LEAD + 2.5,
    }
    return sound, fig, playhead, lissajous


# %% [about]
# This is equal temperament. Every note sits on the zero line of the lower panel, by definition.
# The fifths beat slowly and the thirds more than ten times faster, and the figure turns through
# each chord. It stands still only on octaves (C over C, F over F), which every tuning here keeps
# pure.

# %% [demo tt2] Twinkle in equal temperament
sound, fig, playhead, lissajous = twinkle_demo("equal temperament")

# %% [about]
# This is 5-limit just intonation on C. E is 13.7 cents and A 15.6 cents below equal temperament,
# and B 11.7 cents below. The chords are smooth, and the figure stands still on every note of the
# tune, since each melody note is a just interval above its bass.

# %% [demo tt3] Twinkle in just intonation
sound, fig, playhead, lissajous = twinkle_demo("just intonation")

# %% [about]
# This is Pythagorean tuning. Every fifth is pure, so the figure stands still on C over C, G over
# C, and D over G. The major thirds are 408 cents, and the chords beat faster than in equal
# temperament.

# %% [demo tt4] Twinkle in Pythagorean tuning
sound, fig, playhead, lissajous = twinkle_demo("Pythagorean")

# %% [about]
# This is quarter-comma meantone. The thirds are just, as in just intonation, and every fifth is
# 5.4 cents narrower than just (3.4 narrower than equal temperament's), so the fifths beat a
# little faster than in equal temperament while the thirds are calm.

# %% [demo tt5] Twinkle in quarter-comma meantone
sound, fig, playhead, lissajous = twinkle_demo("quarter-comma meantone")

# %% [markdown]
# ## A chord that just intonation on C cannot tune
#
# Just intonation fixed on C has one bad chord among the white notes: D minor, the ii chord, whose
# fifth D–A is a syntonic comma narrow,
# {{ f"{so.ratio_to_cents(pitch('A4', 'just intonation') / pitch('D4', 'just intonation')):.1f}" }}
# cents, and whose minor third D–F is a Pythagorean 294.1 cents instead of 315.6. The example
# plays four chords, C major, D minor, G major, and C major, with the top voice rising G, A, B, C,
# in just intonation and then in equal temperament. In the just version the figure stands still on
# the first, third, and fourth chords and spins on the second, where the top A is not quite three
# times the bass D. In equal temperament it turns slowly on every chord.

# %%
PROGRESSION = [
    ["C3", "E3", "G3", "G4"],
    ["D3", "F3", "A3", "A4"],
    ["G2", "B2", "D3", "B4"],
    ["C3", "E3", "G3", "C5"],
]
HOLD = 1.6


def progression(tuning):
    chords = [
        (i * HOLD, HOLD - 0.05, [pitch(name, tuning) for name in names])
        for i, names in enumerate(PROGRESSION)
    ]
    events = [(start, duration, f) for start, duration, freqs in chords for f in freqs]
    return events, figure_notes(chords)


# %% [about]
# This plays the four chords in just intonation and then in equal temperament. In the just
# version, listen for the second chord, D minor, which beats roughly where its neighbors are
# smooth.

# %% [demo tt6] C, D minor, G, C, just then equal
just_events, just_notes = progression("just intonation")
equal_events, equal_notes = progression("equal temperament")
gap = len(PROGRESSION) * HOLD + 0.6
events = just_events + [(start + gap, *rest) for start, *rest in equal_events]
sound = finish(play(events, 2 * gap))
fig, playhead = show(sound, events)
lissajous = {
    "notes": just_notes + [(t0 + gap, t1 + gap, *rest) for t0, t1, *rest in equal_notes],
    "window": 0.016,
    "xlabel": "bass",
    "ylabel": "top voice",
    "title": "Bass against top voice",
    "start": LEAD + 2.4,
}

# %% [markdown]
# ## A Bach chorale in four tunings
#
# Twinkle keeps to the three chords that just intonation tunes well. This chorale also has a chord
# on the second degree of its key, which just intonation tunes badly. The example in this section
# plays a four-part chorale from Bach's St. Matthew Passion (1727), no. 10, "Ich bin's, ich sollte
# büßen", on the tune "O Welt, ich muss dich lassen" (also called Innsbruck). Bach wrote it in A♭
# major. It is played here in F major, as The Hymnal 1982 prints the same setting (no. 309, "O Food
# to pilgrims given"). In F it needs only F major's seven notes and three more, F♯, C♯, and B♮, all
# of which a meantone keyboard tuned from F has, so it never meets the wolf. In A♭ on a meantone
# keyboard tuned from C, the usual one, its home chord would be the wolf chord of the A♭ example
# above. Each keyboard is tuned from F, which sits where equal temperament with A4 = 440 Hz puts it.
#
# Singers and string players are not held to a keyboard, and can tune each chord as it comes.
# The fifth choice in the menu plays the chorale that way. The bass keeps to equal temperament,
# so the key cannot drift, and every other note is tuned as a 5-limit just interval above the
# bass note sounding when it starts. A note held while the bass moves keeps its tuning.


# %%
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


TUNED_TO_BASS = "just, tuned to the bass"
LETTERS = "CDEFGAB"
# Just ratios of the intervals in the chorale, by (letter steps, semitones) within an octave:
# 5-limit, the ratios of the just keyboard above. The spelling tells a diminished fifth (64:45)
# from an augmented fourth (45:32), which have the same number of semitones.
JUST_INTERVALS = {
    (0, 0): 1, (1, 1): 16 / 15, (1, 2): 9 / 8, (2, 3): 6 / 5, (2, 4): 5 / 4, (3, 5): 4 / 3,
    (3, 6): 45 / 32, (4, 6): 64 / 45, (4, 7): 3 / 2, (5, 8): 8 / 5, (5, 9): 5 / 3, (6, 10): 9 / 5,
    (6, 11): 15 / 8,
}


def just_above(note, bass, bass_frequency):
    """Frequency of ``note`` tuned as a just interval above ``bass``, which sounds at
    ``bass_frequency`` [Hz]."""
    semitones = round(12 * np.log2(so.note_to_freq(note) / so.note_to_freq(bass)))
    letters = (
        LETTERS.index(note[0]) + 7 * int(note.lstrip("ABCDEFG#b"))
        - LETTERS.index(bass[0]) - 7 * int(bass.lstrip("ABCDEFG#b"))
    )
    octaves, step = divmod(semitones, 12)
    return bass_frequency * JUST_INTERVALS[(letters - 7 * octaves, step)] * 2.0**octaves


def voice_frequencies(parts, tuning, keynote="F4", a4=440.0):
    """The frequency [Hz] of every note of every voice, in the same order as ``parts``. On a
    keyboard in one of TUNINGS a note has one frequency wherever it falls. Tuned to the bass, as
    singers and string players can, the bass keeps to equal temperament, so the key cannot drift,
    and every other note is tuned just above the bass note sounding when it starts. A note held
    while the bass moves keeps its tuning."""
    if tuning != TUNED_TO_BASS:
        return {
            voice: [pitch(note[0], tuning, keynote, a4) for note in part] for voice, part in parts.items()
        }
    bass_line, onset = [], 0.0
    for name, length, _ in parts["bass"]:
        bass_line.append((onset, onset + length, name, pitch(name, "equal temperament", keynote, a4)))
        onset += length
    frequencies = {}
    for voice, notes in parts.items():
        frequencies[voice], onset = [], 0.0
        for name, length, _ in notes:
            if voice == "bass":
                frequencies[voice].append(pitch(name, "equal temperament", keynote, a4))
            else:
                _, _, bass, bass_frequency = next(row for row in bass_line if row[0] <= onset + 1e-9 < row[1])
                frequencies[voice].append(just_above(name, bass, bass_frequency))
            onset += length
    return frequencies


def far_from_equal(voices, tuning, limit=16.0, outer=("soprano", "bass")):
    """Rows (beat, voices) for each chord on a beat in which an outer voice and another voice are
    more than ``limit`` cents wider or narrower apart than in equal temperament, the page's
    baseline: the beat, and the voices that sing those notes. Every interval counts, sevenths and
    tritones too. The default, 16 cents, is a little more than a just third or sixth differs from
    equal temperament's (15.6 cents), so only comma-sized differences are marked. Chords between
    beats, where passing eighth notes fall, and pairs of inner voices are left out: those go by
    without standing out."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    tuned, equal = voice_frequencies(parts, tuning), voice_frequencies(parts, "equal temperament")
    rows = []
    for beat in chord_onsets(parts):
        if beat != int(beat):
            continue
        sounding = {}  # the index, in its voice, of each voice's note sounding on this beat
        for voice, notes in parts.items():
            onset = 0.0
            for index, (_, length, _) in enumerate(notes):
                if onset <= beat + 1e-9 < onset + length:
                    sounding[voice] = index
                onset += length
        far = set()
        names = list(sounding)
        for i, low in enumerate(names):
            for high in names[i + 1 :]:
                if low not in outer and high not in outer:
                    continue
                here, there = (
                    so.ratio_to_cents(frequencies[high][sounding[high]] / frequencies[low][sounding[low]])
                    for frequencies in (tuned, equal)
                )
                if abs(here - there) > limit:
                    far |= {low, high}
        if far:
            rows.append((beat, sorted(far)))
    return rows


def chorale(voices, tuning, keynote="F4", a4=440.0, beats=None):
    """Events (start [s], duration [s], frequency [Hz], note maker) of a chorale on a keyboard
    in one tuning, and Lissajous rows for its bass against its soprano. Within a line every note
    runs on for LEGATO seconds into the next, so the line is joined. A line ends at a fermata:
    the chord there fills LINE_END_STRETCH times the soprano's last note (a three-beat one
    MIDDLE_CHORD beats, the last chord FINAL_CHORD), dying away over the end of that time
    (``sigh``, ``last_sigh`` for the last chord), and the next line
    starts as it ends, so each line end stretches time a little. ``beats`` keeps only the notes
    that start in the first ``beats`` beats."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    holds = line_end_holds(parts)
    last_end = max(holds)

    def seconds(beat, starting=True):
        return beat_seconds(beat, holds, starting)

    frequencies = voice_frequencies(parts, tuning, keynote, a4)
    events, lines = [], {}
    for name, notes in parts.items():
        onset, line = 0.0, []
        for (_, length, _), frequency in zip(notes, frequencies[name], strict=True):
            end = onset + length
            if beats is None or onset < beats - 1e-9:
                start = seconds(onset)
                line_end = next((line_end for line_end in holds if abs(end - line_end) < 1e-9), None)
                if line_end is None:
                    stop = seconds(end, starting=False)
                    events.append((start, stop - start + LEGATO, frequency))
                else:
                    stop = seconds(end, starting=False) + BEAT * holds[line_end]
                    events.append((start, stop - start, frequency, last_sigh if end == last_end else sigh))
                line.append((start, stop, frequency))
            onset = end
        lines[name] = line
    # The figure's notes change whenever the bass or the soprano moves.
    changes = sorted({start for name in ("bass", "soprano") for start, _, _ in lines[name]})
    ends = changes[1:] + [max(end for _, end, _ in lines["soprano"])]
    chords = []
    for start, end in zip(changes, ends, strict=True):
        sounding = [
            next(f for t0, t1, f in lines[name] if t0 <= start + 1e-9 < t1) for name in ("bass", "soprano")
        ]
        chords.append((start, end - start, sounding))
    return events, figure_notes(chords)


def chorale_demo(voices, tuning):
    """A chorale in one tuning: sound, figure, playhead and Lissajous data."""
    events, notes = chorale(voices, tuning)
    total = max(start + duration for start, duration, *_ in events)
    sound = finish(play(events, total + 0.3))
    fig, playhead = show(sound, events)
    lissajous = {
        "notes": notes,
        "window": 0.016,
        "xlabel": "bass",
        "ylabel": "soprano",
        "title": "Bass against soprano",
        "start": LEAD + 3.0,
    }
    return sound, fig, playhead, lissajous


# %% [about]
# Choose a tuning from the menu. The marker on the score follows the sound. Equal temperament is
# the baseline, the tuning most listeners are used to. In each other tuning, the colored notes
# mark the chords on a beat where the soprano or the bass and another voice lie more than 16 cents
# wider or narrower apart than in equal temperament. That is a little more than a just third
# differs from an equal-tempered one, so only comma-sized differences are colored. Passing notes
# between the beats and intervals between the inner voices are left out, because they go by
# without standing out. The lower panel of the figure shows each note's distance in cents from
# equal temperament, and the Lissajous figure draws the bass against the soprano.
#
# **Equal temperament.** Every note sits on the zero line of the lower panel, by definition. No
# third, fourth, fifth, or sixth is more than 16 cents from just: the fifths are 2 cents narrow,
# the major thirds 14 cents wide, and the minor thirds 16 cents narrow. The thirds beat more than
# ten times faster than the fifths. Nothing is colored, because this is the tuning the others are
# compared with.
#
# **Just intonation.** This is 5-limit just intonation on F. The chords on F, C, and B♭ are
# exactly just, and so are the minor chords on D and A. Chords that lean toward other keys are
# not, and 9 are colored. The fifth G–D is a syntonic comma (21.5 cents) narrow, as D–A is on C in
# the section above, and the minor sevenths D–C and A–G are 9:5, 18 cents wider than equal
# temperament's. In bar 7, beat 4, the chord D major with C, the soprano's C lies 31 cents farther
# above the bass F♯ than in equal temperament, because F♯ is tuned 29 cents low.
#
# **Pythagorean.** Every fifth is pure, so the figure stands still whenever the bass and soprano
# are a fifth or octave apart. Every third and sixth is 21.5 cents from just, but only 8 cents
# from equal temperament's (the major thirds are 408 cents against 400), so nothing is colored:
# every chord with a third beats a little faster than in equal temperament. In the opening F major
# chord, F and C are within 2 cents of equal temperament, but the A is 7.8 cents sharp of it, so
# the chord's major third is 408 cents, 21.5 cents wider than just. Heard right after just
# intonation, whose A is 13.7 cents flat, the chord can sound sharp.
#
# **Quarter-comma meantone.** The major thirds are just, and every fifth is 5.4 cents narrower
# than just (3.4 narrower than equal temperament's). In F the chorale never meets the wolf. The 8
# colored chords have a half step or a tritone against an outer voice. Meantone's half steps
# between different letters, such as A–B♭ and E–F, are 117 cents, 17 wider than equal
# temperament's, and its tritones, such as E–B♭ and F♯–C, are 20.5 cents from equal temperament's.
#
# **Just, tuned to the bass.** Every note above the bass is just against the bass note it starts
# over, so it does not beat against that note, and the same written note moves from chord to
# chord: the upper voices' Cs range from 2 cents below to 18 cents above equal temperament. The
# upper voices are not tuned to each other, and 8 chords are colored. In bars 4 and 11 the minor
# seventh D–C is 9:5 above the bass, as in just intonation. In bar 4, beat 2, B (5:3) and F (6:5)
# above the bass D make a tritone 31 cents wider than equal temperament's. In bar 4, beat 4, and
# bar 9, beat 3, a sixth and a whole step above the bass, 5:3 and 9:8, make a fourth of 27:20
# between the upper voices, 20 cents wide, and in bar 7, beat 2, and bar 11, beat 2, 4:3 and 6:5
# make a 9:5 seventh. In bar 10, beat 2, the soprano holds an F tuned as a minor third above a D
# while the bass moves to F, and the alto's D, a sixth above that F, lies a third below the
# soprano that is 31 cents wider than equal temperament's. Singers and string players settle such
# clashes among themselves as they go, which a rule that listens only to the bass cannot do.

# %% [demo tt10] The chorale in five tunings
choices = {}
KEYBOARDS = ("equal temperament", "just intonation", "Pythagorean", "quarter-comma meantone")
for tuning in (*KEYBOARDS, TUNED_TO_BASS):
    sound, fig, playhead, lissajous = chorale_demo(ICH_BINS, tuning)
    marked = far_from_equal(ICH_BINS, tuning)
    choices[tuning] = {"sound": sound, "fig": fig, "playhead": playhead, "lissajous": lissajous,
                       "marked": marked}
menu = "Tuning"
score = {"svg": "docs/gallery/scores/ich-bins.svg", "timeline": chorale_timeline(ICH_BINS)}


# %% [markdown]
# ## Stretched partials and a stretched scale
#
# The examples in this section are sonore's reproduction of Demonstration 31, "Tones and tuning
# with stretched partials", from the Acoustical Society of America's *Auditory Demonstrations*
# (Houtsma, Rossing & Wagenaars, 1987), the compact disc made at the Institute for Perception
# Research (IPO) in Eindhoven. The demonstration, its design, and what it shows are its authors'
# work, after Slaymaker (1970) and Mathews & Pierce (1980). Their booklet is published by the
# Eindhoven University of Technology
# ([TU/e](https://research.tue.nl/en/publications/auditory-demonstrations)).
#
# The chords above beat where the partials of two notes nearly, but not exactly, meet. The
# demonstration separates the two things that decide whether they meet: the partials of each tone
# and the scale the notes are tuned to. A tone's partials are *stretched* when each one is placed
# as a harmonic would be on a logarithmic frequency axis that has been stretched about the
# fundamental: partial $n$ of a tone with fundamental $f_0$ is at $f_0 \, n^{\log_2 s}$, where
# $s$ is the frequency ratio of the stretched "octave". With $s = 2$ the partials are harmonics.
# With $s = 2.1$, as on the disc, the second partial is at 2.1 times the fundamental, the fourth
# at $2.1^2 = 4.41$ times, and the ninth at 10.5 times instead of 9. A scale is stretched in the
# same way when each of its twelve steps is a ratio of $s^{1/12}$ instead of $2^{1/12}$. When the
# tones and the scale are stretched alike, the partials of notes a stretched octave or fifth apart
# fall on one another again.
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
# exponentially, like a struck string. That is brighter than the rounder tone used everywhere else
# on this page, whose ninth partial is 9.5 dB weaker, and it is kept here because the
# demonstration is about where the upper partials fall. The reproduction departs from the disc in
# three ways. The disc played Bach's chorale "Als der gütige Gott"; this page plays the St.
# Matthew Passion chorale of the section above, with the same tempo and phrasing. The booklet does
# not give how fast a note dies away; here its amplitude falls by a factor of $e$ every 1.5 s,
# about 6 dB a second, slowly enough that the long chords at the ends of lines still sound. It is
# a value chosen for the page. The booklet also does not say which note a
# stretched scale keeps in place; here it is F3, the F below middle C, which lies near the middle
# of the chorale's range, so the soprano rises by up to 134 cents and the bass falls by up to 84.
#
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
    """The chorale above with the booklet's tone, on a scale stretched to ``scale_octave`` and
    with partials stretched to ``partial_octave`` (2.0 for either means not stretched)."""
    events, _ = chorale(voices, "equal temperament")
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
    fig, playhead = show(sound, stretched, fmax=6000, ylim=(-100, 150), written=written)
    return sound, fig, playhead


# %% [figure tt14] The partials of F3 and F4, harmonic and stretched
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
# equal-tempered one: the same tuning as the equal-temperament chorale above, played with the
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

# %% [demo tt15] The chorale with stretched partials and scale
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
# ## Choosing a reference pitch
#
# All of the above is about the ratios between notes. Which frequency the A above middle C gets is
# a separate choice, the reference pitch. ISO 16 (1975) fixes A4 = 440 Hz. Before that, reference
# pitches varied widely between places, periods, and kinds of instrument. Haynes (2002) is a
# book-length history of them, not yet read for this page. A4 = 432 Hz is one more reference. It
# moves every note down by {{ f"{so.ratio_to_cents(440 / 432):.1f}" }} cents, about a third of an
# equal-tempered semitone, and changes nothing else. The health benefits claimed for 432 Hz rest
# mainly on one small pilot study (Calamassi & Pomponi, 2019, with 33 listeners in two 20-minute
# sessions), which reported a mean heart rate 4.79 beats per minute lower with the music at 432 Hz
# (p = 0.05). That is one pilot result, not evidence that the tuning affects health.

# %% [about]
# This plays the first half of the tune in equal temperament, at A4 = 440 Hz and then at A4 = 432
# Hz. In the lower panel every note of the second half is 31.8 cents below the zero line, and on
# the spectrogram's logarithmic axis the whole picture moves down by the same distance.

# %% [demo tt7] Twinkle at 440 Hz, then at 432 Hz
half = 8
first, _ = twinkle("equal temperament", beats=half)
second, _ = twinkle("equal temperament", a4=432.0, beats=half)
gap = half * TWINKLE_BEAT + 0.6
events = first + [(start + gap, *rest) for start, *rest in second]
sound = finish(play(events, 2 * gap))
fig, playhead = show(sound, events)

# %% [markdown]
# Keyboard tunings have a long history. Roughly in order, it runs from Pythagorean tuning through
# the meantone temperaments and the well temperaments, in which every key is usable but each has
# its own shading, to equal temperament, which became the usual tuning of pianos in the nineteenth
# century. This page does not argue that history. Barbour (1951) surveys the tunings with their
# numbers, and Duffin (2007) makes the case for listening to the older ones.

# %% [markdown]
# ## References
#
# - Bach (1727). *Matthäus-Passion*, BWV 244. Chorale no. 10, "Ich bin's, ich sollte büßen".
#   [IMSLP](https://imslp.org/wiki/St._Matthew_Passion,_BWV_244_%28Bach,_Johann_Sebastian%29).
# - Barbour (1951). *Tuning and Temperament: A Historical Survey*. Michigan State College Press.
# - Calamassi & Pomponi (2019). Music tuned to 440 Hz versus 432 Hz and the health effects: a
#   double-blind cross-over pilot study. *Explore* 15(4), 283–290.
#   [doi:10.1016/j.explore.2019.04.001](https://doi.org/10.1016/j.explore.2019.04.001).
# - Duffin (2007). *How Equal Temperament Ruined Harmony (and Why You Should Care)*. W. W.
#   Norton.
# - Episcopal Church (1985). *The Hymnal 1982*. Church Hymnal Corporation. No. 309, "O Food to
#   pilgrims given". [Hymnary.org](https://hymnary.org/hymn/EH1982/309).
# - Haynes (2002). *A History of Performing Pitch: The Story of "A"*. Scarecrow Press.
# - Houtsma, Rossing & Wagenaars (1987). *Auditory Demonstrations* (compact disc and booklet).
#   Institute for Perception Research (IPO), Eindhoven, and the Acoustical Society of America.
#   [Booklet](https://research.tue.nl/en/publications/auditory-demonstrations).
# - ISO 16:1975. Acoustics — Standard tuning frequency (standard musical pitch).
#   [ISO](https://www.iso.org/standard/3601.html).
#   [`utils.note_to_freq`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/utils.py#L155)
#   [`utils.ratio_to_cents`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/utils.py#L138)
# - Mathews & Pierce (1980). Harmony and nonharmonic partials. *JASA* 68(5), 1252–1257.
#   [doi:10.1121/1.385116](https://doi.org/10.1121/1.385116).
# - Slaymaker (1970). Chords from tones having stretched partials. *JASA* 47(6B), 1569–1571.
#   [doi:10.1121/1.1912089](https://doi.org/10.1121/1.1912089).
