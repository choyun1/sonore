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
# meantone, plays the chorale tuned as singers can tune it, each note just above the bass, and
# plays the tune at A4 = 440 Hz and at 432 Hz. It draws each pair of notes as a Lissajous figure,
# which stands still when the ratio is exact and turns when it is not.

# %% [markdown]
# Every note is a harmonic complex tone of eight partials with amplitudes falling as $1/n^{1.5}$, a
# round tone whose partials are still strong enough for two notes' partials to meet and beat. It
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
# ## Tuning a Bach chorale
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


# %%
TUNED_TO_BASS = "just, tuned to the bass"
TUNED_TOGETHER = "just, with the voices tuned together"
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
    while the bass moves keeps its tuning. Tuned together, so.adaptive_tuning tunes each chord as
    it comes, pulling every pair of voices toward just while each voice's steps stay near
    equal temperament, and the bass and every note of the keynote hold the key."""
    if tuning == TUNED_TOGETHER:
        plain = {voice: [(name, length) for name, length, _ in notes] for voice, notes in parts.items()}
        tuned = so.adaptive_tuning(plain, a4=a4, keynote=keynote.rstrip("0123456789"))
        return {voice: list(values) for voice, values in tuned.items()}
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


def outer_pairs_on_beats(parts, tuning, outer=("soprano", "bass")):
    """For each chord on a beat, (beat, [(low voice, high voice, low note, high note, cents
    apart in ``tuning``, cents apart in equal temperament), ...]) for every pair of voices with
    an outer voice in it. Chords between beats, where passing eighth notes fall, and pairs of
    inner voices are left out: those go by without standing out."""
    tuned, equal = voice_frequencies(parts, tuning), voice_frequencies(parts, "equal temperament")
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
        pairs = []
        names = list(sounding)
        for i, low in enumerate(names):
            for high in names[i + 1 :]:
                if low not in outer and high not in outer:
                    continue
                here, there = (
                    so.ratio_to_cents(frequencies[high][sounding[high]] / frequencies[low][sounding[low]])
                    for frequencies in (tuned, equal)
                )
                notes = parts[low][sounding[low]][0], parts[high][sounding[high]][0]
                pairs.append((low, high, *notes, float(here), float(there)))
        yield beat, pairs


def far_from_equal(voices, tuning, limit=16.0):
    """Rows (beat, voices) for each chord on a beat in which an outer voice and another voice are
    more than ``limit`` cents wider or narrower apart than in equal temperament, the page's
    baseline: the beat, and the voices that sing those notes. Every interval counts, sevenths and
    tritones too. The default, 16 cents, is a little more than a just third or sixth differs from
    equal temperament's (15.6 cents), so only comma-sized differences are marked."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    rows = []
    for beat, pairs in outer_pairs_on_beats(parts, tuning):
        far = set()
        for low, high, _, _, here, there in pairs:
            if abs(here - there) > limit:
                far |= {low, high}
        if far:
            rows.append((beat, sorted(far)))
    return rows


def from_just(low_note, high_note, cents):
    """How far an interval ``cents`` wide from ``low_note`` up to ``high_note`` is from its nearest
    just size in so.JUST_RATIOS, spelled by the notes' letters."""
    semitones = round(cents / 100)
    letters = (
        LETTERS.index(high_note[0]) + 7 * int(high_note.lstrip("ABCDEFG#b"))
        - LETTERS.index(low_note[0]) - 7 * int(low_note.lstrip("ABCDEFG#b"))
    )
    octaves, step = divmod(semitones, 12)
    sizes = so.JUST_RATIOS[(letters - 7 * octaves, step)]
    return min(abs(cents - 1200 * octaves - so.ratio_to_cents(float(ratio))) for ratio in sizes)


def far_from_just(voices, tuning, limit=10.0):
    """Rows (beat, voices) for each chord on a beat in which an outer voice and another voice are
    more than ``limit`` cents from their nearest just size. This is the rule for the tuning that
    aims at just chords. There, distance from equal temperament says little: a just minor third
    is already 15.6 cents from it, so chords within a cent of just would be marked and chords
    that beat would not. On this chorale every chord on a beat has its worst such pair either
    within 7.7 cents of just or more than 10 cents from it."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    rows = []
    for beat, pairs in outer_pairs_on_beats(parts, tuning):
        far = set()
        for low, high, low_note, high_note, here, _ in pairs:
            if here < 0:  # a voice listed first can sing below one listed after it
                low, high, low_note, high_note, here = high, low, high_note, low_note, -here
            if from_just(low_note, high_note, here) > limit:
                far |= {low, high}
        if far:
            rows.append((beat, sorted(far)))
    return rows


def chorale(voices, tuning, keynote="F4", a4=440.0, beats=None):
    """Events (start [s], duration [s], frequency [Hz], note maker) of a chorale on a keyboard
    in one tuning (``chorale_events``), and Lissajous rows for its bass against its soprano.
    ``beats`` keeps only the notes that start in the first ``beats`` beats."""
    parts = {name: read_voice(text) for name, text in voices.items()}
    events, lines = chorale_events(parts, voice_frequencies(parts, tuning, keynote, a4), beats)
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
# Choose a tuning from the menu. The marker on the score follows the sound. Equal temperament is the
# baseline, the tuning most listeners are used to. In every other tuning but the last, the colored
# notes mark the chords on a beat where the soprano or the bass and another voice lie more than 16
# cents wider or narrower apart than in equal temperament. That is a little more than a just third
# differs from an equal-tempered one, so only comma-sized differences are colored. Passing notes
# between the beats and intervals between the inner voices are left out, because they go by without
# standing out. The lower panel of the figure shows each note's distance in cents from equal
# temperament, and the Lissajous figure draws the bass against the soprano.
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
#
# **Just, with the voices tuned together.** Each note's frequency comes from
# `so.adaptive_tuning`, which tunes each chord as it starts by weighted least squares, after
# Stange, Wick & Hinrichsen (2018). It pulls every pair of voices sounding together toward its
# just size, pulls each voice's steps toward their equal-tempered sizes (leaps, and half steps
# between two letters such as A–B♭, toward their just sizes), and holds the bass and every F, the
# keynote, near equal temperament so the key does not drift. A note held while others move keeps
# its tuning. The strength of each pull was chosen by ear on this chorale. The same written note
# still moves from chord to chord: the upper voices' Cs range from 0.4 cents below to 15.8 cents
# above equal temperament. For
# this choice the colored notes follow a different rule from the others: they mark the chords on
# a beat where the soprano or the bass and another voice lie more than 10 cents from their just
# size. Distance from equal temperament would say little here, because a just minor third is
# already 15.6 cents from it: the 16-cent rule would color 3 chords whose pairs are within 1.3
# cents of just and none of the chords that beat. The 5 colored chords are four dominant seventh
# chords (bar 2, beat 2; bar 4, beat 4; bar 7, beat 4; bar 9, beat 3) and the diminished chord
# B–D–F of bar 4, beat 2. None of them can be just in every pair at once, and each keeps a pair
# 10 to 14 cents from just. In every other chord on a beat, no pair with an outer voice is more
# than 7.7 cents from just.

# %%
# Instruments for the chorale: notes rebuilt from measured recordings (instrument-tones.md).
import dataclasses

TONE_DATA = "docs/gallery/data/instrument-tones/"
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def at_unit_level(tracks):
    """The note scaled to RMS 1 over its steady part, so every part and note of a chorale is
    equally strong, as the listening rounds settled (instrument-tones.md, D9)."""
    middle = tracks.amp[:, int(tracks.steady[0] / tracks.hop) : int(tracks.steady[1] / tracks.hop)]
    level = np.sqrt(0.5 * np.sum(np.median(middle, axis=1) ** 2))
    return dataclasses.replace(tracks, amp=tracks.amp / level, noise_psd=tracks.noise_psd / level**2)


def load_tones(name):
    """The measured notes of one set, as so.HarmonicTracks by key ("C4", "cello/C3",
    "male6/C4") at unit level, and each note's settled time [s] where the set stores one."""
    data = np.load(fetch(TONE_DATA + name + ".npz"))
    tracks, settled = {}, {}
    for key in sorted({k.rsplit("/", 1)[0] for k in data.files}):
        f0, start, stop, hop = data[key + "/scalars"]
        tracks[key] = at_unit_level(so.HarmonicTracks(
            amp=10 ** (data[key + "/amp_db"].astype(float) / 20),
            contour=data[key + "/contour"].astype(float),
            f0=float(f0),
            steady=(float(start), float(stop)),
            noise_freqs=data[key + "/noise_freqs"].astype(float),
            noise_psd=data[key + "/noise_psd"].astype(float),
            noise_level=data[key + "/noise_level"].astype(float),
            fs=FS,
            hop=float(hop),
        ))
        if key + "/settled" in data.files:
            settled[key] = float(data[key + "/settled"])
    return tracks, settled


def midi_number(note):
    return int(round(69 + 12 * np.log2(so.note_to_freq(note) / 440.0)))


def midi_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def smooth_across_notes(tones, semitones=2):
    """Each note's harmonic levels moved to the median of its neighbors within ``semitones``
    on the same instrument, harmonic by harmonic, over their steady parts; the note's own
    changes in time are kept. A recording's single-harmonic levels change by up to 18 dB from
    note to note with the room and microphone (instrument-tones.md, round 1), and Cho heard
    the organ's C4 and F4 and the violin's C4 as muted: the organ C4's harmonics 2 and 3 were
    26 and 30 dB under its fundamental against 11 to 25 dB on its neighbors."""
    def steady_db(tracks):
        a, b = int(tracks.steady[0] / tracks.hop), int(tracks.steady[1] / tracks.hop)
        return 20 * np.log10(np.median(tracks.amp[:, a:b], axis=1) + 1e-12)
    keyed = {}
    for key, tracks in tones.items():
        instrument, _, note = key.rpartition("/")
        keyed[key] = (instrument, midi_number(note), steady_db(tracks))
    out = {}
    for key, tracks in tones.items():
        instrument, midi, own = keyed[key]
        near = [db for inst, m, db in keyed.values() if inst == instrument and abs(m - midi) <= semitones]
        rows = min(len(db) for db in near)
        target = np.median(np.stack([db[:rows] for db in near]), axis=0)
        offset = np.zeros(len(own))
        offset[:rows] = target - own[:rows]
        offset[rows:] = offset[rows - 1] if rows else 0.0
        amp = tracks.amp * 10 ** (offset[:, None] / 20)
        out[key] = at_unit_level(dataclasses.replace(tracks, amp=amp))
    return out


_SPEAK = {}


def speaking_time(tracks):
    """Seconds from the start of a rebuilt note to where its level first comes within 6 dB of
    its steady part. Recorded attacks take 5 to 170 ms to get there (violins 80 ms at the
    median, organ pipes 20 ms), so notes started at the written time were heard out of step
    (Cho); each attacked note starts this much early instead."""
    if id(tracks) not in _SPEAK:
        x = tracks.to_sound(tracks.f0, duration=1.5, noise=False).data[:, 0]
        h = int(0.005 * FS)
        levels = np.array([np.sqrt(np.mean(x[j : j + h] ** 2)) for j in range(0, len(x) - h, h)])
        db = 20 * np.log10(levels + 1e-12)
        ref = np.median(db[int(tracks.steady[0] / 0.005) : int(min(1.2, tracks.steady[0] + 0.5) / 0.005)])
        _SPEAK[id(tracks)] = np.argmax(db > ref - 6) * 0.005
    return _SPEAK[id(tracks)]


ALIGN = True  # start attacked notes early by their speaking time
# Standard deviation [s] of a random offset on each attacked note, as a player's hands or bow
# would give (Cho chose it 2027-01-02).
JITTER = 0.008
SMOOTH = True  # move each note's spectrum toward its neighbors' (smooth_across_notes)
ORGAN, _ = load_tones("organ")
STRINGS, _ = load_tones("strings")
RAW_ORGAN, RAW_STRINGS = ORGAN, STRINGS
ORGAN, STRINGS = smooth_across_notes(ORGAN), smooth_across_notes(STRINGS)
def with_vibrato(tracks, cents, rate, seed, ease=0.3):
    """The note with a vibrato of +-``cents`` at ``rate`` [Hz] added to its pitch contour,
    easing in over ``ease`` seconds from the start of its steady part. TinySOL's winds were
    recorded without vibrato (their pitch moves by 0.4 to 1.3 cents at the median, the violins'
    by 5.6), and Cho asked for vibrato on the oboe and bassoons, which players usually give."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(tracks.contour)) * tracks.hop
    depth = cents * np.clip((t - tracks.steady[0]) / ease, 0, 1)
    this_rate = rate * (1 + 0.05 * rng.standard_normal())  # players' rates differ a little
    wobble = depth * np.sin(2 * np.pi * this_rate * t + rng.uniform(0, 2 * np.pi))
    return dataclasses.replace(tracks, contour=tracks.contour * 2 ** (wobble / 1200))


def quiet_attack_noise(tracks, over_db=6.0):
    """The note with the noise in its attack held to at most ``over_db`` above the median noise
    of its steady part. The bassoon's attacks left a noise burst up to 35 dB above its steady
    noise once the harmonics were subtracted, which Cho heard as a transient at a phrase start."""
    start = int(tracks.steady[0] / tracks.hop)
    ceiling = np.median(tracks.noise_level[start:]) * 10 ** (over_db / 20)
    level = tracks.noise_level.copy()
    level[:start] = np.minimum(level[:start], ceiling)
    return dataclasses.replace(tracks, noise_level=level)


# +-cents: flute, oboe and bassoon players usually use vibrato; a clarinet's pitch only wavers a
# little (Cho heard it dead straight as odd).
WIND_VIBRATO = {"flute": 12.0, "oboe": 12.0, "bassoon": 12.0, "clarinet": 3.0}
WINDS = smooth_across_notes(load_tones("winds")[0])
WINDS = {key: quiet_attack_noise(tracks) for key, tracks in WINDS.items()}
WINDS = {key: with_vibrato(tracks, WIND_VIBRATO[key.split("/")[0]], 5.2, seed)
         if key.split("/")[0] in WIND_VIBRATO else tracks
         for seed, (key, tracks) in enumerate(WINDS.items())}
VOICES, SETTLED = load_tones("voices")
VOICE_FADE = 0.1  # seconds a sung note fades after the next entrance, with VOICE_JOIN "crossfade"
VOICE_JOIN = "recorded"  # how a vocal quartet singer joins notes: "recorded" or a glide [s]
BOW_CHANGE = (8.0, 0.08)  # depth [dB] and width [s] of the dip at a repeated string note (None: a new attack)
VIOLIN2_SKIP = 0.4  # seconds into its recording the second violin starts each note
QUARTET = {"bass": "cello", "tenor": "viola", "alto": "violin", "soprano": "violin"}
# The parts' ranges in TinySOL: the flute and oboe go down to B3 and B-flat 3 and the clarinet to D3,
# so the alto (down to G3) is the clarinet and the tenor (down to C3) a second bassoon.
WIND_QUARTET = {"bass": "bassoon", "tenor": "bassoon", "alto": "clarinet", "soprano": "flute"}
CHOIR = {  # the singers of each part, as in the listening rounds
    "bass": ["male8", "male6", "male4"],
    "tenor": ["male6", "male8", "male4"],
    "alto": ["female4", "female8"],
    "soprano": ["female5", "female4"],
}
DOWN, UP = 8, 4  # how far a sung take is moved, down and up [semitones]


def take_for(singer, midi):
    """The singer's take nearest above the note within DOWN semitones, else the nearest below
    within UP; None if neither. Cho heard takes moved down 3, 5 and 8 semitones as fine."""
    candidates = [(midi_number(key.split("/")[1]), key) for key in VOICES if key.startswith(singer + "/")]
    above = sorted((m - midi, key) for m, key in candidates if 0 <= m - midi <= DOWN)
    if above:
        return above[0][1]
    below = sorted((midi - m, key) for m, key in candidates if 0 < midi - m <= UP)
    return below[0][1] if below else None


def die_away(sound, fall):
    """The page's line ending (as in ``sigh``): the level falls by 45 dB over the last ``fall``
    seconds along a smoothstep in dB, the phrasing Cho settled on for this chorale."""
    x = sound.data[:, 0].copy()
    n_tail = min(len(x), int(fall * FS))
    position = np.arange(n_tail) / n_tail
    x[len(x) - n_tail :] *= 10 ** (-45 * position**2 * (3 - 2 * position) / 20)
    return so.Sound(x, FS)


def chorale_lines(parts, frequencies):
    """Each voice's notes as lines, lists of (start [s], time to the next note [s], frequency
    [Hz], written note, fall [s]), from chorale_events. A line ends where the chorale's lines
    end, whose last note dies away over ``fall`` seconds (SIGH, FINAL_SIGH for the last chord;
    None elsewhere), and before a repeated note, which a player or singer sounds again."""
    events, _ = chorale_events(parts, frequencies)
    written = [(voice, name) for voice, notes in parts.items() for name, _, _ in notes]
    lines = {voice: [] for voice in parts}
    current = {voice: [] for voice in parts}
    for (start, duration, f0, *how), (voice, name) in zip(events, written, strict=True):
        line = current[voice]
        if line and line[-1][3] == name:
            lines[voice].append(line)
            line = current[voice] = []
        if line:
            previous = line[-1]
            line[-1] = (previous[0], start - previous[0], previous[2], previous[3], None)
        fall = (FINAL_SIGH if how[0] is last_sigh else SIGH) if how else None
        line.append((start, duration, f0, name, fall))
        if how:
            lines[voice].append(line)
            current[voice] = []
    for voice, line in current.items():
        if line:
            lines[voice].append(line)
    return lines


# Seconds of fade after a note's written end, the room giving the decay (None: its recorded
# ending, which masked the next note).
TAIL = 0.06
OVERLAP = 0.03  # seconds a note is held at full level past the next onset


def one_note(tracks, f0, duration, fall, tail_after, seed, keep="harmonics", skip=0.0, fade_in=0.0):
    """One note held to the end of its written time. At a line end it dies away as the page's
    notes do; elsewhere, if ``tail_after``, its recorded ending follows over the next note."""
    if fall is not None:
        sound = tracks.to_sound(f0, duration=duration, ending=False, keep=keep, skip=skip, fade_in=fade_in,
                                seed=seed)
        return die_away(sound, fall)
    if TAIL is None:  # the whole recorded ending, hall included
        tail = tracks.times[-1] - tracks.steady[1] if tail_after else 0.0
        return tracks.to_sound(f0, duration=duration - LEGATO + tail, keep=keep, skip=skip, fade_in=fade_in,
                               seed=seed)
    # Held to the end of the overlap, then a fade of TAIL seconds: the room supplies the decay.
    held = duration - LEGATO + OVERLAP + TAIL
    sound = tracks.to_sound(f0, duration=held, ending=False, keep=keep, skip=skip, fade_in=fade_in, seed=seed)
    x = sound.data[:, 0].copy()
    n_fade = int(TAIL * FS)
    x[len(x) - n_fade :] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_fade))
    return so.Sound(x, FS)


def line_events(line, notes_of, how, seed, scale=1.0, fade_in=0.0):
    """Events for one player's line. ``how`` is "overlap" (each note with its attack, held, its
    recorded ending over the next note, as the organ) or a glide time [s] for so.harmonic_line."""
    events = []
    if how == "overlap":
        pairs = zip(line, notes_of, strict=True)
        for j, ((start, gap, f, _, fall), (tracks, keep, skip)) in enumerate(pairs):
            length = gap + LEGATO if fall is None else gap
            sound = one_note(tracks, f, length, fall, True, seed + j, keep, skip, fade_in)
            events.append((start, length, f, (lambda s: lambda f0, d: s * scale)(sound)))
        return events
    start, fall = line[0][0], line[-1][4]
    total = sum(gap for _, gap, *_ in line)
    sound = so.harmonic_line(
        [(tracks, f, gap, keep, skip)
         for (_, gap, f, _, _), (tracks, keep, skip) in zip(line, notes_of, strict=True)],
        join=max(0.06, how), glide=how, fade_in=fade_in, ending=fall is None, seed=seed,
    )
    if fall is not None:
        sound = die_away(sound, fall)
    return [(start, total, None, lambda f0, d: sound * scale)]


def ensemble_chorale(voices, tuning, ensemble, how="overlap", keynote="F4", a4=440.0, only=None):
    """Events for play(): the chorale in ``tuning`` played by ``ensemble`` (organ, string
    quartet, choir), joined within each line by ``how`` (see line_events; the organ always
    overlaps, as pipes cannot glide)."""
    global TAIL, OVERLAP  # the vocal quartet changes how its notes end, and sets them back
    parts = {name: read_voice(text) for name, text in voices.items()}
    frequencies = voice_frequencies(parts, tuning, keynote, a4)
    events = []
    all_lines = chorale_lines(parts, frequencies)
    # Two voices that start the same note together play one organ pipe, and two violins on one
    # note should not cancel. Rebuilt notes get random harmonic phases, so two copies of the
    # same recording summed at once cancel some harmonics: Cho heard the soprano's C4 drop
    # where the alto doubles it. The organ plays such a note once, coherently (same phases,
    # half level each); the second violin starts its recording's contour later, so the two
    # vibratos differ.
    onsets = {}
    for lines in all_lines.values():
        for line in lines:
            for start, _, _, name, _ in line:
                onsets[(round(start, 3), name)] = onsets.get((round(start, 3), name), 0) + 1
    merged_from = {}
    for voice, lines in all_lines.items():
        if only is not None and voice != only:
            continue
        skip_until = -1
        for i, line in enumerate(lines):
            if ensemble in ("string quartet", "wind quartet") and BOW_CHANGE is not None:
                if i <= skip_until:
                    continue
                merged_from[voice] = None
            if ensemble == "organ":
                for start, gap, f, name, fall in line:
                    shared = onsets[(round(start, 3), name)]
                    length = gap + LEGATO if fall is None else gap
                    seed = int(round(start * 100)) * 128 + midi_number(name)
                    tracks = ORGAN[midi_name(midi_number(name))]
                    sound = one_note(tracks, f, length, fall, True, seed) * (1 / shared)
                    spread = JITTER * np.random.default_rng(seed).standard_normal()
                    early = (speaking_time(tracks) if ALIGN else 0.0) - spread
                    events.append((start - early, length, f, (lambda s: lambda f0, d: s)(sound)))
                continue
            if ensemble in ("string quartet", "wind quartet"):
                if BOW_CHANGE is not None:
                    # A repeated note inside a phrase is a bow change, not a new note: the
                    # lines split there are played as one line with a brief dip (Cho heard a
                    # new recorded attack there as far too much rearticulation).
                    k = i
                    while (lines[k][-1][4] is None and k + 1 < len(lines)
                           and lines[k + 1][0][3] == lines[k][-1][3]):
                        k += 1
                    skip_until = k
                    bows = [lines[m][0][0] for m in range(i + 1, k + 1)]
                    line = [n for m in range(i, k + 1) for n in lines[m]]
                    # A split line's last note carries its written duration, not the time to
                    # the next note; re-time every note to the next one's start so the merged
                    # line stays on the beat.
                    line = [(n[0], nxt[0] - n[0], *n[2:])
                            for n, nxt in zip(line, line[1:], strict=False)] + [line[-1]]
                notes_of = []
                for j, (_, _, _, n, _) in enumerate(line):
                    strings = ensemble == "string quartet"
                    tones, players = (STRINGS, QUARTET) if strings else (WINDS, WIND_QUARTET)
                    tracks = tones[f"{players[voice]}/{midi_name(midi_number(n))}"]
                    # Past the line's first note a note starts in its steady part; the second
                    # violin starts VIOLIN2_SKIP further in.
                    skip = tracks.steady[0] + VIOLIN2_SKIP if strings and voice == "alto" and j > 0 else 0.0
                    notes_of.append((tracks, "harmonics", skip))
                # Lines that start on one note together get the same phases, so they add.
                seed = int(round(line[0][0] * 100)) * 128 + midi_number(line[0][3])
                # The first note starts early by its speaking time and is longer by as much,
                # so the later notes still change at their written times.
                spread = JITTER * np.random.default_rng(seed + 7).standard_normal()
                early = (speaking_time(notes_of[0][0]) if ALIGN else 0.0) - spread
                first_start, first_gap, *rest = line[0]
                line = [(first_start - early, first_gap + early, *rest)] + line[1:]
                new = line_events(line, notes_of, how, seed=seed)
                if BOW_CHANGE is not None and bows:
                    start0, total, f, maker = new[0]
                    sound = maker(None, None)
                    x = sound.data[:, 0].copy()
                    depth_db, width = BOW_CHANGE
                    t = np.arange(len(x)) / FS
                    for bow in bows:
                        # Deepest a quarter of the width before the written time, back to
                        # full level a quarter after, as the new bow stroke speaks on time.
                        center = bow - start0 - width / 4
                        near = np.abs(t - center) < width / 2
                        shape = 0.5 + 0.5 * np.cos(2 * np.pi * (t[near] - center) / width)
                        x[near] *= 10 ** (-depth_db * shape / 20)
                    new = [(start0, total, f, (lambda y: lambda f0, d: y)(so.Sound(x, FS)))]
                events += new
                continue
            if ensemble == "vocal quartet":
                # One singer per part: the part's first singer where they have a take in
                # range, else the next of CHOIR's singers who does.
                run, run_singer = [], None
                for note in line + [None]:
                    choice = None
                    if note is not None:
                        for singer in CHOIR[voice]:
                            key = take_for(singer, midi_number(note[3]))
                            if key is not None:
                                choice = (singer, key)
                                break
                    if run and (choice is None or choice[0] != run_singer):
                        sub = [n for n, _ in run]
                        notes_of = [(VOICES[key], "envelope", SETTLED[key]) for _, key in run]
                        if VOICE_JOIN == "crossfade":  # held past the next entrance, then faded out
                            kept = TAIL, OVERLAP
                            TAIL, OVERLAP = VOICE_FADE, 0.06
                            events += line_events(sub, notes_of, "overlap", seed=1000 * i + 10 * len(events),
                                                  fade_in=0.06)
                            TAIL, OVERLAP = kept
                        elif VOICE_JOIN == "recorded":  # each note with its entrance and its recorded ending
                            kept, TAIL = TAIL, None
                            events += line_events(sub, notes_of, "overlap", seed=1000 * i + 10 * len(events),
                                                  fade_in=0.06)
                            TAIL = kept
                        else:  # one sound per singer's stretch of the line, gliding VOICE_JOIN seconds
                            events += line_events(sub, notes_of, VOICE_JOIN, seed=1000 * i + 10 * len(events),
                                                  fade_in=0.06)
                        run = []
                    if choice is not None:
                        run.append((note, choice[1]))
                        run_singer = choice[0]
                continue
            singers = CHOIR[voice]
            for k, singer in enumerate(singers):
                run = []  # a singer sings the stretches of the line they have takes for
                for note in line + [None]:
                    key = take_for(singer, midi_number(note[3])) if note else None
                    if key is not None:
                        run.append((note, key))
                        continue
                    if run:
                        sub = [n for n, _ in run]
                        notes_of = [(VOICES[key], "envelope", SETTLED[key]) for _, key in run]
                        events += line_events(sub, notes_of, how, seed=1000 * i + 10 * k,
                                              scale=1 / np.sqrt(len(singers)), fade_in=0.06)
                        run = []
    return events


# %% [demo tt10] The chorale in six tunings
choices = {}
KEYBOARDS = ("equal temperament", "just intonation", "Pythagorean", "quarter-comma meantone")
for tuning in (*KEYBOARDS, TUNED_TO_BASS, TUNED_TOGETHER):
    sound, fig, playhead, lissajous = chorale_demo(ICH_BINS, tuning)
    if tuning == TUNED_TOGETHER:
        marked = far_from_just(ICH_BINS, tuning)
    else:
        marked = far_from_equal(ICH_BINS, tuning)
    sounds = {"Tone": sound}
    for label, ensemble, join in (("Organ", "organ", "overlap"), ("String quartet", "string quartet", 0.005),
                                  ("Wind quartet", "wind quartet", 0.005),
                                  ("Vocal quartet", "vocal quartet", "overlap")):
        events = ensemble_chorale(ICH_BINS, tuning, ensemble, join)
        total = max(start + duration for start, duration, *_ in events)
        played = play(events, total + 3).data[:, 0]
        last = np.flatnonzero(np.abs(played) > 1e-4 * np.abs(played).max())[-1]
        sounds[label] = finish(so.Sound(played[: last + int(0.05 * FS)], FS))
    choices[tuning] = {"sounds": sounds, "fig": fig, "playhead": {label: playhead for label in sounds},
                       "lissajous": lissajous, "marked": marked}
menu = "Tuning"
sound_menu = "Played by"
score = {"svg": "docs/gallery/scores/ich-bins.svg", "timeline": chorale_timeline(ICH_BINS)}


# %% [markdown]
# The [Scales and tuning](scales.html#h-stretched-partials-and-a-stretched-scale) page plays this
# chorale again with stretched partials and a stretched scale, as sonore's reproduction of
# Demonstration 31 of the Acoustical Society of America's *Auditory Demonstrations* (Houtsma,
# Rossing & Wagenaars, 1987).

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
# - Stange, Wick & Hinrichsen (2018). Playing music in just intonation: A dynamically adaptive
#   tuning scheme. *Computer Music Journal* 42(3), 47–62.
#   [doi:10.1162/comj_a_00478](https://doi.org/10.1162/comj_a_00478).
#   [`tuning.adaptive_tuning`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/tuning.py#L138)
# - ISO 16:1975. Acoustics — Standard tuning frequency (standard musical pitch).
#   [ISO](https://www.iso.org/standard/3601.html).
#   [`utils.note_to_freq`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/utils.py#L155)
#   [`utils.ratio_to_cents`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/utils.py#L138)
