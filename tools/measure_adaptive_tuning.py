"""Measurements for the adaptive tuning design (docs/design/music/adaptive-tuning.md).

    python tools/measure_adaptive_tuning.py

This script prototypes, in its own code, the two published ways to tune a piece chord by chord
that the design compares, and runs them on the Tuning page's chorale (ICH_BINS, read from
docs/gallery/music/temperament.py without running the page):

- a weighted least-squares solve at each moment a note starts, written from Stange, Wick &
  Hinrichsen (2018), equations 9, 17 and A.1, and its section 5 on alternative interval sizes;
- lowering Sethares's roughness measure, written from Sethares (2002), equations 1, 2 and 4,
  with the page's tone (eight harmonics, amplitudes falling as 1/n^1.5).

It shares no code with sonore's tuning helpers or with the page. Pitches are in cents relative
to equal temperament with A4 = 440 Hz (the paper's lambda, equation 5). Time is counted at the
page's 0.85 s per beat, without the stretches at the line ends. Every table it prints is quoted
in the design document.
"""

import ast
import itertools
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "gallery" / "music" / "temperament.py"
BEAT = 0.85  # seconds per quarter note, the page's tempo
LETTERS = "CDEFGAB"
NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Just ratios of spelled intervals within an octave, keyed by (letter steps, semitones). Two
# entries have a second size that the paper's Table 3 lists: the major second (9/8 or 10/9) and
# the minor seventh (9/5 or 16/9). The least-squares solve tries both (the paper's section 5).
JUST = {
    (0, 0): [1],
    (0, 1): [25 / 24],
    (1, 1): [16 / 15],
    (1, 2): [9 / 8, 10 / 9],
    (1, 3): [75 / 64],
    (2, 3): [6 / 5],
    (2, 4): [5 / 4],
    (3, 4): [32 / 25],
    (3, 5): [4 / 3],
    (3, 6): [45 / 32],
    (4, 6): [64 / 45],
    (4, 7): [3 / 2],
    (4, 8): [25 / 16],
    (5, 7): [192 / 125],
    (5, 8): [8 / 5],
    (5, 9): [5 / 3],
    (6, 9): [128 / 75],
    (5, 10): [125 / 72],
    (6, 10): [9 / 5, 16 / 9],
    (6, 11): [15 / 8],
    (7, 11): [48 / 25],
    (7, 12): [2],
}
# 5-limit just keyboard on the keynote, by semitones above it (the page's "just intonation").
JUST_KEYBOARD = [1, 25 / 24, 9 / 8, 6 / 5, 5 / 4, 4 / 3, 45 / 32, 3 / 2, 25 / 16, 5 / 3, 9 / 5, 15 / 8]


def cents(ratio):
    return 1200 * math.log2(ratio)


# ---------------------------------------------------------------------------------------------
# The chorale


def read_chorale():
    """ICH_BINS from the page's source, as the literal it is (the page is not run)."""
    tree = ast.parse(PAGE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ICH_BINS":
            return ast.literal_eval(node.value)
    raise RuntimeError("ICH_BINS not found on the page")


def parse_note(name):
    """(MIDI number, diatonic number) of a name such as "Bb3" or "C#4"."""
    letter, rest = name[0], name[1:]
    accidental = rest.count("#") - rest.count("b")
    octave = int(rest.lstrip("#b"))
    return 12 * (octave + 1) + NATURAL[letter] + accidental, LETTERS.index(letter) + 7 * octave


def notes_of(chorale):
    """Every note as a dict: voice, position in its voice, name, MIDI, diatonic number, onset and
    end in beats."""
    notes = []
    for voice, text in chorale.items():
        onset = 0.0
        for index, token in enumerate(text.replace("|", " ").split()):
            name, _, length = token.rstrip("!").partition(":")
            if length:
                top, _, bottom = length.partition("/")
                length = float(top) / float(bottom or 1)
            else:
                length = 1.0
            midi, diatonic = parse_note(name)
            notes.append(
                dict(
                    voice=voice,
                    index=index,
                    name=name,
                    midi=midi,
                    diatonic=diatonic,
                    onset=onset,
                    end=onset + length,
                )
            )
            onset += length
    return notes


def just_options(low, high):
    """The just sizes, as cents away from equal temperament, of the interval from note ``low``
    up to note ``high`` (octaves kept, as the ratio times 2 per octave)."""
    if (high["midi"], high["diatonic"]) < (low["midi"], low["diatonic"]):
        low, high = high, low
    semitones = high["midi"] - low["midi"]
    letters = high["diatonic"] - low["diatonic"]
    octaves, step = divmod(semitones, 12)
    key = (letters - 7 * octaves, step)
    if key not in JUST:
        raise KeyError(f"no just size for {low['name']}-{high['name']} {key}")
    return [cents(ratio) - 100 * step for ratio in JUST[key]], (low, high)


def sounding_at(notes, beat):
    return [note for note in notes if note["onset"] <= beat + 1e-9 < note["end"]]


# ---------------------------------------------------------------------------------------------
# Tunings that need no solve


def equal(notes):
    return {id(note): 0.0 for note in notes}


def just_keyboard(notes, keynote="F4"):
    key_midi, _ = parse_note(keynote)
    out = {}
    for note in notes:
        step = (note["midi"] - key_midi) % 12
        out[id(note)] = cents(JUST_KEYBOARD[step]) - 100 * step
    return out


def tuned_to_bass(notes):
    """The bass in equal temperament; every other note just above the bass note sounding at its
    onset (first listed just size), as PR 397's fifth menu choice does."""
    out = {}
    for note in notes:
        if note["voice"] == "bass":
            out[id(note)] = 0.0
    for note in notes:
        if note["voice"] != "bass":
            bass = next(n for n in sounding_at(notes, note["onset"]) if n["voice"] == "bass")
            options, (low, high) = just_options(bass, note)
            sign = 1 if low is bass else -1
            out[id(note)] = out[id(bass)] + sign * options[0]
    return out


# ---------------------------------------------------------------------------------------------
# Least squares, chord by chord (Stange, Wick & Hinrichsen 2018)


def least_squares(
    notes,
    vertical=1.0,
    melodic=0.0,
    memory=0.0,
    memory_time=3.0,
    anchor=0.01,
    bass_anchor=0.0,
    hold=None,
    outer=1.0,
    on_beat=1.0,
    leaps="equal",
    octaves=1.0,
    keynote=0.0,
):
    """Tune every note by a weighted least-squares solve at each beat on which a note starts.

    Springs (each a squared difference in cents times its weight):
      vertical: every pair of sounding notes, toward its just size; of a pair with two sizes,
        the solve keeps the set of choices with the lowest total (paper, section 5);
      melodic: each new note against the previous note of its voice, toward the equal-tempered
        step (this design's addition, for Cho's "melodic steps stay natural");
      memory: each new note against every note that has ended, toward their just interval, with
        weight memory * exp(-(seconds since it ended) / memory_time) (paper, equation 17, with
        a note's remembered loudness falling from 1 at its end);
      anchor: each new note toward equal temperament (paper, appendix A: a weak pull that fixes
        the overall pitch);
      bass_anchor: the bass toward equal temperament (this design's way to keep the key).
      keynote: every F, the keynote, toward equal temperament (added after Cho heard the Fs of
        a just D minor chord as sharp, take 14).
    Notes still sounding from before keep their pitch when ``hold`` is None; otherwise they are
    solved again with a spring of weight ``hold`` to where they were.
    Returns ({note id: cents from equal temperament}, number of solves).
    """
    tuned = {}
    previous_in_voice = {}
    for note in notes:
        previous_in_voice[id(note)] = next(
            (n for n in notes if n["voice"] == note["voice"] and n["index"] == note["index"] - 1), None
        )
    onsets = sorted({note["onset"] for note in notes})
    solves = 0
    for beat in onsets:
        sounding = sounding_at(notes, beat)
        new = [note for note in sounding if abs(note["onset"] - beat) < 1e-9]
        held = [note for note in sounding if note not in new]
        free = new if hold is None else sounding
        springs = []  # (weight, [(note, +1 or -1), ...], target in cents)
        for note in free:
            before = previous_in_voice[id(note)]
            if melodic and before is not None and note in new and before["end"] >= beat - 1e-9:
                springs.append((melodic, [(note, 1), (before, -1)], melodic_target(before, note, leaps)))
            if anchor:
                springs.append((anchor, [(note, 1)], 0.0))
            if keynote and note["midi"] % 12 == 5:  # every F, the chorale's keynote
                springs.append((keynote, [(note, 1)], 0.0))
            if bass_anchor and note["voice"] == "bass":
                springs.append((bass_anchor, [(note, 1)], 0.0))
            if hold is not None and note in held:
                springs.append((hold, [(note, 1)], tuned[id(note)]))
            if memory and note in new:
                for old in notes:
                    if old["end"] <= beat + 1e-9 and id(old) in tuned:
                        weight = memory * math.exp(-(beat - old["end"]) * BEAT / memory_time)
                        if weight > 1e-4:
                            options, (low, high) = just_options(old, note)
                            sign = 1 if high is note else -1
                            springs.append((weight, [(note, sign), (old, -sign)], options[0]))
        pairs = [(a, b) for a, b in itertools.combinations(sounding, 2) if a in free or b in free]
        choices = [just_options(a, b) for a, b in pairs]

        def pair_weight(low, high, beat):
            """The vertical weight, times ``outer`` for a pair with the soprano or the bass and
            times ``on_beat`` on a whole beat: the pairs Cho hears as standing out (PR #397).
            Times ``octaves`` for a unison or octave, where any mistuning is heard as a slow
            shimmer."""
            weight = vertical * (on_beat if beat == int(beat) else 1.0)
            if (high["midi"] - low["midi"]) % 12 == 0:
                weight *= octaves
            return weight * (outer if {"soprano", "bass"} & {low["voice"], high["voice"]} else 1.0)

        best = None
        for pick in itertools.product(*[range(len(options)) for options, _ in choices]):
            chord_springs = [
                (pair_weight(low, high, beat), [(high, 1), (low, -1)], options[k])
                for (options, (low, high)), k in zip(choices, pick, strict=True)
            ]
            matrix, vector = assemble(springs + chord_springs, free, tuned)
            solution, *_ = np.linalg.lstsq(matrix, vector, rcond=None)
            cost = float(np.sum((matrix @ solution - vector) ** 2))
            solves += 1
            if best is None or cost < best[0]:
                best = (cost, solution)
        for column, note in enumerate(free):
            tuned[id(note)] = float(best[1][column])
    return tuned, solves


def melodic_target(before, after, leaps):
    """Where the melodic spring from ``before`` to ``after`` in one voice pulls, as cents away
    from the equal-tempered step. leaps="equal": always 0. leaps="just": a leap of three or more
    semitones pulls toward its just size, since a leap of a third, fourth, or fifth is itself a
    consonant interval, and steps pull toward 0. leaps="just+semitones": also a half step between
    two letters (A to B-flat, 16:15) pulls toward its just size; a half step on one letter (C to
    C-sharp) and a whole step still pull toward 0."""
    semitones = abs(after["midi"] - before["midi"])
    diatonic_half_step = semitones == 1 and after["diatonic"] != before["diatonic"]
    if leaps == "equal" or (semitones < 3 and not (leaps == "just+semitones" and diatonic_half_step)):
        return 0.0
    options, (low, high) = just_options(before, after)
    return options[0] if high is after else -options[0]


def assemble(springs, free, tuned):
    """The weighted least-squares system: one row sqrt(w) (c . lambda - target) per spring, over
    the ``free`` notes, with the pitches of notes already tuned moved to the target side."""
    column = {id(note): k for k, note in enumerate(free)}
    rows, targets = [], []
    for weight, coefficients, target in springs:
        row = np.zeros(len(free))
        for note, sign in coefficients:
            if id(note) in column:
                row[column[id(note)]] += sign
            else:
                target -= sign * tuned[id(note)]
        if np.any(row):
            rows.append(math.sqrt(weight) * row)
            targets.append(math.sqrt(weight) * target)
    return np.array(rows), np.array(targets)


# ---------------------------------------------------------------------------------------------
# What a tuning does


def measures(notes, tuned):
    """Numbers that say how a tuning treats chords, melodies and the key, all in cents:
    vertical: root-mean-square distance of every pair of notes sounding on a beat from its
      nearest just size; outer: the same for pairs with the soprano or the bass;
    melodic: root-mean-square and largest distance of each voice's steps from their equal-
      tempered size;
    key: largest distance of any F (the keynote, in any octave) from equal temperament, and the
      mean pitch of the last chord, which says where the key has ended up;
    spread: largest difference in pitch between two appearances of the same written note."""
    vertical, outer = [], []
    last_beat = max(note["onset"] for note in notes)
    for beat in range(int(last_beat) + 1):
        sounding = sounding_at(notes, beat)
        if not sounding:
            continue
        for a, b in itertools.combinations(sounding, 2):
            options, (low, high) = just_options(a, b)
            size = tuned[id(high)] - tuned[id(low)]
            distance = min(abs(size - option) for option in options)
            vertical.append(distance)
            if {"soprano", "bass"} & {a["voice"], b["voice"]}:
                outer.append(distance)
    melodic = []
    by_voice = {}
    for note in notes:
        by_voice.setdefault(note["voice"], []).append(note)
    for voice_notes in by_voice.values():
        for before, after in zip(voice_notes, voice_notes[1:], strict=False):
            melodic.append(tuned[id(after)] - tuned[id(before)])
    by_name = {}
    for note in notes:
        by_name.setdefault(note["midi"], []).append(tuned[id(note)])
    rms = lambda values: float(np.sqrt(np.mean(np.square(values))))  # noqa: E731
    return dict(
        vertical=rms(vertical),
        outer=rms(outer),
        melodic=rms(melodic),
        melodic_max=float(np.max(np.abs(melodic))),
        key_max=max(abs(tuned[id(note)]) for note in notes if note["name"][:2].rstrip("0123456789") == "F"),
        key_last=float(np.mean([tuned[id(note)] for note in sounding_at(notes, last_beat)])),
        spread=max(max(v) - min(v) for v in by_name.values()),
    )


# The settings of takes 6 to 13 on Cho's listening page, in order; each changes one thing.
BASS_FIXED = dict(anchor=0.0, bass_anchor=1e6)
LISTENING_TAKES = [
    ("6: melodic 4, bass fixed", dict(melodic=4.0, **BASS_FIXED)),
    ("7: + beat chords x4", dict(melodic=4.0, on_beat=4.0, **BASS_FIXED)),
    (
        "9: + bass on a spring of 4, weak pull 0.1 on every note",
        dict(melodic=4.0, on_beat=4.0, anchor=0.1, bass_anchor=4.0),
    ),
    (
        "11: + leaps pulled toward just",
        dict(melodic=4.0, on_beat=4.0, anchor=0.1, bass_anchor=4.0, leaps="just"),
    ),
    (
        "12: + half steps between letters toward 16:15",
        dict(melodic=4.0, on_beat=4.0, anchor=0.1, bass_anchor=4.0, leaps="just+semitones"),
    ),
    (
        "13: + unisons and octaves x100",
        dict(melodic=4.0, on_beat=4.0, anchor=0.1, bass_anchor=4.0, leaps="just+semitones", octaves=100.0),
    ),
    (
        "14: + every F pulled toward ET with weight 4",
        dict(
            melodic=4.0,
            on_beat=4.0,
            anchor=0.1,
            bass_anchor=4.0,
            leaps="just+semitones",
            octaves=100.0,
            keynote=4.0,
        ),
    ),
]


def beat_chord_checks(notes, tuned):
    """How many whole beats have some pair more than 10 cents from its nearest just size, and
    the largest distance of any unison or octave from pure, at any moment (cents)."""
    rough_beats, octave_worst = 0, 0.0
    for beat in sorted({note["onset"] for note in notes}):
        worst = 0.0
        for a, b in itertools.combinations(sounding_at(notes, beat), 2):
            options, (low, high) = just_options(a, b)
            size = tuned[id(high)] - tuned[id(low)]
            distance = min(abs(size - option) for option in options)
            worst = max(worst, distance)
            if (high["midi"] - low["midi"]) % 12 == 0:
                octave_worst = max(octave_worst, distance)
        rough_beats += beat == int(beat) and worst > 10
    return rough_beats, octave_worst


def step_sizes(notes, tuned):
    """Root-mean-square and largest distance (cents) of every step of one or two semitones in
    any voice from its equal-tempered size."""
    steps = []
    by_voice = {}
    for note in notes:
        by_voice.setdefault(note["voice"], []).append(note)
    for voice_notes in by_voice.values():
        for before, after in zip(voice_notes, voice_notes[1:], strict=False):
            if abs(after["midi"] - before["midi"]) < 3:
                steps.append(tuned[id(after)] - tuned[id(before)])
    return float(np.sqrt(np.mean(np.square(steps)))), float(np.max(np.abs(steps)))


def print_table(rows):
    print(
        f"{'tuning':52s} {'vert':>5s} {'outer':>5s} {'melod':>5s} {'m.max':>5s}"
        f" {'F max':>6s} {'last':>6s} {'spread':>6s}"
    )
    for label, m in rows:
        print(
            f"{label:52s} {m['vertical']:5.1f} {m['outer']:5.1f} {m['melodic']:5.1f}"
            f" {m['melodic_max']:5.1f} {m['key_max']:6.1f} {m['key_last']:6.1f} {m['spread']:6.1f}"
        )


# ---------------------------------------------------------------------------------------------
# Roughness (Sethares 2002, equations 1, 2 and 4)

HARMONICS = np.arange(1, 9)
AMPLITUDES = HARMONICS**-1.5  # the page's tone
A_FIT, B_FIT, D_STAR, S1, S2 = 3.5, 5.75, 0.24, 0.021, 19.0


def roughness(fundamentals, amplitudes=AMPLITUDES, pair="product"):
    """Sum over every pair of partials of two different notes of
    v [exp(-a s |f2 - f1|) - exp(-b s |f2 - f1|)], s = d* / (s1 min(f1, f2) + s2), where v is
    v1 v2 (Sethares 2002, equation 1) or, with pair="min", min(v1, v2), the form Sethares's later
    writing uses, which lets weak upper partials count for more. A note's partials against its
    own are left out: they do not change when it is retuned."""
    freqs = np.outer(fundamentals, HARMONICS)
    total = 0.0
    for i, j in itertools.combinations(range(len(fundamentals)), 2):
        f1, f2 = freqs[i][:, None], freqs[j][None, :]
        s = D_STAR / (S1 * np.minimum(f1, f2) + S2)
        gap = np.abs(f2 - f1)
        weights = (
            np.outer(amplitudes, amplitudes)
            if pair == "product"
            else np.minimum.outer(amplitudes, amplitudes)
        )
        total += float(np.sum(weights * (np.exp(-A_FIT * s * gap) - np.exp(-B_FIT * s * gap))))
    return total


def frequency(note, lam):
    return 440.0 * 2 ** ((note["midi"] - 69) / 12 + lam / 1200)


def dyad_curve(low_name, around, width=40.0, **tone):
    """Roughness of two notes, the upper swept +-width cents around ``around`` cents above the
    lower: where its lowest point is, and how much rougher equal temperament is there."""
    low_midi, _ = parse_note(low_name)
    f_low = 440.0 * 2 ** ((low_midi - 69) / 12)
    sweep = np.arange(around - width, around + width + 0.01, 0.5)
    values = np.array([roughness([f_low, f_low * 2 ** (c / 1200)], **tone) for c in sweep])
    equal_size = 100 * round(around / 100)
    at = lambda c: roughness([f_low, f_low * 2 ** (c / 1200)], **tone)  # noqa: E731
    interior = [k for k in range(1, len(sweep) - 1) if values[k] < min(values[k - 1], values[k + 1])]
    return sweep[np.argmin(values)], [float(sweep[k]) for k in interior], at(equal_size), at(around)


def descend(notes_here, fixed_voice="bass", method="Powell", **tone):
    """Lower the chord's roughness from equal temperament, with every note of one pitch class
    moved together (doubled notes stay in unison or octaves, as any tuning of a chord would keep
    them) and the pitch class of ``fixed_voice`` held, each free pitch class within +-50 cents.
    Without the tie, exactly coinciding partials of doubled notes make a corner in the roughness
    at the start, where a gradient method stops at once. ``method`` is a SciPy minimizer:
    Powell needs no gradient; L-BFGS-B uses numerical ones. Both stop at a nearby low point, as
    Sethares's step-by-step descent does. Returns (cents from equal temperament for each note,
    whether the minimizer reported success)."""
    held = next(n["midi"] % 12 for n in notes_here if n["voice"] == fixed_voice)
    classes = sorted({n["midi"] % 12 for n in notes_here} - {held})

    def pitches(x):
        return [0.0 if n["midi"] % 12 == held else x[classes.index(n["midi"] % 12)] for n in notes_here]

    scale = roughness([frequency(n, 0.0) for n in notes_here], **tone)

    def cost(x):
        return (
            roughness([frequency(n, v) for n, v in zip(notes_here, pitches(x), strict=True)], **tone) / scale
        )

    options = dict(ftol=1e-14, gtol=1e-10) if method == "L-BFGS-B" else dict(xtol=1e-3, ftol=1e-12)
    result = minimize(
        cost, np.zeros(len(classes)), method=method, bounds=[(-50, 50)] * len(classes), options=options
    )
    return pitches(result.x), bool(result.success)


def main():
    chorale = read_chorale()
    notes = notes_of(chorale)
    print(
        f"chorale: {len(notes)} notes, {len({n['onset'] for n in notes})} onsets,"
        f" {int(max(n['onset'] for n in notes)) + 1} beats"
    )

    print("\n1. Tunings compared (cents; see measures())")
    rows = [
        ("equal temperament", equal(notes)),
        ("just keyboard on F", just_keyboard(notes)),
        ("just, tuned to the bass (PR 397)", tuned_to_bass(notes)),
    ]
    started = time.perf_counter()
    paper_vertical, solves = least_squares(notes)
    elapsed = time.perf_counter() - started
    rows.append(("LS vertical only, weak anchor 0.01 (paper 3, A)", paper_vertical))
    rows.append(("LS vertical + memory 1, 3 s (paper 4), anchor 0.01", least_squares(notes, memory=1.0)[0]))
    rows.append(
        (
            "LS vertical + memory 1, held notes re-solved (hold 1)",
            least_squares(notes, memory=1.0, hold=1.0)[0],
        )
    )
    for melodic in (0.0, 0.25, 1.0, 4.0, 1e4):
        rows.append(
            (
                f"LS vertical + melodic {melodic} + bass fixed",
                least_squares(notes, melodic=melodic, anchor=0.0, bass_anchor=1e6)[0],
            )
        )
    rows.append(
        (
            "LS vertical + melodic 1 + bass weight 4 + anchor 0.01",
            least_squares(notes, melodic=1.0, bass_anchor=4.0)[0],
        )
    )
    print_table([(label, measures(notes, tuned)) for label, tuned in rows])
    print(f"least-squares solves for the vertical-only run: {solves}, {1e3 * elapsed:.0f} ms in all")

    print("\n1b. The takes Cho listened to on 2027-01-01, each adding one change to the one before")
    print(f"{'take':58s} {'vert':>5s} {'>10':>4s} {'oct':>5s} {'steps':>6s} {'s.max':>6s} {'F max':>6s}")
    for label, settings in LISTENING_TAKES:
        tuned = least_squares(notes, **settings)[0]
        m = measures(notes, tuned)
        rough_beats, octave_worst = beat_chord_checks(notes, tuned)
        steps_rms, steps_max = step_sizes(notes, tuned)
        print(
            f"{label:58s} {m['vertical']:5.1f} {rough_beats:4d} {octave_worst:5.1f} {steps_rms:6.1f}"
            f" {steps_max:6.1f} {m['key_max']:6.1f}"
        )

    tones = {
        "page tone, v1 v2": {},
        "page tone, min(v1, v2)": dict(pair="min"),
        "8 equal harmonics (Adaptun's unit amplitudes)": dict(amplitudes=np.ones(8), pair="min"),
    }
    print("\n2. Roughness of two notes, the upper swept +-40 c around just (lower note F3, then A4)")
    for tone_label, tone in tones.items():
        print(f"  {tone_label}")
        for low in ("F3", "A4"):
            for label, size in (
                ("major third 5/4", cents(5 / 4)),
                ("minor third 6/5", cents(6 / 5)),
                ("fifth 3/2", cents(3 / 2)),
                ("major sixth 5/3", cents(5 / 3)),
            ):
                lowest, minima, at_equal, at_just = dyad_curve(low, size, **tone)
                print(
                    f"    {low} {label:16s} lowest at {lowest:6.1f} c (just {size:6.1f});"
                    f" local minima {', '.join(f'{m:.1f}' for m in minima) or 'none'};"
                    f" ET/just roughness {at_equal / at_just:.3f}"
                )

    print("\n3. Roughness of each chord on a beat, relative to equal temperament, and a descent from")
    print("   equal temperament with the bass's pitch class held")
    tunings = {label: tuned for label, tuned in rows[:4]}
    tunings["LS melodic 1, bass fixed"] = rows[8][1]
    last_beat = int(max(n["onset"] for n in notes))
    rms = lambda values: float(np.sqrt(np.mean(np.square(values))))  # noqa: E731
    for tone_label, tone in tones.items():
        ratios = {label: [] for label in tunings}
        methods = ("Powell", "L-BFGS-B")
        descents = {method: dict(moved=[], after=[], drop=[], near=0, failed=0) for method in methods}
        before = []
        for beat in range(last_beat + 1):
            here = sounding_at(notes, beat)
            if len({n["midi"] % 12 for n in here}) < 2:
                continue
            base = roughness([frequency(n, 0.0) for n in here], **tone)
            for label, tuned in tunings.items():
                ratios[label].append(roughness([frequency(n, tuned[id(n)]) for n in here], **tone) / base)
            for a, b in itertools.combinations(range(len(here)), 2):
                options, _ = just_options(here[a], here[b])
                before.append(min(abs(option) for option in options))
            for method, record in descents.items():
                lam, success = descend(here, method=method, **tone)
                record["failed"] += not success
                tuned_here = [frequency(n, v) for n, v in zip(here, lam, strict=True)]
                record["drop"].append(roughness(tuned_here, **tone) / base)
                record["moved"] += [abs(v) for v in lam if v != 0.0]
                chord_after = []
                for a, b in itertools.combinations(range(len(here)), 2):
                    options, (low, high) = just_options(here[a], here[b])
                    k_low, k_high = (a, b) if low is here[a] else (b, a)
                    chord_after.append(min(abs(lam[k_high] - lam[k_low] - option) for option in options))
                record["after"] += chord_after
                record["near"] += rms(chord_after) < 1.0
        print(f"  {tone_label}")
        for label, values in ratios.items():
            print(
                f"    {label:48s} median {np.median(values):.3f},"
                f" range {min(values):.3f} to {max(values):.3f}"
            )
        for method, record in descents.items():
            print(
                f"    descent ({method}): roughness median {np.median(record['drop']):.3f} of ET;"
                f" notes moved median {np.median(record['moved'] or [0]):.1f} c; pairs from just, RMS"
                f" {rms(before):.1f} c before, {rms(record['after']):.1f} c after; {record['near']} of"
                f" {len(record['drop'])} beats within 1 c RMS of just;"
                f" {record['failed']} stops not reported as converged"
            )


if __name__ == "__main__":
    main()
