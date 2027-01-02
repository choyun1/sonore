"""Adaptive tuning: a frequency for every note of a score, with each chord pulled toward just
intervals, each voice's steps kept near their equal-tempered sizes, and one voice holding the
key. Written from Stange, Wick & Hinrichsen (2018), "Playing Music in Just Intonation: A
Dynamically Adaptive Tuning Scheme", Computer Music Journal 42(3), 47-62; the springs they do
not have are described where they are added. Design: docs/design/music/adaptive-tuning.md."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

__all__ = ["adaptive_tuning", "JUST_RATIOS"]

# Just ratios of spelled intervals within an octave, keyed by (letter steps, semitones): (2, 4)
# is a major third, (3, 4) a diminished fourth. Spelling decides what the semitones alone
# cannot: C to G-sharp (25:16) and C to A-flat (8:5) are both 8 semitones. Two intervals have a
# second size, as in Table 3 of Stange et al.: the major second (9:8 or 10:9) and the minor
# seventh (9:5 or 16:9); at each moment the solve keeps whichever gives the lower total.
JUST_RATIOS: dict[tuple[int, int], tuple[Fraction, ...]] = {
    key: tuple(Fraction(ratio) for ratio in ratios.split())
    for key, ratios in {
        (0, 0): "1",
        (0, 1): "25/24",
        (1, 1): "16/15",
        (1, 2): "9/8 10/9",
        (1, 3): "75/64",
        (2, 3): "6/5",
        (2, 4): "5/4",
        (3, 4): "32/25",
        (3, 5): "4/3",
        (3, 6): "45/32",
        (4, 6): "64/45",
        (4, 7): "3/2",
        (4, 8): "25/16",
        (5, 7): "192/125",
        (5, 8): "8/5",
        (5, 9): "5/3",
        (6, 9): "128/75",
        (5, 10): "125/72",
        (6, 10): "9/5 16/9",
        (6, 11): "15/8",
        (7, 11): "48/25",
        (7, 12): "2",
    }.items()
}

_LETTERS = "CDEFGAB"
_NATURAL_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACCIDENTALS = {"#": 1, "\u266f": 1, "b": -1, "\u266d": -1}

# Every new note is also pulled, with this small weight, toward its equal-tempered pitch. It is
# the weak spring of Stange et al. (appendix A), which fixes the overall pitch, and it lets the
# anchored voice bend a little under a chord instead of forcing the others to drift against it
# (adaptive-tuning.md, D2). The listening that chose it is in that note's table 1b.
_PULL_TO_EQUAL = 0.1


@dataclass(eq=False)
class _Note:
    voice: str
    name: str
    semitone: int  # semitones from C0
    letter_step: int  # letters from C0 (C0 = 0, D0 = 1, ..., C1 = 7)
    onset: Fraction
    end: Fraction
    previous: _Note | None


def _parse(name: str) -> tuple[int, int]:
    """(semitones from C0, letters from C0) of a note name such as "Bb3" or "C#4"."""
    match = re.fullmatch(r"\s*([A-Ga-g])([#b\u266f\u266d]*)(-?[0-9]+)\s*", name)
    if match is None:
        raise ValueError(f"note must be a name such as 'A4', 'C#3' or 'Bb2', not {name!r}")
    letter, accidentals, octave = match.group(1).upper(), match.group(2), int(match.group(3))
    semitone = 12 * octave + _NATURAL_SEMITONES[letter] + sum(_ACCIDENTALS[a] for a in accidentals)
    return semitone, _LETTERS.index(letter) + 7 * octave


def _notes(parts: Mapping[str, Sequence[tuple[str, float]]]) -> list[_Note]:
    notes = []
    for voice, line in parts.items():
        onset = Fraction(0)
        previous = None
        for entry in line:
            name, length = entry
            # Lengths such as 1/3 are read as the nearest fraction, so that onsets add up
            # exactly and a note on beat 2 is on the beat, not 1e-16 after it.
            beats = Fraction(length).limit_denominator(10_000)
            if beats <= 0:
                raise ValueError(f"note {name!r} in {voice!r} must last more than 0 beats")
            semitone, letter_step = _parse(name)
            note = _Note(voice, name, semitone, letter_step, onset, onset + beats, previous)
            notes.append(note)
            onset += beats
            previous = note
    return notes


def _just_cents(low: _Note, high: _Note, table: Mapping[tuple[int, int], Sequence[Fraction]]) -> list[float]:
    """The just sizes of the interval from ``low`` up to ``high``, as cents away from its
    equal-tempered size; each octave added to an interval keeps its just ratio times 2."""
    octaves, semitones = divmod(high.semitone - low.semitone, 12)
    key = (high.letter_step - low.letter_step - 7 * octaves, semitones)
    if key not in table:
        raise ValueError(
            f"no just size for {low.name} to {high.name} ({key[0]} letters, {key[1]} semitones "
            "within the octave); add one with ratios="
        )
    return [1200 * math.log2(ratio) - 100 * semitones for ratio in table[key]]


def _ordered(a: _Note, b: _Note) -> tuple[_Note, _Note]:
    return (a, b) if (a.semitone, a.letter_step) <= (b.semitone, b.letter_step) else (b, a)


def _melodic_target(before: _Note, after: _Note, table) -> float:
    """Where the spring between two notes of one voice pulls, in cents away from the
    equal-tempered step. A step of one or two semitones on its own letters keeps its
    equal-tempered size, so a voice's stepwise line stays even. A leap of three or more
    semitones is itself a consonant interval, and a half step between two letters (A to
    B-flat) is the 16:15 singers lean into, so those pull toward their just sizes. Cho chose
    these by ear (adaptive-tuning.md, D3)."""
    semitones = abs(after.semitone - before.semitone)
    half_step_between_letters = semitones == 1 and after.letter_step != before.letter_step
    if semitones < 3 and not half_step_between_letters:
        return 0.0
    low, high = _ordered(before, after)
    size = _just_cents(low, high, table)[0]
    return size if high is after else -size


def adaptive_tuning(
    parts: Mapping[str, Sequence[tuple[str, float]]],
    *,
    a4: float = 440.0,
    anchor: str | None = None,
    anchor_weight: float = 4.0,
    melodic: float = 4.0,
    beat_weight: float = 4.0,
    octave_weight: float = 100.0,
    ratios: Mapping[tuple[int, int], float | Sequence[float]] | None = None,
    keynote: str | None = None,
    keynote_weight: float = 4.0,
) -> dict[str, np.ndarray]:
    """A frequency [Hz] for every note of a score, tuned chord by chord the way singers and
    string players tune: chords pulled toward just intervals, each voice's steps kept near
    their equal-tempered sizes, and one voice held near equal temperament so the key cannot
    drift.

    ``parts`` maps each voice's name to its notes in order, each a ``(note name, length in
    beats)`` pair such as ``("Bb3", 0.5)``; note names are read as by :func:`note_to_freq`.
    The result maps each voice to an array with one frequency per note. Only the order of
    onsets matters, so no tempo is needed. Rests are not read: a voice is one note after
    another.

    The method is the weighted least squares of Stange, Wick & Hinrichsen (2018). At each
    moment one or more notes start, their pitches (in cents away from equal temperament) are
    the values that make the weighted sum of squared spring lengths smallest, with these
    springs:

    - each pair of notes sounding together, toward its just size, with weight 1, times
      ``beat_weight`` on a whole number of beats from the first note (the chords a listener
      hears as standing out), times ``octave_weight`` for a unison or octave (where any
      mistuning is heard as a slow shimmer);
    - each new note against the previous note of its voice, toward its equal-tempered step,
      or toward the just size for a leap of three or more semitones or a half step between
      two letters, with weight ``melodic``. The paper has no such spring; it is added so a
      voice's line does not go "wonky";
    - the ``anchor`` voice toward equal temperament with weight ``anchor_weight``, so the key
      stays where equal temperament puts it. The paper fixes the pitch with its weak spring
      alone, and the key drifts over a piece;
    - every new note toward equal temperament with weight 0.1 (the paper's appendix A);
    - with ``keynote`` given, every note of that pitch class, in any octave and voice, toward
      equal temperament with weight ``keynote_weight``. Without it, a just chord on the
      second degree with its bass held to equal temperament lifts the keynote by up to a
      syntonic comma, and the home note is heard as sharp against where it was before.

    Notes still sounding from an earlier moment keep their pitch; re-solving them makes them
    glide while they sound. Two interval sizes have alternatives (see :data:`JUST_RATIOS`);
    every combination is solved and the one with the lowest total kept.

    ``anchor`` names the voice that holds the key; by default the voice whose notes are lowest
    on average, as a bass line usually holds it. Name the voice that has the tonic to anchor
    on it instead. ``ratios`` adds to or replaces entries of :data:`JUST_RATIOS`, keyed by
    (letter steps, semitones) within the octave, each a ratio or a sequence of alternatives:
    ``{(6, 10): 7 / 4}`` tunes minor sevenths to 7:4. ``keynote`` is a pitch class such as
    ``"F"`` or ``"Bb"``, spelled as in a note name without the octave; ``"F"`` and ``"E#"``
    are the same pitch class here.

    The design, with what each setting changes on a Bach chorale and how the defaults were
    chosen by listening, is docs/design/music/adaptive-tuning.md.
    """
    if not a4 > 0:
        raise ValueError(f"a4 must be a frequency above 0 Hz, not {a4!r}")
    for label, weight in [
        ("anchor_weight", anchor_weight),
        ("melodic", melodic),
        ("beat_weight", beat_weight),
        ("octave_weight", octave_weight),
        ("keynote_weight", keynote_weight),
    ]:
        if not (weight >= 0 and math.isfinite(weight)):
            raise ValueError(f"{label} must be a finite weight of 0 or more, not {weight!r}")
    table: dict[tuple[int, int], tuple[Fraction, ...]] = dict(JUST_RATIOS)
    for key, value in (ratios or {}).items():
        sizes = (value,) if isinstance(value, (int, float, Fraction)) else tuple(value)
        if not sizes or not all(size > 0 for size in sizes):
            raise ValueError(f"ratios[{key!r}] must be one ratio above 0 or a sequence of them")
        table[key] = tuple(Fraction(size) for size in sizes)

    keynote_class = None
    if keynote is not None:
        try:
            keynote_class = _parse(f"{keynote}4")[0] % 12
        except ValueError:
            raise ValueError(f"keynote must be a pitch class such as 'F' or 'Bb', not {keynote!r}") from None
    notes = _notes(parts)
    if not notes:
        return {voice: np.zeros(0) for voice in parts}
    if anchor is None:
        sounding_voices = [voice for voice in parts if parts[voice]]
        anchor = min(
            sounding_voices,
            key=lambda voice: np.mean([note.semitone for note in notes if note.voice == voice]),
        )
    elif anchor not in parts:
        raise ValueError(f"anchor must be one of the voices {list(parts)}, not {anchor!r}")

    cents: dict[int, float] = {}  # id(note) -> cents away from equal temperament
    for moment in sorted({note.onset for note in notes}):
        sounding = [note for note in notes if note.onset <= moment < note.end]
        new = [note for note in sounding if note.onset == moment]
        column = {id(note): k for k, note in enumerate(new)}

        # Each spring is (weight, [(note, +1 or -1), ...], target in cents): the signed sum of
        # the notes' pitches should equal the target.
        springs: list[tuple[float, list[tuple[_Note, int]], float]] = []
        for note in new:
            springs.append((_PULL_TO_EQUAL, [(note, 1)], 0.0))
            if note.semitone % 12 == keynote_class and keynote_weight:
                springs.append((keynote_weight, [(note, 1)], 0.0))
            if note.voice == anchor and anchor_weight:
                springs.append((anchor_weight, [(note, 1)], 0.0))
            if note.previous is not None and melodic:
                target = _melodic_target(note.previous, note, table)
                springs.append((melodic, [(note, 1), (note.previous, -1)], target))
        on_beat = moment.denominator == 1
        pairs = []
        for a, b in itertools.combinations(sounding, 2):
            if id(a) in column or id(b) in column:
                low, high = _ordered(a, b)
                weight = beat_weight if on_beat else 1.0
                if (high.semitone - low.semitone) % 12 == 0:
                    weight *= octave_weight
                pairs.append((weight, low, high, _just_cents(low, high, table)))

        best_cost, best = math.inf, np.zeros(len(new))
        for pick in itertools.product(*[range(len(sizes)) for *_, sizes in pairs]):
            chord = [
                (weight, [(high, 1), (low, -1)], sizes[k])
                for (weight, low, high, sizes), k in zip(pairs, pick, strict=True)
            ]
            rows, targets = [], []
            for weight, terms, target in springs + chord:
                row = np.zeros(len(new))
                for note, sign in terms:
                    if id(note) in column:
                        row[column[id(note)]] += sign
                    else:  # a note tuned at an earlier moment is a fixed number here
                        target -= sign * cents[id(note)]
                if weight and np.any(row):
                    rows.append(math.sqrt(weight) * row)
                    targets.append(math.sqrt(weight) * target)
            matrix, vector = np.array(rows), np.array(targets)
            solution = np.linalg.lstsq(matrix, vector, rcond=None)[0]
            cost = float(np.sum((matrix @ solution - vector) ** 2))
            if cost < best_cost:
                best_cost, best = cost, solution
        for note in new:
            cents[id(note)] = float(best[column[id(note)]])

    middle_a = 9 + 12 * 4  # A4, in semitones from C0
    frequencies: dict[str, list[float]] = {voice: [] for voice in parts}
    for note in notes:
        semitones = note.semitone - middle_a + cents[id(note)] / 100
        frequencies[note.voice].append(a4 * 2 ** (semitones / 12))
    return {voice: np.array(values) for voice, values in frequencies.items()}
