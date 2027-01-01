"""Checks so.adaptive_tuning against the design it was built from,
docs/design/music/adaptive-tuning.md (D7).

This checker shares no code with the library. It reads the chorale from the Tuning page's
source, writes out the sum of squared spring lengths the design describes, and minimizes it at
each moment with a general-purpose minimizer (scipy's BFGS, started from equal temperament)
instead of the library's linear solve. Where an interval has two just sizes, it minimizes once
per combination and keeps the lowest. It then compares every note with so.adaptive_tuning, and
prints the numbers the design note quotes for the recommended settings (table 1b, take 14)
using the measurement script's own measures.

    python tools/check_adaptive_tuning_claims.py
"""

import ast
import itertools
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import sonore as so

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "gallery" / "music" / "temperament.py"

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Just sizes by (letters, semitones) within an octave, typed again from the design note's D5
# and PR #397's table rather than imported.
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
# The recommended settings (design note, D2 c and D3): melodic 4, whole-beat pairs x4,
# unisons and octaves x100, the bass on a spring of 4, 0.1 on every note, and, for the chorale
# in F, every F on a spring of 4 (take 14).
MELODIC, ON_BEAT, OCTAVE, BASS, EVERY_NOTE, KEYNOTE = 4.0, 4.0, 100.0, 4.0, 0.1, 4.0


def chorale():
    tree = ast.parse(PAGE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ICH_BINS":
            return ast.literal_eval(node.value)
    raise RuntimeError("ICH_BINS not found")


def parts_of(text_by_voice):
    parts = {}
    for voice, text in text_by_voice.items():
        parts[voice] = []
        for token in text.replace("|", " ").split():
            name, _, length = token.rstrip("!").partition(":")
            parts[voice].append((name, Fraction(length or 1)))
    return parts


def position(name):
    """(semitones, letters), each counted from C0."""
    letter, octave = name[0], int(name.lstrip("ABCDEFG#b"))
    semitones = 12 * octave + STEPS[letter] + name.count("#") - name.count("b")
    return semitones, "CDEFGAB".index(letter) + 7 * octave


def just_cents(low, high):
    """Cents away from equal temperament of each just size from ``low`` up to ``high``."""
    (s1, l1), (s2, l2) = position(low), position(high)
    octaves, semitones = divmod(s2 - s1, 12)
    return [1200 * math.log2(r) - 100 * semitones for r in JUST[(l2 - l1 - 7 * octaves, semitones)]]


def upward(a, b):
    return (a, b) if position(a["name"]) <= position(b["name"]) else (b, a)


def pitch(note, x, slot, done):
    """A note's cents from equal temperament: a variable if it starts now, else as tuned."""
    where = (note["voice"], note["index"])
    return x[slot[where]] if where in slot else done[where]


def melodic_target(before, after):
    """Steps of one or two semitones, except half steps between letters, pull toward equal
    temperament; leaps and half steps between letters toward just (design note, D3)."""
    (s1, l1), (s2, l2) = position(before["name"]), position(after["name"])
    if abs(s2 - s1) < 3 and not (abs(s2 - s1) == 1 and l1 != l2):
        return 0.0
    low, high = upward(before, after)
    size = just_cents(low["name"], high["name"])[0]
    return size if high is after else -size


def total(x, new, pairs, pick, slot, done, key, keynote):
    """The sum of squared spring lengths at one moment, for one choice of just sizes."""
    cost = 0.0
    for note in new:
        lam = pitch(note, x, slot, done)
        cost += EVERY_NOTE * lam**2
        if note["voice"] == "bass":
            cost += BASS * lam**2
        if keynote and position(note["name"])[0] % 12 == STEPS[keynote]:
            cost += KEYNOTE * lam**2
        before = key.get((note["voice"], note["index"] - 1))
        if before is not None:
            step = lam - pitch(before, x, slot, done)
            cost += MELODIC * (step - melodic_target(before, note)) ** 2
    for (weight, low, high, sizes), k in zip(pairs, pick, strict=True):
        cost += weight * (pitch(high, x, slot, done) - pitch(low, x, slot, done) - sizes[k]) ** 2
    return cost


def check_tune(parts, keynote=None):
    """{(voice, index): cents from equal temperament}, minimizing each moment's sum of springs."""
    notes = []
    for voice, line in parts.items():
        onset = Fraction(0)
        for index, (name, length) in enumerate(line):
            notes.append({"voice": voice, "index": index, "name": name, "on": onset, "off": onset + length})
            onset += length
    key = {(n["voice"], n["index"]): n for n in notes}
    done = {}
    for moment in sorted({n["on"] for n in notes}):
        sounding = [n for n in notes if n["on"] <= moment < n["off"]]
        new = [n for n in sounding if n["on"] == moment]
        slot = {(n["voice"], n["index"]): k for k, n in enumerate(new)}

        pairs = []
        for a, b in itertools.combinations(sounding, 2):
            if a in new or b in new:
                low, high = upward(a, b)
                weight = ON_BEAT if moment.denominator == 1 else 1.0
                if (position(high["name"])[0] - position(low["name"])[0]) % 12 == 0:
                    weight *= OCTAVE
                pairs.append((weight, low, high, just_cents(low["name"], high["name"])))

        best = None
        for pick in itertools.product(*[range(len(p[3])) for p in pairs]):
            problem = (new, pairs, pick, slot, done, key, keynote)
            result = minimize(total, np.zeros(len(new)), args=problem, method="BFGS", options={"gtol": 1e-10})
            if best is None or result.fun < best.fun:
                best = result
        for note in new:
            done[(note["voice"], note["index"])] = float(best.x[slot[(note["voice"], note["index"])]])
    return done


def main():
    text = chorale()
    parts = parts_of(text)
    checked = check_tune(parts, keynote="F")
    plain = {v: [(n, float(length)) for n, length in line] for v, line in parts.items()}
    library = so.adaptive_tuning(plain, keynote="F")
    worst = 0.0
    for (voice, index), lam in checked.items():
        name = parts[voice][index][0]
        from_library = 1200 * math.log2(library[voice][index] / so.note_to_freq(name))
        worst = max(worst, abs(from_library - lam))
    print(f"chorale, {len(checked)} notes: largest difference, library vs BFGS [cents]  {worst:.2e}")

    # D5: a C major chord C3-E4-G4 on a beat with the recommended settings
    one = Fraction(1)
    triad = check_tune({"bass": [("C3", one)], "alto": [("E4", one)], "soprano": [("G4", one)]})
    third = triad[("alto", 0)] - triad[("bass", 0)] - (1200 * math.log2(5 / 4) - 400)
    fifth = triad[("soprano", 0)] - triad[("bass", 0)] - (1200 * math.log2(3 / 2) - 700)
    print(f"C3-E4-G4 on a beat, cents wider than just: third {third:.2f}, fifth {fifth:.2f}")

    # Table 1b, take 14, from the measurement script's measures on the library's frequencies
    sys.path.insert(0, str(ROOT / "tools"))
    import measure_adaptive_tuning as measure

    notes = measure.notes_of(text)
    tuned = {
        id(n): 1200 * math.log2(library[n["voice"]][n["index"]] / so.note_to_freq(n["name"])) for n in notes
    }
    summary = measure.measures(notes, tuned)
    rough_beats, octave_worst = measure.beat_chord_checks(notes, tuned)
    step_rms, step_max = measure.step_sizes(notes, tuned)
    print(
        "table 1b, take 14, so.adaptive_tuning with the keynote F: "
        f"vert {summary['vertical']:.1f}, >10 {rough_beats}, oct {octave_worst:.1f}, "
        f"steps {step_rms:.1f}, s.max {step_max:.1f}, F max {summary['key_max']:.1f}"
    )


if __name__ == "__main__":
    main()
