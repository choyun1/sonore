"""Numerical checks for what the Tuning and temperament page says about its chorale's chords.

    python tools/check_chorale_claims.py

The page (docs/gallery/music/temperament.py) says, for the chorale in F in each tuning, how far
its intervals are from just and which chords are colored on the score. This script runs the
page's code cells that define the tunings and the chorale (not its demos), then measures every
chord again with its own interval arithmetic: for each beat on which a note starts, every pair
of sounding notes whose size rounds to a third, fourth, fifth, or sixth (octaves folded away)
is compared with the just interval of that size. It prints the numbers the page quotes, and
checks which chords the page colors: chords on a beat in which the soprano or the bass and
another voice, at any interval, are more than 16 cents wider or narrower apart than in equal
temperament. It does the same for the chorale tuned to the bass, whose notes it tunes again,
and for the chorale with the voices tuned together, whose notes come from so.adaptive_tuning
(checked on its own by tools/check_adaptive_tuning_claims.py); for that tuning it also prints
how far each colored pair is from its nearest just size.
"""

import math
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "gallery" / "music" / "temperament.py"
JUST = {3: 6 / 5, 4: 5 / 4, 5: 4 / 3, 7: 3 / 2, 8: 8 / 5, 9: 5 / 3}
TUNINGS = ("equal temperament", "just intonation", "Pythagorean", "quarter-comma meantone")


def page_code():
    """The page's namespace after its setup and plain code cells up to the chorale's demo."""
    namespace = {"__name__": "__check__"}
    os.chdir(ROOT)
    for cell in re.split(r"(?m)^(?=# %%)", PAGE.read_text())[1:]:
        head = cell.splitlines()[0].strip()
        if head in ("# %%", "# %% [setup]"):
            exec(compile(cell, str(PAGE), "exec"), namespace)  # noqa: S102
        if "def chorale_demo" in cell:
            return namespace
    raise RuntimeError("the chorale's code was not found")


def chords(page):
    """(beat, {voice: note name}) for every beat on which a voice starts a note."""
    parts = {name: page["read_voice"](text) for name, text in page["ICH_BINS"].items()}
    onsets = set()
    for notes in parts.values():
        onset = 0.0
        for _, length, _ in notes:
            onsets.add(onset)
            onset += length
    out = []
    for beat in sorted(onsets):
        sounding = {}
        for voice, notes in parts.items():
            onset = 0.0
            for name, length, _ in notes:
                if onset <= beat + 1e-9 < onset + length:
                    sounding[voice] = name
                onset += length
        out.append((beat, sounding))
    return out


def deviations(page, sounding, tuning):
    """(|cents from just|, lower name, upper name) for each measured pair in one chord."""
    notes = sorted((page["pitch"](name, tuning, "F4"), name) for name in sounding.values())
    out = []
    for i, (low, low_name) in enumerate(notes):
        for high, high_name in notes[i + 1 :]:
            size = (1200 * math.log2(high / low)) % 1200
            steps = round(size / 100) % 12
            if steps in JUST:
                out.append((abs(size - 1200 * math.log2(JUST[steps])), low_name, high_name))
    return out


def main():
    page = page_code()
    all_chords = chords(page)
    print(f"chords (beats on which a note starts): {len(all_chords)}")
    for tuning in TUNINGS:
        worst = [max(deviations(page, s, tuning), default=(0, "", "")) for _, s in all_chords]
        rough = [w for w in worst if w[0] > 20]
        print(
            f"{tuning}: largest deviation {max(w[0] for w in worst):.1f} cents; "
            f"chords with an interval more than 20 cents off: {len(rough)}"
        )
        if tuning == "just intonation":
            pairs = Counter()
            for _, s in all_chords:
                for dev, low, high in deviations(page, s, tuning):
                    if dev > 20:
                        pairs["-".join(sorted(re.sub(r"\d", "", n) for n in (low, high)))] += 1
            print(f"  note pairs more than 20 cents off, by count: {dict(pairs.most_common())}")
        if tuning == "Pythagorean":
            thirds = {
                round(dev, 1)
                for _, s in all_chords
                for dev, low, high in deviations(page, s, tuning)
                if round(
                    (1200 * math.log2(page["pitch"](high, tuning, "F4") / page["pitch"](low, tuning, "F4")))
                    % 1200
                    / 100
                )
                % 12
                in (3, 4, 8, 9)
            }
            print(f"  deviations of its thirds and sixths [cents]: {sorted(thirds)}")
        if tuning == "equal temperament":
            kinds = {steps: round(100 * steps - 1200 * math.log2(ratio), 1) for steps, ratio in JUST.items()}
            print(f"  equal minus just, by semitones: {kinds}")
    # The colored notes: in chords on a beat, pairs of any interval with the soprano or the bass
    # more than 16 cents wider or narrower apart than in equal temperament.
    for tuning in TUNINGS:
        far = []
        for beat, s in all_chords:
            if beat % 1:  # chords between the beats are left out
                continue
            voice_of = {name: voice for voice, name in s.items()}
            names = sorted(s.values(), key=lambda n: page["pitch"](n, "equal temperament", "F4"))
            pairs = []
            for i, low in enumerate(names):
                for high in names[i + 1 :]:
                    if not {voice_of[low], voice_of[high]} & {"soprano", "bass"}:
                        continue
                    size = {
                        how: 1200 * math.log2(page["pitch"](high, how, "F4") / page["pitch"](low, how, "F4"))
                        for how in (tuning, "equal temperament")
                    }
                    if abs(size[tuning] - size["equal temperament"]) > 16:
                        pairs.append(f"{low}-{high} {size[tuning] - size['equal temperament']:+.1f}")
            if pairs:
                far.append((beat, pairs))
        page_rows = page["far_from_equal"](page["ICH_BINS"], tuning)
        assert [b for b, _ in page_rows] == [b for b, _ in far], (tuning, page_rows, far)
        print(f"{tuning}: chords with a pair more than 16 cents from its equal-tempered size: {len(far)}")
        for beat, pairs in far:
            print(f"  beat {beat:5}: {', '.join(pairs)}")
    tuned_to_bass(page)
    tuned_together(page)
    print("ok")


def tuned_to_bass(page):
    """The fifth choice: the bass in equal temperament and every other note a 5-limit just
    interval above the bass note sounding when it starts. Each note's frequency is worked out
    again here from the semitones above the bass (a tritone spelled as a fifth, such as F#-C, is
    64:45, one spelled as a fourth 45:32), and the colored chords are counted again."""
    ratios = {
        0: 1,
        1: 16 / 15,
        2: 9 / 8,
        3: 6 / 5,
        4: 5 / 4,
        5: 4 / 3,
        7: 3 / 2,
        8: 8 / 5,
        9: 5 / 3,
        10: 9 / 5,
        11: 15 / 8,
    }
    letters = "CDEFGAB"

    def equal(name):
        return page["pitch"](name, "equal temperament", "F4")

    def number(name):  # letter steps from C0
        return letters.index(name[0]) + 7 * int(name.lstrip("ABCDEFG#b"))

    parts = {name: page["read_voice"](text) for name, text in page["ICH_BINS"].items()}
    bass_line, onset = [], 0.0
    for name, length, _ in parts["bass"]:
        bass_line.append((onset, onset + length, name))
        onset += length
    notes = {}  # voice -> [(onset, end, name, frequency)]
    for voice, part in parts.items():
        notes[voice], onset = [], 0.0
        for name, length, _ in part:
            if voice == "bass":
                frequency = equal(name)
            else:
                bass = next(b for start, end, b in bass_line if start <= onset + 1e-9 < end)
                semitones = round(12 * math.log2(equal(name) / equal(bass)))
                octaves, step = divmod(semitones, 12)
                if step == 6:
                    ratio = 64 / 45 if (number(name) - number(bass)) % 7 == 4 else 45 / 32
                else:
                    ratio = ratios[step]
                frequency = equal(bass) * ratio * 2**octaves
            notes[voice].append((onset, onset + length, name, frequency))
            onset += length
    page_frequencies = page["voice_frequencies"](parts, page["TUNED_TO_BASS"])
    for voice in parts:
        assert all(
            abs(1200 * math.log2(mine[3] / theirs)) < 1e-6
            for mine, theirs in zip(notes[voice], page_frequencies[voice], strict=True)
        ), voice
    cs = [
        1200 * math.log2(f / equal(n))
        for v in ("soprano", "alto", "tenor")
        for _, _, n, f in notes[v]
        if n[:-1] == "C"
    ]
    print(f"tuned to the bass: the upper voices' Cs from {min(cs):+.1f} to {max(cs):+.1f} cents")
    far = []
    for beat in sorted({start for voice in notes for start, *_ in notes[voice]}):
        if beat % 1:
            continue
        sounding = {
            v: next((n, f) for start, end, n, f in notes[v] if start <= beat + 1e-9 < end) for v in notes
        }
        pairs = []
        voices = list(sounding)
        for i, a in enumerate(voices):
            for b in voices[i + 1 :]:
                if not {a, b} & {"soprano", "bass"}:
                    continue
                (na, fa), (nb, fb) = sounding[a], sounding[b]
                off = 1200 * math.log2(fb / fa) - 1200 * math.log2(equal(nb) / equal(na))
                if abs(off) > 16:
                    pairs.append(f"{a} {na}-{b} {nb} {off:+.1f}")
        if pairs:
            far.append((beat, pairs))
    page_rows = page["far_from_equal"](page["ICH_BINS"], page["TUNED_TO_BASS"])
    assert [b for b, _ in page_rows] == [b for b, _ in far], (page_rows, far)
    print(
        f"tuned to the bass: chords with a pair more than 16 cents from its equal-tempered size: {len(far)}"
    )
    for beat, pairs in far:
        print(f"  beat {beat:5}: {', '.join(pairs)}")


def tuned_together(page):
    """The sixth choice: every note from so.adaptive_tuning. The colored chords are counted again
    from the page's frequencies, and each colored pair is compared with its just size (the
    5-limit ratio of its semitones, octaves folded away; 10 semitones as 9:5)."""
    just = {3: 6 / 5, 4: 5 / 4, 5: 4 / 3, 7: 3 / 2, 8: 8 / 5, 9: 5 / 3, 10: 9 / 5}

    def equal(name):
        return page["pitch"](name, "equal temperament", "F4")

    parts = {name: page["read_voice"](text) for name, text in page["ICH_BINS"].items()}
    frequencies = page["voice_frequencies"](parts, page["TUNED_TOGETHER"])
    notes = {}
    for voice, part in parts.items():
        notes[voice], onset = [], 0.0
        for (name, length, _), frequency in zip(part, frequencies[voice], strict=True):
            notes[voice].append((onset, onset + length, name, frequency))
            onset += length
    cs = [
        1200 * math.log2(f / equal(n))
        for v in ("soprano", "alto", "tenor")
        for _, _, n, f in notes[v]
        if n[:-1] == "C"
    ]
    print(f"tuned together: the upper voices' Cs from {min(cs):+.1f} to {max(cs):+.1f} cents")
    far = []
    for beat in sorted({start for voice in notes for start, *_ in notes[voice]}):
        if beat % 1:
            continue
        sounding = {
            v: next((n, f) for start, end, n, f in notes[v] if start <= beat + 1e-9 < end) for v in notes
        }
        pairs = []
        voices = list(sounding)
        for i, a in enumerate(voices):
            for b in voices[i + 1 :]:
                if not {a, b} & {"soprano", "bass"}:
                    continue
                (na, fa), (nb, fb) = sounding[a], sounding[b]
                size = 1200 * math.log2(fb / fa)
                off = size - 1200 * math.log2(equal(nb) / equal(na))
                if abs(off) > 16:
                    step = round(abs(size) / 100) % 12
                    from_just = abs(size) % 1200 - 1200 * math.log2(just[step])
                    pairs.append(f"{a} {na}-{b} {nb} {off:+.1f} (from just {from_just:+.1f})")
        if pairs:
            far.append((beat, pairs))
    print(f"tuned together: chords with a pair more than 16 cents from its equal-tempered size: {len(far)}")
    for beat, pairs in far:
        print(f"  beat {beat:5}: {', '.join(pairs)}")
    # The page colors this choice's chords by distance from just instead: chords on a beat with
    # a pair, of an outer voice and another, more than 10 cents from its just size (tritones as
    # 45:32 or 64:45, whichever is nearer; sevenths as 9:5 or 16:9). Also printed: the largest
    # such distance in the chords it leaves uncolored, and the same count over all pairs.
    sizes = {**just, 1: 16 / 15, 2: 9 / 8, 6: 45 / 32, 11: 15 / 8, 0: 1}
    alternatives = {2: [9 / 8, 10 / 9], 6: [45 / 32, 64 / 45], 10: [9 / 5, 16 / 9]}
    rough, rough_any, calm_worst = [], 0, 0.0
    for beat in sorted({start for voice in notes for start, *_ in notes[voice]}):
        if beat % 1:
            continue
        sounding = {
            v: next((n, f) for start, end, n, f in notes[v] if start <= beat + 1e-9 < end) for v in notes
        }
        worst_outer, worst_any, far_voices = 0.0, 0.0, set()
        voices = list(sounding)
        for i, a in enumerate(voices):
            for b in voices[i + 1 :]:
                size = abs(1200 * math.log2(sounding[b][1] / sounding[a][1]))
                octaves, step = divmod(round(size / 100), 12)
                size -= 1200 * octaves
                candidates = alternatives.get(step, [sizes[step]])
                distance = min(abs(size - 1200 * math.log2(r)) for r in candidates)
                worst_any = max(worst_any, distance)
                if {a, b} & {"soprano", "bass"}:
                    worst_outer = max(worst_outer, distance)
                    if distance > 10:
                        far_voices |= {a, b}
        rough_any += worst_any > 10
        if far_voices:
            rough.append((beat, sorted(far_voices), sorted(n for n, _ in sounding.values()), worst_outer))
        else:
            calm_worst = max(calm_worst, worst_outer)
    page_rows = page["far_from_just"](page["ICH_BINS"], page["TUNED_TOGETHER"])
    assert page_rows == [(beat, voices) for beat, voices, _, _ in rough], (page_rows, rough)
    print(f"tuned together, colored: chords on a beat with an outer pair >10 cents from just: {len(rough)}")
    for beat, _, names, worst in rough:
        print(
            f"  beat {beat:5} (bar {int(beat - 1) // 4 + 1}, beat {int(beat - 1) % 4 + 1}): "
            f"{' '.join(names)}, {worst:.1f}"
        )
    print(
        f"  the same over all pairs: {rough_any}; the worst outer pair in the other chords: {calm_worst:.1f}"
    )


if __name__ == "__main__":
    main()
