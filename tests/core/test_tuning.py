"""so.adaptive_tuning: chords come out just where they can, the anchored voice holds the key,
and the weights do what their docstring says (docs/design/music/adaptive-tuning.md, D7)."""

import math

import numpy as np
import pytest

import sonore as so


def cents_between(low, high):
    return 1200 * math.log2(high / low)


def test_a_major_triad_on_the_beat_is_just_within_a_fraction_of_a_cent():
    # The pull of 0.1 toward equal temperament on every note widens each interval slightly
    # toward its equal-tempered size; with the default weights that is under 0.25 cents.
    tuned = so.adaptive_tuning({"top": [("G4", 1)], "middle": [("E4", 1)], "bass": [("C3", 1)]})
    third = cents_between(tuned["bass"][0], tuned["middle"][0]) - 1200
    fifth = cents_between(tuned["bass"][0], tuned["top"][0]) - 1200
    assert 1200 * math.log2(5 / 4) < third < 1200 * math.log2(5 / 4) + 0.25
    assert 1200 * math.log2(3 / 2) < fifth < 1200 * math.log2(3 / 2) + 0.25


def test_the_spelling_decides_the_just_size():
    # C to G-sharp is an augmented fifth, 25:16; C to A-flat a minor sixth, 8:5. Both are 8
    # semitones, so only the letters tell them apart.
    sharp = so.adaptive_tuning({"top": [("G#4", 1)], "bass": [("C4", 1)]})
    flat = so.adaptive_tuning({"top": [("Ab4", 1)], "bass": [("C4", 1)]})
    # The pull of 0.1 on every note toward equal temperament keeps each about half a cent
    # short of just: the two sizes are 41 cents apart, against 0 in equal temperament.
    augmented_fifth = cents_between(sharp["bass"][0], sharp["top"][0])
    minor_sixth = cents_between(flat["bass"][0], flat["top"][0])
    assert augmented_fifth == pytest.approx(1200 * math.log2(25 / 16), abs=1)
    assert minor_sixth == pytest.approx(1200 * math.log2(8 / 5), abs=1)


def test_a_heavy_anchor_keeps_its_voice_on_equal_temperament():
    parts = {"soprano": [("E4", 1), ("F4", 1), ("D4", 1)], "bass": [("C3", 1), ("A2", 1), ("Bb2", 1)]}
    tuned = so.adaptive_tuning(parts, anchor_weight=1e9)
    equal = [so.note_to_freq(name) for name, _ in parts["bass"]]
    assert np.allclose(1200 * np.log2(tuned["bass"] / equal), 0, atol=1e-6)


def test_the_anchor_is_the_lowest_voice_unless_named():
    parts = {"upper": [("E4", 1), ("F4", 1)], "lower": [("C3", 1), ("D3", 1)]}
    named = so.adaptive_tuning(parts, anchor="lower")
    assert np.array_equal(so.adaptive_tuning(parts)["lower"], named["lower"])
    heavy_upper = so.adaptive_tuning(parts, anchor="upper", anchor_weight=1e9)
    assert heavy_upper["upper"][0] == pytest.approx(so.note_to_freq("E4"), rel=1e-9)


def test_a_very_large_melodic_weight_makes_every_step_equal_tempered():
    # Steps of two semitones and half steps on one letter (C to C-sharp) pull toward their
    # equal-tempered sizes; leaps and half steps between letters pull toward just, so the
    # lines here have neither, and the repeated E3 has a target of 0. Not equal
    # temperament overall: each voice keeps the offset of its first note.
    parts = {
        "soprano": [("E4", 1), ("D4", 1), ("E4", 1), ("F#4", 1)],
        "alto": [("C4", 1), ("Bb3", 1), ("C4", 1), ("C#4", 1)],
        "bass": [("C3", 1), ("D3", 1), ("E3", 1), ("E3", 1)],
    }
    tuned = so.adaptive_tuning(parts, melodic=1e9)
    for voice, line in parts.items():
        equal = np.array([so.note_to_freq(name) for name, _ in line])
        offsets = 1200 * np.log2(tuned[voice] / equal)
        assert np.ptp(offsets) < 1e-3, voice


def test_a_minor_seventh_takes_one_of_its_two_sizes_whole():
    # A dominant seventh chord cannot be all just: G-B-D just and F a just 6:5 above D make
    # G-F 9:5, while F a just tritone 64:45 above B makes it 16:9. The solve tries both sizes
    # for G-F and keeps the one with the lower total, so the result is exactly the result with
    # that size alone; which one wins is checked against a general minimizer on a whole
    # chorale by tools/check_adaptive_tuning_claims.py.
    chord = {"s": [("F4", 1)], "a": [("D4", 1)], "t": [("B3", 1)], "b": [("G2", 1)]}
    both = so.adaptive_tuning(chord)
    alone = [so.adaptive_tuning(chord, ratios={(6, 10): size}) for size in (9 / 5, 16 / 9)]
    matches = [all(np.array_equal(both[v], one[v]) for v in chord) for one in alone]
    assert sum(matches) == 1
    assert not all(np.array_equal(alone[0][v], alone[1][v]) for v in chord)


def test_ratios_replaces_a_size():
    interval = {"top": [("Bb3", 1)], "bass": [("C3", 1)]}
    tuned = so.adaptive_tuning(interval, anchor_weight=1e9, ratios={(6, 10): 7 / 4})
    seventh = cents_between(tuned["bass"][0], tuned["top"][0])
    assert seventh == pytest.approx(1200 * math.log2(7 / 4), abs=1.0)


def test_held_notes_keep_their_pitch():
    parts = {"top": [("E4", 1), ("F4", 1)], "bass": [("C3", 2)]}
    tuned = so.adaptive_tuning(parts)
    assert tuned["bass"].shape == (1,)
    # The F above a held C is a just fourth plus an octave only if the held C did not move.
    assert cents_between(tuned["bass"][0], tuned["top"][1]) - 1200 == pytest.approx(
        1200 * math.log2(4 / 3), abs=2
    )


def test_a4_scales_every_frequency():
    parts = {"top": [("A4", 1), ("C5", 1)], "bass": [("F3", 1), ("A3", 1)]}
    at_440 = so.adaptive_tuning(parts)
    at_415 = so.adaptive_tuning(parts, a4=415.0)
    for voice in parts:
        assert np.allclose(at_415[voice] / at_440[voice], 415 / 440)


def test_bad_input_is_refused_with_a_reason():
    with pytest.raises(ValueError, match="note must be"):
        so.adaptive_tuning({"v": [("H4", 1)]})
    with pytest.raises(ValueError, match="more than 0 beats"):
        so.adaptive_tuning({"v": [("C4", 0)]})
    with pytest.raises(ValueError, match="anchor must be"):
        so.adaptive_tuning({"v": [("C4", 1)]}, anchor="bass")
    with pytest.raises(ValueError, match="melodic"):
        so.adaptive_tuning({"v": [("C4", 1)]}, melodic=-1)
    with pytest.raises(ValueError, match="no just size"):
        so.adaptive_tuning({"top": [("Cb4", 1)], "bass": [("B#3", 1)]})


def test_keynote_pulls_every_note_of_its_pitch_class_toward_equal_temperament():
    # A just D minor chord with D held to equal temperament puts its F 15.6 cents above equal
    # temperament; the keynote spring brings the F down, in whichever voice and octave it is.
    chord = {"soprano": [("F4", 1)], "alto": [("D4", 1)], "tenor": [("A3", 1)], "bass": [("D3", 1)]}
    plain = so.adaptive_tuning(chord)
    with_key = so.adaptive_tuning(chord, keynote="F")
    heavy = so.adaptive_tuning(chord, keynote="F", keynote_weight=1e9)

    def f_offset(tuned):
        return 1200 * math.log2(tuned["soprano"][0] / so.note_to_freq("F4"))

    assert f_offset(plain) > 14
    assert 0 < f_offset(with_key) < f_offset(plain)
    assert f_offset(heavy) == pytest.approx(0, abs=1e-6)
    assert np.array_equal(so.adaptive_tuning(chord, keynote="E#")["soprano"], with_key["soprano"])


def test_a_bad_keynote_is_refused():
    with pytest.raises(ValueError, match="keynote must be"):
        so.adaptive_tuning({"v": [("C4", 1)]}, keynote="H")
