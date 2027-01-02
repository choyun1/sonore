"""Harmonic tracks: measuring a note and rebuilding it at another frequency.

The test note is made here with known harmonic levels, vibrato and attack, so
every measured number has a known answer.
"""

import numpy as np
import pytest

import sonore as so
from sonore.views.view import NotInvertibleError

FS = 22050
F0 = 220.0
LEVELS = 1 / np.arange(1, 11)  # harmonics 1..10 at 1/k
VIBRATO_HZ, VIBRATO_CENTS = 5.0, 20.0


def make_note(duration=1.6, f0=F0, levels=LEVELS, scoop_cents=0.0, noise=1e-4, seed=1, release=0.1):
    t = np.arange(int(duration * FS)) / FS
    cents = VIBRATO_CENTS * np.sin(2 * np.pi * VIBRATO_HZ * t)
    cents += scoop_cents * np.exp(-t / 0.08)
    phase = np.cumsum(2 * np.pi * f0 * 2 ** (cents / 1200) / FS)
    envelope = np.clip(t / 0.05, 0, 1) * np.clip((duration - t) / release, 0, 1)
    x = sum(a * np.cos(k * phase) for k, a in enumerate(levels, start=1)) * envelope
    x = x + noise * np.random.default_rng(seed).standard_normal(len(t))
    return so.Sound(x, FS)


@pytest.fixture(scope="module")
def tracks():
    return so.harmonic_tracks(make_note())


def measured_levels(sound, f0, n=10):
    """Relative harmonic amplitudes from the FFT of the middle half second: the
    root of the power within 3% of each harmonic, so vibrato's spreading of the
    higher harmonics does not lower them."""
    x = sound.data[:, 0]
    mid = x[len(x) // 2 - FS // 4 : len(x) // 2 + FS // 4]
    spectrum = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) * 4 / len(mid)
    freqs = np.fft.rfftfreq(len(mid), 1 / FS)
    return np.array(
        [np.sqrt(np.sum(spectrum[np.abs(freqs - k * f0) < 0.03 * k * f0] ** 2)) for k in range(1, n + 1)]
    )


def test_measures_pitch_levels_and_vibrato(tracks):
    assert abs(1200 * np.log2(tracks.f0 / F0)) < 2
    steady = tracks._steady_hops()
    levels = np.median(tracks.amp[:10, steady], axis=1)
    assert np.max(np.abs(20 * np.log10(levels / LEVELS))) < 0.5
    cents = 1200 * np.log2(tracks.contour[steady])
    # A sine of extent E cents has a standard deviation of E / sqrt(2).
    assert abs(np.std(cents) - VIBRATO_CENTS / np.sqrt(2)) < 2
    assert tracks.amp[10:].max() < 1e-3


def test_rebuilds_at_a_new_frequency(tracks):
    new = 330.0
    sound = tracks.to_sound(new, noise=False)
    x = sound.data[:, 0]
    # Median pitch over the middle: peak of harmonic 1 over many vibrato cycles.
    spectrum = np.abs(np.fft.rfft(x[FS // 4 : -FS // 4] * np.hanning(len(x) - FS // 2), 16 * len(x)))
    freqs = np.fft.rfftfreq(16 * len(x), 1 / FS)
    band = np.abs(freqs - new) < 20
    assert abs(1200 * np.log2(freqs[band][np.argmax(spectrum[band])] / new)) < 3
    assert abs(sound.duration - tracks.times[-1]) < 1e-3


def test_keep_envelope_reads_levels_at_the_new_harmonics(tracks):
    new = 2 * F0
    sound = tracks.to_sound(new, keep="envelope", noise=False)
    # Harmonic k of the new note sits at harmonic 2k of the old, whose level is 1/(2k).
    # (Harmonic 5 would sit on the last one, 10, where the measured f0's few cents decide
    # whether it reads the last level or falls toward silence above it.)
    expected = 1 / (2 * np.arange(1, 5))
    got = np.median(tracks._amp_at(new)[:4, tracks._steady_hops()], axis=1)
    assert np.max(np.abs(20 * np.log10(got / expected))) < 0.5
    assert sound.duration > 1


def test_harmonics_mode_moves_levels_with_the_pitch(tracks):
    levels = measured_levels(tracks.to_sound(F0 * 1.5, noise=False), F0 * 1.5, 5)
    ratios = 20 * np.log10(levels / levels[0]) - 20 * np.log10(LEVELS[:5] / LEVELS[0])
    assert np.max(np.abs(ratios)) < 1.5


@pytest.mark.parametrize("duration", [0.2, 0.9, 1.6, 4.0])
def test_any_duration_without_level_jumps(tracks, duration):
    sound = tracks.to_sound(duration=duration, noise=False)
    assert abs(sound.duration - duration) < 2 / FS + tracks.hop
    x = sound.data[:, 0]
    block = int(0.01 * FS)
    rms = np.array([np.sqrt(np.mean(x[i : i + block] ** 2)) for i in range(0, len(x) - block, block)])
    inside = rms[5:-12]  # away from the attack and the ending
    if len(inside) > 2:
        assert np.max(np.abs(np.diff(20 * np.log10(inside + 1e-12)))) < 1.0


def test_short_notes_end_with_the_recorded_ending():
    # A note with a 0.8 s recorded ending (a linear fall in amplitude), made 0.8 s long:
    # shorter than its attack plus that ending, so it crosses into the ending and is cut
    # there. 100 ms before the end, before the 80 ms fade, it has already fallen.
    tracks = so.harmonic_tracks(make_note(duration=2.5, release=0.8))
    x = tracks.to_sound(duration=0.8, noise=False).data[:, 0]
    block = int(0.02 * FS)
    rms = np.array([np.sqrt(np.mean(x[i : i + block] ** 2)) for i in range(0, len(x) - block, block)])
    assert abs(len(x) / FS - 0.8) < 0.01
    assert 20 * np.log10(rms[-6] / rms.max()) < -3


def test_steady_mode_holds_pitch_and_levels(tracks):
    sound = tracks.to_sound(mode="steady", duration=2.0, noise=False)
    x = sound.data[:, 0]
    block = int(0.05 * FS)
    rms = [np.sqrt(np.mean(x[i : i + block] ** 2)) for i in range(int(0.5 * FS), int(1.8 * FS), block)]
    assert 20 * np.log10(max(rms) / min(rms)) < 0.3
    assert abs(sound.duration - 2.0) < tracks.hop


def test_settled_skips_a_scoop():
    tracks = so.harmonic_tracks(make_note(scoop_cents=150))
    settled = tracks.settled()
    # 150 cents decaying with a 80 ms time constant is within 25 cents after about 0.14 s;
    # the vibrato's 20 cents leaves only 5 to spare, so allow some slack.
    assert 0.1 < settled < 0.4


def test_noise_is_kept_at_its_level():
    rng_note = make_note(noise=0.02)
    tracks = so.harmonic_tracks(rng_note)
    with_noise = tracks.to_sound().data[:, 0]
    without = tracks.to_sound(noise=False).data[:, 0]
    added = np.sqrt(np.mean((with_noise - without)[FS // 2 : FS] ** 2))
    assert abs(20 * np.log10(added / 0.02)) < 2


def test_stereo_amplitudes_are_rms_over_channels():
    note = make_note().data[:, 0]
    stereo = so.Sound(np.column_stack([note, 0.5 * note]), FS)
    tracks = so.harmonic_tracks(stereo)
    level = np.median(tracks.amp[0, tracks._steady_hops()])
    assert abs(20 * np.log10(level / np.sqrt((1 + 0.25) / 2))) < 0.5


def test_without_smoothing_the_gaps_are_still_filled():
    tracks = so.harmonic_tracks(make_note(), smooth_hz=None)
    steady = tracks.amp[:10, tracks._steady_hops()]
    assert steady.min() > 0


def test_refusals(tracks):
    with pytest.raises(ValueError, match="frequency"):
        tracks.to_sound(0)
    with pytest.raises(ValueError, match="mode"):
        tracks.to_sound(mode="loud")
    with pytest.raises(ValueError, match="keep"):
        tracks.to_sound(keep="formants")
    with pytest.raises(ValueError, match="skip"):
        tracks.to_sound(skip=100)
    with pytest.raises(NotInvertibleError):
        tracks.synthesize()
    with pytest.raises(ValueError, match="voiced"):
        so.harmonic_tracks(so.Sound(np.zeros(FS), FS))


def changes_at(sound, f_before, f_after, around, span=0.15):
    """Time [s] where the power near f_after first exceeds the power near f_before, in 10 ms
    windows from ``around - span`` to ``around + span``."""
    x = sound.data[:, 0]
    width = int(0.01 * FS)
    for start in range(int((around - span) * FS), int((around + span) * FS), width // 2):
        segment = x[start : start + width] * np.hanning(width)
        t = np.arange(width) / FS
        before = abs(np.sum(segment * np.exp(-2j * np.pi * f_before * t)))
        after = abs(np.sum(segment * np.exp(-2j * np.pi * f_after * t)))
        if after > before:
            return (start + width / 2) / FS
    return None


def test_harmonic_line_keeps_written_times(tracks):
    """A line lasts the sum of its notes, and each pitch change is centered on the written
    time of the next note, so lines of different instruments stay together."""
    notes = [(tracks, 220.0, 0.6), (tracks, 330.0, 0.5), (tracks, 247.5, 0.7)]
    sound = so.harmonic_line(notes, join=0.06, glide=0.005, seed=3)
    assert abs(sound.duration - 1.8) < 0.01
    assert abs(changes_at(sound, 220.0, 330.0, 0.6) - 0.6) < 0.015
    assert abs(changes_at(sound, 330.0, 247.5, 1.1) - 1.1) < 0.015


def test_harmonic_line_is_one_sound_without_gaps(tracks):
    """Inside a line the level never drops by more than 6 dB below its median: the notes are
    joined, not each given its own attack and ending."""
    notes = [(tracks, f, 0.4) for f in (220.0, 247.5, 277.2, 293.7, 330.0)]
    x = so.harmonic_line(notes, seed=1).data[:, 0]
    width = int(0.01 * FS)
    levels = np.array([np.sqrt(np.mean(x[i : i + width] ** 2)) for i in range(0, len(x) - width, width)])
    db = 20 * np.log10(levels / np.median(levels))
    inside = db[int(0.15 / 0.01) : int((2.0 - 0.3) / 0.01)]
    assert inside.min() > -6


def test_ending_false_holds_the_steady_level(tracks):
    """``ending=False`` leaves out the recorded ending: the last 50 ms is as strong as the
    middle, where with the ending (a 0.1 s release here) the level falls."""

    def tail_re_middle(sound):
        x = sound.data[:, 0]
        middle = np.sqrt(np.mean(x[len(x) // 2 - 2000 : len(x) // 2 + 2000] ** 2))
        return 20 * np.log10(np.sqrt(np.mean(x[-int(0.05 * FS) :] ** 2)) / middle)

    held = tracks.to_sound(220.0, duration=1.5, ending=False)
    ended = tracks.to_sound(220.0, duration=1.5)
    assert abs(tail_re_middle(held)) < 2
    assert tail_re_middle(ended) < -6
    line = so.harmonic_line([(tracks, 220.0, 0.6), (tracks, 247.5, 0.9)], ending=False)
    assert abs(tail_re_middle(line)) < 2
