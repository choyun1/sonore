"""Partials: peaks linked into tracks and played back by an oscillator bank.

The SNR bounds are the design note's measurements (C9, by
tools/check_synchrosqueeze_claims.py), rounded down."""

import numpy as np
import pytest

import sonore as so

FS = 16000
ONSET, OFFSET = 0.3, 1.0
STEADY = slice(int(0.4 * FS), int(0.9 * FS))


def _snr_db(reference, estimate):
    return 10 * np.log10(np.sum(reference**2) / np.sum((reference - estimate) ** 2))


def _gated_complex():
    """Ten harmonics of 200 Hz (amplitude 1/h) with 5 Hz vibrato of 2%,
    switched on abruptly at 0.3 s and off at 1.0 s: the note's test sound."""
    t = np.arange(int(1.3 * FS)) / FS
    phase = 2 * np.pi * np.cumsum(200 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))) / FS
    gate = (t >= ONSET) & (t < OFFSET)
    return so.Sound(sum(np.cos(h * phase) / h for h in range(1, 11)) * gate, FS)


@pytest.fixture(scope="module")
def complex_tracks():
    sound = _gated_complex()
    return sound, so.partial_tracks(sound)


def test_a_steady_tone_is_one_partial_that_comes_back():
    t = np.arange(FS // 2) / FS
    sound = so.Sound(0.5 * np.cos(2 * np.pi * (440.3 * t) + 0.7), FS)
    tracks = so.partial_tracks(sound)
    assert tracks.n_partials == 1
    # the time windows that run past either end read the frequency a little off
    np.testing.assert_allclose(tracks.freq[5:-5], 440.3, atol=0.05)
    # read at the bin: 440.3 Hz is 0.42 bins off the grid, so it reads 1.6% low (2.3% at most, halfway)
    np.testing.assert_allclose(tracks.amp[5:-5], 0.5 * (1 - 0.0164), rtol=1e-3)
    middle = slice(FS // 10, -FS // 10)
    # the 1.6% amplitude reading alone limits this to 35.7 dB
    assert _snr_db(sound.data[middle, 0], tracks.to_sound().data[middle, 0]) > 35


def test_the_harmonic_complex_comes_back_above_the_measured_snrs(complex_tracks):
    sound, tracks = complex_tracks
    assert tracks.n_partials == 12  # the ten harmonics, two of them broken once at the onset or offset
    x = sound.data[STEADY, 0]
    assert _snr_db(x, tracks.to_sound().data[STEADY, 0]) > 36  # cubic phase, 37.0 dB measured
    assert _snr_db(x, tracks.to_sound(time_scale=1.0, freq_map=1.0).data[STEADY, 0]) > 29  # integrated, 29.6


def test_nothing_sounds_before_an_abrupt_onset(complex_tracks):
    sound, tracks = complex_tracks
    onset = int(ONSET * FS)
    before = tracks.to_sound().data[onset - int(0.02 * FS) : onset, 0]
    after = sound.data[onset : onset + int(0.02 * FS), 0]
    assert np.sum(before**2) < 1e-3 * np.sum(after**2)  # about 2e-4 measured
    parabolic = so.partial_tracks(sound, peaks="parabolic").to_sound().data[onset - int(0.02 * FS) : onset, 0]
    assert np.sum(parabolic**2) > 0.01 * np.sum(after**2)  # the window center smears the onset back


def test_cropping_only_removes_peaks():
    """Cropped peaks are a subset of the uncropped ones, read the same way;
    around the onset some peaks were cropped."""
    sound = _gated_complex()
    cropped = so.partial_tracks(sound)
    whole = so.partial_tracks(sound, crop=False)
    uncropped = set(zip(whole.time.round(12), whole.freq.round(9), strict=True))
    assert set(zip(cropped.time.round(12), cropped.freq.round(9), strict=True)) <= uncropped
    assert len(whole.time) > len(cropped.time)


def test_time_scale_and_freq_map(complex_tracks):
    _, tracks = complex_tracks
    stretched = tracks.to_sound(time_scale=2.0)
    assert len(stretched) == 2 * tracks.n_samples
    t = np.arange(FS // 2) / FS
    tone = so.partial_tracks(so.Sound(np.cos(2 * np.pi * 300 * t), FS))
    for freq_map in (1.5, lambda f: f + 200):
        moved = tone.to_sound(freq_map=freq_map).data[FS // 10 : -FS // 10, 0]
        spectrum = np.abs(np.fft.rfft(moved * np.hanning(len(moved))))
        peak = np.argmax(spectrum) * FS / len(moved)
        assert peak == pytest.approx(450.0 if freq_map == 1.5 else 500.0, abs=3)
    # moved to Nyquist or above, a partial is silent
    assert np.all(tone.to_sound(freq_map=lambda f: f + FS).data == 0)


def test_select_keeps_rows_and_channels_stay_apart():
    t = np.arange(FS // 2) / FS
    stereo = so.Sound(np.column_stack([np.cos(2 * np.pi * 300 * t), 0.5 * np.cos(2 * np.pi * 1200 * t)]), FS)
    tracks = so.partial_tracks(stereo)
    assert set(tracks.channel) == {0, 1} and tracks.n_partials == 2
    np.testing.assert_allclose(tracks.freq[tracks.channel == 1][5:-5], 1200, atol=0.1)
    played = tracks.to_sound()
    assert played.n_channels == 2
    middle = slice(FS // 10, -FS // 10)
    assert _snr_db(stereo.data[middle], played.data[middle]) > 40
    left_only = tracks.select(tracks.channel == 0).to_sound()
    assert np.all(left_only.data[:, 1] == 0)
    np.testing.assert_allclose(left_only.data[:, 0], played.data[:, 0])


def test_silence_gives_no_partials_and_a_short_sound_is_tracked():
    silence = so.partial_tracks(so.Sound(np.zeros(FS // 4), FS))
    assert silence.n_partials == 0 and len(silence.time) == 0
    assert np.all(silence.to_sound().data == 0) and len(silence.to_sound()) == FS // 4
    # 100 samples, less than half of the 480-sample window
    short = so.partial_tracks(so.Sound(np.cos(2 * np.pi * 1000 * np.arange(100) / FS), FS))
    assert short.n_partials > 0 and np.all(short.time < 100 / FS + short.hop)
    assert len(short.to_sound()) == 100


def test_arguments_are_checked():
    sound = so.Sound(np.cos(np.arange(FS // 4)), FS)
    with pytest.raises(ValueError, match="reassigned"):
        so.partial_tracks(sound, peaks="quadratic")
    with pytest.raises(ValueError, match="kaiser"):
        so.partial_tracks(sound, window="hamming")


def test_plot_draws_one_segment_per_pair_of_breakpoints(complex_tracks):
    import matplotlib

    matplotlib.use("Agg")
    _, tracks = complex_tracks
    ax = tracks.plot()
    assert len(ax.collections[0].get_segments()) == len(tracks.time) - tracks.n_partials
    assert ax.get_ylabel() == "Frequency [Hz]"
