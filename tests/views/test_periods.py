"""Period marks, jitter and shimmer (docs/design/views/voice-measures.md).

The true jitter of a synthetic voice is that of the times between its
glottal closures: a cycle stretched to its own length has its closure partway
through, so the time between closures mixes two neighboring cycle lengths
(voice-measures.md, "Test sounds and settings")."""

import numpy as np
import pytest
from scipy.signal import lfilter, resample_poly

import sonore as so

FS = 20000.0
FORMANTS = [(730, 60), (1090, 100), (2440, 120), (3400, 175), (4500, 250)]
OVERSAMPLE = 4


def closure_phase(rd=1.0):
    phase = np.linspace(0, 1, 20001)[:-1]
    return phase[np.argmin(so.lf_pulse(phase, rd))]


def sustained_vowel(periods, amplitudes=None, lead=0.05):
    """An /a/ made cycle by cycle from LF pulses (Rd 1), each cycle stretched to
    its own length and scaled by its own amplitude, made at four times the rate
    and decimated so the closure does not alias. Returns the sound and the
    times between its glottal closures."""
    amplitudes = np.ones(len(periods)) if amplitudes is None else np.asarray(amplitudes)
    starts = lead + np.concatenate([[0.0], np.cumsum(periods)])
    fine_t = np.arange(int((starts[-1] + lead) * FS * OVERSAMPLE)) / (FS * OVERSAMPLE)
    cycle = np.searchsorted(starts, fine_t, side="right") - 1
    inside = (cycle >= 0) & (cycle < len(periods))
    index = cycle[inside]
    source = np.zeros(len(fine_t))
    source[inside] = amplitudes[index] * so.lf_pulse((fine_t[inside] - starts[index]) / periods[index], 1.0)
    x = resample_poly(source, 1, OVERSAMPLE)
    for freq, bandwidth in FORMANTS:
        radius = np.exp(-np.pi * bandwidth / FS)
        a = [1, -2 * radius * np.cos(2 * np.pi * freq / FS), radius**2]
        x = lfilter([sum(a)], a, x)
    closures = starts[:-1] + closure_phase() * np.asarray(periods)
    return so.Sound(x / np.max(np.abs(x)), FS), np.diff(closures)


def local_jitter(periods):
    return np.mean(np.abs(np.diff(periods))) / np.mean(periods)


def marks_of(sound):
    return so.period_marks(sound, so.f0_track(sound))


@pytest.mark.parametrize("jitter_sd", [0.005, 0.01, 0.02])
def test_jitter_of_a_sustained_vowel_is_that_of_its_closures(jitter_sd):
    # Measured within 3% at 110 Hz for these settings (voice-measures.md, C1).
    rng = np.random.default_rng(int(jitter_sd * 1000))
    periods = (1 + jitter_sd * rng.standard_normal(220)) / 110.0
    sound, closure_periods = sustained_vowel(periods)
    measured = marks_of(sound).jitter()[0]
    assert measured == pytest.approx(local_jitter(closure_periods), rel=0.05)


def test_a_voice_without_jitter_reads_almost_none():
    sound, _ = sustained_vowel(np.full(220, 1 / 110.0))
    marks = marks_of(sound)
    assert marks.jitter()[0] < 1e-4
    # One mark per cycle in the long stretch (it may stop a cycle or two from
    # either end; the tracker can also voice a lone time window in the decay).
    longest = max(marks.periods(), key=len)
    assert 214 <= len(longest) <= 221
    # The onset and the decay are not yet periodic and move the first periods by up to 0.3%.
    assert np.median(longest) == pytest.approx(1 / 110.0, rel=1e-5)
    assert np.allclose(longest, 1 / 110.0, rtol=1e-2)


def click_train(gains, period=160, fs=16000.0):
    """Identical short Hann clicks one period apart, each scaled by its gain:
    nothing rings into the next period, so a period's peak is its gain."""
    click = np.hanning(9)
    x = np.zeros(period * (len(gains) + 2))
    for number, gain in enumerate(gains):
        start = period * (number + 1)
        x[start : start + 9] += gain * click
    return so.Sound(x, fs)


@pytest.mark.parametrize("cut", [0.0, 0.002, 0.004, 0.006, 0.008])
def test_a_sound_voiced_from_its_first_sample_is_marked(cut):
    # A sustained vowel trimmed to start mid-vowel: the first mark is looked
    # for where its centered window fits, so the stretch is marked wherever
    # in the cycle the cut falls. Before, half of such cuts lost the stretch.
    sound, _ = sustained_vowel(np.full(60, 1 / 110.0))
    trimmed = sound[0.1 + cut : 0.5]
    marks = marks_of(trimmed)
    assert len(marks.periods()) and len(marks.periods()[0]) > 30
    assert marks.jitter()[0] < 1e-3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jitter_is_read_at_the_same_point_of_each_cycle_from_the_first_sample(seed):
    # Voiced from the first sample and fading in, so the largest sample half
    # a period in is part of the louder second cycle, not its strongest peak.
    # The first mark goes to the first cycle's peak one period on instead:
    # marks elsewhere in the cycle read this jitter low by about a quarter.
    rng = np.random.default_rng(seed)
    periods = (1 + 0.005 * rng.standard_normal(110)) / 110.0
    sound, closure_periods = sustained_vowel(periods, lead=0.0)
    measured = marks_of(sound.ramp(0.02)).jitter()[0]
    assert measured == pytest.approx(local_jitter(closure_periods), rel=0.05)


def test_shimmer_is_exact_where_a_periods_amplitude_is():
    rng = np.random.default_rng(3)
    gains = 1 + 0.05 * rng.standard_normal(200)
    marks = marks_of(click_train(gains))
    peaks = np.concatenate(marks.amplitudes())
    # Every marked period holds exactly one click; match them to the gains by value.
    misfits = [np.abs(peaks - gains[k : k + len(peaks)]).max() for k in range(len(gains) - len(peaks) + 1)]
    offset = int(np.argmin(misfits))
    matched = gains[offset : offset + len(peaks)]
    assert np.allclose(peaks, matched, rtol=1e-9)
    assert marks.shimmer()[0] == pytest.approx(np.mean(np.abs(np.diff(matched))) / np.mean(matched), rel=1e-9)
    db = np.mean(np.abs(20 * np.log10(matched[1:] / matched[:-1])))
    assert marks.shimmer("local, dB")[0] == pytest.approx(db, rel=1e-9)


def table(times, peak=None):
    """A PeriodMarks of one stretch with marks at ``times``."""
    times = np.asarray(times, float)
    peak = np.ones(len(times) - 1) if peak is None else np.asarray(peak, float)
    return so.PeriodMarks(
        channel=np.zeros(len(times), int),
        stretch=np.zeros(len(times), int),
        time=times,
        peak=np.append(peak, np.nan),
        rms=np.append(peak, np.nan),
        n_channels=1,
    )


def test_variants_follow_their_definitions():
    rng = np.random.default_rng(5)
    periods = 0.008 * (1 + 0.01 * rng.standard_normal(60))
    amplitudes = 1 + 0.05 * rng.standard_normal(60)
    marks = table(np.concatenate([[0.0], np.cumsum(periods)]), amplitudes)
    mean = periods.mean()
    assert marks.jitter("local, absolute")[0] == pytest.approx(np.mean(np.abs(np.diff(periods))))
    rap = np.mean(np.abs(periods[1:-1] - (periods[:-2] + periods[1:-1] + periods[2:]) / 3)) / mean
    assert marks.jitter("rap")[0] == pytest.approx(rap)
    ppq5 = np.mean(np.abs(periods[2:-2] - np.convolve(periods, np.ones(5) / 5, "valid"))) / mean
    assert marks.jitter("ppq5")[0] == pytest.approx(ppq5)
    # The Praat manual: DDP is three times RAP, and DDA three times APQ3.
    assert marks.jitter("ddp")[0] == pytest.approx(3 * rap)
    assert marks.shimmer("dda")[0] == pytest.approx(3 * marks.shimmer("apq3")[0])
    apq11 = np.mean(np.abs(amplitudes[5:-5] - np.convolve(amplitudes, np.ones(11) / 11, "valid")))
    assert marks.shimmer("apq11")[0] == pytest.approx(apq11 / amplitudes.mean())


def test_a_period_that_breaks_the_rules_splits_the_run():
    # 8 ms periods with one doubled: the doubled one is more than 1.3 times its
    # neighbors, so it pairs with neither, as in Praat's voice report.
    periods = np.array([0.008, 0.0081, 0.008, 0.016, 0.008, 0.0079, 0.008])
    marks = table(np.concatenate([[0.0], np.cumsum(periods)]))
    kept = [periods[:3], periods[3:4], periods[4:]]
    pairs = np.concatenate([np.abs(np.diff(run)) for run in kept if len(run) > 1])
    expected = pairs.mean() / np.concatenate([run for run in kept if len(run) > 1]).mean()
    assert marks.jitter()[0] == pytest.approx(expected)
    # A ceiling below the doubled period drops it the same way.
    assert marks.jitter(period_ceiling=0.0125)[0] == pytest.approx(expected)


def test_channels_are_marked_separately():
    still, _ = sustained_vowel(np.full(110, 1 / 110.0))
    rng = np.random.default_rng(9)
    shaky, _ = sustained_vowel((1 + 0.02 * rng.standard_normal(110)) / 110.0)
    length = min(len(still), len(shaky))
    both = so.Sound(np.column_stack([still.data[:length, 0], shaky.data[:length, 0]]), FS)
    marks = marks_of(both)
    assert set(np.unique(marks.channel)) == {0, 1}
    jitter = marks.jitter()
    assert jitter.shape == (2,)
    assert jitter[0] < 1e-4 < 0.005 < jitter[1]


def test_too_few_periods_give_nan_and_bad_arguments_raise():
    marks = table([0.0, 0.008])
    assert np.isnan(marks.jitter()[0]) and np.isnan(marks.shimmer("apq11")[0])
    with pytest.raises(ValueError, match="jitter kind"):
        marks.jitter("apq3")
    with pytest.raises(ValueError, match="shimmer kind"):
        marks.shimmer("rap")
    with pytest.raises(ValueError, match="peak"):
        marks.shimmer(amplitude="max")
    with pytest.raises(ValueError, match="period_factor"):
        marks.jitter(period_factor=1.0)
    sound, _ = sustained_vowel(np.full(20, 1 / 110.0))
    stereo = so.Sound(np.column_stack([sound.data[:, 0]] * 2), FS)
    with pytest.raises(ValueError, match="channels"):
        so.period_marks(stereo, so.f0_track(sound))
    with pytest.raises(TypeError, match="F0Track"):
        so.period_marks(sound, None)


def test_silence_has_no_marks():
    silence = so.Sound(np.zeros(8000), 16000.0)
    marks = marks_of(silence)
    assert len(marks.time) == 0
    assert np.isnan(marks.jitter()[0])
    assert "0 marks" in repr(marks)


def test_rms_shimmer_of_a_sustained_vowel_is_near_that_of_its_pulses():
    # Measured within 7% on clean vowels at 110 and 220 Hz (voice-measures.md, C1);
    # the peak reading is higher, since the ringing of earlier cycles adds to some peaks.
    rng = np.random.default_rng(12)
    amplitudes = 1 + 0.05 * rng.standard_normal(220)
    sound, _ = sustained_vowel(np.full(220, 1 / 110.0), amplitudes)
    true_shimmer = np.mean(np.abs(np.diff(amplitudes))) / np.mean(amplitudes)
    marks = marks_of(sound)
    assert marks.shimmer(amplitude="rms")[0] == pytest.approx(true_shimmer, rel=0.1)
    assert marks.shimmer()[0] > marks.shimmer(amplitude="rms")[0]
