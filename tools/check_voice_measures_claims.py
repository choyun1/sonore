"""Numerical checks for the claims in docs/design/views/voice-measures.md.

A prototype of the proposed voice measures, written out here from their
published definitions so the numbers in the design document can be
reproduced; it is not library code. It uses ``so.f0_track`` to find the
voiced stretches and the approximate period, because the proposal builds on
it, and nothing else from sonore except ``so.Sound``.

- Period marks by waveform matching (the method Titze & Liang, 1993, found
  most precise): from a mark, the next one is the shift, near the tracked
  period, at which one period of the waveform best matches the period
  before it, refined between samples by a parabola.
- Jitter and shimmer from the marks, as the Praat manual defines them
  (pages "Voice 2. Jitter" and "Voice 3. Shimmer").
- HNR from the F0 tracker's periodicity score r, as 10 log10(r / (1 - r))
  (Boersma, 1993).
- CPP as on the "What is a voice" gallery page (Hillenbrand, Cleveland &
  Erickson, 1994), and smoothed over time and quefrency (Hillenbrand &
  Houde, 1996).

Praat, through parselmouth, is the external check for each measure. It is a
development-time dependency only, as in tools/crosscheck_cepstrum.py:

    pip install praat-parselmouth
    python tools/check_voice_measures_claims.py [path/to/fda_eval]

With the path to the FDA database (the folder holding rl/ and sb/; see
tools/check_f0_fda.py), the period marks are also compared with marks taken
from the laryngograph. Takes about two minutes without it.

Each line prints the claim number and the number that supports it.
"""

import sys
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import lfilter, resample_poly

import sonore as so

FS = 20000.0
RNG = np.random.default_rng(1)

# Vowel /a/ formants and bandwidths [Hz], as in tools/check_glottal_source_claims.py.
FORMANTS = [(730, 60), (1090, 100), (2440, 120), (3400, 175), (4500, 250)]

# Praat's defaults for the voice report: period floor and ceiling [s], the
# largest ratio of neighboring periods, and of neighboring amplitudes.
PERIOD_FLOOR, PERIOD_CEILING, PERIOD_FACTOR, AMPLITUDE_FACTOR = 0.0001, 0.02, 1.3, 1.6


def report(claim, text, value):
    print(f"{claim:4s} {text:<88s} {value:.4g}")


# ------------------------------------------------------------ test voices
def lf_flow_derivative(t_sample, period_starts, rd=1.0, oversample=4):
    """An LF flow derivative whose cycle i starts at period_starts[i]. Each
    cycle's amplitude is given by the caller multiplying afterwards; here
    every cycle has Ee = 1. Evaluated at oversample x the rate and
    decimated, so that the closure does not alias much."""
    fine_rate = FS * oversample
    fine_t = np.arange(int(t_sample * fine_rate)) / fine_rate
    cycle = np.searchsorted(period_starts, fine_t, side="right") - 1
    inside = (cycle >= 0) & (cycle < len(period_starts) - 1)
    out = np.zeros(len(fine_t))
    index = cycle[inside]
    length = period_starts[index + 1] - period_starts[index]
    phase = (fine_t[inside] - period_starts[index]) / length
    out[inside] = so.lf_pulse(phase, rd)
    return out, cycle, inside


def vowel(periods, amplitudes, rd=1.0, noise_db=None, lead=0.05):
    """A sustained /a/ whose glottal cycles have the given lengths [s] and
    peak excitations, through five formant resonators, at FS. With noise_db,
    white noise is added at that level relative to the vowel's power."""
    starts = lead + np.concatenate([[0.0], np.cumsum(periods)])
    duration = starts[-1] + lead
    fine, cycle, inside = lf_flow_derivative(duration, starts, rd)
    gain = np.zeros(len(fine))
    gain[inside] = np.asarray(amplitudes)[cycle[inside]]
    source = resample_poly(fine * gain, 1, 4)
    x = source
    for freq, bandwidth in FORMANTS:
        radius = np.exp(-np.pi * bandwidth / FS)
        theta = 2 * np.pi * freq / FS
        a = [1, -2 * radius * np.cos(theta), radius**2]
        x = lfilter([sum(a)], a, x)
    if noise_db is not None:
        x = x + RNG.standard_normal(len(x)) * np.sqrt(np.mean(x**2) * 10 ** (noise_db / 10))
    return x / np.max(np.abs(x)), starts


def closure_phase(rd=1.0):
    """The LF pulse's main excitation te, as a fraction of the period: where
    the flow derivative reaches its negative peak."""
    phase = np.linspace(0, 1, 200001)[:-1]
    return phase[np.argmin(so.lf_pulse(phase, rd))]


def closure_periods(starts, rd=1.0):
    """Intervals between the main excitations of consecutive cycles [s]. A
    cycle stretched to length T_i has its excitation at start_i + te T_i, so
    these are (1 - te) T_i + te T_(i+1), not the T_i put in: what a mark on
    the waveform, or a laryngograph, can see."""
    lengths = np.diff(starts)
    return np.diff(starts[:-1] + closure_phase(rd) * lengths)


def perturbed_cycles(n, f0, jitter_sd, shimmer_sd):
    """n cycle lengths and amplitudes: independent Gaussian perturbations with
    the given standard deviations, as fractions of the mean."""
    periods = (1 + jitter_sd * RNG.standard_normal(n)) / f0
    amplitudes = 1 + shimmer_sd * RNG.standard_normal(n)
    return periods, amplitudes


# ------------------------------------------------------------ the measures
def jitter(periods, kind="local"):
    """Praat manual "Voice 2. Jitter", over one run of consecutive periods."""
    periods = np.asarray(periods)
    mean = periods.mean()
    match kind:
        case "local":
            return np.mean(np.abs(np.diff(periods))) / mean
        case "local, absolute":
            return np.mean(np.abs(np.diff(periods)))
        case "rap":
            neighborhood = np.convolve(periods, np.ones(3) / 3, "valid")
            return np.mean(np.abs(periods[1:-1] - neighborhood)) / mean
        case "ppq5":
            neighborhood = np.convolve(periods, np.ones(5) / 5, "valid")
            return np.mean(np.abs(periods[2:-2] - neighborhood)) / mean
        case "ddp":
            return np.mean(np.abs(np.diff(periods, 2))) / mean


def shimmer(amplitudes, kind="local"):
    """Praat manual "Voice 3. Shimmer", over one run of consecutive periods."""
    amplitudes = np.asarray(amplitudes)
    mean = amplitudes.mean()
    match kind:
        case "local":
            return np.mean(np.abs(np.diff(amplitudes))) / mean
        case "local, dB":
            return np.mean(np.abs(20 * np.log10(amplitudes[1:] / amplitudes[:-1])))
        case "apq3" | "apq5" | "apq11":
            width = int(kind[3:])
            neighborhood = np.convolve(amplitudes, np.ones(width) / width, "valid")
            half = width // 2
            return np.mean(np.abs(amplitudes[half:-half] - neighborhood)) / mean
        case "dda":
            return np.mean(np.abs(np.diff(amplitudes, 2))) / mean


def pooled(runs, measure, kind):
    """A measure over several runs of periods, as Praat pools them: every
    neighbor pair that passes the period rules counts once, and the mean
    is over all the periods kept. Here, for the local measures only."""
    differences, values = [], []
    for run in runs:
        run = np.asarray(run)
        if len(run) < 2:
            continue
        differences.append(np.abs(np.diff(run)))
        values.append(run)
    if not differences:
        return np.nan
    return np.mean(np.concatenate(differences)) / np.mean(np.concatenate(values))


def period_runs(marks_list, amplitude_list=None):
    """Split each run of marks into runs of periods that pass Praat's rules:
    period within [floor, ceiling], neighbors within the period factor."""
    runs, amplitude_runs = [], []
    for k, marks in enumerate(marks_list):
        periods = np.diff(marks)
        amplitudes = amplitude_list[k] if amplitude_list is not None else np.ones(len(periods))
        current, current_amplitudes = [], []
        for i, period in enumerate(periods):
            ok = PERIOD_FLOOR <= period <= PERIOD_CEILING
            if ok and current and not (1 / PERIOD_FACTOR <= period / current[-1] <= PERIOD_FACTOR):
                ok = False
            if ok:
                current.append(period)
                current_amplitudes.append(amplitudes[i])
            else:
                if len(current) > 1:
                    runs.append(current)
                    amplitude_runs.append(current_amplitudes)
                current, current_amplitudes = (
                    ([period], [amplitudes[i]]) if PERIOD_FLOOR <= period <= PERIOD_CEILING else ([], [])
                )
        if len(current) > 1:
            runs.append(current)
            amplitude_runs.append(current_amplitudes)
    return runs, amplitude_runs


def voiced_runs(track):
    """(start, end) times of each run of voiced time windows of an F0Track."""
    voiced = track.voiced[0]
    edges = np.diff(np.concatenate([[0], voiced.astype(int), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(track.t[a], track.t[b - 1]) for a, b in zip(starts, ends, strict=True)]


def parabola_peak(values, index):
    """Fractional offset of the vertex of the parabola through values[index - 1 : index + 2]."""
    left, middle, right = values[index - 1], values[index], values[index + 1]
    denominator = left - 2 * middle + right
    return 0.0 if denominator == 0 else 0.5 * (left - right) / denominator


def sample_at(x, positions):
    """x at fractional sample positions, by linear interpolation."""
    return np.interp(positions, np.arange(len(x)), x)


def period_marks(x, fs, track, search=0.2):
    """Marks by waveform matching. In each voiced run, the first mark is the
    largest positive sample in the first tracked period. From a mark at m,
    with T the tracked period there, the next mark is m + L for the shift L
    within (1 +- search) T that maximizes the normalized correlation between
    x[m - T/2, m + T/2) and the same stretch L later, refined by a parabola through the
    correlation at the best integer shift and its neighbors. Each mark is
    the period lengths are the differences of marks, so each is one
    matched shift. Returns one array of marks [s] per run, and the amplitude of each
    period (the largest absolute sample between its marks)."""
    marks_list, amplitude_list = [], []
    f0_at = lambda t: np.interp(t, track.t, np.where(track.voiced[0], track.f0[0], np.nan))  # noqa: E731
    for start, end in voiced_runs(track):
        first_period = fs / f0_at(start)
        if not np.isfinite(first_period):
            continue
        begin = int(start * fs)
        stretch = x[begin : begin + int(first_period)]
        if len(stretch) < 3:
            continue
        mark = float(begin + np.argmax(stretch))
        marks = [mark]
        while True:
            period = fs / f0_at(mark / fs)
            if not np.isfinite(period):
                period = marks[-1] - marks[-2] if len(marks) > 1 else None
            if period is None:
                break
            length = int(round(period))
            lo, hi = int(np.floor((1 - search) * period)), int(np.ceil((1 + search) * period))
            first = mark - period / 2  # the window is centered on the mark
            if (
                first < 0
                or int(mark) + hi + length + 2 >= len(x)
                or (mark + period) / fs > end + 0.5 * period / fs
            ):
                break
            here = sample_at(x, first + np.arange(length))
            shifts = np.arange(lo, hi + 1)
            later = sample_at(x, first + shifts[:, None] + np.arange(length)[None, :])
            norm = np.sqrt(np.sum(here**2) * np.sum(later**2, axis=1))
            correlation = later @ here / np.where(norm > 0, norm, 1)
            best = int(np.argmax(correlation[1:-1])) + 1
            mark = mark + shifts[best] + parabola_peak(correlation, best)
            marks.append(mark)
        if len(marks) < 3:
            continue
        marks = np.array(marks)
        amplitudes = np.array([peak_amplitude(x, a, b) for a, b in zip(marks[:-1], marks[1:], strict=True)])
        marks_list.append(marks / fs)
        amplitude_list.append(amplitudes)
    return marks_list, amplitude_list


def peak_amplitude(x, start, end):
    """The largest |x| over the period from start to end (marks, in samples),
    read over its length centered on its first mark, so that a peak on the
    next mark is not counted twice; refined between samples by a parabola
    through the largest sample and its neighbors."""
    half = (end - start) / 2
    lo, hi = max(int(np.ceil(start - half)), 0), int(np.ceil(start + half))
    magnitude = np.abs(x[lo:hi])
    best = int(np.argmax(magnitude))
    if 0 < best < len(magnitude) - 1:
        left, middle, right = magnitude[best - 1 : best + 2]
        denominator = left - 2 * middle + right
        if denominator < 0:
            return middle - 0.125 * (left - right) ** 2 / denominator
    return magnitude[best]


def rms_amplitude(x, start, end):
    """The RMS of x over the period from start to end (in samples), over its
    length centered on its first mark, as in peak_amplitude."""
    half = (end - start) / 2
    return np.sqrt(np.mean(x[max(int(np.ceil(start - half)), 0) : int(np.ceil(start + half))] ** 2))


def hnr_from_score(track):
    """Boersma's (1993) HNR from the periodicity score r of each voiced time
    window: 10 log10(r / (1 - r)) dB."""
    score = track.score[0][track.voiced[0]]
    score = np.clip(score, 1e-6, 1 - 1e-6)
    return 10 * np.log10(score / (1 - score))


def cpp(x, fs, track=None, smoothed=False, win=0.040, hop=0.005, f_lo=60.0, f_hi=330.0):
    """Cepstral peak prominence [dB] per time window: the cepstrum of the log
    power spectrum in dB (10 log10 |c|^2), the straight line fitted to it by
    least squares from 1 ms to the end, and the height of the largest peak
    between 1/f_hi and 1/f_lo above that line. With smoothed, the cepstra are
    first averaged over 20 ms of time windows and over 0.5 ms of quefrency
    (the smoothing Praat's CPPS defaults to; Hillenbrand & Houde, 1996,
    smoothed in the same two directions). Returned for the time windows
    voiced in the track (all of them without a track)."""
    length = int(round(win * fs))
    step = int(round(hop * fs))
    n_fft = 1 << int(np.ceil(np.log2(length)))
    window = np.hanning(length)
    starts = np.arange(0, len(x) - length, step)
    frames = np.stack([x[s : s + length] * window for s in starts])
    power = np.abs(np.fft.rfft(frames, n_fft, axis=1)) ** 2
    cepstrum = np.fft.irfft(np.log(power + 1e-20), n_fft, axis=1)[:, : n_fft // 2]
    cepstrum_db = 10 * np.log10(cepstrum**2 + 1e-30)
    quefrency = np.arange(n_fft // 2) / fs
    if smoothed:
        time_width = max(int(round(0.020 / hop)), 1)
        quefrency_width = max(int(round(0.0005 * fs)), 1)
        cepstrum_db = lfilter(np.ones(time_width) / time_width, 1, cepstrum_db, axis=0)
        kernel = np.ones(quefrency_width) / quefrency_width
        cepstrum_db = np.apply_along_axis(lambda row: np.convolve(row, kernel, "same"), 1, cepstrum_db)
    trend_range = quefrency >= 0.001
    pitch_range = (quefrency >= 1 / f_hi) & (quefrency <= 1 / f_lo)
    coefficients = np.polyfit(quefrency[trend_range], cepstrum_db[:, trend_range].T, 1)
    peak = np.argmax(np.where(pitch_range[None, :], cepstrum_db, -np.inf), axis=1)
    rows = np.arange(len(starts))
    prominence = cepstrum_db[rows, peak] - (coefficients[0] * quefrency[peak] + coefficients[1])
    if track is None:
        return prominence
    centers = (starts + length / 2) / fs
    voiced = np.interp(centers, track.t, track.voiced[0].astype(float)) > 0.5
    return prominence[voiced]


# ------------------------------------------------------------ Praat
def praat_report(x, fs, f_lo=60.0, f_hi=500.0):
    sound = parselmouth.Sound(x, fs)
    points = call(sound, "To PointProcess (periodic, cc)", f_lo, f_hi)
    out = {}
    for kind in ("local", "local, absolute", "rap", "ppq5", "ddp"):
        out[f"jitter {kind}"] = call(
            points, f"Get jitter ({kind})", 0, 0, PERIOD_FLOOR, PERIOD_CEILING, PERIOD_FACTOR
        )
    for kind in ("local", "local_dB", "apq3", "apq5", "apq11", "dda"):
        out[f"shimmer {kind}"] = call(
            [sound, points],
            f"Get shimmer ({kind})",
            0,
            0,
            PERIOD_FLOOR,
            PERIOD_CEILING,
            PERIOD_FACTOR,
            AMPLITUDE_FACTOR,
        )
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, f_lo, 0.1, 1.0)
    out["hnr"] = call(harmonicity, "Get mean", 0, 0)
    cepstrogram = call(sound, "To PowerCepstrogram", f_lo, 0.002, 5000, 50)
    out["cpps"] = call(
        cepstrogram,
        "Get CPPS",
        False,
        0.02,
        0.0005,
        f_lo,
        330,
        0.05,
        "parabolic",
        0.001,
        0.0,
        "Straight",
        "Robust",
    )
    out["n_points"] = call(points, "Get number of points")
    out["points"] = np.array([call(points, "Get time from index", i + 1) for i in range(out["n_points"])])
    return out


def ours(x, fs):
    track = so.f0_track(so.Sound(x, fs))
    marks, amplitudes = period_marks(x, fs, track)
    runs, amplitude_runs = period_runs(marks, amplitudes)
    out = {
        "jitter local": pooled(runs, "jitter", "local"),
        "shimmer local": pooled(amplitude_runs, "shimmer", "local"),
    }
    rms = [
        np.array([rms_amplitude(x, a * fs, b * fs) for a, b in zip(m[:-1], m[1:], strict=True)])
        for m in marks
    ]
    out["shimmer local, rms"] = pooled(period_runs(marks, rms)[1], "shimmer", "local")
    longest = max(runs, key=len) if runs else []
    longest_amplitudes = amplitude_runs[runs.index(longest)] if runs else []
    for kind in ("rap", "ppq5", "ddp"):
        out[f"jitter {kind}"] = jitter(longest, kind) if len(longest) > 5 else np.nan
    for kind in ("local, dB", "apq3", "apq5", "apq11", "dda"):
        out[f"shimmer {kind}"] = shimmer(longest_amplitudes, kind) if len(longest_amplitudes) > 11 else np.nan
    out["hnr"] = np.mean(hnr_from_score(track)) if track.voiced[0].any() else np.nan
    out["cpp"] = np.median(cpp(x, fs, track))
    out["cpps"] = np.mean(cpp(x, fs, track, smoothed=True))
    out["marks"] = np.concatenate(marks) if marks else np.array([])
    out["track"] = track
    return out


# ============================================================ claims
if __name__ == "__main__":
    # ---------------------------------------------------- C1: synthetic jitter and shimmer
    print("Sustained /a/, LF source (Rd 1), 2 s, five formant resonators, 20 kHz; 5 voices per setting.")
    print("True values are computed from the cycle lengths and peak excitations put in.")
    library_difference = 0.0
    for f0 in (110.0, 220.0):
        for jitter_sd, shimmer_sd in ((0.0, 0.0), (0.005, 0.03), (0.01, 0.05), (0.02, 0.10)):
            truths, mine, praat, library = [], [], [], []
            for _ in range(5):
                n = int(2.0 * f0)
                periods, amplitudes = perturbed_cycles(n, f0, jitter_sd, shimmer_sd)
                x, starts = vowel(periods, amplitudes)
                truths.append((jitter(closure_periods(starts)), shimmer(amplitudes)))
                result = ours(x, FS)
                mine.append((result["jitter local"], result["shimmer local"], result["shimmer local, rms"]))
                library_marks = so.period_marks(so.Sound(x, FS), result["track"])
                library.append(library_marks.jitter()[0])
                reference = praat_report(x, FS)
                praat.append((reference["jitter local"], reference["shimmer local"]))
            library_difference = max(
                library_difference, np.max(np.abs(np.array(library) - np.array(mine)[:, 0]))
            )
            truths, mine, praat = (100 * np.array(a) for a in (truths, mine, praat))
            label = f"F0 {f0:.0f} Hz, jitter sd {100 * jitter_sd:.1f}%, shimmer sd {100 * shimmer_sd:.0f}%"
            report("C1", f"{label}: true local jitter %", truths[:, 0].mean())
            report("C1", f"{label}:   prototype local jitter %", mine[:, 0].mean())
            report("C1", f"{label}:   Praat local jitter %", praat[:, 0].mean())
            report("C1", f"{label}: true local shimmer %", truths[:, 1].mean())
            report("C1", f"{label}:   prototype local shimmer %, peak amplitude", mine[:, 1].mean())
            report("C1", f"{label}:   prototype local shimmer %, RMS amplitude", mine[:, 2].mean())
            report("C1", f"{label}:   Praat local shimmer %", praat[:, 1].mean())

    report("C1", "largest |so.period_marks jitter - prototype jitter| over these voices", library_difference)

    # ---------------------------------------------------- C2: jitter in noise
    print()
    for noise_db in (-30, -20, -10):
        truths, mine, praat = [], [], []
        for _ in range(5):
            periods, amplitudes = perturbed_cycles(240, 120.0, 0.01, 0.05)
            x, starts = vowel(periods, amplitudes, noise_db=noise_db)
            truths.append((jitter(closure_periods(starts)), shimmer(amplitudes)))
            result = ours(x, FS)
            mine.append((result["jitter local"], result["shimmer local"], result["shimmer local, rms"]))
            reference = praat_report(x, FS)
            praat.append((reference["jitter local"], reference["shimmer local"]))
        truths, mine, praat = (100 * np.array(a) for a in (truths, mine, praat))
        label = f"F0 120 Hz, jitter sd 1%, shimmer 5%, white noise {noise_db} dB re vowel"
        report("C2", f"{label}: true local jitter %", truths[:, 0].mean())
        report("C2", f"{label}:   prototype / Praat", np.nan)
        print(f"       {mine[:, 0].mean():.3f} / {praat[:, 0].mean():.3f}")
        report("C2", f"{label}: true local shimmer %", truths[:, 1].mean())
        report("C2", f"{label}:   prototype peak / prototype RMS / Praat", np.nan)
        print(f"       {mine[:, 1].mean():.2f} / {mine[:, 2].mean():.2f} / {praat[:, 1].mean():.2f}")

    # ---------------------------------------------------- C3: HNR
    print()
    print("HNR [dB] of a steady 150 Hz vowel (no jitter) plus white noise at a set HNR (power ratio):")
    for hnr_true in (0, 5, 10, 20, 30):
        periods = np.full(300, 1 / 150.0)
        x, _ = vowel(periods, np.ones(300), noise_db=-hnr_true)
        result = ours(x, FS)
        reference = praat_report(x, FS)
        report("C3", f"set {hnr_true:2d} dB: prototype (score), mean over voiced windows", result["hnr"])
        report("C3", f"set {hnr_true:2d} dB:   Praat (cc), mean", reference["hnr"])
        report(
            "C3",
            f"set {hnr_true:2d} dB:   share of time windows the tracker voices",
            result["track"].voiced[0].mean(),
        )

    print()
    print("HNR [dB] of a 150 Hz vowel with jitter and no noise (three voices per setting):")
    for jitter_sd in (0.0025, 0.005, 0.01, 0.02):
        mine, praat = [], []
        for _ in range(3):
            periods, _ = perturbed_cycles(300, 150.0, jitter_sd, 0.0)
            x, _ = vowel(periods, np.ones(300))
            mine.append(ours(x, FS)["hnr"])
            praat.append(praat_report(x, FS)["hnr"])
        report("C3", f"jitter sd {100 * jitter_sd:.2f}%: prototype (score), mean HNR", np.mean(mine))
        report("C3", f"jitter sd {100 * jitter_sd:.2f}%:   Praat (cc), mean HNR", np.mean(praat))

    # ---------------------------------------------------- C4: CPP
    print()
    print("CPP [dB] vs noise, steady 150 Hz vowel; prototype CPP (median), prototype CPPS, Praat CPPS:")
    for hnr_true in (0, 5, 10, 20, 30):
        x, _ = vowel(np.full(300, 1 / 150.0), np.ones(300), noise_db=-hnr_true)
        result = {"cpp": np.median(cpp(x, FS)), "cpps": np.mean(cpp(x, FS, smoothed=True))}
        cepstrum = so.Cepstrum(so.STFT(so.Sound(x, FS), win_dur=0.040, hop_dur=0.005))
        library = cepstrum.peak_prominence(smooth_time=0.02, smooth_quefrency=0.0005)
        reference = praat_report(x, FS)
        report("C4", f"HNR {hnr_true:2d} dB: prototype CPP, median over time windows", result["cpp"])
        report("C4", f"HNR {hnr_true:2d} dB:   prototype CPPS, mean", result["cpps"])
        report("C4", f"HNR {hnr_true:2d} dB:   Praat CPPS", reference["cpps"])
        report(
            "C4",
            f"HNR {hnr_true:2d} dB:   so.Cepstrum.peak_prominence CPPS (centered smoothing), mean",
            np.nanmean(library),
        )

    # ---------------------------------------------------- C8: jitter across F0
    # C1 measured two pitches only. The same vowels with 1% jitter, no shimmer
    # and no noise, swept over F0, show how far the reading of so.period_marks,
    # and Praat's, strays from the closure-to-closure jitter as the pitch moves.
    # Its own generator, so the numbers above do not depend on this one.
    print()
    print(
        "Local jitter read / true (closure-to-closure), jitter sd 1%, no shimmer or noise, 5 voices per F0:"
    )
    RNG = np.random.default_rng(6)
    for f0 in np.arange(90.0, 251.0, 10.0):
        library_ratios, praat_ratios = [], []
        for _ in range(5):
            periods, amplitudes = perturbed_cycles(int(2.0 * f0), f0, 0.01, 0.0)
            x, starts = vowel(periods, amplitudes)
            true_jitter = jitter(closure_periods(starts))
            sound = so.Sound(x, FS)
            library_ratios.append(so.period_marks(sound, so.f0_track(sound)).jitter()[0] / true_jitter)
            praat_ratios.append(praat_report(x, FS)["jitter local"] / true_jitter)
        report(
            "C8",
            f"F0 {f0:.0f} Hz: so.period_marks / true, median (smallest, largest)",
            np.median(library_ratios),
        )
        print(f"       ({min(library_ratios):.2f}, {max(library_ratios):.2f})")
        report("C8", f"F0 {f0:.0f} Hz:   Praat / true, median (smallest, largest)", np.median(praat_ratios))
        print(f"       ({min(praat_ratios):.2f}, {max(praat_ratios):.2f})")

    if len(sys.argv) < 2:
        sys.exit()

    # ---------------------------------------------------- C5: FDA, marks vs laryngograph
    sys.path.insert(0, str(Path(__file__).parent))
    from check_f0_fda import read_fx

    root = Path(sys.argv[1])
    print()
    for speaker in ("rl", "sb"):
        period_errors, mine_runs_j, egg_runs_j, praat_runs_j, gross, matched_total = [], [], [], [], 0, 0
        speaker_jitter = {"mine": [], "egg": [], "praat": [], "fx": []}
        same_cycles = {"mine": [], "egg": [], "mean": []}
        for fx in sorted((root / speaker).glob("*.fx")):
            x = np.fromfile(fx.with_suffix(".sig"), ">i2").astype(float) / 32768
            # Laryngograph marks. The .fx points are period midpoints, each 1/f after the mark
            # before, so they give whole-sample marks; each is moved to the largest rise of the
            # laryngograph signal (the closure, where vocal-fold contact grows fastest) within
            # 0.5 ms of 0.5 ms before it (where those rises sit, measured on rl001 and sb001),
            # refined by a parabola. The time between the two is the same in every cycle, so it
            # does not change a period.
            larynx_rise = np.diff(np.fromfile(fx.with_suffix(".lar"), ">i2").astype(float))
            egg_runs, fx_runs = [], []
            for segment in read_fx(fx):
                periods = 1 / segment[:, 1]
                marks = segment[:, 0] - periods / 2
                marks = np.concatenate([marks, [marks[-1] + periods[-1]]])
                fx_runs.append(marks)
                refined = []
                for mark in marks:
                    center = int(round(mark * FS)) - 10
                    lo = max(center - 10, 1)
                    peak = lo + int(np.argmax(larynx_rise[lo : center + 11]))
                    refined.append((peak + 0.5 + parabola_peak(larynx_rise, peak)) / FS)
                egg_runs.append(np.array(refined))
            fx_period_runs, _ = period_runs(fx_runs)
            speaker_jitter["fx"].append(pooled(fx_period_runs, "jitter", "local"))
            result = ours(x, FS)
            praat = praat_report(x, FS)
            egg_marks = np.concatenate(egg_runs)
            egg_period_runs, _ = period_runs(egg_runs)
            speaker_jitter["egg"].append(pooled(egg_period_runs, "jitter", "local"))
            speaker_jitter["mine"].append(result["jitter local"])
            speaker_jitter["praat"].append(praat["jitter local"])
            # Match periods: a prototype period [a, b) to the laryngograph period whose start is
            # nearest a minus the sentence's median offset.
            mine_marks = result["marks"]
            if len(mine_marks) < 3:
                continue
            nearest = np.searchsorted(egg_marks, mine_marks).clip(1, len(egg_marks) - 1)
            nearest -= np.abs(egg_marks[nearest - 1] - mine_marks) < np.abs(egg_marks[nearest] - mine_marks)
            offset = np.median(mine_marks - egg_marks[nearest])
            shifted = mine_marks - offset
            nearest = np.searchsorted(egg_marks, shifted).clip(1, len(egg_marks) - 1)
            nearest -= np.abs(egg_marks[nearest - 1] - shifted) < np.abs(egg_marks[nearest] - shifted)
            mine_periods = np.diff(mine_marks)
            egg_periods = np.diff(egg_marks)[np.minimum(nearest[:-1], len(egg_marks) - 2)]
            consecutive = (np.diff(nearest) == 1) & (mine_periods < 0.02)
            relative = mine_periods[consecutive] / egg_periods[consecutive] - 1
            # The same cycles, both ways: neighbor differences only where both periods of a pair are matched.
            pair = (
                consecutive[1:] & consecutive[:-1] & (np.abs(mine_periods[1:] / mine_periods[:-1] - 1) < 0.3)
            )
            same_cycles["mine"].append(np.abs(np.diff(mine_periods))[pair])
            same_cycles["egg"].append(np.abs(np.diff(egg_periods))[pair])
            same_cycles["mean"].append(egg_periods[1:][pair])
            gross += np.sum(np.abs(relative) > 0.2)
            matched_total += len(relative)
            period_errors.append(np.abs(relative[np.abs(relative) <= 0.2]))
        period_errors = np.concatenate(period_errors)
        mean_period = np.mean(np.concatenate(same_cycles["mean"]))
        name = {"rl": "male rl", "sb": "female sb"}[speaker]
        for key, label in (("egg", "laryngograph"), ("mine", "prototype")):
            report(
                "C5",
                f"FDA {name}: local jitter % on the same matched cycles, {label}",
                100 * np.mean(np.concatenate(same_cycles[key])) / mean_period,
            )
        name = {"rl": "male rl", "sb": "female sb"}[speaker]
        report(
            "C5", f"FDA {name}: prototype periods matched to consecutive laryngograph marks", matched_total
        )
        report("C5", f"FDA {name}:   share more than 20% off", gross / matched_total)
        report(
            "C5",
            f"FDA {name}:   median |period error| % of the laryngograph period (rest)",
            100 * np.median(period_errors),
        )
        report(
            "C5", f"FDA {name}:   90th percentile |period error| %", 100 * np.percentile(period_errors, 90)
        )
        for key, label in (
            ("fx", "laryngograph, .fx whole-sample marks"),
            ("egg", "laryngograph, refined marks"),
            ("mine", "prototype"),
            ("praat", "Praat"),
        ):
            report(
                "C5",
                f"FDA {name}: median over 50 sentences of local jitter %, {label}",
                100 * np.nanmedian(speaker_jitter[key]),
            )
        mine_j, egg_j = np.array(speaker_jitter["mine"]), np.array(speaker_jitter["egg"])
        praat_j = np.array(speaker_jitter["praat"], dtype=float)
        ok = np.isfinite(mine_j) & np.isfinite(egg_j) & np.isfinite(praat_j)
        report(
            "C5",
            f"FDA {name}: correlation over sentences, prototype vs laryngograph jitter",
            np.corrcoef(mine_j[ok], egg_j[ok])[0, 1],
        )
        report(
            "C5",
            f"FDA {name}: correlation over sentences, Praat vs laryngograph jitter",
            np.corrcoef(praat_j[ok], egg_j[ok])[0, 1],
        )
