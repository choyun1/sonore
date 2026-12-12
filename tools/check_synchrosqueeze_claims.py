"""Numerical checks for the claims in docs/design/views/sharpened-resynthesis.md (C1-C11).

Two routes back to sound from a sharpened time-frequency picture are written
out here from their papers, with NumPy and SciPy only, so these checks share
no code with an implementation that does not exist yet:

- the Fourier-based synchrosqueezing transform (Oberlin, Meignen & Perrier,
  2014, 2015): STFT coefficients moved in frequency only, to the frequency
  reassignment gives them, then summed over frequency to get the sound back;
- partials tracked on spectral peaks and played by an oscillator bank,
  with the peaks' frequencies read by parabolic interpolation (McAulay &
  Quatieri, 1986; Serra & Smith, 1990) or by reassignment, and their times
  by reassignment (Fitz & Haken, 2002).

sonore is not imported. With a path to a WAV file as the only argument, the
partial-tracking numbers (C10-C11) are also printed for that recording; the
design document uses CMU ARCTIC bdl_arctic_a0131.wav (a male talker).

    python tools/check_synchrosqueeze_claims.py [speech.wav]
"""

import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.signal.windows import kaiser

FS = 16000.0
RNG = np.random.default_rng(0)


def report(claim, text, value):
    print(f"{claim:4s} {text:<84s} {value:.4g}")


def snr_db(reference, estimate):
    return 10 * np.log10(np.sum(reference**2) / np.sum((reference - estimate) ** 2))


# ------------------------------------------------------------------ windows
def window_and_derivative(n_win, fs, kind="hann"):
    """A window peaking at its middle sample, its derivative [1/s] and the
    time of each sample from the middle sample [s]. ``kind`` "hann": the
    periodic Hann window, derivative from its formula. "kaiser": a Kaiser
    window with shape 12 (sidelobes about 90 dB down), as in Fitz & Haken's
    Figure 1, its derivative taken through the FFT, as their
    frequency-weighted window is."""
    k = np.arange(n_win)
    tau = (k - n_win // 2) / fs
    match kind:
        case "hann":
            window = 0.5 - 0.5 * np.cos(2 * np.pi * k / n_win)
            derivative = 0.5 * (2 * np.pi / n_win) * np.sin(2 * np.pi * k / n_win) * fs
        case "kaiser":
            window = kaiser(n_win + 1, 12.0)[:-1]
            cycles = np.fft.fftfreq(n_win) * n_win
            derivative = np.real(np.fft.ifft(np.fft.fft(window) * 2j * np.pi * cycles / n_win)) * fs
    return window, derivative, tau


def stft_columns(x, n_win, n_fft, hop, window_values, centers=None):
    """One-sided STFT with one column per window center (every ``hop``
    samples from 0), phase referenced to the window's middle sample. The
    signal is zero outside its samples."""
    half = n_win // 2
    padded = np.concatenate([np.zeros(half), x, np.zeros(n_win)])
    if centers is None:
        centers = np.arange(0, len(x), hop)
    segments = np.lib.stride_tricks.sliding_window_view(padded, n_win)[centers] * window_values
    # put the middle sample at index 0, so phase is referenced to it
    buffer = np.zeros((len(centers), n_fft))
    buffer[:, : n_win - half] = segments[:, half:]
    buffer[:, n_fft - half :] = segments[:, :half]
    return np.fft.rfft(buffer, axis=1)  # (n_windows, n_bins)


def stft_and_reassignment(x, n_win, n_fft, hop, fs, centers=None, window_kind="hann"):
    window, derivative, tau = window_and_derivative(n_win, fs, window_kind)
    X = stft_columns(x, n_win, n_fft, hop, window, centers)
    X_dw = stft_columns(x, n_win, n_fft, hop, derivative, centers)
    X_tw = stft_columns(x, n_win, n_fft, hop, tau * window, centers)
    power = np.abs(X) ** 2
    bin_freqs = np.arange(n_fft // 2 + 1) * fs / n_fft
    with np.errstate(divide="ignore", invalid="ignore"):
        f_hat = bin_freqs[None, :] - np.imag(X_dw * X.conj()) / power / (2 * np.pi)
        t_shift = np.real(X_tw * X.conj()) / power
    return X, f_hat, t_shift, window


def bin_weights(n_fft):
    weights = np.full(n_fft // 2 + 1, 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0  # n_fft is even here
    return weights


# ------------------------------------------------------------ synchrosqueezing
def synchrosqueeze(X, f_hat, n_fft, fs, threshold):
    """Move each weighted coefficient to the bin nearest its reassigned
    frequency, in its own column; coefficients at or below ``threshold``
    (absolute) stay where they are."""
    n_windows, n_bins = X.shape
    weighted = X * bin_weights(n_fft)[None, :]
    own_bin = np.broadcast_to(np.arange(n_bins), X.shape)
    destination = np.where(np.isfinite(f_hat), np.round(f_hat / fs * n_fft), own_bin)
    destination = np.clip(destination, 0, n_bins - 1).astype(int)
    destination = np.where(np.abs(X) > threshold, destination, own_bin)
    flat_index = (np.arange(n_windows)[:, None] * n_bins + destination).ravel()
    squeezed = np.zeros(n_windows * n_bins, complex)
    np.add.at(squeezed, flat_index, weighted.ravel())
    return squeezed.reshape(n_windows, n_bins)


def column_sum(coefficients, window, n_fft):
    """The sample at each window center: the sum over all bins, divided by
    n_fft times the window's middle value (Oberlin et al.'s formula (3))."""
    return np.real(coefficients.sum(axis=1)) / (n_fft * window[len(window) // 2])


def bins_for_fraction(coefficients, fraction=0.9):
    """Per column, how many bins hold ``fraction`` of the column's energy."""
    energy = np.sort(np.abs(coefficients) ** 2, axis=1)[:, ::-1]
    cumulative = np.cumsum(energy, axis=1) / energy.sum(axis=1, keepdims=True)
    return np.argmax(cumulative >= fraction, axis=1) + 1


# ---------------------------------------------------------------- test sounds
def two_modes(n, fs):
    """A 500 Hz tone with 3 Hz vibrato of +-40 Hz and a 1200 -> 2000 Hz
    linear chirp at half its amplitude; their instantaneous frequencies."""
    t = np.arange(n) / fs
    vibrato_freq = 500 + 40 * np.sin(2 * np.pi * 3 * t)
    vibrato = np.cos(2 * np.pi * np.cumsum(vibrato_freq) / fs)
    chirp_freq = 1200 + 800 * t / t[-1]
    chirp = 0.5 * np.cos(2 * np.pi * np.cumsum(chirp_freq) / fs)
    return vibrato, chirp, vibrato_freq, chirp_freq


def harmonic_with_onset(fs, f0=200.0, n_harmonics=10, onset=0.3, offset=1.0, duration=1.3):
    """A harmonic complex with 5 Hz vibrato of +-2%, switched on abruptly at
    ``onset`` and off at ``offset``; harmonic h has amplitude 1/h."""
    n = int(duration * fs)
    t = np.arange(n) / fs
    f0_track = f0 * (1 + 0.02 * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(f0_track) / fs
    gate = ((t >= onset) & (t < offset)).astype(float)
    x = sum(np.cos(h * phase) / h for h in range(1, n_harmonics + 1)) * gate
    return x, f0_track, gate


# ---------------------------------------------------------- partial tracking
def find_peaks(X, f_hat, t_shift, centers, n_win, n_fft, fs, window, floor_db, method, crop_s=None):
    """Local maxima of each column's magnitude within ``floor_db`` of the
    loudest cell. Each peak: time [s], frequency [Hz], amplitude, phase
    at that time. ``method`` "parabolic" reads frequency and amplitude from a
    parabola through the dB magnitudes at the peak bin and its neighbors and
    keeps the window center as the time; "reassigned" takes frequency and
    time from reassignment (Fitz & Haken, 2002). With ``crop_s``, a reassigned
    peak whose time correction is larger than ``crop_s`` seconds is dropped:
    Fitz & Haken's "cropping" of off-center components, which they apply at
    the time between window centers (their section 4)."""
    magnitude = np.abs(X)
    floor = magnitude.max() * 10 ** (floor_db / 20)
    amplitude_scale = 2 / window.sum()  # a cosine of amplitude a peaks at a * sum(w) / 2
    peaks_per_window = []
    for column in range(X.shape[0]):
        mag = magnitude[column]
        is_peak = (mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:]) & (mag[1:-1] > floor)
        peaks = []
        for k in np.flatnonzero(is_peak) + 1:
            center_time = centers[column] / fs
            match method:
                case "parabolic":
                    left, middle, right = 20 * np.log10(mag[k - 1 : k + 2])
                    offset = 0.5 * (left - right) / (left - 2 * middle + right)
                    freq = (k + offset) * fs / n_fft
                    amp = 10 ** ((middle - 0.25 * (left - right) * offset) / 20) * amplitude_scale
                    time_ = center_time
                    phase = np.angle(X[column, k])
                case "reassigned":
                    if crop_s is not None and abs(t_shift[column, k]) > crop_s:
                        continue
                    freq = f_hat[column, k]
                    amp = mag[k] * amplitude_scale  # at the bin, not interpolated
                    time_ = center_time + t_shift[column, k]
                    # carry the phase from the window center to the reassigned time
                    phase = np.angle(X[column, k]) + 2 * np.pi * freq * t_shift[column, k]
            peaks.append((time_, freq, amp, phase))
        peaks_per_window.append(peaks)
    return peaks_per_window


def link_peaks(peaks_per_window, max_jump_hz):
    """Greedy nearest-frequency linking across successive time windows
    (McAulay & Quatieri, 1986): each live partial takes the closest unclaimed
    peak within ``max_jump_hz``, closest pairs first; unclaimed peaks start
    partials; partials that find nothing end."""
    finished, live = [], []
    for peaks in peaks_per_window:
        pairs = sorted(
            (abs(partial[-1][1] - peak[1]), p, q)
            for p, partial in enumerate(live)
            for q, peak in enumerate(peaks)
            if abs(partial[-1][1] - peak[1]) <= max_jump_hz
        )
        used_partials, used_peaks = set(), set()
        for _, p, q in pairs:
            if p in used_partials or q in used_peaks:
                continue
            live[p].append(peaks[q])
            used_partials.add(p)
            used_peaks.add(q)
        finished += [partial for p, partial in enumerate(live) if p not in used_partials]
        live = [partial for p, partial in enumerate(live) if p in used_partials]
        live += [[peak] for q, peak in enumerate(peaks) if q not in used_peaks]
    return finished + live


def synthesize_partials(partials, n, fs, phase_rule, ramp_s, min_breakpoints=2):
    """Oscillator bank. Amplitude is linear between breakpoints. Each partial
    fades in from zero over ``ramp_s`` seconds before its first breakpoint
    and out over ``ramp_s`` after its last, at the frequency of that
    breakpoint: McAulay & Quatieri's birth and death rule, also used by
    Serra & Smith (1990), with ``ramp_s`` one hop. ``phase_rule``
    "integrated": frequency linear between breakpoints, phase its running
    sum from the first breakpoint's phase. "cubic": McAulay & Quatieri's
    cubic phase, which meets each breakpoint's measured phase and frequency
    (as written out in Fitz, 1999, equations 3.9 to 3.11)."""
    out = np.zeros(n)
    for partial in partials:
        if len(partial) < min_breakpoints:
            continue
        times, freqs, amps, phases = (np.array(column) for column in zip(*partial, strict=True))
        if np.any(np.diff(times) <= 0):  # reassigned times can cross; keep them in order
            order = np.argsort(times)
            times, freqs, amps, phases = times[order], freqs[order], amps[order], phases[order]
            keep = np.concatenate([[True], np.diff(times) > 0])
            times, freqs, amps, phases = times[keep], freqs[keep], amps[keep], phases[keep]
            if len(times) < 2:
                continue
        # zero-amplitude breakpoints one ramp before the first and after the last
        times = np.concatenate([[times[0] - ramp_s], times, [times[-1] + ramp_s]])
        freqs = np.concatenate([[freqs[0]], freqs, [freqs[-1]]])
        amps = np.concatenate([[0.0], amps, [0.0]])
        phases = np.concatenate(
            [
                [phases[0] - 2 * np.pi * freqs[0] * ramp_s],
                phases,
                [phases[-1] + 2 * np.pi * freqs[-1] * ramp_s],
            ]
        )
        first = max(int(np.ceil(times[0] * fs)), 0)
        last = min(int(np.floor(times[-1] * fs)), n - 1)
        if last <= first:
            continue
        sample_times = np.arange(first, last + 1) / fs
        amplitude = np.interp(sample_times, times, amps)
        match phase_rule:
            case "integrated":
                freq = np.interp(sample_times, times, freqs)
                phase = phases[0] + 2 * np.pi * (freqs[0] * (sample_times[0] - times[0]))
                phase = phase + 2 * np.pi * np.concatenate([[0], np.cumsum(freq[:-1]) / fs])
            case "cubic":
                phase = np.empty_like(sample_times)
                segment = np.clip(np.searchsorted(times, sample_times, side="right") - 1, 0, len(times) - 2)
                for s in range(len(times) - 1):
                    inside = segment == s
                    if not np.any(inside):
                        continue
                    span = times[s + 1] - times[s]
                    w0, w1 = 2 * np.pi * freqs[s], 2 * np.pi * freqs[s + 1]
                    # unwrap count M: the maximally smooth cubic (Fitz, 1999, equation 3.11)
                    M = np.round(
                        ((phases[s] + w0 * span - phases[s + 1]) + (w1 - w0) * span / 2) / (2 * np.pi)
                    )
                    target = phases[s + 1] + 2 * np.pi * M - phases[s] - w0 * span
                    alpha = 3 / span**2 * target - (w1 - w0) / span
                    beta = -2 / span**3 * target + (w1 - w0) / span**2
                    local = sample_times[inside] - times[s]
                    phase[inside] = phases[s] + w0 * local + alpha * local**2 + beta * local**3
        out[first : last + 1] += amplitude * np.cos(phase)
    return out


# label: (peak reading, window, cropping), as reported in C8-C11
PARTIAL_SETUPS = {
    "parabolic, Hann": ("parabolic", "hann", False),
    "reassigned, Hann": ("reassigned", "hann", False),
    "parabolic, Kaiser": ("parabolic", "kaiser", False),
    "reassigned, Kaiser": ("reassigned", "kaiser", False),
    "reassigned, Kaiser, cropped": ("reassigned", "kaiser", True),
}


def track_and_play(x, fs, *, win_dur, hop_dur, setup, phase_rule, floor_db=-60.0):
    method, window_kind, crop = PARTIAL_SETUPS[setup]
    n_win = 2 * int(round(win_dur * fs / 2))
    hop = int(round(hop_dur * fs))
    n_fft = 2 * n_win
    centers = np.arange(0, len(x), hop)
    X, f_hat, t_shift, window = stft_and_reassignment(x, n_win, n_fft, hop, fs, centers, window_kind)
    crop_s = hop / fs if crop else None
    peaks = find_peaks(X, f_hat, t_shift, centers, n_win, n_fft, fs, window, floor_db, method, crop_s)
    max_jump_hz = fs / n_win  # about half a Hann main lobe
    partials = link_peaks(peaks, max_jump_hz)
    return partials, synthesize_partials(partials, len(x), fs, phase_rule, hop / fs)


# ======================================================================= claims
def main():
    n_win, n_fft = 512, 512  # 32 ms Hann window at 16 kHz
    duration = 1.0
    n = int(duration * FS)
    window, _, _ = window_and_derivative(n_win, FS)

    # C1: the column-sum inverse of the plain STFT, every sample a window center
    noise = RNG.standard_normal(n)
    X, f_hat, _, _ = stft_and_reassignment(noise, n_win, n_fft, 1, FS)
    rebuilt = column_sum(X * bin_weights(n_fft)[None, :], window, n_fft)
    report(
        "C1",
        "STFT at a hop of 1 sample, column sums vs the signal (white noise), max |error|",
        np.abs(rebuilt - noise).max(),
    )

    # C2: squeezing changes no column sum, whatever the threshold
    for threshold_db in (-np.inf, -60.0, -20.0):
        threshold = np.abs(X).max() * 10 ** (threshold_db / 20) if np.isfinite(threshold_db) else -1.0
        squeezed = synchrosqueeze(X, f_hat, n_fft, FS, threshold)
        error = np.abs(column_sum(squeezed, window, n_fft) - noise).max()
        report(
            "C2",
            f"synchrosqueezed, threshold {threshold_db} dB, column sums vs the signal, max |error|",
            error,
        )

    vibrato, chirp, vibrato_freq, chirp_freq = two_modes(n, FS)
    mixture = vibrato + chirp
    X, f_hat, _, _ = stft_and_reassignment(mixture, n_win, n_fft, 1, FS)
    threshold = np.abs(X).max() * 1e-3  # -60 dB
    squeezed = synchrosqueeze(X, f_hat, n_fft, FS, threshold)
    report(
        "C2",
        "synchrosqueezed two-mode mixture, column sums vs the signal, max |error|",
        np.abs(column_sum(squeezed, window, n_fft) - mixture).max(),
    )

    # C3: at a larger hop only the window centers come back
    for hop in (4, 16, 128):
        centers = np.arange(0, n, hop)
        X_hop, f_hop, _, _ = stft_and_reassignment(mixture, n_win, n_fft, hop, FS, centers)
        sums = column_sum(synchrosqueeze(X_hop, f_hop, n_fft, FS, threshold), window, n_fft)
        at_centers = np.abs(sums - mixture[centers]).max()
        interpolated = np.interp(np.arange(n), centers, sums)
        report("C3", f"hop {hop:3d}: max |error| at window centers", at_centers)
        report(
            "C3",
            f"hop {hop:3d}: SNR [dB] with linear interpolation between centers",
            snr_db(mixture, interpolated),
        )

    # C4: concentration. Bins holding 90% of a column's energy, median over columns
    interior = slice(n_win, n - n_win)
    tone = np.cos(2 * np.pi * 1000.3 * np.arange(n) / FS)
    for name, signal in (
        ("steady tone 1000.3 Hz", tone),
        ("vibrato tone", vibrato),
        ("chirp 1200-2000 Hz", chirp / 0.5),
    ):
        X_sig, f_sig, _, _ = stft_and_reassignment(signal, n_win, n_fft, 1, FS)
        squeezed_sig = synchrosqueeze(X_sig, f_sig, n_fft, FS, np.abs(X_sig).max() * 1e-3)
        report(
            "C4",
            f"{name}: STFT bins for 90% of a column's energy (median)",
            np.median(bins_for_fraction(X_sig[interior] * bin_weights(n_fft))),
        )
        report(
            "C4",
            f"{name}: synchrosqueezed bins for 90% (median)",
            np.median(bins_for_fraction(squeezed_sig[interior])),
        )

    # C5: a mode comes back by summing a band around its instantaneous frequency
    bin_hz = FS / n_fft
    bins = np.arange(n_fft // 2 + 1) * bin_hz
    weighted_stft = X * bin_weights(n_fft)[None, :]
    for half_width_bins in (1, 2, 5):
        half_width = half_width_bins * bin_hz
        for name, mode, mode_freq in (("vibrato", vibrato, vibrato_freq), ("chirp", chirp, chirp_freq)):
            band = np.abs(bins[None, :] - mode_freq[:, None]) <= half_width
            from_squeezed = column_sum(np.where(band, squeezed, 0), window, n_fft)
            from_stft = column_sum(np.where(band, weighted_stft, 0), window, n_fft)
            report(
                "C5",
                f"{name}, band +-{half_width:.0f} Hz: SNR [dB] synchrosqueezed / plain STFT",
                snr_db(mode[interior], from_squeezed[interior]),
            )
            report("C5", "   plain STFT, same band", snr_db(mode[interior], from_stft[interior]))
    # a partition of the frequency axis into bands gives the signal back exactly
    edges = np.array([0, 300, 800, 1100, 2500, FS / 2 + 1])
    parts = [
        column_sum(np.where((bins >= lo) & (bins < hi), squeezed, 0), window, n_fft)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    report(
        "C5",
        "five bands partitioning 0-8 kHz, summed modes vs the signal, max |error|",
        np.abs(sum(parts) - mixture).max(),
    )

    # C6: cost of the hop of one sample
    for seconds, fs, win in ((1.0, 16000, 512), (3.0, 16000, 512), (3.0, 44100, 2048)):
        n_bins = win // 2 + 1
        megabytes = n_bins * int(seconds * fs) * 16 / 1e6
        report(
            "C6", f"{seconds:.0f} s at {fs} Hz, {win}-sample window: complex128 coefficients [MB]", megabytes
        )
    start = time.perf_counter()
    X_t, f_t, _, _ = stft_and_reassignment(noise, n_win, n_fft, 1, FS)
    synchrosqueeze(X_t, f_t, n_fft, FS, np.abs(X_t).max() * 1e-3)
    report(
        "C6",
        "1 s at 16 kHz, 512 window: seconds for analysis and squeezing (this checker, one run)",
        time.perf_counter() - start,
    )

    # C7: second-order effects. Spread of the chirp's squeezed energy across bins grows with the chirp rate
    for rate in (0.0, 800.0, 8000.0):  # Hz per second
        t = np.arange(n) / FS
        signal = np.cos(2 * np.pi * (1500 * t + rate * (t - 0.5) ** 2 / 2))
        X_c, f_c, _, _ = stft_and_reassignment(signal, n_win, n_fft, 1, FS)
        squeezed_c = synchrosqueeze(X_c, f_c, n_fft, FS, np.abs(X_c).max() * 1e-3)
        report(
            "C7",
            f"chirp at {rate:.0f} Hz/s: synchrosqueezed bins for 90% (median)",
            np.median(bins_for_fraction(squeezed_c[interior])),
        )

    # C8-C9: partials on a harmonic complex with vibrato and an abrupt onset
    for kind in ("hann", "kaiser"):
        window_values = window_and_derivative(480, FS, kind)[0]
        response = 20 * np.log10(np.abs(np.fft.rfft(window_values, 480 * 64)) + 1e-300)
        response -= response.max()
        first_null = np.argmax(np.diff(response) > 0)
        report("C8", f"{kind} window: highest sidelobe [dB re main lobe peak]", response[first_null:].max())
        report("C8", f"{kind} window: main lobe half width [bins of the window length]", first_null / 64)
    x, f0_track, gate = harmonic_with_onset(FS)
    onset_sample = int(0.3 * FS)
    steady = slice(int(0.4 * FS), int(0.9 * FS))
    for setup in PARTIAL_SETUPS:
        partials, _ = track_and_play(x, FS, win_dur=0.03, hop_dur=0.005, setup=setup, phase_rule="cubic")
        errors = []
        for partial in partials:
            for time_, freq, _, _ in partial:
                sample = int(round(time_ * FS))
                if int(0.4 * FS) <= sample < int(0.9 * FS):
                    harmonic = max(1, round(freq / f0_track[sample]))
                    errors.append(abs(freq - harmonic * f0_track[sample]) / harmonic)
        report(
            "C8", f"{setup}: breakpoint frequency error per harmonic number, median [Hz]", np.median(errors)
        )
        report(
            "C8",
            f"{setup}: number of partials with at least 2 breakpoints",
            sum(len(partial) >= 2 for partial in partials),
        )
        for phase_rule in ("integrated", "cubic"):
            _, y = track_and_play(x, FS, win_dur=0.03, hop_dur=0.005, setup=setup, phase_rule=phase_rule)
            report(
                "C9",
                f"{setup} peaks, {phase_rule} phase: SNR [dB] in the steady part",
                snr_db(x[steady], y[steady]),
            )
            before = y[onset_sample - int(0.02 * FS) : onset_sample]
            after = x[onset_sample : onset_sample + int(0.02 * FS)]
            report(
                "C9",
                "   energy in the 20 ms before the onset re the first 20 ms after (0 = none at all)",
                np.sum(before**2) / np.sum(after**2),
            )

    # C10-C11: a recording
    if len(sys.argv) > 1:
        file_fs, data = wavfile.read(sys.argv[1])
        speech = data.astype(float) / np.max(np.abs(data))
        if file_fs != int(FS):
            speech = resample_poly(speech, int(FS), file_fs)
        for setup in PARTIAL_SETUPS:
            for phase_rule in ("integrated", "cubic"):
                partials, y = track_and_play(
                    speech, FS, win_dur=0.03, hop_dur=0.005, setup=setup, phase_rule=phase_rule
                )
                report("C10", f"speech, {setup} peaks, {phase_rule} phase: SNR [dB]", snr_db(speech, y))
            report(
                "C11",
                f"speech, {setup}: partials with at least 2 breakpoints",
                sum(len(partial) >= 2 for partial in partials),
            )
            report(
                "C11",
                f"speech, {setup}: breakpoints per second",
                sum(len(partial) for partial in partials if len(partial) >= 2) / (len(speech) / FS),
            )
        report("C11", "speech: seconds of sound", len(speech) / FS)


if __name__ == "__main__":
    main()
