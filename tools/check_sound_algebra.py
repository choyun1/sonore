"""Numerical checks of the claims on the draft gallery page "The algebra of sounds".

The page says which rules of arithmetic hold for sonore's operations on sounds (adding,
scaling, multiplying sample by sample, convolving, joining, and shifting in time and frequency)
and which do not. This script checks each claim in two ways. The rules about what sonore does
(what it refuses, what lengths come out, which results are exactly equal) are checked by calling
sonore. The mathematical facts behind them (the Fourier transform turning one product into the
other, and the phase that appears when a time shift and a frequency shift swap order) are
checked with NumPy alone, sharing no code with sonore. Each line prints what was compared and
the largest difference found. "Exact" means the arrays are equal bit for bit; otherwise the
difference is given as a fraction of the larger signal's peak.

    python tools/check_sound_algebra.py
"""

import numpy as np

import sonore as so
from sonore import dB

FS = 16000
rng = np.random.default_rng(0)
failures = []


def report(name, ok, detail):
    if not ok:
        failures.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name:<66s} {detail}")


def relative_difference(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.max(np.abs(x - y)) / max(np.max(np.abs(x)), np.max(np.abs(y)), 1e-300))


def close(name, x, y, tolerance=1e-12):
    difference = relative_difference(x, y)
    report(name, difference <= tolerance, f"largest difference {difference:.1e} of the peak")


def exact(name, x, y):
    same = np.array_equal(np.asarray(x), np.asarray(y))
    report(name, same, "exactly equal" if same else f"differ by {relative_difference(x, y):.1e} of the peak")


def refuses(name, action, error):
    try:
        action()
    except error as raised:
        report(name, True, f"refused: {type(raised).__name__}")
        return
    report(name, False, "was not refused")


def noise(n=FS // 2):
    return so.Sound(rng.standard_normal(n), FS)


a, b, c = noise(), noise(), noise()

# ---- Adding and scaling: sounds of one rate and one length form a vector space
exact("a + b equals b + a", (a + b).data, (b + a).data)
close("(a + b) + c equals a + (b + c), up to rounding", ((a + b) + c).data, (a + (b + c)).data, 1e-15)
report(
    "(a + b) + c and a + (b + c) are not always bit-for-bit equal",
    not np.array_equal(((a + b) + c).data, (a + (b + c)).data),
    "floating-point addition rounds differently in the two orders",
)
exact("a + (-a) is silence", (a + (-a)).data, np.zeros_like(a.data))
exact("a - a is silence", (a - a).data, np.zeros_like(a.data))
exact("a + 0 is a (so that sum() works)", (a + 0).data, a.data)
exact("sum([a, b, c]) equals a + b + c", sum([a, b, c]).data, (a + b + c).data)
close("2 * (a + b) equals 2*a + 2*b, up to rounding", (2 * (a + b)).data, (2 * a + 2 * b).data, 1e-15)
refuses("adding sounds of different lengths is refused", lambda: a + noise(FS // 4), ValueError)
refuses("adding sounds of different rates is refused", lambda: a + so.Sound(b.data, 2 * FS), ValueError)
refuses("adding a bare number is refused", lambda: a + 0.5, TypeError)

# ---- Decibels: + 6*dB is a multiplication
close("a + 6*dB multiplies the samples by 10**(6/20)", (a + 6 * dB).data, a.data * 10 ** (6 / 20), 1e-15)
close(
    "(a + 6*dB) + 3*dB equals a + 9*dB, up to rounding",
    ((a + 6 * dB) + 3 * dB).data,
    (a + 9 * dB).data,
    1e-15,
)
close(
    "(a + b) + 6*dB equals (a + 6*dB) + (b + 6*dB)",
    ((a + b) + 6 * dB).data,
    ((a + 6 * dB) + (b + 6 * dB)).data,
    1e-15,
)
first, second = (a + 6 * dB) + b, (a + b) + 6 * dB
difference_db = 20 * np.log10((second - first).rms / b.rms)
close(
    "(a + b) + 6*dB minus (a + 6*dB) + b is b raised by 20*log10(10**(6/20) - 1) dB",
    (second - first).data,
    (b * (10 ** (6 / 20) - 1)).data,
    1e-14,
)
report("  that difference", True, f"is b at {difference_db:+.2f} dB")
report(
    "no level in dB turns a into -a",
    all((x * dB).gain > 0 for x in (-120, -6, 0, 6, 120)),
    "gain = 10**(x/20) > 0 for every x",
)

# ---- Multiplying sample by sample
ones = so.Sound(np.ones(len(a)), FS)
exact("a * b equals b * a", (a * b).data, (b * a).data)
exact("a * ones is a", (a * ones).data, a.data)
close("a * (b + c) equals a*b + a*c, up to rounding", (a * (b + c)).data, (a * b + a * c).data, 1e-14)
t = np.arange(FS) / FS
early = so.Sound(np.where(t < 0.4, np.sin(2 * np.pi * 500 * t), 0.0), FS)
late = so.Sound(np.where(t >= 0.6, np.sin(2 * np.pi * 700 * t), 0.0), FS)
exact(
    "a tone that stops before another starts multiplies it to silence", (early * late).data, np.zeros((FS, 1))
)
product = so.pure_tone(1.0, FS, 1000) * so.pure_tone(1.0, FS, 300)
spectrum = np.abs(np.fft.rfft(product.data[:, 0]))
peaks = sorted(float(bin_index * FS / len(product)) for bin_index in np.argsort(spectrum)[-2:])
report(
    "1000 Hz times 300 Hz has energy at 700 and 1300 Hz only",
    peaks == [700.0, 1300.0],
    f"two largest bins at {peaks} Hz",
)

# ---- Convolution: sequences of every length
short = noise(300)
convolved = a.convolve(short)
report(
    "a.convolve(b) is len(a) + len(b) - 1 samples long",
    len(convolved) == len(a) + len(short) - 1,
    f"{len(a)} + {len(short)} - 1 = {len(convolved)}",
)
close("a.convolve(b) equals b.convolve(a), up to rounding", convolved.data, short.convolve(a).data, 1e-12)
close(
    "(a * b) * c equals a * (b * c) for convolution, up to rounding",
    a.convolve(short).convolve(c).data,
    a.convolve(short.convolve(c)).data,
    1e-12,
)
click = so.Sound(np.array([1.0]), FS)
close("a.convolve(one-sample click of 1) is a", a.convolve(click).data, a.data, 1e-13)
close(
    "a.convolve(b + c) equals a.convolve(b) + a.convolve(c)",
    short.convolve(b + c).data,
    (short.convolve(b) + short.convolve(c)).data,
    1e-12,
)
early_short, late_short = early[0.3:0.4], late[0.6:0.7]
nonzero = np.max(np.abs(early_short.convolve(late_short).data))
report(
    "two nonzero sounds never convolve to silence (example: the two tones)",
    nonzero > 1e-3,
    f"peak of the convolution {nonzero:.2f}",
)
# A finite sound other than a scaled, delayed click has no finite convolution inverse: the inverse of
# [1, -0.9] is 1, 0.9, 0.81, ..., and cutting it after K samples leaves an error of 0.9**K.
for kept in (10, 100):
    truncated_inverse = 0.9 ** np.arange(kept)
    result = np.convolve([1.0, -0.9], truncated_inverse)
    error = np.abs(result - np.eye(1, kept + 1)[0]).max()
    report(
        f"[1, -0.9] convolved with its inverse cut at {kept} samples",
        abs(error - 0.9**kept) < 1e-12,
        f"leaves {error:.2e} = 0.9**{kept}",
    )

# ---- Delay is convolution with a later click
delayed = a.delay(25 / FS)
late_click = so.Sound(np.eye(1, 26, 25)[0], FS)
close(
    "a.delay(25 samples) equals a.convolve(click at sample 25)",
    delayed.data,
    a.convolve(late_click).data,
    1e-13,
)
exact("delay(10 samples) then delay(15) equals delay(25)", a.delay(10 / FS).delay(15 / FS).data, delayed.data)

# ---- Joining end to end
empty = so.Sound(np.zeros(0), FS)
exact(
    "concat is associative",
    so.concat([so.concat([a, short]), c]).data,
    so.concat([a, so.concat([short, c])]).data,
)
exact("concat with an empty sound changes nothing", so.concat([empty, a, empty]).data, a.data)
report(
    "concat is not commutative",
    not np.array_equal(so.concat([a, short]).data, so.concat([short, a]).data),
    "a then b differs from b then a",
)
exact(
    "concat([a, b]) equals a padded after plus b padded before",
    so.concat([a, short]).data,
    (a.pad(after=len(short) / FS) + short.pad(before=len(a) / FS)).data,
)

# ---- The Fourier transform swaps the two products (NumPy only)
x, h = rng.standard_normal(400), rng.standard_normal(60)
n_fft = len(x) + len(h) - 1
close(
    "DFT of the linear convolution = product of DFTs padded to n + m - 1",
    np.fft.fft(np.convolve(x, h)),
    np.fft.fft(x, n_fft) * np.fft.fft(h, n_fft),
    1e-12,
)
circular = np.real(np.fft.ifft(np.fft.fft(x) * np.fft.fft(h, len(x))))
wraparound = relative_difference(circular, np.convolve(x, h)[: len(x)])
report(
    "without that padding, the product of DFTs gives the circular convolution",
    wraparound > 0.1,
    f"differs from the linear one by {wraparound:.2f} of the peak",
)
y = rng.standard_normal(len(x))
X, Y = np.fft.fft(x), np.fft.fft(y)
circular_spectra = np.array([np.sum(X * np.roll(Y[::-1], k + 1)) for k in range(len(x))]) / len(x)
close(
    "DFT of x*y (sample by sample) = circular convolution of the DFTs / N",
    np.fft.fft(x * y),
    circular_spectra,
    1e-11,
)

# ---- Time and frequency shifts (NumPy only, on a circle of N samples)
N, k, m = 64, 5, 3
signal = rng.standard_normal(N) + 1j * rng.standard_normal(N)
n = np.arange(N)


def time_shift(v, shift):
    return np.roll(v, shift)


def frequency_shift(v, bins):
    return v * np.exp(2j * np.pi * bins * n / N)


close(
    "shift in time then frequency = phase exp(2 pi i k m / N) times the other order",
    frequency_shift(time_shift(signal, k), m),
    np.exp(2j * np.pi * k * m / N) * time_shift(frequency_shift(signal, m), k),
    1e-13,
)
report(
    "the two orders differ when k*m/N is not a whole number",
    relative_difference(frequency_shift(time_shift(signal, k), m), time_shift(frequency_shift(signal, m), k))
    > 0.1,
    "",
)

# The page's example, run as the page runs it: the recording padded with 50 ms of silence, shifted
# up 100 Hz through its analytic signal, and delayed 5 ms by a circular shift, in both orders.
# 100 Hz * 5 ms = 1/2 cycle, so the two results are negatives of each other.
from scipy.signal import hilbert  # noqa: E402

recording = so.load("docs/speech/slt_arctic_a0131.flac")
period = round(recording.fs / 100)  # one period of the 100 Hz shift, so the shift repeats with the sound
recording = recording.pad_to(period * int(np.ceil((len(recording) + round(0.05 * recording.fs)) / period)))
time_axis = np.arange(len(recording)) / recording.fs
delay_samples = round(0.005 * recording.fs)


def shift_up(data, hz):
    return np.real(hilbert(data) * np.exp(2j * np.pi * hz * time_axis))


shift_then_delay = np.roll(shift_up(recording.data[:, 0], 100), delay_samples)
delay_then_shift = shift_up(np.roll(recording.data[:, 0], delay_samples), 100)
close(
    "shift 100 Hz then delay 5 ms = -(delay 5 ms then shift 100 Hz)",
    shift_then_delay,
    -delay_then_shift,
    1e-12,
)
# For a real sound the phase multiplies the analytic signal: with f * tau = 1/4 (phase -i) the two
# real results are not multiples of each other; one is the Hilbert transform of the other.
quarter = round(0.0025 * recording.fs)
first_order = np.roll(shift_up(recording.data[:, 0], 100), quarter)
second_order = shift_up(np.roll(recording.data[:, 0], quarter), 100)
best_scale = float(first_order @ second_order / (second_order @ second_order))
report(
    "with a phase of -i the real results are not multiples of each other",
    relative_difference(first_order, best_scale * second_order) > 0.5,
    f"best scale factor {best_scale:.1e}",
)

# ---- What the algebra leaves out
square_spectrum = np.abs(np.fft.rfft((so.pure_tone(1.0, FS, 1000) * so.pure_tone(1.0, FS, 1000)).data[:, 0]))
square_peaks = sorted(float(bin_index * FS / FS) for bin_index in np.argsort(square_spectrum)[-2:])
report(
    "a 1000 Hz tone squared has its components at 0 and 2000 Hz",
    square_peaks == [0.0, 2000.0],
    f"{square_peaks} Hz",
)
report("the gain of -7000 dB rounds to 0", ((-7000) * dB).gain == 0.0, f"gain {((-7000) * dB).gain}")

# ---- The STFT of a delayed sound is the STFT delayed, with a phase: magnitudes just move over
hop = 80
speech_like = noise(FS // 2).pad(after=0.05)
stft = so.STFT(speech_like, win_dur=320 / FS, hop_dur=hop / FS)
stft_delayed = so.STFT(
    speech_like.delay(3 * hop / FS)[: len(speech_like) / FS], win_dur=320 / FS, hop_dur=hop / FS
)
inner = slice(8, stft.data.shape[-1] - 8)
shifted = slice(8 + 3, stft.data.shape[-1] - 8 + 3)
close(
    "|STFT| of a sound delayed by 3 hops is |STFT| moved 3 windows later",
    np.abs(stft_delayed.data[..., shifted]),
    np.abs(stft.data[..., inner]),
    1e-10,
)

print()
print(f"{len(failures)} failed" + (": " + ", ".join(failures) if failures else ""))
raise SystemExit(1 if failures else 0)
