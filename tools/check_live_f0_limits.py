"""How the live page's F0 tracker fails: the numbers its text quotes.

The live page (docs/live/) runs ``so.F0TrackStream`` with its defaults, the
same as ``so.f0_track``'s: a search from 60 to 500 Hz, a voiced time window
where the periodicity score passes 0.5. The page explains what the tracker
expects (one periodic sound, F0 in that range, louder than the noise) and
how it fails otherwise. This checker measures each failure it describes, on
synthetic sounds at 16 kHz, the page's rate, with the tracker's defaults:

- a whistle (a sine with a 5 Hz, 2% vibrato, in white noise at 20 dB SNR)
  from 250 Hz to 3 kHz: reported at the largest whole fraction of its pitch
  that fits the range (a half, a third, ...) once it is above 500 Hz;
- a sung note (harmonics falling as 1/k up to 7 kHz) at 300 to 900 Hz:
  an octave low above the range;
- a voice below the range (harmonics of 40 to 55 Hz): unvoiced;
- a 200 Hz complex in white noise at 6 to -3 dB SNR: tracked while the
  periodic part is stronger, unvoiced once the noise is as strong;
- two complexes at once (200 + 300 Hz, 200 + 237 Hz): one F0, their common
  period or none.

Each line prints the share of time windows voiced and the median tracked
F0; the script exits non-zero if a sound does not fail the way the page says.

    python tools/check_live_f0_limits.py
"""

import sys

import numpy as np

import sonore as so

FS = 16000
SECONDS = 1.0
TIMES = np.arange(int(SECONDS * FS)) / FS


def whistle(pitch, snr_db=20.0):
    """A sine at ``pitch`` with a 5 Hz, 2% vibrato, in white noise."""
    instantaneous_pitch = pitch * (1 + 0.02 * np.sin(2 * np.pi * 5 * TIMES))
    tone = np.sqrt(2) * np.sin(2 * np.pi * np.cumsum(instantaneous_pitch) / FS)
    noise = np.random.default_rng(0).standard_normal(len(tone)) * 10 ** (-snr_db / 20)
    return tone + noise


def harmonics(f0, f_max=7000.0):
    """Harmonics of ``f0`` up to ``f_max``, amplitudes falling as 1/k, at RMS 1."""
    numbers = np.arange(1, int(f_max / f0) + 1)
    samples = np.sum(np.sin(2 * np.pi * np.outer(numbers, TIMES) * f0) / numbers[:, None], axis=0)
    return samples / samples.std()


def tracked(samples):
    """Share of time windows voiced and median F0 of the voiced ones (0 if none)."""
    f0 = so.f0_track(so.Sound(0.05 * samples, FS)).f0[0]
    voiced = f0 > 0
    return float(voiced.mean()), float(np.median(f0[voiced])) if voiced.any() else 0.0


failures = []


def expect(label, samples, voiced_at_least=None, unvoiced=False, median_near=None):
    voiced_share, median = tracked(samples)
    print(f"  {label:34s} voiced {voiced_share:4.0%}, median F0 {median:7.1f} Hz")
    if unvoiced and voiced_share > 0.05:
        failures.append(f"{label}: expected unvoiced, {voiced_share:.0%} voiced")
    if voiced_at_least is not None and voiced_share < voiced_at_least:
        failures.append(f"{label}: expected voiced, {voiced_share:.0%} voiced")
    if median_near is not None and abs(median / median_near - 1) > 0.03:
        failures.append(f"{label}: expected about {median_near:g} Hz, got {median:.1f}")


print("Whistles (sine, 2% vibrato, 20 dB SNR): above 500 Hz, a whole fraction of the pitch")
WHISTLES = [(250, 1), (400, 1), (600, 2), (800, 2), (1000, 3), (1200, 3), (1500, 3), (2000, 4), (3000, 6)]
for pitch, fraction in WHISTLES:
    voiced_at_least = 0.6 if pitch == 3000 else 0.95  # 3 kHz is voiced on only about 70%
    label = f"whistle {pitch} Hz (1/{fraction})"
    expect(label, whistle(pitch), voiced_at_least, median_near=pitch / fraction)

print("Sung notes (harmonics to 7 kHz): above 500 Hz, an octave low")
for f0, fraction in [(300, 1), (450, 1), (550, 2), (700, 2), (900, 2)]:
    expect(f"note {f0} Hz (1/{fraction})", harmonics(f0), 0.95, median_near=f0 / fraction)

print("Below 60 Hz: unvoiced")
for f0 in (40, 50, 55):
    expect(f"voice {f0} Hz", harmonics(f0), unvoiced=True)

print("200 Hz complex in white noise: unvoiced once the noise is as strong")
noise = np.random.default_rng(1).standard_normal(len(TIMES))
for snr_db, voiced in [(6, True), (3, True), (0, False), (-3, False)]:
    samples = harmonics(200) + noise * 10 ** (-snr_db / 20)
    if voiced:
        expect(f"{snr_db:+d} dB SNR", samples, 0.95, median_near=200)
    else:
        expect(f"{snr_db:+d} dB SNR", samples, unvoiced=True)
expect("noise alone", noise, unvoiced=True)

print("Two pitches at once: one F0, the common period or none")
expect("200 + 300 Hz", harmonics(200) + harmonics(300), 0.95, median_near=100)
expect("200 + 237 Hz", harmonics(200) + harmonics(237), unvoiced=True)

if failures:
    print("FAILED:\n  " + "\n  ".join(failures))
    sys.exit(1)
print("Every sound fails (or not) the way the live page says.")
