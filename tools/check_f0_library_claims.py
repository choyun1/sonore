"""Today's so.f0_track on the material of docs/design/views/f0.md, C5 to C7 and C10.

tools/check_f0_claims.py measures a prototype written out from the design,
independent of sonore, and its numbers in C1 to C8 are the prototype's.
The library has since moved away from it (eight candidates from every dip
below 1, a two-period score of at least 16.7 ms with an exact shift,
refinement from harmonics up to 1.5 kHz, and a rule against octave-down
choices), so this script runs so.f0_track itself on the same synthetic set,
the same white noise and the same gallery sentence, reusing the prototype
checker's test signals and scoring so the two sets of numbers compare
directly. It also tracks the low voices of C10's amendment with f_lo=30.

    python tools/check_f0_library_claims.py

Each line prints the claim number, "lib" for the library, and the number.
"""

import numpy as np
import soundfile as sf
from check_f0_claims import CONTOURS, FS, HP300, NOISE, SPEECH, VIBRATO, errors, vowel, with_noise
from scipy.signal import sosfiltfilt

import sonore as so


def report(claim, text, value):
    print(f"{claim:4s} lib {text:<80s} {value:.4g}")


def track(x, **kwargs):
    result = so.f0_track(so.Sound(x, FS), **kwargs)
    return result.t, result.f0[0]


def main():
    # C5: the synthetic set
    cases = dict(CONTOURS)
    for snr in (20, 10, 5, 0):
        cases[f"vibrato, white noise {snr} dB SNR"] = (VIBRATO, snr)
    cases["vibrato, high-passed at 300 Hz"] = (VIBRATO, "hp")
    for label, spec in cases.items():
        f0, change = spec if isinstance(spec, tuple) else (spec, None)
        x = vowel(f0)
        if change == "hp":
            x = sosfiltfilt(HP300, x)
        elif change is not None:
            x = with_noise(x, change)
        gross, median, largest = errors(*track(x), f0)
        report("C5", f"{label}: gross error rate", gross)
        report("C5", f"{label}: median fine error, %", median)
        report("C5", f"{label}: largest fine error, %", largest)
    for threshold in (0.5, 0.3):
        t, est = track(with_noise(vowel(VIBRATO), 0), threshold=threshold)
        report(
            "C5", f"vibrato at 0 dB SNR, threshold {threshold}: gross error rate", errors(t, est, VIBRATO)[0]
        )
        report(
            "C5",
            f"vibrato at 0 dB SNR, threshold {threshold}: median fine error, %",
            errors(t, est, VIBRATO)[1],
        )

    # C6: noise alone
    report(
        "C6", "one second of white noise: time windows called voiced, fraction", np.mean(track(NOISE)[1] > 0)
    )

    # C7: the gallery sentence against Harvest (the stored contour the prototype checker reads)
    sentence, rate = sf.read(SPEECH / "bdl_arctic_a0131.flac")
    assert rate == FS
    t, est = track(sentence)
    harvest = np.loadtxt(SPEECH / "bdl_arctic_a0131_f0.csv", delimiter=",", skiprows=2)
    h = np.interp(t, harvest[:, 0], harvest[:, 1])
    hv = np.interp(t, harvest[:, 0], (harvest[:, 1] > 0).astype(float)) > 0.5
    voiced = est > 0
    both = voiced & hv
    report("C7", "sentence: Harvest-voiced time windows called voiced, fraction", np.mean(voiced[hv]))
    report("C7", "sentence: Harvest-unvoiced time windows called voiced, fraction", np.mean(voiced[~hv]))
    report(
        "C7",
        "sentence: both voiced, within 5% of Harvest, fraction",
        np.mean(np.abs(est[both] / h[both] - 1) < 0.05),
    )

    # C10 amendment: low voices with f_lo=30, steady and with a 3% vibrato
    n = int(FS)
    times = np.arange(n) / FS
    for f0 in (35.0, 40.0, 45.0, 50.0, 55.0):
        contour = np.full(n, f0)
        report(
            "C10",
            f"steady {f0:.0f} Hz, f_lo=30: gross error rate",
            errors(*track(vowel(contour), f_lo=30), contour)[0],
        )
    contour = 45 * (1 + 0.03 * np.sin(2 * np.pi * 5.5 * times))
    report(
        "C10",
        "45 Hz, +-3% vibrato at 5.5 Hz, f_lo=30: gross error rate",
        errors(*track(vowel(contour), f_lo=30), contour)[0],
    )


if __name__ == "__main__":
    main()
