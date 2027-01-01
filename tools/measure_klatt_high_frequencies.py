"""How much of the vocal tract's high-frequency response the Klatt cascade
keeps at different sampling rates (docs/design/sources/klatt-higher-poles.md).

A chain of Klatt's digital resonators (unit gain at 0 Hz) has a response that
repeats every fs, and the repeats act as extra poles above the ones built
(Gold & Rabiner, 1968). At Klatt's 10 kHz the five formants plus their
repeats approximate a vocal tract up to about 4 to 5 kHz; at higher rates
the repeats move up and out of the way, and nothing replaces the missing
resonances. This prints the cascade's gain for Klatt's neutral vowel
(formants at 500, 1500, 2500, 3500, 4500 Hz, bandwidths as in
KLATT_DEFAULTS) at several rates, and for a lossless uniform tube with the
same formants (|H| = 1 / |cos(pi f / (2 * 500 Hz))| with every resonance
present), for reference. Standalone: NumPy only.

    python tools/measure_klatt_high_frequencies.py
"""

import numpy as np

FORMANTS = [(500, 60), (1500, 90), (2500, 150), (3500, 200), (4500, 250)]
FREQS = [1000, 2000, 3000, 4000, 5000, 6000, 7000]


def cascade_db(freqs, fs, formants):
    """Gain in dB of Klatt resonators in series, from their difference
    equation: A / (1 - B z^-1 - C z^-2), A = 1 - B - C."""
    z = np.exp(2j * np.pi * np.asarray(freqs, float) / fs)
    total = np.ones(len(z), complex)
    for f, bw in formants:
        c = -np.exp(-2 * np.pi * bw / fs)
        b = 2 * np.exp(-np.pi * bw / fs) * np.cos(2 * np.pi * f / fs)
        total *= (1 - b - c) / (1 - b / z - c / z**2)
    return 20 * np.log10(np.abs(total))


def main():
    print("Gain of the five-formant cascade (dB), at", ", ".join(f"{f / 1000:g} kHz" for f in FREQS))
    for fs in (10000, 16000, 22050, 44100):
        cells = [
            f"{g:+6.1f}" if f < fs / 2 else "     -"
            for f, g in zip(FREQS, cascade_db(FREQS, fs, FORMANTS), strict=True)
        ]
        print(f"  fs {fs:5d} Hz   " + " ".join(cells))
    # Option (b) of the note: the tube's own resonances above F5 built as
    # more Klatt resonators (5.5, 6.5, ... kHz, below 0.95 of Nyquist, with
    # F5's bandwidth), and then Fant's first-order correction for every
    # resonance still left out, exp((f / 500)^2 * sum 1 / (2n - 1)^2) over
    # the missing n (Gold & Rabiner, 1968, eq. 6).
    for fs in (16000, 44100):
        extra = [(500.0 * (2 * n - 1), 250) for n in range(6, 200) if 500.0 * (2 * n - 1) < 0.95 * fs / 2]
        built = 5 + len(extra)
        missing = np.arange(built + 1, 100000)
        tail = np.sum(1.0 / (2 * missing - 1) ** 2)
        gains = cascade_db(FREQS, fs, FORMANTS + extra)
        corrected = gains + 20 * np.log10(np.e) * (np.asarray(FREQS) / 500.0) ** 2 * tail
        for name, values in ((f"fs {fs} + poles", gains), ("  + correction", corrected)):
            cells = [f"{g:+6.1f}" if f < fs / 2 else "     -" for f, g in zip(FREQS, values, strict=True)]
            print(f"  {name:13s}" + " ".join(cells))
    # A lossless uniform tube has the same first five resonances and all the
    # rest; its gain at the formants is infinite, so compare between them.
    tube = [-20 * np.log10(abs(np.cos(np.pi * f / (2 * 500.0)))) for f in FREQS]
    print("  uniform tube  " + " ".join(f"{g:+6.1f}" for g in tube), "(lossless; between resonances)")
    print(
        "Difference from fs 44100 to fs 10000 below 5 kHz (dB):",
        " ".join(
            f"{a - b:+.1f}"
            for f, a, b in zip(
                FREQS, cascade_db(FREQS, 44100, FORMANTS), cascade_db(FREQS, 10000, FORMANTS), strict=True
            )
            if f < 5000
        ),
    )


def analog_tube_db(freqs, spacing, bandwidths, n_poles=4000):
    """Gain in dB of analog resonators (unit gain at 0 Hz) at every odd
    multiple of spacing, the first ones with the given bandwidths and the
    rest with the last: a uniform tube with losses, to many thousands of
    resonances, as a reference for the digital cascade."""
    w = 2 * np.pi * np.asarray(freqs, float)
    total = np.zeros(len(w))
    for n in range(1, n_poles + 1):
        bandwidth = bandwidths[min(n, len(bandwidths)) - 1]
        wn = 2 * np.pi * spacing * (2 * n - 1)
        sigma = np.pi * bandwidth
        pole_mag2 = wn**2 + sigma**2
        total += 10 * np.log10(pole_mag2**2 / ((pole_mag2 - w**2) ** 2 + (2 * sigma * w) ** 2))
    return total


def worst_error(fs, spacing, top, grid_top=7000.0):
    """Largest difference in dB, on a 5 Hz grid from 50 Hz to grid_top,
    between the digital cascade at fs (tube resonances built below top)
    and the analog tube."""
    bandwidths = [60, 90, 150, 200, 250]
    built = [
        (spacing * (2 * n - 1), bandwidths[min(n, 5) - 1])
        for n in range(1, 400)
        if spacing * (2 * n - 1) < top
    ]
    grid = np.arange(50, min(grid_top, 0.95 * fs / 2), 5.0)
    return np.max(np.abs(cascade_db(grid, fs, built) - analog_tube_db(grid, spacing, bandwidths)))


def rates():
    """Whether building the tube's resonances up to Nyquist is enough
    depends on where Nyquist falls: the repeats of a resonance at F lie at
    fs - F, and land on the tube's own resonances only when fs is a
    multiple of twice the spacing."""
    print("Worst error against a lossy analog tube, 50 Hz to 7 kHz (dB):")
    cases = [
        ("500 Hz spacing, fs 16000, built to Nyquist", 16000, 500, 8000),
        ("500 Hz spacing, fs 22050, built below 0.95 Nyquist", 22050, 500, 0.95 * 11025),
        ("500 Hz spacing, fs 22050, built to Nyquist", 22050, 500, 11025),
        ("500 Hz spacing, fs 44100, built below 0.95 Nyquist", 44100, 500, 0.95 * 22050),
        ("500 Hz spacing, fs 44100, built to Nyquist", 44100, 500, 22050),
        ("500 Hz spacing, fs 44000 (a multiple of 1000)", 44000, 500, 22000),
        ("600 Hz spacing, fs 16000, built to Nyquist", 16000, 600, 8000),
        ("600 Hz spacing, fs 43200 (a multiple of 1200)", 43200, 600, 21600),
    ]
    for name, fs, spacing, top in cases:
        print(f"  {name:52s} {worst_error(fs, spacing, top):5.1f}")


if __name__ == "__main__":
    rates()
    main()
