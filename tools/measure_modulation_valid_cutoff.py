"""Measurements for the 2026-12-30 proposal in docs/design/views/modulation-spectrogram.md
on where ModulationSpectrogram's `valid` mask should stop a band's modulation rates.

Today a cell is marked not measurable when its rate exceeds the band's -3 dB
width W. C6 justified that on an ideal rectangular band, where 1.1% of a
noise envelope's AC power lies above W. This script measures, for real
filters (sonore's cosine and gammatone banks, 24 bands from 100 to 7000 Hz,
at 16 kHz), with its own FFT filtering and Hilbert envelopes:

1. W, from the filter's own magnitude response on a fine grid;
2. the share of the envelope's AC power above W, for 60 s of Gaussian noise
   (the rectangular band's figure is 1.1%);
3. the rate, as a multiple of W, above which only 1.1% of that power lies,
   so the mask would mean for this filter what it means for the ideal band;
4. how much of a 10% amplitude modulation at rate W, on a tone at the
   band's center, survives in the band's envelope (in dB of depth);
5. the rate, as a multiple of W (in steps of 0.05 W), at which a tone at the band's center with
   10% sinusoidal amplitude modulation keeps only a tenth of its depth in
   the band's envelope (-20 dB): above it, a modulation in the sound barely
   reaches this band;
6. the same rate from the magnitude response alone, where
   (|H(fc + f)| + |H(fc - f)|) / (2 |H(fc)|) falls to 0.1, the sidebands'
   mean gain: a formula the library could use without simulating.

    python tools/measure_modulation_valid_cutoff.py
"""

import numpy as np
from scipy.signal import hilbert

import sonore as so

FS = 16000
SECONDS = 60
SHARE = 0.011  # the ideal band's share above W (modulation-spectrogram.md, C6)
BANDS = (3, 11, 20)  # about 250 Hz, 1 kHz and 3.7 kHz


def minus_3_db_width(fb, band):
    freqs = np.linspace(1.0, FS / 2, 400001)
    magnitude = np.abs(np.asarray(fb.response(freqs)))[:, band]
    return np.sum(magnitude >= magnitude.max() / np.sqrt(2)) * (freqs[1] - freqs[0])


def through_band(x, fb, band):
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    response = np.asarray(fb.response(freqs))[:, band]
    return np.fft.irfft(np.fft.rfft(x) * response, len(x))


def noise_envelope_power(fb, band, noise):
    envelope = np.abs(hilbert(through_band(noise, fb, band)))
    power = np.abs(np.fft.rfft(envelope - envelope.mean())) ** 2
    return np.fft.rfftfreq(len(noise), 1 / FS), power


def kept_depth(fb, band, rate):
    """Depth of a 10% AM at the band's center frequency, read from the band's
    envelope, over the depth put in."""
    n = 4 * FS
    t = np.arange(n) / FS
    tone = (1 + 0.1 * np.cos(2 * np.pi * rate * t)) * np.cos(2 * np.pi * fb.cfs[band] * t)
    envelope = np.abs(hilbert(through_band(tone, fb, band)))[FS : 3 * FS]  # away from the ends
    spectrum = np.fft.rfft(envelope) / len(envelope)
    bin_index = int(round(rate * len(envelope) / FS))
    return 2 * np.abs(spectrum[bin_index]) / np.abs(spectrum[0]) / 0.1


def sideband_rate(fb, band, rates):
    """First rate at which the mean sideband gain falls to 0.1 of the center's."""
    center = fb.cfs[band]
    gain = lambda f: np.abs(np.asarray(fb.response(np.atleast_1d(f))))[:, band]  # noqa: E731
    ratio = (gain(center + rates) + gain(np.maximum(center - rates, 0.0))) / (2 * gain(center))
    return rates[np.argmax(ratio <= 0.1)] if np.any(ratio <= 0.1) else np.nan


def main():
    noise = np.random.default_rng(0).standard_normal(SECONDS * FS)
    banks = {
        "cosine": so.cosine_filterbank(n_bands=24, f_lo=100, f_hi=7000),
        "gammatone": so.gammatone_filterbank(n_bands=24, f_lo=100, f_hi=7000),
    }
    print(
        "bank      center  W [Hz]  noise above W  1.1% above (xW)  AM kept at W  AM -20 dB (xW)  formula (xW)"
    )
    for name, fb in banks.items():
        for band in BANDS:
            width = minus_3_db_width(fb, band)
            freqs, power = noise_envelope_power(fb, band, noise)
            ac = power[1:].sum()
            above_width = power[freqs > width].sum() / ac
            tail = np.cumsum(power[::-1])[::-1] / ac  # share above each rate
            rate_share = freqs[np.argmax(tail <= SHARE)]
            rates = width * np.arange(0.5, 4.001, 0.05)
            depths = np.array([kept_depth(fb, band, rate) for rate in rates])
            rate_depth = rates[np.argmax(depths <= 0.1)] if np.any(depths <= 0.1) else np.nan
            depth_at_width_db = 20 * np.log10(kept_depth(fb, band, width))
            print(
                f"{name:10s} {fb.cfs[band]:6.0f}  {width:6.0f}  {100 * above_width:12.1f}%"
                f"  {rate_share / width:15.2f}  {depth_at_width_db:9.1f} dB  {rate_depth / width:14.2f}"
                f"  {sideband_rate(fb, band, rates) / width:12.2f}"
            )


if __name__ == "__main__":
    main()
