"""The long-term spectrum of an orchestra, for the singing-voice gallery page.

The page's section on the singer's formant plays a voice against noise shaped
like an orchestra's long-term average spectrum (docs/design/music/singing-page.md,
D6). This script measures that spectrum from a public-domain recording and
prints it as third-octave band levels, which the page copies:

    python tools/measure_orchestra_spectrum.py PATH/TO/RECORDING

The recording used: Beethoven, Symphony No. 5, first movement (Allegro con
brio), performed for Musopen and released by Musopen into the public domain,
from the Internet Archive item "SymphonyNo.5", file
Ludwig_van_Beethoven_-_symphony_no._5_in_c_minor_op._67_-_i._allegro_con_brio.ogg
(Ogg Vorbis, 44.1 kHz stereo, 8 min 20 s; SHA-256 3ba817a0...0dc1b, downloaded
2027-01-02). It is not shipped with sonore.

The spectrum is averaged over the loud passages only: 100 ms stretches whose
RMS is within 10 dB of the loudest such stretch, since the page asks how a
singer carries over the orchestra when it plays loudly. The two channels are
averaged. Band levels are in dB relative to the strongest band.
"""

import sys

import numpy as np
import soundfile as sf

CENTERS = 1000 * 2 ** (np.arange(-14, 11) / 3)  # 40 Hz to 10 kHz
PIECE = 0.1  # [s]


def band_levels(data, fs):
    mono = data.mean(axis=1) if data.ndim == 2 else data
    n = int(PIECE * fs)
    pieces = mono[: len(mono) // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(pieces**2, axis=1))
    loud = pieces[rms > rms.max() * 10 ** (-10 / 20)]
    spectrum = np.mean(np.abs(np.fft.rfft(loud * np.hanning(n), axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    bands = np.array(
        [spectrum[(freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum() for c in CENTERS]
    )
    levels = 10 * np.log10(bands)
    return levels - levels.max(), len(loud) * PIECE


if __name__ == "__main__":
    data, fs = sf.read(sys.argv[1])
    levels, seconds = band_levels(data, fs)
    print(f"# {seconds:.1f} s of loud passages; third-octave bands re the strongest [dB]")
    print("ORCHESTRA_BANDS = {")
    for center, level in zip(CENTERS, levels, strict=True):
        print(f"    {center:.0f}: {level:.1f},")
    print("}")
