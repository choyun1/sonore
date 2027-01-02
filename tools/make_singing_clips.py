"""Cut the short VocalSet clips that the gallery page "The singing voice" plays.

VocalSet (Wilkins, Seetharaman, Wahl & Pardo, 2018; Zenodo 1442513) is
licensed CC BY 4.0, which allows these excerpts with credit; the credit is
in docs/singing/SOURCES.md. Pass the folder that holds the singers' folders
as laid out in the VocalSet zip:

    python tools/make_singing_clips.py PATH/TO/VOCALSET

Each clip is cut from one take at the times below, faded in and out over
20 ms, and written to docs/singing/ as 16-bit FLAC at the take's own rate
(44.1 kHz). The levels are left as recorded; the page sets them.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# name: (take, start [s], end [s]). The start and end times were read off
# an F0 track of each take (so.f0_track) so that each clip holds one steady
# note, or the stated part of a scale.
CLIPS = {
    "m8_oo_C3": ("male8/long_tones/straight/m8_long_straight_u.wav", 0.8, 2.6),
    "f5_oo_C5": ("female5/long_tones/straight/f5_long_straight_u.wav", 7.5, 9.5),
    "m6_scale_ah_straight": ("male6/scales/straight/m6_scales_straight_a.wav", 0.3, 8.0),
    "m6_scale_ah_vibrato": ("male6/scales/vibrato/m6_scales_vibrato_a.wav", 0.7, 8.7),
}
FADE = 0.02  # [s]


def main(vocalset: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (take, start, end) in CLIPS.items():
        data, fs = sf.read(vocalset / take)
        data = data if data.ndim == 1 else data[:, 0]
        clip = data[int(start * fs) : int(end * fs)].copy()
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(int(FADE * fs)) / int(FADE * fs))
        clip[: len(ramp)] *= ramp
        clip[-len(ramp) :] *= ramp[::-1]
        sf.write(out / f"{name}.flac", clip, fs, subtype="PCM_16")
        print(f"{name}.flac  {take}  {start:g}-{end:g} s  ({len(clip) / fs:.2f} s at {fs} Hz)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(__file__).resolve().parent.parent / "docs" / "singing")
