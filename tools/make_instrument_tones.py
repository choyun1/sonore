"""Measure the recorded notes the gallery rebuilds, into docs/gallery/data/instrument-tones/.

Each note is read from its downloaded set, resampled to the gallery's 22050 Hz, and measured
with so.harmonic_tracks; the measurements of one set go in one compressed .npz, so a notebook
fetches three files rather than a hundred (instrument-tones.md, D3):

    organ.npz    Piteå School of Music, the stop the set names HVPrincipal8, MIDI 36-84 (C2-C6)
    strings.npz  TinySOL ordinario mf: cello 36-64, viola 48-72, violin 55-84
    voices.npz   VocalSet straight long tones on "a": the ten choir takes' singers, every
                 C and F they sang

The data carry their sets' licenses (see SOURCE.md there): the organ's are CC BY-SA 2.5,
the strings' and voices' CC BY 4.0.

    python tools/make_instrument_tones.py --organ DIR --tinysol DIR --vocalset DIR

--organ is a folder of the Principal's WAVs named like 060-C.wav (MIDI number first),
decoded from the set's WavPack files with ffmpeg; --tinysol is TinySOL's root; --vocalset
is VocalSet 1.1's FULL/ folder. A few minutes.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

import sonore as so

FS = 22050
OUT = Path(__file__).resolve().parent.parent / "docs" / "gallery" / "data" / "instrument-tones"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
STRINGS = {  # name: (TinySOL folder, file prefix, lowest and highest MIDI note kept)
    "cello": ("Violoncello", "Vc", 36, 64),
    "viola": ("Viola", "Va", 48, 72),
    "violin": ("Violin", "Vn", 55, 84),
}
WINDS = {  # name: (TinySOL folder, file prefix, lowest and highest MIDI note kept)
    "flute": ("Flute", "Fl", 59, 84),
    "oboe": ("Oboe", "Ob", 58, 84),
    "clarinet": ("Clarinet_Bb", "ClBb", 50, 79),
    "bassoon": ("Bassoon", "Bn", 34, 67),
}
SINGERS = ("male4", "male6", "male8", "female4", "female5", "female8")


def note_name(midi):
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def read(path):
    """A file at FS, its channels kept."""
    x, fs = sf.read(path, always_2d=True)
    if fs != FS:
        x = signal.resample_poly(x, FS, fs, axis=0)
    return x


def pack(store, key, tracks, **extra):
    """Add one note's measurements to ``store`` under ``key/field``; levels as float16 dB."""
    store[f"{key}/amp_db"] = np.round(20 * np.log10(tracks.amp + 1e-12), 2).astype(np.float16)
    store[f"{key}/contour"] = tracks.contour.astype(np.float32)
    store[f"{key}/noise_freqs"] = tracks.noise_freqs.astype(np.float32)
    store[f"{key}/noise_psd"] = tracks.noise_psd.astype(np.float32)
    store[f"{key}/noise_level"] = tracks.noise_level.astype(np.float16)
    store[f"{key}/scalars"] = np.array([tracks.f0, *tracks.steady, tracks.hop], dtype=np.float64)
    for name, value in extra.items():
        store[f"{key}/{name}"] = np.asarray(value)


def organ(folder):
    store = {}
    for midi in range(36, 85):
        path = folder / f"{midi:03d}-{NAMES[midi % 12]}.wav"
        pack(store, note_name(midi), so.harmonic_tracks(so.Sound(read(path), FS)))
    return store


def strings(root, family="Strings", instruments=STRINGS):
    """Every mf ordinario note of the family's instruments in their ranges, by "name/NOTE"."""
    store = {}
    for name, (folder, short, low, high) in instruments.items():
        files = sorted((root / family / folder / "ordinario").glob(f"{short}-ord-*-mf-*.wav"))
        for midi in range(low, high + 1):
            tag = f"{NAMES[midi % 12]}{midi // 12 - 1}"
            match = [f for f in files if f"-ord-{tag}-mf-" in f.name]
            if not match:
                print(f"no {name} {tag}")
                continue
            pack(store, f"{name}/{note_name(midi)}", so.harmonic_tracks(so.Sound(read(match[0]), FS)))
    return store


def long_notes(x, threshold_db=-25, min_dur=0.8):
    """(start, stop) samples of the stretches of ``x`` within ``threshold_db`` of its loudest
    50 ms that last at least ``min_dur`` seconds: the separate notes of one VocalSet file."""
    block = int(0.05 * FS)
    levels = np.array([np.sqrt(np.mean(x[i : i + block] ** 2)) for i in range(0, len(x) - block, block)])
    loud = levels > levels.max() * 10 ** (threshold_db / 20)
    edges = np.flatnonzero(np.diff(np.r_[0, loud.astype(int), 0]))
    spans = zip(edges[::2], edges[1::2], strict=True)
    return [(a * block, b * block) for a, b in spans if (b - a) * 0.05 >= min_dur]


def voices(root):
    store = {}
    for singer in SINGERS:
        short = singer[0] + singer.lstrip("femal")
        x = read(root / singer / "long_tones" / "straight" / f"{short}_long_straight_a.wav").mean(axis=1)
        taken = set()
        for a, b in long_notes(x):
            note = x[max(a - int(0.05 * FS), 0) : b + int(0.2 * FS)]
            tracks = so.harmonic_tracks(so.Sound(note, FS))
            midi = int(round(69 + 12 * np.log2(tracks.f0 / 440)))
            if NAMES[midi % 12] not in ("C", "F") or midi in taken:
                continue  # straight tones are sung on C and F; keep the first take of each
            taken.add(midi)
            pack(store, f"{singer}/{note_name(midi)}", tracks, settled=tracks.settled())
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("organ", "tinysol", "vocalset"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, store in (
        ("organ", organ(args.organ)),
        ("strings", strings(args.tinysol)),
        ("winds", strings(args.tinysol, "Winds", WINDS)),
        ("voices", voices(args.vocalset)),
    ):
        np.savez_compressed(OUT / f"{name}.npz", **store)
        notes = sorted({key.rsplit("/", 1)[0] for key in store})
        print(f"{name}: {len(notes)} notes, {(OUT / f'{name}.npz').stat().st_size / 1e6:.1f} MB")
        if name == "voices":
            print("  ", ", ".join(notes))


if __name__ == "__main__":
    main()
