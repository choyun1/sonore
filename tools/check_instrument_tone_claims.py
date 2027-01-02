"""Numerical checks for the claims in docs/design/music/instrument-tones.md (C1-C16).

C1-C12 are about three sets of recorded notes and about the notes the
prototype rebuilt from them; C13-C16 are about the library's
so.harmonic_tracks and HarmonicTracks.to_sound, run on the same recorded
notes. Every number is measured here by heterodyne analysis (Moorer, 1977;
the method of Grey's 1977 timbre studies): each harmonic k of a note with
fundamental f0 is shifted to 0 Hz by multiplying the signal by
exp(-2 pi i k f0 t), and a moving average over four periods keeps it alone;
twice the magnitude is the harmonic's amplitude, and the phase's slope is its
frequency offset. The prototype and the library measure with sonore's partial
tracker instead, so the checker shares no analysis code with either. sonore
is imported only for so.synth_ir (C11) and for the library under test.

Data (not in the repository; see the design document, "Sources"):

    --organ DIR     Piteå School of Music organ, one folder per stop
                    (HVPrincipal8, POSGedakt8, HVTrumpet8) of WAVs named
                    like 060-C.wav, decoded from the set's WavPack files
    --tinysol DIR   TinySOL's root (Strings/, Winds/, ...)
    --vocalset DIR  VocalSet 1.1's FULL/ folder
    --rebuilt DIR   the prototype's rebuilt notes
                    (notes/instrument-tones/rebuilt in the project files; the
                    cello also with start-phase seeds 1-3)
    --iowa DIR      optional: University of Iowa MIS cello file, for C10

    python tools/check_instrument_tone_claims.py --organ ... --tinysol ... \
        --vocalset ... --rebuilt ... [--iowa ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


def report(claim, text, value):
    print(f"{claim:4s} {text:<92s} {value}")


def et(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def cents(a, b):
    return 1200 * np.log2(a / b)


def read_mono(path):
    x, fs = sf.read(path, always_2d=True)
    return x.mean(axis=1), fs


def peak_frequency(x, fs, guess, span_cents=80):
    """Frequency of the largest spectral peak within span_cents of guess:
    Hann window, 8x zero padding, parabola through the log magnitudes."""
    n = len(x)
    spectrum = np.abs(np.fft.rfft(x * np.hanning(n), 8 * n))
    freqs = np.fft.rfftfreq(8 * n, 1 / fs)
    band = np.flatnonzero(np.abs(cents(np.maximum(freqs, 1e-9), guess)) < span_cents)
    i = band[np.argmax(spectrum[band])]
    a, b, c = np.log(spectrum[i - 1 : i + 2])
    return freqs[i] + 0.5 * (a - c) / (a - 2 * b + c) * (freqs[1] - freqs[0])


def heterodyne(x, fs, f0, k, periods=4):
    """Complex envelope of harmonic k: amplitude 2|z|, at every sample."""
    t = np.arange(len(x)) / fs
    z = x * np.exp(-2j * np.pi * k * f0 * t)
    n = int(round(periods * fs / f0))
    return 2 * np.convolve(z, np.ones(n) / n, mode="same")


def harmonic_levels(x, fs, f0, n_harmonics=8, span=None):
    """Median amplitude [dB re the loudest] of harmonics 1..n over span (s, s)."""
    i0, i1 = (int(s * fs) for s in span) if span else (0, len(x))
    levels = np.array([np.median(np.abs(heterodyne(x, fs, f0, k)[i0:i1])) for k in range(1, n_harmonics + 1)])
    return 20 * np.log10(levels / levels.max())


def f0_contour(x, fs, f0, hop=0.005):
    """Fundamental's frequency over time [Hz] from the phase slope of harmonic 1
    (or 2 where the fundamental is weak), low-passed at 20 Hz, on a hop grid."""
    strongest = (
        1 if np.median(np.abs(heterodyne(x, fs, f0, 1))) >= np.median(np.abs(heterodyne(x, fs, f0, 2))) else 2
    )
    z = heterodyne(x, fs, f0, strongest, periods=2)
    phase = np.unwrap(np.angle(z))
    inst = np.gradient(phase) * fs / (2 * np.pi) / strongest + f0
    sos = signal.butter(2, 20, fs=fs, output="sos")
    inst = signal.sosfiltfilt(sos, inst)
    return inst[:: int(hop * fs)]


def level_db(x, fs, win=0.05):
    n = int(win * fs)
    return np.array(
        [20 * np.log10(np.sqrt(np.mean(x[i : i + n] ** 2)) + 1e-12) for i in range(0, len(x) - n, n // 2)]
    )


# ------------------------------------------------------------------ organ
def check_organ(root):
    principal = root / "HVPrincipal8"
    offsets = []
    for path in sorted(principal.glob("*.wav")):
        midi = int(path.name[:3])
        x, fs = read_mono(path)
        offsets.append(cents(peak_frequency(x[int(0.8 * fs) : int(2.3 * fs)], fs, et(midi)), et(midi)))
    offsets = np.array(offsets)
    report(
        "C1",
        f"Principal 8', {len(offsets)} notes: largest |cents from ET at A4 = 440 Hz|",
        f"{np.abs(offsets).max():.2f}",
    )
    report("C1", "Principal 8': median |cents from ET|", f"{np.median(np.abs(offsets)):.2f}")

    worst = 0.0
    for stop in ("HVPrincipal8", "POSGedakt8", "HVTrumpet8"):
        x, fs = read_mono(root / stop / "060-C.wav")
        seg = x[int(0.8 * fs) : int(2.3 * fs)]
        f0 = peak_frequency(seg, fs, et(60))
        levels = harmonic_levels(seg, fs, f0, 10)
        for k in range(1, 11):
            if levels[k - 1] > -40:
                worst = max(worst, abs(cents(peak_frequency(seg, fs, k * f0, 30), k * f0)))
    report(
        "C2",
        "C4 of three stops: largest |cents| of a harmonic (1-10, within 40 dB of loudest) from k f0",
        f"{worst:.2f}",
    )

    largest = (0.0, None)
    for midi in range(57, 65):
        path = next(principal.glob(f"{midi:03d}-*.wav"))
        x, fs = sf.read(path, always_2d=True)
        seg = x[int(0.8 * fs) : int(2.3 * fs)]
        f0 = peak_frequency(seg.mean(axis=1), fs, et(midi))
        both = [harmonic_levels(seg[:, ch], fs, f0, 4) for ch in (0, 1)]
        diff = np.abs(both[0] - both[1])
        if diff.max() > largest[0]:
            largest = (diff.max(), (midi, int(np.argmax(diff)) + 1))
    report(
        "C3",
        "Principal 8' notes 57-64, harmonics 1-4: largest left-right level difference [dB]",
        f"{largest[0]:.1f} (note {largest[1][0]}, harmonic {largest[1][1]})",
    )

    # Each channel alone, since C3 shows that one microphone can change a single
    # harmonic's level by more than 15 dB.
    stereo, fs = sf.read(root / "POSGedakt8" / "060-C.wav", always_2d=True)
    seg = stereo[int(0.8 * fs) : int(2.3 * fs)]
    f0 = peak_frequency(seg.mean(axis=1), fs, et(60))
    for channel, name in ((0, "left"), (1, "right")):
        levels = harmonic_levels(seg[:, channel], fs, f0, 7)
        report(
            "C4",
            f"Gedackt 8' C4, {name}: harmonics 2-7 [dB re harmonic 1]",
            " ".join(f"{v:.1f}" for v in levels[1:]),
        )


# ------------------------------------------------------------------ TinySOL
TINYSOL = {
    "cello": ("Strings/Violoncello/ordinario/Vc-ord-C3-mf-3c-N.wav", 48),
    "viola": ("Strings/Viola/ordinario/Va-ord-G3-mf-3c-N.wav", 55),
    "violin2": ("Strings/Violin/ordinario/Vn-ord-E4-mf-3c-N.wav", 64),
    "violin1": ("Strings/Violin/ordinario/Vn-ord-C5-mf-2c-N.wav", 72),
    "bassoon": ("Winds/Bassoon/ordinario/Bn-ord-C3-mf-N-R100u.wav", 48),
    "oboe": ("Winds/Oboe/ordinario/Ob-ord-E4-mf-N-N.wav", 64),
    "clarinet": ("Winds/Clarinet_Bb/ordinario/ClBb-ord-G4-mf-N-N.wav", 67),
    "flute": ("Winds/Flute/ordinario/Fl-ord-C5-mf-N-T17d.wav", 72),
}


def check_tinysol(root, rebuilt):
    offsets, spreads, fidelity = [], {}, []
    for name, (rel, midi) in TINYSOL.items():
        x, fs = read_mono(root / rel)
        mid = x[int(0.3 * len(x)) : int(0.7 * len(x))]
        f0 = peak_frequency(mid, fs, et(midi))
        offsets.append(cents(f0, et(midi)))
        contour = f0_contour(x, fs, f0)
        n = len(contour)
        spreads[name] = np.std(cents(contour[int(0.3 * n) : int(0.7 * n)], f0))
        y, _ = read_mono(rebuilt / f"{name}_rebuilt_asplayed.wav")
        span = (0.3 * len(y) / fs, 0.7 * len(y) / fs)
        recorded_levels = harmonic_levels(x, fs, f0, 8, span)
        rebuilt_levels = harmonic_levels(y, fs, f0, 8, span)
        fidelity.append(np.mean(np.abs(recorded_levels - rebuilt_levels)))
    report("C5", "TinySOL, 8 notes: largest |cents from ET|", f"{np.max(np.abs(offsets)):.1f}")
    report(
        "C5",
        "TinySOL: pitch standard deviation in the middle 40% [cents], smallest..largest",
        f"{min(spreads.values()):.1f}..{max(spreads.values()):.1f}",
    )
    report(
        "C6",
        "TinySOL rebuilt as played vs recorded: mean |level difference| of harmonics 1-8 [dB], worst note",
        f"{max(fidelity):.2f}",
    )

    # The recorded segment the prototype rebuilt, so both are measured over the same
    # span; and the rebuild with four different random start phases, because a
    # harmonic's measured roughness depends on them: the heterodyne's four-period
    # average does not fully reject a strong neighbor while the pitch moves.
    x, fs = read_mono(rebuilt / "cello_recorded.wav")
    rebuilds = [read_mono(rebuilt / "cello_rebuilt_asplayed.wav")[0]]
    rebuilds += [read_mono(rebuilt / f"cello_rebuilt_asplayed_seed{s}.wav")[0] for s in (1, 2, 3)]
    f0 = peak_frequency(x[int(0.3 * len(x)) : int(0.7 * len(x))], fs, et(48))

    def roughness(z):
        step = int(0.005 * fs)
        out = []
        for k in range(1, 9):
            env = 20 * np.log10(
                np.abs(heterodyne(z, fs, f0, k))[int(0.3 * len(z)) : int(0.7 * len(z)) : step] + 1e-12
            )
            out.append(np.mean(np.abs(np.diff(env))))
        return np.array(out)

    recorded = roughness(x)
    rebuilt_rough = np.array([roughness(y) for y in rebuilds])
    report(
        "C7",
        "cello, harmonics 1-8: mean |level change| per 5 ms [dB], recorded",
        " ".join(f"{v:.2f}" for v in recorded),
    )
    report(
        "C7",
        "same, rebuilt as played, 4 start-phase seeds: smallest..largest",
        " ".join(
            f"{a:.2f}..{b:.2f}" for a, b in zip(rebuilt_rough.min(0), rebuilt_rough.max(0), strict=True)
        ),
    )
    report(
        "C7",
        "cello: harmonics rougher than recorded by more than 0.05 dB in every seed",
        ", ".join(str(k + 1) for k in np.flatnonzero((rebuilt_rough > recorded + 0.05).all(axis=0)))
        or "none",
    )


# ------------------------------------------------------------------ VocalSet
CHOIR = {  # part: [(singer, recorded MIDI note)]; the first is the solo voice
    "bass": [("male8", 48), ("male6", 48), ("male4", 48)],
    "tenor": [("male6", 60), ("male8", 60), ("male4", 60)],
    "alto": [("female4", 60), ("female8", 72)],
    "soprano": [("female5", 72), ("female4", 72)],
}


def long_notes(path, threshold_db=-25, min_dur=0.8):
    x, fs = read_mono(path)
    block = int(0.05 * fs)
    levels = np.array([np.sqrt(np.mean(x[i : i + block] ** 2)) for i in range(0, len(x) - block, block)])
    loud = levels > levels.max() * 10 ** (threshold_db / 20)
    edges = np.flatnonzero(np.diff(np.r_[0, loud.astype(int), 0]))
    spans = zip(edges[::2], edges[1::2], strict=True)
    return x, fs, [(a * block, b * block) for a, b in spans if (b - a) * 0.05 >= min_dur]


def take(root, singer, midi, vowel="a"):
    short = singer[0] + singer.lstrip("femal")
    x, fs, spans = long_notes(
        root / singer / "long_tones" / "straight" / f"{short}_long_straight_{vowel}.wav"
    )
    best = None
    for a, b in spans:
        seg = x[max(a - int(0.05 * fs), 0) : b + int(0.2 * fs)]
        f0 = peak_frequency(seg[len(seg) // 3 : 2 * len(seg) // 3], fs, et(midi), 100)
        miss = abs(cents(f0, et(midi)))
        if best is None or miss < best[0]:
            best = (miss, seg, f0)
    return best[1], fs, best[2]


def check_vocalset(root, rebuilt):
    scoops, swells, spreads = [], [], []
    for singers in CHOIR.values():
        for singer, midi in singers:
            x, fs, f0 = take(root, singer, midi)
            contour = f0_contour(x, fs, f0)
            level = level_db(x, fs)
            n = len(contour)
            steady_level = np.median(level[len(level) // 3 : 2 * len(level) // 3])
            # Entrance: from the first window within 10 dB of the steady level, where
            # the fundamental is strong enough for its phase slope to be read.
            start = np.flatnonzero(level > steady_level - 10)[0] * 0.025
            # Pitch in the entrance: the spectral peak nearest the note (within 300 cents)
            # in 40 ms windows every 10 ms over the first 0.3 s, read on the harmonic that
            # is stronger of the first two in the steady part (higher harmonics lie too
            # close to their neighbors in cents for a 300-cent search).
            center = np.median(contour[n // 3 : 2 * n // 3])
            mid = x[len(x) // 3 : 2 * len(x) // 3]
            k = 1 + int(np.argmax(harmonic_levels(mid, fs, center, 2)))
            win = int(0.04 * fs)
            readings = [
                peak_frequency(x[i : i + win], fs, k * center, 300) / k
                for i in range(int(start * fs), int((start + 0.3) * fs), int(0.01 * fs))
            ]
            scoops.append(np.max(np.abs(cents(np.array(readings), center))))
            swells.append(np.flatnonzero(level > steady_level - 3)[0] * 0.025 - start)
            spreads.append(np.std(cents(contour[int(0.3 * n) : int(0.7 * n)], f0)))
    report(
        "C8",
        "VocalSet, 10 choir takes: largest pitch distance from the note in the first 0.3 s [cents]",
        f"{max(scoops):.0f}",
    )
    report(
        "C8",
        "VocalSet, 10 choir takes: longest time to come within 3 dB of the steady level [s]",
        f"{max(swells):.2f}",
    )
    report(
        "C8",
        "VocalSet, 10 choir takes: pitch standard deviation in the middle 40% [cents], range",
        f"{min(spreads):.1f}..{max(spreads):.1f}",
    )

    info = json.loads((rebuilt / "voices_a" / "round3.json").read_text())
    worst = 0.0
    for part in CHOIR:
        singer, midi = CHOIR[part][0]
        x, fs, f0 = take(root, singer, midi)
        y, _ = read_mono(rebuilt / "voices_a" / f"{part}_rebuilt_same_pitch.wav")
        skip = int(info[part]["skipped_s"] * fs)
        n = min(len(x) - skip, len(y))
        span = (0.3 * n / fs, 0.7 * n / fs)
        diff = np.mean(
            np.abs(
                harmonic_levels(x[skip : skip + n], fs, f0, 8, span) - harmonic_levels(y[:n], fs, f0, 8, span)
            )
        )
        worst = max(worst, diff)
    report(
        "C9",
        "VocalSet solo voices rebuilt at recorded pitch vs recorded: mean |level diff| h1-8 [dB], worst",
        f"{worst:.2f}",
    )

    rms = {}
    for part, (singer, midi) in ((p, s[0]) for p, s in CHOIR.items()):
        x, fs, _ = take(root, singer, midi)
        rms[part] = 20 * np.log10(np.sqrt(np.mean(x[len(x) // 3 : 2 * len(x) // 3] ** 2)))
    report(
        "C12",
        "VocalSet solo takes: recorded RMS level, loudest minus quietest [dB]",
        f"{max(rms.values()) - min(rms.values()):.1f}",
    )


# ------------------------------------------------------------------ the library


def check_library(rebuilt):
    """so.harmonic_tracks and HarmonicTracks.to_sound, measured by heterodyne like the rest.

    The inputs are the recorded segments the prototype rebuilt (the TinySOL notes and
    the four solo voices), so the library is checked on the notes Cho heard."""
    import sonore as so

    fidelity, pitch_error = [], []
    for name, (_, midi) in TINYSOL.items():
        x, fs = read_mono(rebuilt / f"{name}_recorded.wav")
        tracks = so.harmonic_tracks(so.Sound(x, fs))
        target = et(midi)
        y = tracks.to_sound(target).data[:, 0]
        mid = slice(int(0.3 * len(y)), int(0.7 * len(y)))
        same = tracks.to_sound().data[:, 0]
        f0 = peak_frequency(x[mid], fs, tracks.f0, 80)
        # A note with vibrato has its spectral peak a little off its median pitch; the
        # rebuilt note should be off its target by the same cents as the recording.
        pitch_error.append(abs(cents(peak_frequency(y[mid], fs, target, 80), target) - cents(f0, tracks.f0)))
        span = (0.3 * len(same) / fs, 0.7 * len(same) / fs)
        recorded, rebuilt_levels = harmonic_levels(x, fs, f0, 8, span), harmonic_levels(same, fs, f0, 8, span)
        fidelity.append(np.mean(np.abs(recorded - rebuilt_levels)))
    report(
        "C13",
        "library, 8 TinySOL notes rebuilt at ET: largest |cents off target - recording's cents off its f0|",
        f"{max(pitch_error):.2f}",
    )
    report(
        "C13",
        "library, same notes at recorded pitch: mean |level diff| h1-8 [dB], worst",
        f"{max(fidelity):.2f}",
    )

    # Voices moved with keep="envelope": harmonic k of the moved note should have the level
    # the recording's harmonics have at k times the new frequency (linear in dB between them).
    worst = 0.0
    for part, shift in (("tenor", -5), ("alto", 4), ("bass", 3), ("soprano", -3)):
        x, fs = read_mono(rebuilt / "voices_a" / f"{part}_recorded.wav")
        tracks = so.harmonic_tracks(so.Sound(x, fs))
        skip = tracks.settled()
        new = tracks.f0 * 2 ** (shift / 12)
        y = tracks.to_sound(new, keep="envelope", skip=skip).data[:, 0]
        span_x = (skip + 0.3 * len(y) / fs, skip + 0.7 * len(y) / fs)
        span_y = (0.3 * len(y) / fs, 0.7 * len(y) / fs)
        f0 = peak_frequency(x[int(span_x[0] * fs) : int(span_x[1] * fs)], fs, tracks.f0, 80)
        n_recorded = min(40, int(0.45 * fs / f0))
        recorded = harmonic_levels(x, fs, f0, n_recorded, span_x)
        k = np.arange(1, 13)
        k = k[k * new < n_recorded * f0]
        expected = np.interp(k * new, np.arange(1, n_recorded + 1) * f0, recorded)
        moved = harmonic_levels(y, fs, new, int(k[-1]), span_y)
        # Both are in dB re their own loudest; compare the shapes over the strong harmonics.
        strong = expected > -40
        offset = np.median((moved - expected)[strong])
        worst = max(worst, np.mean(np.abs(moved - expected - offset)[strong]))
    report(
        "C14",
        "library, 4 voices moved 3-5 semitones, keep=envelope: mean |level - envelope| [dB], worst",
        f"{worst:.2f}",
    )

    # Harmonic numbering: a harmonic within 40 dB of the loudest that jumps by more than
    # 6 dB in one 5 ms hop of its raw (unsmoothed) track, inside the steady part, was the
    # mark of a higher harmonic given the wrong number, heard as a click on the cello.
    jumps = {}
    for name in TINYSOL:
        x, fs = read_mono(rebuilt / f"{name}_recorded.wav")
        raw = so.harmonic_tracks(so.Sound(x, fs), smooth_hz=None)
        inside = raw._steady_hops()
        level = 20 * np.log10(raw.amp[:, inside] + 1e-12)
        strong = np.median(level, axis=1) > np.median(level, axis=1).max() - 40
        steps = np.abs(np.diff(level[strong], axis=1))
        jumps[name] = int(np.sum(steps > 6))
    report(
        "C16",
        "library, raw tracks: hops where a strong harmonic jumps > 6 dB, per note",
        " ".join(f"{name} {count}" for name, count in jumps.items()),
    )

    # Notes made longer and shorter: no level step larger than the recording's own.
    x, fs = read_mono(rebuilt / "cello_recorded.wav")
    tracks = so.harmonic_tracks(so.Sound(x, fs))

    def largest_step(z):
        block = int(0.01 * fs)
        level = np.array([np.sqrt(np.mean(z[i : i + block] ** 2)) for i in range(0, len(z) - block, block)])
        inside = 20 * np.log10(level[30:-40] + 1e-12)  # past the attack, before the ending
        return np.max(np.abs(np.diff(inside)))

    steps = [largest_step(tracks.to_sound(duration=d).data[:, 0]) for d in (None, 2.0, 14.0)]
    report(
        "C15",
        "library, cello largest 10 ms level step [dB]: recorded / rebuilt 7.35 s / 2 s / 14 s",
        f"{largest_step(x):.2f} / {steps[0]:.2f} / {steps[1]:.2f} / {steps[2]:.2f}",
    )


# ------------------------------------------------------------------ rest
def check_iowa(root):
    x, fs = read_mono(root / "Cello.arco.mf.sulC.C3C4.mono.aif")
    seg = x[int(2 * fs) : int(5 * fs)]  # the first note, C3
    report(
        "C10",
        "Iowa MIS cello, first note of the C3-C4 file: cents from ET C3",
        f"{cents(peak_frequency(seg, fs, et(48), 100), et(48)):.0f}",
    )


def check_room():
    import sonore as so

    fs = 44100
    ir = so.synth_ir(0.85, fs, drr_db=8.0, rng=np.random.default_rng(1)).data[:, 0]
    sos = signal.butter(4, [500, 1000], btype="band", fs=fs, output="sos")
    band = signal.sosfiltfilt(sos, ir)
    decay = 10 * np.log10(np.cumsum(band[::-1] ** 2)[::-1] / np.sum(band**2))
    i20, i40 = np.argmax(decay < -20), np.argmax(decay < -40)
    report(
        "C11",
        "synth_ir(0.85, drr_db=8): RT60 at 500-1000 Hz from the -20 to -40 dB slope [s]",
        f"{(i40 - i20) / fs * 3:.2f}",
    )
    beat_c4_e4 = abs(4 * et(64) - 5 * et(60))
    beat_c3_e4 = abs(2 * et(64) - 5 * et(48))
    report(
        "C11",
        "beat rates in ET [Hz]: C4-E4 (5th vs 4th harmonic) / C3-E4 (5th vs 2nd)",
        f"{beat_c4_e4:.1f} / {beat_c3_e4:.1f}",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("organ", "tinysol", "vocalset", "rebuilt", "iowa"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.organ:
        check_organ(args.organ)
    if args.tinysol and args.rebuilt:
        check_tinysol(args.tinysol, args.rebuilt)
    if args.vocalset and args.rebuilt:
        check_vocalset(args.vocalset, args.rebuilt)
    if args.iowa:
        check_iowa(args.iowa)
    if args.rebuilt:
        check_library(args.rebuilt)
    check_room()
