"""How the CheapTrick envelope and the D4C aperiodicity depend on the sound's level.

Both add a power floor before a logarithm or a division. The floor is 1e-12 times
the channel's mean power (``_power_floor`` in sonore/views/spectral_envelope.py), so
that scaling a sound by g scales its envelope by exactly g**2 and leaves its
aperiodicity alone. Before 0.12.0 the floor was an absolute 1e-12, which decided
more and more bins the quieter the recording (issue #352).

This script measures, on the stored sentence excerpt of
tests/data/pyworld_reference.npz and on the gallery's male and female sentences:

1. the largest change, in dB, of the envelope and of the aperiodicity when the
   sound is scaled by -40, -60, -80 and -100 dB (after undoing the g**2);
2. how far the relative floor moves each sound's envelope and aperiodicity from
   the absolute floor at the sound's own level (the change in output this fix makes);
3. if pyworld is installed, the envelope's distance from WORLD's CheapTrick at each
   level, and WORLD's own change with level, as in the review script ``scale.py``
   (notes/design-doc-review/2026-12-30-batch2/world/).

    python tools/measure_envelope_level.py
"""

from pathlib import Path

import numpy as np
import soundfile as sf

import sonore as so
from sonore.views import aperiodicity as aperiodicity_module
from sonore.views import spectral_envelope as envelope_module

ROOT = Path(__file__).resolve().parents[1]
GAINS_DB = (-40, -60, -80, -100)


def stored_sentence():
    reference = np.load(ROOT / "tests" / "data" / "pyworld_reference.npz")
    return so.Sound(reference["sentence_sound"], 16000), (reference["sentence_t"], reference["sentence_f0"])


def gallery_sentence(name):
    samples, fs = sf.read(ROOT / "docs" / "speech" / f"{name}.flac")
    track = np.loadtxt(ROOT / "docs" / "speech" / f"{name}_f0.csv", delimiter=",", skiprows=2)
    return so.Sound(samples, fs), (track[:, 0], track[:, 1])


def analyze(sound, track):
    envelope = so.pitch_adaptive_envelope(sound, track).data[0]
    aperiodicity = so.band_aperiodicity(sound, track).data[0]
    return envelope, aperiodicity


def largest_db_change(new, old):
    return float(np.max(np.abs(10 * np.log10(new / old))))


def analyze_with_absolute_floor(sound, track):
    """The analyses as they were before the fix: the floor fixed at 1e-12."""
    original = envelope_module._power_floor
    absolute = lambda samples: 1e-12  # noqa: E731
    envelope_module._power_floor = absolute
    aperiodicity_module._power_floor = absolute
    try:
        return analyze(sound, track)
    finally:
        envelope_module._power_floor = original
        aperiodicity_module._power_floor = original


def main():
    sounds = {
        "stored sentence excerpt": stored_sentence(),
        "male sentence (bdl a0131)": gallery_sentence("bdl_arctic_a0131"),
        "female sentence (slt a0131)": gallery_sentence("slt_arctic_a0131"),
    }
    for label, (sound, track) in sounds.items():
        rms = float(np.sqrt(np.mean(sound.data[:, 0] ** 2)))
        print(f"{label}: RMS {20 * np.log10(rms):.1f} dB re 1")
        envelope, aperiodicity = analyze(sound, track)
        for gain_db in GAINS_DB:
            gain = 10 ** (gain_db / 20)
            quiet = so.Sound(sound.data * gain, sound.fs)
            quiet_envelope, quiet_aperiodicity = analyze(quiet, track)
            print(
                f"  scaled by {gain_db:4d} dB: envelope moves at most "
                f"{largest_db_change(quiet_envelope, envelope * gain**2):.1e} dB, aperiodicity at most "
                f"{largest_db_change(quiet_aperiodicity, aperiodicity):.1e} dB"
            )
        old_envelope, old_aperiodicity = analyze_with_absolute_floor(sound, track)
        envelope_change = np.abs(10 * np.log10(envelope / old_envelope))
        moved = envelope_change > 0.1
        highest_moved = 10 * np.log10(old_envelope[moved].max()) if moved.any() else float("nan")
        print(
            f"  relative vs absolute floor at this level: envelope median "
            f"{np.median(envelope_change):.1e} dB, "
            f"largest {envelope_change.max():.2f} dB; {100 * moved.mean():.2f}% of time-frequency cells move "
            f"by more than 0.1 dB, all of them at or below {highest_moved:.0f} dB re 1 before the fix; "
            f"aperiodicity largest {largest_db_change(aperiodicity, old_aperiodicity):.1e} dB"
        )

    try:
        import pyworld
    except ImportError:
        print("pyworld is not installed: the comparison with WORLD is skipped")
        return
    sound, (times, f0) = sounds["stored sentence excerpt"]
    samples = sound.data[:, 0]
    world_full = pyworld.cheaptrick(np.ascontiguousarray(samples), f0, times, 16000, q1=-0.09)
    print("stored sentence excerpt against pyworld's CheapTrick (first and last 3 windows, 0 Hz left out):")
    for gain_db in (0, *GAINS_DB):
        gain = 10 ** (gain_db / 20)
        quiet = np.ascontiguousarray(samples * gain)
        ours = so.pitch_adaptive_envelope(so.Sound(quiet, 16000), (times, f0)).data[0].T
        world = pyworld.cheaptrick(quiet, f0, times, 16000, q1=-0.09)
        gap = np.abs(10 * np.log10(ours / world))[3:-3, 1:]
        world_own = np.abs(10 * np.log10(world / (world_full * gain**2)))[3:-3, 1:]
        print(
            f"  {gain_db:4d} dB: sonore vs WORLD median {np.median(gap):.3f} dB, 95th percentile "
            f"{np.percentile(gap, 95):.2f} dB; WORLD vs WORLD at full scale, 95th percentile "
            f"{np.percentile(world_own, 95):.2f} dB"
        )


if __name__ == "__main__":
    main()
