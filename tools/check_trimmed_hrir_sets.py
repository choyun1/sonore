"""Check for docs/design/spatial/moving-sound.md, D4 (What came of it, 2026-12-30).

MIT KEMAR's HRIRs start about 0.9 ms after the sound left the loudspeaker,
far less than the 4.1 ms of travel at the 1.4 m they were measured at, so a
source rendered nearer than about 1.1 m would need a negative delay. This
prints, for a still source at azimuth 30 degrees and several distances,
whether so.move_sound and so.spatialize render it, how far apart the two
are (difference power over spatialize's power, in dB), and where the left
ear's output first rises above 1e-6 of the peak (a value of 0 would mean
the start of the response was cut).

    python tools/check_trimmed_hrir_sets.py [path/to/MIT_KEMAR_normal_pinna.sofa]

The default path is where Debian's libmysofa package installs the file.
"""

import sys
import warnings

import numpy as np

import sonore as so

path = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/libmysofa/MIT_KEMAR_normal_pinna.sofa"
warnings.simplefilter("ignore")
kemar = so.HRIRSet.from_sofa(path)
noise = so.gaussian_noise(0.3, kemar.fs, rng=0)
print("distance [cm]   move_sound vs spatialize [dB]   first sample above 1e-6 of peak (left ear)")
for distance in (200, 140, 120, 110, 100, 50, 25):
    try:
        moving = so.move_sound(noise, so.hcc_trajectory(distance, 0, 30), kemar).data
    except ValueError as error:
        print(f"{distance:>13}   move_sound refused: {error}")
        continue
    still = so.spatialize(noise, so.hcc_to_rect(distance, 0, 30), kemar).data
    n = min(len(moving), len(still))
    difference_db = 10 * np.log10(np.mean((moving[:n] - still[:n]) ** 2) / np.mean(still**2))
    first = int(np.argmax(np.abs(still[:, 0]) > 1e-6 * np.abs(still).max()))
    print(f"{distance:>13}   {difference_db:>27.1f}   {first:>8}")
