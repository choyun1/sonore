# HRIR data on demand

sonore spatializes with measured HRIRs but ships none. This note covers how
it fetches them.

This is the note rewritten on 2026-12-12 to the writing rule (see
"Writing" in `philosophy.md`); nothing it describes changed. The earlier
text is kept at
[commit ffa9708](https://github.com/choyun1/sonore/blob/ffa9708/docs/design/spatial/hrir-data.md).

## In short

**The problem.** sonore needs measured HRIRs to place sounds around a
listener, but PKU-IOA, the set it uses, publishes no terms of use, so
sonore cannot bundle or rehost it.

**What is done.** `so.load_hrirs("pku-ioa")` downloads one SOFA file per
distance from sofacoustics.org on first use, checks it against a pinned
SHA-256 and caches it. The SOFA copy is the mirror image of the original
files, and the loader flips its azimuth back; checked against Cho's copy
of the original files, every response then matches exactly.

## Terms

- **HRIR** (head-related impulse response): the response measured at one
  ear to a click from one direction and distance.
- **SOFA**: the AES69 file format for such measurements, read here with
  `h5py`.
- **Azimuth**: the horizontal angle of a source, 0° straight ahead.
  PKU-IOA counts it clockwise (90° is the right), SOFA counter-clockwise
  (90° is the left).
- **SHA-256**: a checksum of a file's bytes; a file whose checksum differs
  from the pinned one is not the file that was checked.

## Which database

PKU-IOA (Qu et al., 2009): KEMAR, 8 distances from 20 to 160 cm, elevation
-40 to 90 degrees, 793 directions per distance, 65536 Hz, 1024 taps. It is one
of the few public sets that varies distance as well as direction, so a source
can move toward or away from the head.

Its terms of use are not published: the database readme carries a copyright
line only. So sonore never bundles or rehosts it. It downloads the copy that
the SOFA conventions project serves, one SOFA file of about 13 MB per distance,
from <https://sofacoustics.org/data/database/pku-ioa/>. Users cite Qu et al.
(2009).

That copy is the left-right mirror image of the original `.dat` files: it
keeps PKU-IOA's clockwise azimuth in SOFA's counter-clockwise field. Checked
on 2026-10-01 against a full set of `.dat` files: after flipping the azimuth,
every IR matches exactly, and only then does a source on the right reach the
right ear first and louder (+15 dB, 39 samples earlier at 1 m). The registry
marks the copy, and the loader flips it back.

## Behavior

- `load_hrirs("pku-ioa", distances=(100,))` returns one `HRIRSet`. Distances
  are in cm, as in head-centered coordinates. The default is 1 m only (13 MB);
  ask for several distances to get distance-dependent interpolation, or
  `distances="all"` for all 8 (104 MB).
- Each file is downloaded once into a cache directory, checked against a
  pinned SHA-256, and moved into place only after the check passes. A
  half-finished or tampered download never lands in the cache.
- The cache directory is `$SONORE_DATA_DIR` if set, else the platform's user
  cache directory (`~/.cache/sonore` on Linux, `~/Library/Caches/sonore` on
  macOS, `%LOCALAPPDATA%\sonore\Cache` on Windows).
- `HRIRSet.concat` merges sets with the same sampling rate and length, so the
  per-distance files become one set.
- Downloading uses the standard library, so it adds no dependency. Reading SOFA
  needs `h5py`, already the `sofa` extra.
- `HRIRSet.from_pku_ioa` also searches subfolders, so the original `.dat`
  layout (`dist20/elev-40/azi0_elev-40_dist20.dat`, ...) loads directly.

## Verification

`tools/check_pku_ioa_sofa.py`, run where the network allows it:

1. downloads the 8 SOFA files and prints their SHA-256 for the registry;
2. given a local copy of the original `.dat` files, checks that every SOFA
   position and IR matches the `.dat` set, which catches a coordinate
   convention mismatch between the two sources.

Tests never touch the network: they write small SOFA files and serve them
through a patched download function.

## Not covered

Other databases. The registry is a dictionary, so adding one is a name, a
base URL, file names and hashes.
