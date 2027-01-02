# Measured instrument notes

These files hold measurements of recorded single notes, made by
`tools/make_instrument_tones.py` with `so.harmonic_tracks`: for each note, the level of each
harmonic every 5 ms (in dB, as float16), the pitch contour as a ratio to the note's median
pitch, and the spectrum and level of the noise left when the harmonics are removed. The
gallery rebuilds notes from them with `HarmonicTracks.to_sound`; the recordings themselves are
not here. The design is in `docs/design/music/instrument-tones.md`.

The measurements are adaptations of the recordings, so each file carries the license of the
set it was measured from. They are not part of the sonore package, whose code is MIT licensed.

## organ.npz

Measured from Lars Palo's sample set of the organ of the Piteå School of Music (Grönlunds,
1989): the stop the set names HVPrincipal8 (Principal 8′), MIDI notes 36 to 84 (C2 to C6), both microphones.
The set is published at <https://familjenpalo.se/vpo/download/> under the Creative Commons
Attribution-ShareAlike 2.5 license (<https://creativecommons.org/licenses/by-sa/2.5/>).

**This file is licensed under CC BY-SA 2.5.** Credit: measurements of the Piteå School of
Music organ sample set by Lars Palo. Sounds built from it, such as the gallery's rebuilt organ
notes, are adaptations too and carry the same license and credit.

## strings.npz

Measured from TinySOL (Cella, Ghisi, Lostanlen, Lévy, Fineberg & Maresz, 2020; Zenodo record
3685367), the ordinary (ordinario) mezzo-forte notes of the cello (MIDI 36 to 64), viola (48
to 72), and violin (55 to 84), recorded at IRCAM. TinySOL is published under the Creative
Commons Attribution 4.0 license (<https://creativecommons.org/licenses/by/4.0/>).

**This file is licensed under CC BY 4.0.** Credit: measurements of TinySOL (IRCAM Studio
On Line), by Cella et al. (2020).

## voices.npz

Measured from VocalSet (Wilkins, Seetharaman, Wahl & Pardo, 2018; Zenodo record 1442513,
file `VocalSet11.zip`): the straight long tones on the vowel "a" of singers male4, male6,
male8, female4, female5, and female8, one take of every C and F each sang. VocalSet is
published under the Creative Commons Attribution 4.0 license.

**This file is licensed under CC BY 4.0.** Credit: measurements of VocalSet by Wilkins et al.
(2018).

## Remaking them

Download the three sets, decode the organ's WavPack files to WAV with ffmpeg, and run

    python tools/make_instrument_tones.py --organ DIR --tinysol DIR --vocalset DIR

as its docstring describes. The organ set's md5 is `d9f08974986a96ad3be98444938c06a0`.
