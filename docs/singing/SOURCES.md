# Singing recordings

Short excerpts from VocalSet, played on the gallery page "The singing voice"
(docs/gallery/music/singing.py) beside the page's synthetic voice, so that a
listener can hear what the synthesis leaves out (docs/design/music/singing-page.md,
D5). They are cut by `tools/make_singing_clips.py`, which gives each clip's take
and times; the only change is a 20 ms fade at each end.

| File | Singer (VocalSet's voice type) | What is sung | Take | Times |
|---|---|---|---|---|
| `m8_oo_C3.flac` | male8 (bass) | "oo" held on C3, straight tone | `male8/long_tones/straight/m8_long_straight_u.wav` | 0.8 to 2.6 s |
| `f5_oo_C5.flac` | female5 (mezzo-soprano) | "oo" held on C5, straight tone | `female5/long_tones/straight/f5_long_straight_u.wav` | 7.5 to 9.5 s |
| `m6_scale_ah_straight.flac` | male6 (baritone) | a scale on "ah", C3 to D4 and back, straight tone | `male6/scales/straight/m6_scales_straight_a.wav` | 0.3 to 8.0 s |
| `m6_scale_ah_vibrato.flac` | male6 (baritone) | the same scale sung with vibrato | `male6/scales/vibrato/m6_scales_vibrato_a.wav` | 0.7 to 8.7 s |

**Source.** VocalSet 1.1: Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B.
(2018). VocalSet: A singing voice dataset. *Proc. ISMIR 2018*, 468–474.
Zenodo record 1442513 (file `VocalSet11.zip`), DOI
[10.5281/zenodo.1193957](https://doi.org/10.5281/zenodo.1193957).

**License.** Creative Commons Attribution 4.0 International
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), as listed on the
Zenodo record. The excerpts are modified only by cutting and by the fades
above.
