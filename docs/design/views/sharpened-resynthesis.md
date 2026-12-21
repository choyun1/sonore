# Back to sound from a sharpened picture: synchrosqueezing and partials

Status: **accepted by Cho 2026-12-12: D1 to D12 as recommended.** Synchrosqueezing,
Kaiser windows in reassignment (`so.synchrosqueeze`) and partials (`so.partial_tracks`)
are built, and so is the gallery section (D11). This
note covers the roadmap item "routes back to sound from a sharpened
time-frequency picture: a synchrosqueezed STFT (the coefficients moved in
frequency only, so it stays exactly invertible) and partials tracked on the
reassigned spectrogram, played by an oscillator bank (as in Fitz & Haken's
Loris)", and proposes to fold in the neighboring item "peak-based
sinusoidal modeling (McAulay & Quatieri, 1986) alongside the channel
oscillator bank". AI-assisted (Claude). It is written to the writing rule
"every claim says what it means" (sonore-infer `docs/README.md`).

Revised the same day after reading Fitz & Haken (2002), which Cho
supplied: the partials now follow the paper (a Kaiser window, "cropping"
of peaks with large time corrections), replacing a frequency check the
first draft had made up. Revised again after reading Fitz's thesis (1999),
Fitz & Haken (1995), Serra & Smith (1990) and Meignen et al. (2012), also
supplied by Cho: partials now fade in and out over one hop, as McAulay &
Quatieri and Serra & Smith do, which changed C9 and C10; the cubic phase
formula is checked against the thesis; D8 now describes the noise model in
full.

## In short

**The problem.** `so.reassigned_spectrogram` draws a sharper picture of a
sound than the STFT does: it moves each cell's power to the time and
frequency that the cell's phase points to. It has no way back to sound,
and its docstring says why: moving power is not a linear operation, and
the picture drops the phase and which cell each point came from. So
sonore can show a sharpened picture but cannot edit it and hear the
edit, or pull one component out of it.

**What is proposed.** Two published ways back, which keep different
things.

- A *synchrosqueezed STFT* (Oberlin, Meignen & Perrier, 2014, 2015): each
  complex STFT coefficient, phase included, is moved in frequency only, to
  its reassigned frequency. Unedited, it gives back exactly the original
  sound, at every sample, if every sample is a window center (a hop of one
  sample): it does not make the sound sharper, only the picture. Its use
  is editing: because each component sits in one or two bins, a band of
  the squeezed picture around one component gives that component back
  alone, much more cleanly than the same band of the plain STFT. Proposed
  as a `View` called `SynchrosqueezedSTFT` (D3 to D6), if Cho keeps it
  (D1).
- *Partials* (McAulay & Quatieri, 1986; Fitz & Haken, 2002): in each time
  window keep only the spectral peaks, link them across windows into
  partials, and play each partial with one oscillator. Few numbers per
  partial, easy to edit (shift a partial, stretch time), and it drops
  everything that is not a steady sinusoid. Fitz & Haken take each peak's
  frequency and time from reassignment, analyze with a Kaiser window
  whose sidelobes are about 90 dB down, and drop ("crop") peaks whose time
  correction is larger than the hop. Proposed as a `View` called
  `PartialTracks`, with the McAulay & Quatieri item folded in as one
  choice of how a peak is read (D2, D7, D8, D12).

**What the measurements say** (all from
`tools/check_synchrosqueeze_claims.py`; details in "Claims").

- The squeezed STFT gives the sound back to within 1e-15 (rounding), but
  only at a hop of one sample. With a hop of 4 samples the samples between
  window centers are lost, and filling them by straight lines gives an
  SNR of 12 dB (C1 to C3). At a hop of one sample it takes about 66 MB per
  second of sound at 16 kHz with a 512-sample window (C6).
- Pulling a vibrato tone out of a two-component sound by summing a ±31 Hz
  band around its true frequency gives 50 dB SNR from the squeezed STFT
  and 14 dB from the plain STFT (C5).
- The window decides whether reassigned peaks work. With a Hann window,
  whose sidelobes are only 31 dB down, sidelobe peaks enter the partials
  and a harmonic complex with vibrato comes back at 15 dB SNR. With Fitz &
  Haken's Kaiser window it comes back at 37 dB (C8, C9).
- Cropping, as Fitz & Haken argue, makes the simple phase rule work: with
  the frequency integrated between breakpoints (the rule that survives
  time stretching and pitch shifting), the harmonic complex comes back at
  29.6 dB cropped against 20.7 dB uncropped, and at 1.5 dB from parabolic
  peaks (C9).
- Reassigned times keep an abrupt onset sharp: the resynthesis puts about
  0.02% of the onset's energy in the 20 ms before it (only the one-hop
  fade-in), against 1.4% to 2.9% with window-center times (C9).
- On a male talker's sentence every variant gives 15 to 17 dB with cubic
  phase; with integrated phase, reassigned and cropped Kaiser peaks give
  13.4 dB and parabolic Hann peaks 2.8 dB (C10).

**What came of it (2026-12-12).** Cho accepted D1 to D12 as recommended on
2026-12-12. Nothing is built yet.

**How sources are marked.** [measured]: printed by
`tools/check_synchrosqueeze_claims.py` on 2026-12-12 on the cloud
container. [arithmetic]: computed from sizes, not run. [paper]: stated in
the cited paper and read there. [inference]: my reasoning, with its basis
given. [untested]: not checked here.

## Terms

- **STFT, bin, time window, hop.** The short-time Fourier transform
  `V(m, k)`: the sound under a window centered at sample `m`, Fourier
  transformed with `K` points; `k` is the bin, whose frequency is
  `k fs / K`. A *time window* is one column `m`. The *hop* is the number of
  samples between successive window centers. As in `GaborFrame` (through
  SciPy), the phase of each column is referenced to its window's middle
  sample.
- **Frame.** In sonore only the mathematical frame: a linear analysis with
  frame bounds 0 < A ≤ B, and so a stable exact inverse (philosophy.md).
- **Reassigned frequency `f_hat(m, k)` and time correction.** The
  frequency that the phase of cell `(m, k)` points to: `f_hat = k fs / K −
  Im(V_dw conj V) / (2 pi |V|²)`, where `V_dw` is the STFT taken with the
  window's time derivative. For a steady tone, every cell near it has
  `f_hat` equal to the tone's frequency. It is the `f_hat` that
  `reassigned_spectrogram` computes, and Fitz & Haken's equation (8)
  [paper]. The *time correction* is `Re(V_tw conj V) / |V|²`, with `V_tw`
  the STFT taken with the time-weighted window (their equation (7)); the
  *reassigned time* `t_hat` is the window's center plus it.
- **Sidelobes.** A window's Fourier transform has a main lobe and smaller
  lobes beside it. The highest sidelobe, in dB below the main lobe's peak,
  says how loud a false peak a strong tone can make in neighboring bins:
  −31.5 dB for the Hann window, −89.9 dB for a Kaiser window with shape
  parameter 12, whose main lobe is about twice as wide (half width 3.95
  bins of the window length against 2) [measured].
- **Column sum.** The sum of a time window's coefficients over all bins of
  both signs of frequency. For a real sound, stored as one-sided bins, it
  counts every bin except 0 Hz and Nyquist twice (`GaborFrame`'s bin
  weights).
- **Synchrosqueezing.** Moving each weighted coefficient `V(m, k)` to the
  bin nearest `f_hat(m, k)` in the same column `m` and adding it there.
  Coefficients more than a *threshold* below the loudest one stay in their
  own bin, because their `f_hat` is mostly noise.
- **Component (mode).** One part of a sound whose frequency and amplitude
  change slowly: one tone, one harmonic of a voice.
- **Band around a component.** All bins within `±d` Hz of the component's
  instantaneous frequency, at each time window.
- **Peak.** A bin whose magnitude is above both neighbors and within a
  floor (here −60 dB) of the loudest cell. A *parabolic peak* takes its
  frequency and amplitude from a parabola through the dB magnitudes of the
  bin and its two neighbors, and its time from the window center
  (McAulay & Quatieri, 1986; the parabola is Serra & Smith, 1990). A
  *reassigned peak* takes its frequency from `f_hat` and its time from
  `t_hat` (Fitz & Haken, 2002).
- **Cropping.** Dropping a reassigned peak whose time correction is larger
  than the hop. Fitz & Haken: such "off-center components" come from a
  transient near the edge of the window, "introduce unreliable spectral
  parameter estimates", and the same information is "more reliably
  represented" in windows centered nearer the transient; "typically, data
  having time corrections greater than the time between consecutive
  analysis window centers is considered to be unreliable, and is removed,
  or cropped" [paper, section 4].
- **Breakpoint, partial.** A breakpoint is one peak's time, frequency,
  amplitude and phase. A partial is a sequence of breakpoints in
  successive time windows, joined by *linking*: each partial continues to
  the unclaimed peak nearest in frequency, within a largest jump, closest
  pairs first; unclaimed peaks start partials, and partials that find no
  peak end (McAulay & Quatieri's rule, as Fitz, 1999, section 3.2, gives
  it). A partial fades in from zero amplitude over one hop before its
  first breakpoint and out over one hop after its last, at that
  breakpoint's frequency (the same thesis section, and Serra & Smith,
  1990).
- **Oscillator bank; integrated and cubic phase.** Each partial is played
  as one cosine whose amplitude is linear between breakpoints. With
  *integrated phase*, the frequency is linear between breakpoints and the
  phase is its running sum, starting from the phase measured at the
  partial's first breakpoint; this is Fitz & Haken's rule (their
  equation (10)) [paper]. With *cubic phase*, the phase between two
  breakpoints is the cubic polynomial that meets both breakpoints'
  measured phase and frequency, with the whole number of extra cycles
  chosen to make it as smooth as possible (McAulay & Quatieri, 1986, as
  written out in Fitz, 1999, equations 3.9 to 3.11) [paper].
- **SNR.** Signal-to-noise ratio of a reconstruction: 10 log10 of the
  original's energy over the energy of (original − reconstruction), over a
  stated stretch of samples, in dB. 20 dB means the error has 1% of the
  original's energy; 50 dB, 0.001%.
- **Bins for 90% of the energy.** For one time window, the smallest number
  of bins whose squared magnitudes add up to 90% of the window's total;
  the median over time windows is reported. Fewer bins means a sharper
  picture.

## Test sounds and settings

All at 16 kHz. Synchrosqueezing: a 512-sample (32 ms) periodic Hann
window, `K` = 512, threshold −60 dB. Partials: a 480-sample (30 ms) Hann
or Kaiser (shape 12) window, `K` = 960, a 5 ms hop, a −60 dB floor, and a
largest jump of `fs / 480` = 33 Hz. These settings were chosen once and
not tuned: no number below was searched over. Fitz & Haken chose the
window for each sound (10 ms for a bongo roll, 53 ms for a flute, 71 ms
for a cello) [paper, appendix A], so a single default is a compromise.

- *Two-component sound* (1 s): a 500 Hz tone with ±40 Hz vibrato at 3 Hz,
  plus a 1200 to 2000 Hz linear chirp at half its amplitude.
- *Vibrato harmonic complex* (1.3 s): a 200 Hz harmonic complex with 10
  harmonics, harmonic `h` at amplitude 1/h, F0 varying ±2% at 5 Hz,
  switched on abruptly at 0.3 s and off at 1.0 s.
- *Speech*: CMU ARCTIC `bdl_arctic_a0131.wav`, a male talker, 2.5 s, whose
  path is passed to the checker as its argument.

## Claims

Each claim says what was compared, by which measure, and what it means for
sonore.

### Synchrosqueezing

- **C1. The plain STFT at a hop of one sample gives the sound back by
  column sums.** Compared: each time window's column sum, divided by `K`
  times the window's middle value, against the sample at that window's
  center, for 1 s of white noise. Largest absolute difference: 6.7e-16
  [measured]. This is the discrete form of Oberlin et al.'s formula (3)
  [paper]. For sonore: a column sum is a way back to sound that does not
  depend on which bin a coefficient sits in, which is what squeezing
  needs.
- **C2. Squeezing changes no column sum.** Compared: the column sums of
  the squeezed STFT against the sound. On white noise, with the threshold
  at minus infinity (every coefficient moved), −60 dB and −20 dB, the
  largest absolute difference is 6.7e-16 to 8.9e-16; on the two-component
  sound, 7.8e-16 [measured]. Nothing leaves its column, so this holds
  whatever the threshold and wherever `f_hat` points [inference, from the
  definition]. For sonore: `to_sound()` on an unedited squeezed STFT is
  the original sound to rounding (so it does not change the sound), and
  the threshold changes the picture, never the sound.
- **C3. At a hop longer than one sample, only the window centers come
  back.** Compared on the two-component sound: the column sums against the
  samples at the window centers (largest difference 7.8e-16 or less at
  hops of 4, 16 and 128 samples), and the whole sound against straight
  lines drawn between those centers (SNR over the whole 1 s: 12.4 dB at a
  hop of 4, 1.3 dB at 16, −2.0 dB at 128) [measured]. The squeezed picture
  does not record which bin each coefficient came from, so the samples
  between centers cannot be rebuilt from it [inference]. For sonore: the
  roadmap's "exactly invertible" holds only at a hop of one sample, and D3
  makes that a requirement.
- **C4. Squeezing sharpens the picture.** Compared: bins for 90% of the
  energy (median over time windows away from the ends), plain STFT against
  squeezed. A steady 1000.3 Hz tone: 3 against 1. The vibrato tone alone:
  2 against 1. The chirp alone: 2 against 1 [measured]. For sonore: for
  these sounds the squeezed picture puts a component in one bin, as the
  reassigned spectrogram does [inference: the reassigned spectrogram was
  not measured by this count].
- **C5. A band around one component gives that component back, and bands
  that cover all frequencies give the whole sound back.** Compared on the
  two-component sound: the column sum of only the bins within ±d Hz of a
  component's true instantaneous frequency, against that component alone,
  as SNR over 32 ms to 968 ms (the ends left out), from the squeezed STFT
  and from the plain STFT [measured]:

  | Band | vibrato tone, squeezed | vibrato tone, plain STFT | chirp, squeezed | chirp, plain STFT |
  |---|---|---|---|---|
  | ±31 Hz (1 bin) | 49.8 dB | 14.1 dB | 45.9 dB | 14.1 dB |
  | ±62 Hz (2 bins) | 68.8 dB | 36.2 dB | 62.6 dB | 34.4 dB |
  | ±156 Hz (5 bins) | 68.9 dB | 61.8 dB | 63.7 dB | 60.6 dB |

  The narrower the band, the more squeezing gains: at ±31 Hz, 36 dB for
  the tone. Five bands covering 0 to 8 kHz without overlap sum to the
  sound with a largest difference of 6.7e-16 [measured]. The checker was
  given the true instantaneous frequency; finding it from the picture
  (ridge extraction) is not part of this proposal (D9). For sonore: this
  is the reason to have synchrosqueezing at all. A band can follow a known
  track, such as 3 × an F0 track for the third harmonic of a voice, and
  give that harmonic as a sound; with wide bands the plain STFT does
  nearly as well.
- **C6. A hop of one sample is costly in memory.** Squeezed coefficients
  stored one-sided as complex128 (16 bytes each): 65.8 MB per second of
  sound at 16 kHz with a 512-sample window; 197 MB for 3 s; 2.17 GB for
  3 s at 44.1 kHz with a 2048-sample window [arithmetic]. The checker's
  analysis and squeezing of 1 s at 16 kHz took 0.56 s in one run on the
  cloud container [measured; timings vary by machine and run]. For sonore:
  a gallery example of a few seconds at 16 kHz fits in memory; a
  three-minute song at 44.1 kHz would need about 130 GB [arithmetic] (D5).
- **C7. First-order squeezing blurs fast glides.** Compared: bins for 90%
  of the energy of the squeezed STFT for linear chirps around 1500 Hz
  rising at 0, 800 and 8000 Hz per second: 1, 1 and 4 [measured]. A
  voice's F0 glides much more slowly than 8000 Hz/s, but its tenth
  harmonic glides ten times as fast as its F0 [inference]. Oberlin et al.
  (2015) correct the blur with a second-order frequency estimate [paper].
  For sonore: left out of the first version (D9).

### Partials

All on the same tracker and oscillator bank; the variants differ in how a
peak is read (parabolic or reassigned), the window (Hann or Kaiser), and
whether reassigned peaks are cropped.

- **C8. With a Hann window, reassigned peaks let sidelobes into the
  partials; with Fitz & Haken's Kaiser window they do not.** Compared on
  the vibrato harmonic complex, in its steady part (0.4 to 0.9 s): each
  breakpoint's frequency against the true frequency of the nearest
  harmonic at its time, the error divided by the harmonic number so that
  it reads as an error in F0, median over breakpoints; and the number of
  partials with at least two breakpoints over the whole sound (the sound
  has 10 harmonics) [measured]:

  | Peaks | median error, Hz of F0 | partials |
  |---|---|---|
  | parabolic, Hann | 0.064 | 114 |
  | reassigned, Hann | 0.14 | 141 |
  | parabolic, Kaiser | 0.019 | 13 |
  | reassigned, Kaiser | 0.024 | 13 |
  | reassigned, Kaiser, cropped | 0.024 | 12 |

  The Hann window's highest sidelobe is 31.5 dB down, above the −60 dB
  floor, so each strong harmonic makes false peaks beside it; the Kaiser
  window's is 89.9 dB down, below the floor [measured]. That the extra
  Hann partials are sidelobe peaks is an inference from these levels and
  from the Kaiser rows. Fitz & Haken use Kaiser windows with 80 to 90 dB
  sidelobe rejection throughout [paper, Figure 1 and appendix A]. For
  sonore: partials are analyzed with a Kaiser window by default (D7), and
  `reassigned_spectrogram` has to accept one (D12).
- **C9. Cropping makes integrated phase work, and reassigned times keep
  the onset sharp.** Compared on the vibrato harmonic complex: the
  resynthesis against the original as SNR over 0.4 to 0.9 s; and the
  energy the resynthesis puts in the 20 ms before the 0.3 s onset, divided
  by the original's energy in the first 20 ms after it [measured]:

  | Peaks | SNR, integrated phase | SNR, cubic phase | energy before onset (integrated, cubic) |
  |---|---|---|---|
  | parabolic, Hann | 3.9 dB | 26.6 dB | 0.023, 0.029 |
  | reassigned, Hann | 3.3 dB | 14.9 dB | 0.00017, 0.00017 |
  | parabolic, Kaiser | 1.5 dB | 38.4 dB | 0.014, 0.021 |
  | reassigned, Kaiser | 20.7 dB | 37.0 dB | 0.00010, 0.00010 |
  | reassigned, Kaiser, cropped | 29.6 dB | 37.0 dB | 0.00020, 0.00020 |

  Three things follow. Cubic phase gives the best waveform match when
  nothing is changed, whatever the peaks (37 to 38 dB with the Kaiser
  window). Integrated phase, which is the rule that still applies after
  time stretching or pitch shifting, needs reassigned, cropped peaks:
  29.6 dB, against 1.5 dB for parabolic peaks with the same window. This
  matches Fitz & Haken's claim that removing off-center components
  "preserves phase in modified and unmodified reconstruction, and thus
  obviates cubic phase interpolation" [paper, section 5]; here it narrows
  the gap rather than closing it. And parabolic peaks, timed at window
  centers, start partials before the onset, because a window centered up
  to 15 ms before it already contains it; reassigned times point to the
  onset itself, so their only energy before it is the one-hop fade-in,
  about 100 times less [inference, from the definitions; Fitz & Haken show
  the same on a square wave, their Figures 6 to 8]. The low SNRs measure
  waveform mismatch; whether they are audible was not listened to
  [untested]. Fitz & Haken note that their square-wave reconstructions
  with and without phase errors "sound identical" [paper, section 5].
  McAulay & Quatieri (1988) report that speech rebuilt with integrated
  phase from zero at each partial's birth was "very intelligible and free
  of artifacts" but "somewhat mechanical", more so for talkers below about
  100 Hz [paper].
- **C10. On speech, partials give back 15 to 17 dB with cubic phase.**
  Compared on the male talker: resynthesis against the recording as SNR
  over the whole 2.5 s [measured]:

  | Peaks | integrated phase | cubic phase |
  |---|---|---|
  | parabolic, Hann | 2.8 dB | 16.0 dB |
  | reassigned, Hann | 2.7 dB | 15.3 dB |
  | parabolic, Kaiser | 8.0 dB | 16.8 dB |
  | reassigned, Kaiser | 13.1 dB | 16.4 dB |
  | reassigned, Kaiser, cropped | 13.4 dB | 16.4 dB |

  What is missing is the part of speech that is not a steady sinusoid over
  30 ms, such as breath, frication and bursts [inference; the residual was
  not analyzed]. The Kaiser window's main lobe at 30 ms is about ±130 Hz
  wide [arithmetic, from C8's half width], wider than this talker's
  harmonic spacing, so neighboring harmonics merge; a longer window would
  separate them and blur onsets more [inference; not measured]. Serra &
  Smith suggest a window of about four periods for periodic sounds
  [paper], about 40 ms for this talker; McAulay & Quatieri (1988) use a
  Hamming window at least 2.5 pitch periods long, set from the average
  pitch, and note that it "doesn't completely eliminate" spurious
  sidelobe peaks [paper], as C8 found for Hann. For
  sonore: partials model the voiced, tonal part, and the gallery should
  play the residual (recording minus partials) so the listener hears what
  was dropped (D8, D11).
- **C11. Partials are small next to the squeezed STFT, but not next to
  the sound.** Counted on the same speech: 2317 to 2666 partials with at
  least two breakpoints, and 6113 to 7629 breakpoints per second
  [measured]. At four numbers per breakpoint that is 24 000 to 30 000
  numbers per second, 1.5 to 1.9 times the 16 000 samples per second,
  against 16 000 × 257 complex numbers per second for the squeezed STFT
  [arithmetic]. Most partials are short ones on noise peaks above the
  −60 dB floor [inference: their number is far above the talker's
  harmonics]. Fitz & Haken also set a minimum frequency separation of
  partials, about 85% of the harmonic spacing [paper, appendix A]; with
  the Kaiser window it did not change the harmonic complex's numbers in a
  side run [measured in a side run, not printed by the checker], and on
  speech it was not measured [untested]. Fitz's thesis keeps a partial
  only if at some point in its life it clears an amplitude threshold, with
  hysteresis so that partials near the threshold do not cut in and out
  (section 5.1.1) [paper]; that would remove most short noise partials,
  but was not tried here [untested]. For sonore: partials are not
  described as a compression of speech.

## Next to what sonore already has

Cho asked (2026-12-12) whether sonore's WORLD-style analyses already do
this for harmonic sources. For one voice they do most of it:
`pitch_adaptive_envelope`, `band_aperiodicity` and an F0 track go back
together through `source_filter_synthesize`, and changing F0, the
envelope or the aperiodicity changes pitch, formants and breathiness. What
they assume, and the new routes do not [inference, from the definitions;
none of this was measured]:

| | WORLD-style | Phase vocoder (`PVAnalysis`) | Partials | Synchrosqueezed STFT |
|---|---|---|---|---|
| Sources | one, with one F0 | any | any | any |
| Inharmonic partials (bells, gongs) | no: harmonics are multiples of F0 | yes, one per bin | yes | yes |
| One harmonic's own amplitude and phase | no: amplitude from the smoothed envelope, phase synthesized | spread over its bins | yes, as one partial | yes, as one band (C5) |
| Unedited sound back | a new waveform with the same F0, envelope and aperiodicity | close for tonal sounds | 15 to 17 dB on speech (C10) | exact (C2) |
| Edit one component, leave the rest | no | no | yes | yes, by masking |

So the case for the new routes is mixtures, inharmonic sounds and editing
one component at a time, not single voices, which WORLD already serves.
This bears most on D1: if the gallery's use is mainly single voices, it
weakens the case for synchrosqueezing more than for partials.

## The proposed design

```python
frame = so.GaborFrame(win_dur=0.032, hop_dur=1 / snd.fs)
squeezed = so.synchrosqueeze(snd, frame)           # SynchrosqueezedSTFT
squeezed.to_sound()                                # the original sound, to rounding
harmonic_3 = squeezed.around(3 * f0_values, 40)    # one component, as a Sound
squeezed.plot()

partials = so.partial_tracks(snd)                  # PartialTracks
partials.to_sound()                                # cubic phase, measured phases
partials.to_sound(time_scale=1.5, freq_map=2**(3/12))  # integrated phase
partials.plot()
```

### `SynchrosqueezedSTFT`: a view that keeps the sound but is not a frame

philosophy.md says only frames synthesize, and every other analysis is a
view that drops something. The squeezed STFT is a case it does not name
yet. It keeps the sound (C1, C2). It is not a frame: the bin a coefficient
moves to depends on the sound, so the analysis is not linear and has no
frame bounds, and an edited picture has no least-squares meaning. What it
drops is which bin each coefficient came from, so the plain STFT cannot be
read back from it, only recomputed from the sound.

So it is a `View`, with

- `discards`: "SynchrosqueezedSTFT discards which bin each coefficient
  came from. It keeps the sound: each time window's coefficients sum to
  its center sample. Where a coefficient moves depends on the sound, so it
  is not a frame, and an edited picture goes back as the sum of what is
  left, not as a least-squares fit."
- `to_sound()` with no arguments: the column sums. The original sound for
  an unedited picture (C2). For a masked picture, the sum of the kept
  bins, which is how Oberlin et al. recover one component [paper, their
  formula (8)].
- `around(freqs, half_width)`: the sound in a band of `±half_width` Hz that
  follows a frequency track, given as one frequency per time window. A
  recipe: a mask, then `to_sound` (C5).
- `plot`: the squeezed magnitude, binned to display pixels as
  `ReassignedSpectrogram.binned` does.

It is built by a function, `so.synchrosqueeze(sound, frame, *,
threshold_db=-60)`, next to `reassigned_spectrogram` in `views/spectra.py`,
which also takes a `GaborFrame`. Both compute `f_hat` with the same
window-derivative code, which then has one copy.

### `PartialTracks`: breakpoints and an oscillator bank

A view holding one table of breakpoints, each with its partial number,
time, frequency, amplitude and phase, as flat arrays (a list of partials of
different lengths is easy to read but slow to edit and plot). It is built
by `so.partial_tracks(sound, *, win_dur=0.03, hop_dur=0.005,
peaks="reassigned", window=("kaiser", 12.0), crop=True, floor_db=-60,
max_jump=None)` in a new `views/partials.py`, as `so.f0_track` builds an
`F0Track`.

- `peaks="reassigned"`: Fitz & Haken's peaks, cropped at the hop when
  `crop=True` (C8, C9). `peaks="parabolic"`: McAulay & Quatieri's peaks,
  which is the roadmap's peak-based sinusoidal model; `crop` does not
  apply to them.
- `discards`: "PartialTracks keeps only spectral peaks that link into
  partials and assumes each changes smoothly between breakpoints; noise,
  breath, frication and clicks are dropped."
- `to_sound(*, time_scale=1.0, freq_map=None)`, with the same arguments as
  `PVAnalysis.to_sound`. With neither, cubic phase meets every measured
  phase (C9). With either, integrated phase from each partial's first
  breakpoint, as Fitz & Haken do and as `PVAnalysis.to_sound` does today.
- `plot`: one line per partial, shaded by level.

`PVAnalysis.to_sound` stays as it is: it plays one oscillator per bin (the
roadmap's "channel oscillator bank"), where partials play one per peak.

## Decisions at a glance

| Decision | Accepted (as recommended) | What came of it (2026-12-12) |
|---|---|---|
| D1. Build both routes, or partials only | Both, in two code PRs: synchrosqueezing first | Accepted 2026-12-12; both built (`so.synchrosqueeze`, `so.partial_tracks`) |
| D2. The McAulay & Quatieri roadmap item | Fold it into partials as `peaks="parabolic"` | Accepted 2026-12-12; built as `peaks="parabolic"`; roadmap item removed |
| D3. Hop for synchrosqueezing | Take a `GaborFrame` and require a hop of one sample | Accepted 2026-12-12; built in `so.synchrosqueeze` |
| D4. What kind of object | A `View` with an exact `to_sound()`, and a new sentence in philosophy.md | Accepted 2026-12-12; built for `SynchrosqueezedSTFT` and `PartialTracks` |
| D5. Memory | complex128, cost stated in the docstring, no size limit | Accepted 2026-12-12; built in `so.synchrosqueeze` |
| D6. Threshold | −60 dB below the loudest coefficient | Accepted 2026-12-12; built in `so.synchrosqueeze` |
| D7. Partials' defaults | Reassigned peaks, Kaiser window, cropped; cubic phase unless time or frequency is changed | Accepted 2026-12-12; built in `so.partial_tracks`; matches the checker's C9 and C10 SNRs |
| D8. Noise and residual | Neither in the first version | Accepted 2026-12-12; nothing to build |
| D9. Out of scope | Ridge extraction, second-order squeezing, filterbank squeezing, breaking partials at transients, morphing, streaming | Accepted 2026-12-12; nothing to build |
| D10. Tests | Listed under D10 | Accepted 2026-12-12; written |
| D11. Gallery | A section on the Analysis and resynthesis page | Accepted 2026-12-12; built 2026-12-21 as the section on resynthesis.html (tone from a mixture, two talkers, speech as partials, an onset) |
| D12. Kaiser windows in reassignment | `reassigned_spectrogram` accepts `("kaiser", beta)` | Accepted 2026-12-12; built in `reassigned_spectrogram` |

## Decisions

- **D1. Build both routes, in two code PRs, synchrosqueezing first.**
  Unedited, synchrosqueezing gives back the original sound and does not
  sharpen it (C2); its value is separating components by masking the
  sharp picture (C5: 50 dB against 14 dB for a ±31 Hz band). Partials give
  an editable model on their own (C8 to C10). Alternative: partials only,
  dropping synchrosqueezing from the roadmap, which removes C1 to C7, D3
  to D6 and about half of the code [estimate]. Recommended: both, because
  the gallery can then show the same sound kept exactly and modeled
  lossily, and pull a harmonic out of a voice; Cho's call.
- **D2. Fold the McAulay & Quatieri roadmap item into partials, as
  `peaks="parabolic"`.** The two differ only in how a peak's frequency,
  amplitude and time are read (C8, C9); linking and the oscillator bank
  are the same, and a second class would hold a second copy of them.
  Alternative: keep it as its own roadmap item and class. Recommended:
  fold it in.
- **D3. Synchrosqueezing takes a `GaborFrame` whose hop must be one
  sample.** At a longer hop the sound does not come back (C3). A longer
  hop raises an error that says how to write the hop
  (`hop_dur=1 / fs`). Alternatives: (a) take `win_dur`, `window` and
  `n_fft` and always use a hop of one sample, so the user never writes the
  hop, but then it does not take a frame as `reassigned_spectrogram` does;
  (b) allow any hop and have `to_sound` refuse unless it is one sample,
  which gives a picture without a way back, as the reassigned spectrogram
  already is. Recommended: the frame and the error.
- **D4. A `View`, not a `Frame`, with an exact `to_sound()`, and a new
  sentence in philosophy.md.** The sentence: "A view can keep the sound
  and still not be a frame. The synchrosqueezed STFT sums back to the
  sound exactly, but where its coefficients go depends on the sound, so it
  has no frame bounds, and an edited picture goes back as the sum of what
  is left, not as the least-squares signal." The list of views with
  `to_sound` in philosophy.md gains `SynchrosqueezedSTFT` and
  `PartialTracks`. Recommended.
- **D5. complex128 coefficients, C6's cost stated in the docstring, no
  size limit.** complex64 would halve the memory [arithmetic], but no
  other sonore view stores single precision. Alternative: refuse sounds
  above a size unless asked. Recommended: complex128, documented.
- **D6. Default threshold −60 dB below the loudest coefficient,** the same
  default as `reassigned_spectrogram`. It changes the picture, never the
  sound (C2). Recommended.
- **D7. Partials: reassigned peaks, a Kaiser window (shape 12) and
  cropping at the hop by default; cubic phase when nothing is changed,
  integrated phase under `time_scale` or `freq_map`.** This is Fitz &
  Haken's analysis [paper]. It gave the sharp onset (C9), the highest
  integrated-phase SNR, which is what matters once the sound is changed
  (29.6 dB on the harmonic complex, 13.4 dB on speech; C9, C10), and
  cubic-phase SNR within 1.4 dB of the best (C9, C10). Fitz & Haken use
  integrated phase even for unchanged sounds; here cubic phase still
  gains 7 dB on the complex and 3 dB on speech when nothing is changed,
  so it is kept for that case, and Fitz & Haken's point that cubic phase
  makes wild frequency excursions under modification [paper, section 5]
  is why it is not used there. Default analysis: 30 ms window, 5 ms hop,
  −60 dB floor, largest jump `fs / n_win`, the settings measured here and
  not tuned; the docstring says the window should be chosen for the
  sound, as Fitz & Haken do. Alternatives: Hann (sonore's usual window)
  with a frequency-separation rule, which also removed the sidelobe
  partials on the complex in a side run [measured in a side run, not
  printed by the checker]; or integrated phase always, as Loris does.
  Recommended: as stated.
- **D8. No noise model and no residual method in the first version; a
  follow-up if the gallery needs breathy or noisy sounds.** Two published
  noise models, both now read [paper]:
  - *Bandwidth enhancement* (Fitz & Haken, 2002, equation (11); Fitz,
    1999, chapters 4 and 5). Each partial gets a noise amplitude as well as
    a sinusoidal one, `y(n) = Ã(n) [sqrt(1 − κ(n)) + sqrt(2 κ(n)) ζ(n)]
    cos θ(n)`, with `ζ` lowpass noise and the "bandwidth" `κ` the fraction
    of the partial's energy that is noise. `κ` comes from *bandwidth
    association by loudness matching*: the spectrum is divided into
    triangular regions two Bark wide whose centers are one Bark apart; in
    each region, loudness (taken as the cube root of energy) is computed
    from the STFT and from the partials; the energy the partials are
    missing is shared among them by their share of the region (thesis
    equations 5.10 to 5.14). An earlier version of the oscillator added
    the noise by narrowband frequency modulation instead (Fitz & Haken,
    1995).
  - *Deterministic plus stochastic* (Serra & Smith, 1990). The partials'
    magnitude spectra are subtracted from the sound's, the residual's
    spectral envelope is approximated by line segments, and the noise is
    resynthesized by inverse FFT with random phases and overlap-add.
  Either is a third way back and needs its own design and measurements;
  bandwidth enhancement also needs a Bark scale and a loudness rule that
  sonore does not have in this form. Fitz & Haken (1995) note why some
  noise model matters: noise kept as many short partials sounds "wormy"
  once time-stretched [paper]. For the first version the residual is one
  subtraction (`snd - partials.to_sound()`), shown on the gallery page
  rather than given a method. Recommended.
- **D9. Out of scope for now:** ridge extraction (finding a component's
  track from the picture), second-order synchrosqueezing (C7),
  synchrosqueezing of wavelets or filterbanks, breaking partials at peaks
  with large time corrections so each transient starts new partials (Fitz
  & Haken's section 6, for sounds such as a bongo roll), morphing between
  two sets of partials (a Loris feature), and streaming either view. Each
  waits for a use. Recommended.
- **D10. Tests.** Synchrosqueezing: `to_sound` exact on noise, speech and
  tones at the default threshold and at the extremes; bands covering all
  frequencies sum to the sound (C5); `f_hat` equal to
  `reassigned_spectrogram`'s cell by cell; the error for a longer hop.
  Partials: a steady tone and the harmonic complex come back above SNRs
  taken from C9, rounded down; no energy before an abrupt onset;
  cropping removes every peak with a time correction above the hop;
  `time_scale=2` doubles the duration; `freq_map` moves every breakpoint's
  frequency; silence gives no partials; a sound shorter than one window.
  Recommended.
- **D11. Gallery: a section "Sharper pictures and the way back" on the
  Analysis and resynthesis page (`resynthesis.html`).** For one male
  talker: the STFT, reassigned and squeezed pictures side by side; the
  third harmonic pulled out of the squeezed picture along 3 × F0; the
  partials drawn and played, and the residual played; a time-stretched
  version from the partials. Each sound with a plain explanation and a
  "Listen for" line, and a private listening page for Cho before the
  section is written. Recommended.
- **D12. `reassigned_spectrogram` accepts Kaiser windows.** Today it takes
  only `"hann"` and `("gaussian", std)`, because it needs the window's
  derivative from a formula. A Kaiser window's derivative has a closed
  form (through the Bessel function I1) [inference, not derived here]; the
  checker instead takes it through the FFT, as Fitz & Haken compute their
  frequency-weighted window [paper, section 1]. SciPy's periodic Kaiser
  window (`get_window(("kaiser", 12.0), n)`) equals the checker's
  [measured in a side run]. The change adds a window and changes no
  existing output. Recommended: the closed form, checked against the FFT
  derivative in a test.

## References

Checked by lookup on 2026-12-12 unless marked.

- Daubechies, I., Lu, J. & Wu, H.-T. (2011). Synchrosqueezed wavelet
  transforms: an empirical mode decomposition-like tool. *Applied and
  Computational Harmonic Analysis* 30(2), 243–261. Volume and pages seen
  in Oberlin et al. (2015)'s reference list; DOI not checked. The origin
  of synchrosqueezing, for wavelets.
- Fitz, K. & Haken, L. (2002). On the use of time-frequency reassignment
  in additive sound modeling. *Journal of the Audio Engineering Society*
  50(11), 879–893 (correction in 51(1/2), 62). Verified on the AES
  E-Library listing. Read in a manuscript copy Cho supplied on
  2026-12-12; section, equation and figure numbers above are that copy's.
- Fitz, K. & Haken, L. (1995). Bandwidth enhanced sinusoidal modeling in
  Lemur. *Proc. International Computer Music Conference 1995*, 154–157.
  Read (copy supplied by Cho).
- Fitz, K. R. (1999). *The reassigned bandwidth-enhanced method of
  additive synthesis.* PhD thesis, University of Illinois at
  Urbana-Champaign. Read in a text copy supplied by Cho; equation and
  section numbers above are that copy's. The source here for McAulay &
  Quatieri's linking and cubic phase (section 3.2), hysteresis
  thresholds (section 5.1.1) and bandwidth association (section 5.2).
- Fulop, S. A. & Fitz, K. (2006). Algorithms for computing the
  time-corrected instantaneous frequency (reassigned) spectrogram, with
  applications. *JASA* 119(1), 360–371. As cited in `frames/frames.md`.
- McAulay, R. J. & Quatieri, T. F. (1986). Speech analysis/synthesis
  based on a sinusoidal representation. *IEEE Trans. Acoustics, Speech,
  and Signal Processing* 34(4), 744–754. Volume and pages verified (MIT
  Lincoln Laboratory listing); DOI not verified. Not read; its linking
  rule, fades and cubic phase are taken from Fitz (1999)'s account of it.
- McAulay, R. J. & Quatieri, T. F. (1988). Speech processing based on a
  sinusoidal model. *The Lincoln Laboratory Journal* 1(2), 153–168
  (pages from the copy's footers). Read
  (copy supplied by Cho): their own overview of the 1986 model, which
  refers to the 1986 paper for the tracker's details.
- Oberlin, T., Meignen, S. & Perrier, V. (2014). The Fourier-based
  synchrosqueezing transform. *Proc. ICASSP 2014*, 315–319. Verified on
  an index record; the HAL preprint (hal-00916088) could not be fetched.
- Oberlin, T., Meignen, S. & Perrier, V. (2015). Second-order
  synchrosqueezing transform or invertible reassignment? Towards ideal
  time-frequency representations. *IEEE Trans. Signal Processing* 63(5),
  1335–1344. doi:10.1109/TSP.2015.2391077. Verified (HAL record); the
  author version was read for formulas (3), (7) and (8).
- Serra, X. & Smith, J. O. (1990). Spectral modeling synthesis: a sound
  analysis/synthesis system based on a deterministic plus stochastic
  decomposition. *Computer Music Journal* 14(4), 12–24. Read (copy
  supplied by Cho): parabolic interpolation on the dB magnitude spectrum,
  Kaiser windows as a general choice, windows of about four periods,
  one-hop fade-ins and fade-outs, and the residual model.
- Meignen, S., Oberlin, T. & McLaughlin, S. (2012). A new algorithm for
  synchrosqueezing: with an application to multicomponent signals
  sampling and denoising. *IEEE Trans. Signal Processing* 60(11).
  HAL preprint hal-00667190 supplied by Cho; not yet read. Its ridge
  extraction is the source for D9's first item if it is taken up.

Loris is GPL (version 2 or later). sonore's code will be written from the
papers above, not from Loris's source, which was not read.
