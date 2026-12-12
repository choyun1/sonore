# Back to sound from a sharpened picture: synchrosqueezing and partials

Status: **proposed 2026-12-12; decisions D1 to D11 open for Cho.** This
note covers the roadmap item "routes back to sound from a sharpened
time-frequency picture: a synchrosqueezed STFT (the coefficients moved in
frequency only, so it stays exactly invertible) and partials tracked on the
reassigned spectrogram, played by an oscillator bank (as in Fitz & Haken's
Loris)", and proposes to fold in the neighboring item "peak-based
sinusoidal modeling (McAulay & Quatieri, 1986) alongside the channel
oscillator bank". AI-assisted (Claude). It is written to the writing rule
"every claim says what it means" (sonore-infer `docs/README.md`).

## In short

**The problem.** `so.reassigned_spectrogram` draws a sharper picture of a
sound than the STFT does: it moves each cell's power to the time and
frequency that the cell's phase points to. It has no way back to sound,
and its docstring says why: moving power is not a linear operation, and
the picture drops the phase and which cell each point came from. So
sonore can show a sharpened picture but cannot play it, edit it and hear
the edit, or pull one component out of it.

**What is proposed.** Two published ways back, which keep different
things.

- A *synchrosqueezed STFT* (Oberlin, Meignen & Perrier, 2014, 2015): each
  complex STFT coefficient, phase included, is moved in frequency only, to
  its reassigned frequency. The sound comes back exactly, at every sample,
  if every sample is a window center (a hop of one sample). A band of the
  squeezed picture around one component gives that component back alone.
  Proposed as a `View` called `SynchrosqueezedSTFT` (D3 to D6).
- *Partials* (McAulay & Quatieri, 1986; Fitz & Haken, 2002): in each time
  window keep only the spectral peaks, link them across windows into
  partials, and play each partial with one oscillator. Few numbers per
  partial, easy to edit (shift a partial, stretch time), and it drops
  everything that is not a steady sinusoid. Proposed as a `View` called
  `PartialTracks`, with the McAulay & Quatieri item folded in as one
  choice of how a peak is read (D2, D7, D8).

**What the measurements say** (all from
`tools/check_synchrosqueeze_claims.py`; details in "Claims").

- The squeezed STFT gives the sound back to within 1e-15 (rounding), but
  only at a hop of one sample. With a hop of 4 samples the samples
  between window centers are lost, and filling them by straight lines
  gives an SNR of 12 dB (C1 to C3).
- At a hop of one sample it takes about 66 MB per second of sound at
  16 kHz with a 512-sample window (C6).
- Pulling a vibrato tone out of a two-component sound by summing a ±31 Hz
  band around its true frequency gives 50 dB SNR from the squeezed STFT
  and 14 dB from the plain STFT (C5).
- Partials resynthesize a harmonic complex with vibrato at 27 to 32 dB SNR
  and a male talker's sentence at about 14 dB. Breakpoint times taken from
  reassignment put no sound before an abrupt onset; window-center times
  put about 2% of the onset's energy in the 20 ms before it (C8 to C10).
- Reading peaks by reassignment only works with a consistency check that
  drops side-lobe peaks. The check is sonore's own, not from a paper, and
  raises the harmonic complex from 15 to 32 dB SNR (C8, C9).

**What came of it.** Nothing yet: the decisions are open.

**How sources are marked.** [measured]: printed by
`tools/check_synchrosqueeze_claims.py` on 2026-12-12 on the cloud
container. [arithmetic]: computed from sizes, not run. [paper]: stated in
the cited paper and read there. [abstract]: from a paper's abstract or
listing only, because the paper was not read. [inference]: my reasoning,
with its basis given. [untested]: not checked here.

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
- **Reassigned frequency `f_hat(m, k)`.** The frequency that the phase of
  cell `(m, k)` points to: `f_hat = k fs / K − Im(V_dw conj V) / (2 pi
  |V|²)`, where `V_dw` is the STFT taken with the window's time
  derivative. For a steady tone, every cell near it has `f_hat` equal to
  the tone's frequency. It is the `f_hat` that `reassigned_spectrogram`
  computes. The *reassigned time* `t_hat` is the time the phase points to,
  defined the same way with the time-weighted window.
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
  bin and its two neighbors, and its time from the window center (McAulay
  & Quatieri, 1986; the parabola is Serra & Smith, 1990). A *reassigned
  peak* takes its frequency from `f_hat` and its time from `t_hat` (Fitz &
  Haken, 2002). A *checked* reassigned peak is one whose `f_hat` lies
  within one bin of its own bin's frequency.
- **Breakpoint, partial.** A breakpoint is one peak's time, frequency,
  amplitude and phase. A partial is a sequence of breakpoints in
  successive time windows, joined by *linking*: each partial continues to
  the unclaimed peak nearest in frequency, within a largest jump, closest
  pairs first; unclaimed peaks start partials, and partials that find no
  peak end (McAulay & Quatieri's rule).
- **Oscillator bank; integrated and cubic phase.** Each partial is played
  as one cosine whose amplitude is linear between breakpoints. With
  *integrated phase*, its frequency is linear between breakpoints and the
  phase is the running sum of that frequency. With *cubic phase*, the
  phase between two breakpoints is the cubic polynomial that meets both
  breakpoints' measured phase and frequency (McAulay & Quatieri, 1986).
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
window, `K` = 960, a 5 ms hop, a −60 dB floor, and a largest jump of
`fs / 480` = 33 Hz (about half a Hann main lobe). These settings were
chosen once and not tuned: no number below was searched over.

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
  exact to rounding, and the threshold changes the picture, never the
  sound.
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
  (ridge extraction) is not part of this proposal (D9). For sonore: a band
  can follow a known track, such as 3 × an F0 track for the third harmonic
  of a voice, and give that harmonic as a sound.
- **C6. A hop of one sample is costly in memory.** Squeezed coefficients
  stored one-sided as complex128 (16 bytes each): 65.8 MB per second of
  sound at 16 kHz with a 512-sample window; 197 MB for 3 s; 2.17 GB for
  3 s at 44.1 kHz with a 2048-sample window [arithmetic]. The checker's
  analysis and squeezing of 1 s at 16 kHz took 0.56 s in one run on the
  cloud container [measured; timings vary by machine and run]. For sonore:
  a gallery example of a few seconds at 16 kHz fits in memory; a song at
  44.1 kHz does not fit on a typical laptop [inference] (D5).
- **C7. First-order squeezing blurs fast glides.** Compared: bins for 90%
  of the energy of the squeezed STFT for linear chirps around 1500 Hz
  rising at 0, 800 and 8000 Hz per second: 1, 1 and 4 [measured]. A
  voice's F0 glides much more slowly than 8000 Hz/s, but its tenth
  harmonic glides ten times as fast as its F0 [inference]. Oberlin et al.
  (2015) correct the blur with a second-order frequency estimate [paper].
  For sonore: left out of the first version (D9).
- **C8. Partial frequencies are close to the truth, but reassigned peaks
  need a check.** Compared on the vibrato harmonic complex, in its steady
  part (0.4 to 0.9 s): each breakpoint's frequency against the true
  frequency of the nearest harmonic at its time, the error divided by the
  harmonic number so that it reads as an error in F0, median over
  breakpoints; and the number of partials with at least two breakpoints
  over the whole sound (the sound has 10 harmonics) [measured]:

  | Peaks | median error, Hz of F0 | partials |
  |---|---|---|
  | parabolic | 0.064 | 114 |
  | reassigned | 0.14 | 141 |
  | reassigned, checked | 0.052 | 19 |

  Unchecked reassigned peaks include side-lobe peaks of the Hann window
  whose `f_hat` points far from their own bin, and linking joins them into
  the harmonics' partials. Evidence: on a 1 s version of the complex
  without the onset, keeping only partials longer than 20 breakpoints
  left the unchecked SNR at 15.4 dB, so the damage is inside the long
  partials, not in short extra ones [measured in a side run of the
  checker's functions, not printed by the checker]. The one-bin check is
  written for this note, not taken from a paper. A published test of
  whether a cell is a sinusoid, the mixed second derivative of the phase
  (reviewed by Fulop & Fitz, 2006), was not tried [untested]. For sonore:
  reassigned peaks are checked by default (D7), and the docstring says
  the check is sonore's own.
- **C9. Cubic phase is needed for the waveform, and reassigned times keep
  the onset sharp.** Compared on the vibrato harmonic complex: the
  resynthesis against the original as SNR over 0.4 to 0.9 s; and the
  energy the resynthesis puts in the 20 ms before the 0.3 s onset, divided
  by the original's energy in the first 20 ms after it [measured]:

  | Peaks | SNR, integrated phase | SNR, cubic phase | energy before onset (integrated, cubic) |
  |---|---|---|---|
  | parabolic | 3.9 dB | 26.7 dB | 0.018, 0.022 (about −17 dB) |
  | reassigned | 3.3 dB | 14.9 dB | 0, 0 |
  | reassigned, checked | 16.7 dB | 32.3 dB | 0, 0 |

  Parabolic peaks are timed at window centers, so a window centered up to
  15 ms before the onset already finds the partials and starts them early;
  reassigned times point to the onset itself [inference, from the
  definitions]. The low SNR with integrated phase measures waveform
  mismatch; whether the mismatch is audible was not listened to
  [untested]. For sonore: `to_sound()` uses cubic phase when nothing is
  changed, and integrated phase only when time or frequency is changed,
  where measured phases no longer fit (D7).
- **C10. On speech, partials give back about 14 dB.** Compared on the male
  talker: resynthesis against the recording as SNR over the whole 2.5 s.
  Cubic phase: 14.9 dB (parabolic), 13.8 dB (reassigned), 14.0 dB
  (reassigned, checked). Integrated phase: 2.8, 2.6 and 6.1 dB
  [measured]. What is missing is the part of speech that is not a steady
  sinusoid over 30 ms, such as breath, frication and bursts [inference;
  the residual was not analyzed]. For sonore: partials model the voiced,
  tonal part, and the gallery should play the residual (recording minus
  partials) so the listener hears what was dropped (D8, D11).
- **C11. Partials are small next to the squeezed STFT, but not next to
  the sound.** Counted on the same speech: 2236 to 2403 partials with at
  least two breakpoints, and 7458 to 7629 breakpoints per second
  [measured]. At four numbers per breakpoint that is about 30 000 numbers
  per second, about twice the 16 000 samples per second, against 16 000 ×
  257 complex numbers per second for the squeezed STFT [arithmetic]. Most
  partials are short ones on noise peaks above the −60 dB floor
  [inference: their number is far above the talker's harmonics]; a higher
  floor or a minimum partial length would cut them [untested]. For
  sonore: partials are not described as a compression of speech.

## The proposed design

```python
frame = so.GaborFrame(win_dur=0.032, hop_dur=1 / snd.fs)
squeezed = so.synchrosqueeze(snd, frame)           # SynchrosqueezedSTFT
squeezed.to_sound()                                # the sound, to rounding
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
- `to_sound()` with no arguments: the column sums. Exact for an unedited
  picture (C2). For a masked picture, the sum of the kept bins, which is
  how Oberlin et al. recover one component [paper, their formula (8)].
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
peaks="reassigned", floor_db=-60, max_jump=None)` in a new
`views/partials.py`, as `so.f0_track` builds an `F0Track`.

- `peaks="reassigned"`: checked reassigned peaks (C8, C9).
  `peaks="parabolic"`: McAulay & Quatieri's peaks, which is the roadmap's
  peak-based sinusoidal model.
- `discards`: "PartialTracks keeps only spectral peaks that link into
  partials and assumes each changes smoothly between breakpoints; noise,
  breath, frication and clicks are dropped."
- `to_sound(*, time_scale=1.0, freq_map=None)`, with the same arguments as
  `PVAnalysis.to_sound`. With neither, cubic phase meets every measured
  phase (C9). With either, integrated phase, as `PVAnalysis.to_sound`
  does today.
- `plot`: one line per partial, shaded by level.

`PVAnalysis.to_sound` stays as it is: it plays one oscillator per bin (the
roadmap's "channel oscillator bank"), where partials play one per peak.

## Decisions at a glance

| Decision | Recommended | What came of it |
|---|---|---|
| D1. How the work is split | One note, two code PRs: synchrosqueezing first, partials second | Open |
| D2. The McAulay & Quatieri roadmap item | Fold it into partials as `peaks="parabolic"` | Open |
| D3. Hop for synchrosqueezing | Take a `GaborFrame` and require a hop of one sample | Open |
| D4. What kind of object | A `View` with an exact `to_sound()`, and a new sentence in philosophy.md | Open |
| D5. Memory | complex128, cost stated in the docstring, no size limit | Open |
| D6. Threshold | −60 dB below the loudest coefficient | Open |
| D7. Partials' defaults | Checked reassigned peaks; cubic phase unless time or frequency is changed | Open |
| D8. Noise and residual | Neither in the first version | Open |
| D9. Out of scope | Ridge extraction, second-order squeezing, filterbank squeezing, morphing, streaming | Open |
| D10. Tests | Listed under D10 | Open |
| D11. Gallery | A section on the Analysis and resynthesis page | Open |

## Decisions

- **D1. One design note for both routes, built in two code PRs:
  synchrosqueezing first, partials second.** Synchrosqueezing is smaller
  and shares `f_hat` with the reassigned spectrogram; partials need peak
  picking, linking and two phase rules. Recommended.
- **D2. Fold the McAulay & Quatieri roadmap item into partials, as
  `peaks="parabolic"`.** The two differ only in how a peak's frequency,
  amplitude and time are read (C8, C9); linking and the oscillator bank
  are the same, and a second class would hold a second copy of them.
  Alternative: keep it as its own roadmap item and class. Recommended:
  fold it in.
- **D3. Synchrosqueezing takes a `GaborFrame` whose hop must be one
  sample.** At a longer hop the sound does not come back (C3), and getting
  the sound back is the reason for the method. A longer hop raises an
  error that says how to write the hop (`hop_dur=1 / fs`). Alternatives:
  (a) take `win_dur`, `window` and `n_fft` and always use a hop of one
  sample, so the user never writes the hop, but then it does not take a
  frame as `reassigned_spectrogram` does; (b) allow any hop and have
  `to_sound` refuse unless it is one sample, which gives a picture without
  a way back, as the reassigned spectrogram already is. Recommended: the
  frame and the error.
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
- **D7. Partials: checked reassigned peaks by default; cubic phase when
  nothing is changed, integrated phase under `time_scale` or `freq_map`.**
  Checked reassigned peaks gave the highest SNR on the harmonic complex
  (32.3 dB against 26.7 dB for parabolic peaks), no sound before the onset
  (C9), and the same SNR as parabolic peaks on speech to within 1 dB
  (C10). Default analysis: 30 ms window, 5 ms hop, −60 dB floor, largest
  jump `fs / n_win`, the settings measured here, not tuned. Recommended.
- **D8. No noise model and no residual method in the first version.**
  Loris gives each partial a noise bandwidth so that breathy sounds
  resynthesize as breathy [abstract]; Serra & Smith model the residual as
  filtered noise [not checked]. Either is a third way back and would need
  its own measurements. The residual is one subtraction (`snd -
  partials.to_sound()`), shown on the gallery page rather than given a
  method. Recommended.
- **D9. Out of scope for now:** ridge extraction (finding a component's
  track from the picture), second-order synchrosqueezing (C7),
  synchrosqueezing of wavelets or filterbanks, morphing between two sets
  of partials (a Loris feature), and streaming either view. Each waits for
  a use. Recommended.
- **D10. Tests.** Synchrosqueezing: `to_sound` exact on noise, speech and
  tones at the default threshold and at the extremes; bands covering all
  frequencies sum to the sound (C5); `f_hat` equal to
  `reassigned_spectrogram`'s cell by cell; the error for a longer hop.
  Partials: a steady tone and the harmonic complex come back above an SNR
  taken from C9, rounded down; no energy before an abrupt onset;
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
  E-Library listing. The paper is behind a paywall and was not read; what
  this note says of it comes from its abstract and from the reassignment
  it builds on.
- Fulop, S. A. & Fitz, K. (2006). Algorithms for computing the
  time-corrected instantaneous frequency (reassigned) spectrogram, with
  applications. *JASA* 119(1), 360–371. As cited in `frames/frames.md`.
- McAulay, R. J. & Quatieri, T. F. (1986). Speech analysis/synthesis
  based on a sinusoidal representation. *IEEE Trans. Acoustics, Speech,
  and Signal Processing* 34(4), 744–754. Volume and pages verified (MIT
  Lincoln Laboratory listing); DOI not verified.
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
  decomposition. *Computer Music Journal* 14(4), 12–24. Not checked.

Loris is GPL (version 2 or later). sonore's code will be written from the
papers above, not from Loris's source, which was not read.
