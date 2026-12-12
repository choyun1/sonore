# Back to sound from a sharpened picture: synchrosqueezing and partials

The roadmap item "routes back to sound from a sharpened time-frequency
picture: a synchrosqueezed STFT (the coefficients moved in frequency only,
so it stays exactly invertible) and partials tracked on the reassigned
spectrogram, played by an oscillator bank (as in Fitz & Haken's Loris)",
and the neighboring item "peak-based sinusoidal modeling (McAulay &
Quatieri, 1986) alongside the channel oscillator bank", which this note
proposes to fold in.

Status: proposed 2026-12-12, decisions open. The claims are checked by
`tools/check_synchrosqueeze_claims.py` (C1–C11). It writes both methods
out from their papers in NumPy and SciPy and does not import sonore, so it
shares no code with an implementation that does not exist yet. Every number
below is what it printed on 2026-12-12 on the cloud container, at 16 kHz
with a 32 ms Hann window for synchrosqueezing and a 30 ms Hann window with
a 5 ms hop for partials, unless stated. The speech numbers (C10, C11) are
for CMU ARCTIC `bdl_arctic_a0131.wav` (a male talker, 2.5 s), passed to
the checker as its argument.

## Why

sonore already sharpens the picture: `so.reassigned_spectrogram` moves each
cell's power to the time and frequency its phase points to. It has no way
back, and says so: "there is no synthesis: reassignment is not linear".
Its `discards` sentence names what is lost, the phase and which cell each
point came from.

Two published methods keep a sharpened picture and a way back to sound,
and they keep different things.

- **Synchrosqueezing** (Daubechies, Lu & Wu, 2011, for wavelets; Oberlin,
  Meignen & Perrier, 2014, for the STFT) moves each complex STFT
  coefficient, phase and all, to the frequency reassignment gives it, but
  never in time. The sound is the sum over frequency of each time
  window's coefficients, and moving a coefficient within its own column
  does not change that sum. So the sound comes back exactly, and a band
  of the sharpened picture around one component gives that component
  back on its own.
- **Partial tracking** (McAulay & Quatieri, 1986; Serra & Smith, 1990;
  Fitz & Haken, 2002) keeps only the peaks of each time window, links
  them into partials (a frequency, an amplitude and a phase at each
  breakpoint), and plays the partials with an oscillator bank. It is a
  few numbers per partial instead of a full grid, it can be edited by
  hand (move a partial, stretch time), and it drops everything that is
  not a partial. Fitz & Haken's contribution, which their Loris library
  implements, is to take each breakpoint's frequency and *time* from
  reassignment, which keeps onsets sharp.

The first is exact and heavy, the second compact and lossy. Seeing both on
the same sound is the didactic point.

## What the mathematics says

### Synchrosqueezing

Write the STFT with its phase referenced to the middle of each time
window, as `GaborFrame` (through SciPy) already does:
`V(m, k) = sum_n x[n] w[n - m] exp(-2 pi i k (n - m) / K)` for a window
centered at sample `m` and an FFT of length `K`. Summing over all `K`
bins (both signs of frequency) leaves only `n = m`:

    sum_k V(m, k) = K w(0) x[m],

the discrete form of Oberlin et al.'s formula (3), where `w(0)` is the
window's middle value. For a real signal and the one-sided bins sonore
stores, the sum counts every bin but 0 Hz and Nyquist twice, which is
`GaborFrame`'s bin weighting.

Synchrosqueezing (their formula (7)) sends each coefficient to the bin
nearest its reassigned frequency `f_hat(m, k)`, the same `f_hat` that
`reassigned_spectrogram` computes, and adds it there:

    T(m, j) = sum over k with round(f_hat(m, k) K / fs) = j of  c_k V(m, k),

with `c_k` the bin weight. Coefficients below a threshold keep their own
bin, because their `f_hat` is mostly noise. Nothing leaves column `m`, so
`sum_j T(m, j) = K w(0) x[m]` still holds, whatever the threshold and
wherever `f_hat` points. A component whose instantaneous frequency is
`phi'(t)` is recovered by summing only the bins within `d` of it (their
formula (8)).

This gives back the sample at the window's center, and only that sample.
To get every sample back, every sample must be a window center: the hop
is one sample. With a longer hop the samples between centers are gone
(C3), because the bins a coefficient left are not recorded. Oberlin et
al. compute it this way, at every sample.

### Partials

In each time window, take the local maxima of the magnitude within a floor
of the loudest cell. A peak gives a breakpoint: a frequency, an amplitude,
a phase and a time.

- *Parabolic peaks* (McAulay & Quatieri, 1986; the parabola is Serra &
  Smith, 1990): the frequency and amplitude of a parabola through the dB
  magnitudes of the peak bin and its two neighbors; the time is the
  window's center.
- *Reassigned peaks* (Fitz & Haken, 2002): the frequency is the peak
  bin's `f_hat`, the time its reassigned time `t_hat`, and the phase is
  carried from the window's center to `t_hat` at frequency `f_hat`. In a
  window that straddles an onset, `t_hat` points to the onset, so the
  partial starts there and not half a window early.

Peaks are linked from one time window to the next by nearest frequency,
closest pairs first, within a largest jump (McAulay & Quatieri's
birth-and-death rule). Each partial is then played by one oscillator,
its amplitude linear between breakpoints. Its phase is either the running
sum of a frequency that is linear between breakpoints ("integrated"), or
McAulay & Quatieri's cubic, which meets the measured phase and frequency
at every breakpoint ("cubic").

## Claims

- **C1. The plain STFT at a hop of one sample sums back to the sound.**
  For 1 s of white noise, the column sums differ from the signal by at
  most 6.7e-16.
- **C2. Squeezing changes no column sum.** With the threshold at minus
  infinity (every coefficient moves), −60 dB and −20 dB, the error stays
  6.7e-16 to 8.9e-16. For a two-component sound (a 500 Hz tone with
  ±40 Hz vibrato at 3 Hz, plus a 1200 to 2000 Hz chirp at half its
  amplitude) it is 7.8e-16.
- **C3. With a hop longer than one sample, only the window centers come
  back.** At hops of 4, 16 and 128 samples the centers are still exact
  (at most 7.8e-16), but filling the samples between them by straight
  lines gives SNRs of 12.4 dB, 1.3 dB and −2.0 dB on the two-component
  sound. Synchrosqueezing is exactly invertible only at a hop of one
  sample.
- **C4. It sharpens.** The median number of bins holding 90% of a time
  window's energy: a steady 1000.3 Hz tone, 3 in the STFT and 1
  squeezed; the vibrato tone, 2 and 1; the chirp, 2 and 1.
- **C5. A band around one component gives that component back, and a
  partition of bands gives the whole sound back.** Summing the bins within
  ±d of each component's true instantaneous frequency (away from the
  ends):

  | Band | vibrato tone, squeezed | plain STFT | chirp, squeezed | plain STFT |
  |---|---|---|---|---|
  | ±31 Hz (1 bin) | 49.8 dB | 14.1 dB | 45.9 dB | 14.1 dB |
  | ±62 Hz (2 bins) | 68.8 dB | 36.2 dB | 62.6 dB | 34.4 dB |
  | ±156 Hz (5 bins) | 68.9 dB | 61.8 dB | 63.7 dB | 60.6 dB |

  The narrower the band, the more squeezing gains. Five bands that
  partition 0 to 8 kHz sum to the sound within 6.7e-16. The true
  instantaneous frequency is given here; finding it from the picture
  (ridge extraction) is a separate step (D9).
- **C6. A hop of one sample is costly.** The squeezed coefficients take
  65.8 MB per second at 16 kHz with a 512-sample window (complex128), so
  197 MB for 3 s, and 2.17 GB for 3 s at 44.1 kHz with a 2048-sample
  window (arithmetic from the sizes). The checker's analysis and
  squeezing of 1 s at 16 kHz took 0.56 s (one run; timings vary).
- **C7. First-order squeezing blurs fast glides.** For linear chirps
  around 1500 Hz, the median bins holding 90% of the energy are 1 at
  0 Hz/s and at 800 Hz/s, and 4 at 8000 Hz/s. Oberlin et al. (2015)
  correct this with a second-order estimate of frequency (D9).
- **C8. Partial frequencies are close; reassigned peaks need a
  consistency check.** On a 200 Hz harmonic complex (10 harmonics,
  amplitude 1/h, ±2% vibrato at 5 Hz, switched on abruptly at 0.3 s and
  off at 1.0 s), the median breakpoint frequency error, divided by the
  harmonic number, is 0.064 Hz for parabolic peaks and 0.14 Hz for
  reassigned peaks. The reassigned peaks include side-lobe peaks whose
  `f_hat` points far from their bin, and these get linked into the
  harmonics' partials. Dropping a peak whose `f_hat` lies more than one
  bin from its own bin ("checked") gives 0.052 Hz and 19 partials,
  against 114 (parabolic) and 141 (reassigned, unchecked). This
  one-bin test is written for this check; it is not from a cited source.
- **C9. Cubic phase matters, and reassigned times keep the onset.** SNR
  in the steady part (0.4 to 0.9 s) of the same complex, and the energy
  the resynthesis puts in the 20 ms before the onset, relative to the
  original's first 20 ms after it:

  | Peaks | integrated phase | cubic phase | energy before the onset |
  |---|---|---|---|
  | parabolic | 3.9 dB | 26.7 dB | 0.018 integrated, 0.022 cubic (−17.5, −16.5 dB) |
  | reassigned, unchecked | 3.3 dB | 14.9 dB | none |
  | reassigned, checked | 16.7 dB | 32.3 dB | none |

  The low SNR with integrated phase is waveform mismatch, not
  necessarily an audible difference; it was not listened to.
- **C10. On speech, partials give back about 14 dB.** For the male
  talker, with cubic phase: 14.9 dB (parabolic), 13.8 dB (reassigned,
  unchecked), 14.0 dB (reassigned, checked); with integrated phase 2.8,
  2.6 and 6.1 dB. What is left is the breath, frication and the parts of
  the voice that are not steady sinusoids within 30 ms.
- **C11. Partials are small next to the squeezed STFT, but not next to
  the sound.** For the same 2.5 s of speech: 2236 to 2403 partials with at
  least two breakpoints and about 7500 breakpoints per second (7629, 7602,
  7458). At four numbers each that is about 30 000 numbers per second,
  about twice the 16 000 samples, against 16 000 × 257 complex numbers per
  second for the squeezed STFT. Most of the partials are short ones on
  noise peaks above the −60 dB floor; a higher floor or a minimum length
  would cut them (not measured).

## The proposed design

```python
frame = so.GaborFrame(win_dur=0.032, hop_dur=1 / snd.fs)
squeezed = so.synchrosqueeze(snd, frame)           # SynchrosqueezedSTFT
squeezed.to_sound()                                # the sound, to rounding
harmonic_3 = squeezed.around(3 * f0_track, 40)     # one component, as a Sound
squeezed.plot()

partials = so.partial_tracks(snd)                  # PartialTracks
partials.to_sound()                                # cubic phase, measured phases
partials.to_sound(time_scale=1.5, freq_map=2**(3/12))  # integrated phase
partials.plot()
```

### `SynchrosqueezedSTFT`: a view that keeps everything but is not a frame

Philosophy.md says only frames synthesize and every other analysis is a
view that drops something. The squeezed STFT is a case it does not yet
name: it keeps the sound (C1, C2), but it is not a frame. Where a
coefficient goes depends on the sound, so the map is not linear, it has
no frame bounds, and an edited picture has no least-squares meaning. What
it drops is where each coefficient came from, so the plain STFT cannot be
read back from it (only recomputed from the sound).

So it is a `View`, with

- `discards`: "SynchrosqueezedSTFT discards which bin each coefficient
  came from. It keeps the sound: each time window's coefficients sum to
  its center sample. Moving them depends on the sound, so it is not a
  frame, and an edited picture goes back as the sum of what is left, not
  as a least-squares fit."
- `to_sound()` with no arguments: the column sums. For an unedited picture
  this is exact (C2). For a masked one it is the sum of the kept bins,
  which is what a mode is in Oberlin et al.
- `around(freqs, half_width)`: the sound in a band that follows a
  frequency track (an array over time, or anything that can be read at
  the window times, such as an `F0Track` times a harmonic number). A
  mask then `to_sound`, as a recipe; C5's partition property is its test.
- `plot`: the squeezed magnitude, binned to display pixels as the
  reassigned spectrogram's `binned` is.

It is built by a function, `so.synchrosqueeze(sound, frame, *,
threshold_db=-60)`, next to `reassigned_spectrogram` in
`views/spectra.py`, which also takes a `GaborFrame`. Both compute `f_hat`
with the same window-derivative code, which then has one copy. The frame
must have a hop of one sample, and a longer hop raises with C3's reason.

### `PartialTracks`: breakpoints and an oscillator bank

A view holding one table of breakpoints, each with its partial number,
time, frequency, amplitude and phase, as flat arrays (a ragged list of
partials is easy to read but slow to edit and plot). It is built by
`so.partial_tracks(sound, *, win_dur=0.03, hop_dur=0.005,
peaks="reassigned", floor_db=-60, max_jump=None)`, as `f0_track` builds
an `F0Track`, in a new `views/partials.py`.

- `peaks="reassigned"` is the checked reassigned peak (C8, C9);
  `peaks="parabolic"` is McAulay & Quatieri's, which is the roadmap's
  peak-based sinusoidal model.
- `discards`: everything that is not a steady sinusoid between
  breakpoints: noise, breath, frication, clicks between breakpoints
  (C10).
- `to_sound(*, time_scale=1.0, freq_map=None)`, the same arguments as
  `PVAnalysis.to_sound`. With neither, the cubic phase meets every
  measured phase (C9). With either, measured phases no longer fit the
  changed times or frequencies, so the phase is integrated, as
  `PVAnalysis.to_sound` does today.
- `plot`: one line per partial, its width or shade by level.

`PVAnalysis.to_sound` stays: it plays every bin (the "channel oscillator
bank" of the roadmap), and partials play only peaks.

## Decisions

- **D1. One design note for both routes, built in two code PRs:
  synchrosqueezing first, partials second.** Synchrosqueezing is smaller
  and shares `f_hat` with the reassigned spectrogram; partials need the
  peak picking, linking and phase rules. Recommended.
- **D2. Fold the "peak-based sinusoidal modeling (McAulay & Quatieri)"
  roadmap item into partials, as `peaks="parabolic"`.** It is the same
  tracker and oscillator bank with a different reading of each peak (C8,
  C9), so a separate class would be a second copy of linking and
  synthesis. Alternative: keep it as its own roadmap item. Recommended:
  fold it in.
- **D3. Synchrosqueezing at a hop of one sample only, taking a
  `GaborFrame` whose hop must be one sample.** At a longer hop the sound
  does not come back (C3), and the roadmap's reason for the method is that
  it does. Alternatives: (a) take `win_dur`, `window` and `n_fft` as
  arguments and always use a hop of one sample, so the user never writes
  `hop_dur=1 / fs` (but then it does not take a frame, as
  `reassigned_spectrogram` does); (b) allow any hop and have `to_sound`
  refuse unless it is one sample (a picture without a way back is
  already what the reassigned spectrogram is). Recommended: the frame,
  with an error that says how to write the hop.
- **D4. A `View`, not a `Frame`, with an exact `to_sound()` and a new
  sentence in philosophy.md.** The sentence: "A view can keep the sound
  and still not be a frame. The synchrosqueezed STFT sums back to the
  sound exactly, but where its coefficients go depends on the sound, so
  it has no frame bounds, and an edited picture goes back as the sum of
  what is left, not as the least-squares signal." The list of views with
  `to_sound` gains `SynchrosqueezedSTFT` and `PartialTracks`.
  Recommended.
- **D5. Coefficients are complex128, with C6's cost stated in the
  docstring and no size limit.** complex64 would halve it (estimate from
  the sizes; not measured) but no other sonore view stores single
  precision. A gallery example uses at most a few seconds at 16 kHz
  (about 200 MB, C6). Alternative: refuse sounds above a size unless
  asked. Recommended: complex128, documented.
- **D6. Default threshold −60 dB below the loudest coefficient**, the
  same default as `reassigned_spectrogram`; below it coefficients stay in
  their own bin. It changes the picture, never the sound (C2).
  Recommended.
- **D7. Partials: checked reassigned peaks by default, cubic phase when
  unchanged, integrated phase under `time_scale` or `freq_map`.** The
  checked reassigned peaks gave the highest SNR on the vibrato complex
  (32.3 dB) and no energy before the onset (C9), and match the parabolic
  ones on speech (C10). The one-bin check is sonore's own (C8) and is
  documented as such. Its published relatives (the mixed second
  derivative of the phase as a test of whether a cell is a sinusoid, in
  Fulop & Fitz, 2006) are not checked here. Default analysis 30 ms
  window, 5 ms hop, −60 dB floor, largest jump `fs / n_win` (about half a
  Hann main lobe), as measured; none of these were tuned beyond C8 to
  C11. Recommended.
- **D8. No bandwidth enhancement and no residual in the first version.**
  Loris gives each partial a noise bandwidth so that breathy sounds
  resynthesize as breathy; Serra & Smith model the residual as filtered
  noise. Both are a third way back and need their own measurements. The
  residual itself is one subtraction (`snd - partials.to_sound()`), shown
  on the gallery page rather than given a method. Recommended.
- **D9. Out of scope:** ridge extraction (finding a component's
  frequency track from the picture; Meignen et al. use a penalized path),
  second-order synchrosqueezing (C7), wavelet or filterbank
  synchrosqueezing, morphing between partial sets (a Loris feature),
  streaming either view. Each waits for a use. Recommended.
- **D10. Tests.** Synchrosqueezing: exact `to_sound` on noise, speech and
  tones at the default and extreme thresholds; the partition property;
  agreement of `f_hat` with `reassigned_spectrogram` cell by cell; the
  hop error. Partials: a steady tone and a harmonic complex come back
  above a stated SNR with cubic phase; an abrupt onset puts no energy
  before it; `time_scale=2` doubles the duration; `freq_map` moves every
  breakpoint's frequency; edge cases (silence gives no partials, a sound
  shorter than one window). The thresholds in the tests come from the
  checker's numbers, rounded down. Recommended.
- **D11. Gallery: a section "Sharper pictures and the way back" on the
  Analysis and resynthesis page (`resynthesis.html`).** For one male
  talker: the STFT, reassigned and synchrosqueezed pictures side by
  side; one harmonic pulled out of the squeezed picture along 3 × F0
  (playable); the partials drawn and played, and the residual played;
  a time-stretched version from the partials. Each sound with a plain
  explanation and a "Listen for" line, and a private listening page for
  Cho before the section is written. Recommended.

## References

Checked by lookup on 2026-12-12 unless marked.

- Daubechies, I., Lu, J. & Wu, H.-T. (2011). Synchrosqueezed wavelet
  transforms: an empirical mode decomposition-like tool. *Applied and
  Computational Harmonic Analysis* 30(2), 243–261. Volume and pages seen
  in Oberlin et al. (2015)'s reference list; DOI not checked.
- Fitz, K. & Haken, L. (2002). On the use of time-frequency reassignment
  in additive sound modeling. *Journal of the Audio Engineering Society*
  50(11), 879–893 (correction in 51(1/2), 62). Verified on the AES
  E-Library listing; the paper itself is behind a paywall and was not
  read, so its method is described here from its abstract and from the
  reassignment it builds on.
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

Loris itself is GPL (version 2 or later). sonore's code will be written
from the papers above, not from Loris's source, which was not read.
