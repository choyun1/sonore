# Filterbanks: one general bank

The redesign of `sonore.frames.filterbank`, together with two changes the
code audit moved here: subbands go back to a sound with `to_sound`, and
masks become views.

Status: accepted 2026-10-03. Cho accepted D1–D12 as recommended and added
D13: the tests must cover enough kinds of bank and choices of centers that
a bank is never reported tight when it is not, because then `to_sound`
would lose part of the sound without saying so. The claims are checked by
`tools/check_filterbank_claims.py` (C1–C11), which uses only NumPy and
SciPy, with every scale and filter written out from its formula, so it
shares no code with the implementation it will later test.

This is the document rewritten on 2026-12-12 to the writing rule (see
"Writing" in `philosophy.md`); no claim, decision, option or number
changed. The text as accepted is kept at
[commit ffa9708](https://github.com/choyun1/sonore/blob/ffa9708/docs/design/frames/filterbanks.md).

## In short

**The problem.** `frames/filterbank.py` had seven classes for one idea,
a set of filters whose squared responses sum to something between two
bounds. The scale, the filter type and the edge filters were classes
instead of arguments, `f_lo` and `f_hi` meant different things for cosine
and bandpass banks, and tightness was a flag each class declared, not
something the code checked.

**What was decided.** One `Filterbank` class holding a scale, centers on
that scale and a filter type (D1, D3, D4), built by three factories
(D2); tightness measured from the summed squared responses on the grid
the coefficients live on (D5), and tested on many kinds of bank so that a
bank that is not tight cannot be reported tight (D13); one meaning for
`f_lo` and `f_hi` (D7); `Subbands.to_sound` (D9); masks as views (D10).

**What came of it (2026-12-12).** Built as decided. Texture synthesis, cochleagrams,
ripples and modulation spectra stayed bit for bit identical. The scales
are the public `so.FrequencyScale`, and the decimated constant-Q
transform that D12 left out was built later as `so.DecimatedFilterbank`
(`frames/decimated-filterbanks.md`).

**What came of it (2026-12-30).** An adversarial review (a fresh Claude
reviewer, so still Claude checking Claude) found that C10 had been read
past what it measured: it holds for unmodified coefficients, but a
poorly conditioned bare bank amplifies what a mask leaves where the bank
barely reaches (C11). No output changed. C10 now says so, C11 was added,
and the `synthesize` and `gammatone_filterbank` docstrings tell users to
keep the edges when coefficients will be changed.

## Terms

- **Filterbank**: a set of filters applied to the same sound; each
  filter's output is a **subband**. Here every filter is applied on the
  DFT grid, without decimation. (Since then `analyze(domain="time")`, the
  streams and `so.DecimatedFilterbank` also run banks another way: as IIR
  filters in time, or decimated. The frame arguments below are about the
  DFT-grid path; noted 2026-12-30.)
- **s(f)**: the sum over filters of |H_k(f)|², the squared responses
  summed at each frequency. The bank is a frame when s lies between two
  bounds 0 < A ≤ B, and **tight** when s is constant.
- **Scale**: a map from Hz to a position (ERB number, octaves, mel,
  linear) on which centers are spaced evenly.
- **Edge filters**: a lowpass below the lowest bandpass center and a
  highpass above the highest, so the bank covers 0 Hz to Nyquist.
- **Envelope peak delay**: the time from a click to the peak of a
  filter's output envelope.
- **Frame**, **canonical dual**, **painless**: as in `frames/frames.md`.

## Why

The file was discussed in the audit (issue #48, sitting 8) out of order.
Cho's position, 2026-10-03:

- The generality the mathematics allows should be kept. There should be
  one general filterbank. Parameters are set where the bank is used, or by
  a function that returns the particular bank wanted, as
  `sources/waveforms.py` does: `pure_tone` and `harmonic_complex` return
  a `Sound`.
- Tightness should be computed, not declared.
- Nobody depends on the API yet, so there is no version bump and no
  aliases. Other redesigns may follow and collect on main.

Today the file has seven classes for what is one idea:

| Class | What varies |
|---|---|
| `Filterbank` | the abstract frame: `response`, `cfs`, `n_filters`, a declared `tight` flag |
| `CosineFilterbank` | half-cycle cosines on some scale, plus a flat lowpass and highpass |
| `ERBFilterbank`, `OctaveFilterbank` | the scale only (two static methods each) |
| `BandpassFilterbank` | any bandpass filter type, plus raised-cosine edge filters |
| `GammatoneFilterbank`, `MorletFilterbank` | the filter type and its scale |

Each class is frozen, so a bank is fixed once built, which is right, but
the choices that should be arguments (the scale, the filter type, the centers,
whether there are edge filters) are classes instead. The same two numbers
also mean different things: for the cosine banks `f_lo` and `f_hi` are
where the flat edge filters begin, with the bandpass filters inside, while
for the bandpass banks they are the lowest and highest bandpass centers,
with the edges outside. Tightness is a class attribute the author promises
(`tight = True`), not a property the code checks.

## What the mathematics allows

An undecimated filterbank applied on the DFT grid is a frame whose frame
operator is diagonal in frequency, `s(f) = sum_k |H_k(f)|^2`. Any set of
responses with `0 < A <= s(f) <= B` is a frame, its canonical dual filters
are `H_k / s`, and it is tight exactly when `s` is constant (Balazs et
al., 2011, call such frames "painless"). Nothing in that statement depends
on the scale, the filter type or the spacing. So one class can hold all of them,
and tightness is a fact about `s` that the bank can measure.

## Claims

Each claim gives the number `tools/check_filterbank_claims.py` printed on
2026-10-03 (16 kHz unless stated).

- **C1. Cosine banks are tight on any increasing scale, up to rounding.**
  With 30 bands between 50 Hz (125 Hz on the octave scale) and 7.6 kHz
  on a 1 s grid, the largest `|s - 1|` is 3.2e-15 (ERB), 1.5e-14
  (octave), 6.2e-15 (mel) and 3.6e-15 (linear). `s` equals 1 exactly in
  only 15–62% of the bins. A measured test of tightness therefore needs a
  tolerance; an exact test would call today's banks not tight.
- **C2. Arbitrary centers stay tight.** With 32 random centers on the ERB
  scale and the gap formula (between centers `k` and `k + 1`, with `u` the
  fractional position, filter `k` is `cos(pi u / 2)` and filter `k + 1` is
  `sin(pi u / 2)`), the largest `|s - 1|` is 4.4e-16.
- **C3. The gap formula is not bit-identical to today's on uniform
  centers.** 4.0% of the responses differ, by at most 3.1e-15. Texture
  output must stay bit-identical, so uniform centers keep today's formula
  (distance in units of the one spacing) and the gap formula is used only
  for centers that are not uniform.
- **C4. Centers must be stored on the scale, not in Hz.** Converting
  uniform ERB centers to Hz and back changes 12.5% of them in the last
  bits, and then 0.65% of the responses. A bank therefore keeps its
  centers in scale units and reports Hz only as `cfs`.
- **C5. Wider cosines.** With each cosine `w` spacings wide (today `w =
  1`), `s` between the inner centers is constant, and equal to `w`, when
  `2w` is a whole number of at least 2: `w` = 1.5, 2 and 2.5 give `s` =
  1.5, 2 and 2.5 exactly. Other widths ripple: `w` = 0.75 gives 0.5 to 1,
  1.25 gives 1.19 to 1.31. So "tight" should mean "`s` is constant", with
  the bound `A = B = s` reported, not "`s` is 1". (A first version of the
  checker looked too close to the ends, where some of the wider cosines
  are missing, and reported a ripple at 2.5; the check now starts
  `ceil(w)` centers in from each end.)
- **C6. The gammatone envelope's peak delay.** For a causal 4th-order
  gammatone the formula `(order - 1) / (2 pi b)` (13.2 ms at 100 Hz,
  0.70 ms at 6 kHz) and the peak measured from the impulse response
  differ by at most 0.076 ms at 16 kHz and 0.072 ms at 44.1 kHz, that is,
  by at most about one sample at 16 kHz. (Corrected 2026-12-30: this holds
  from 100 Hz up, where the comparison was made. Below that the formula
  falls short of the measured peak, by 0.13 ms at 50 Hz, 1.2 ms at 30 Hz
  and 3.2 ms at 20 Hz, review script `probe_numbers.py` in the project
  notes, `notes/design-doc-review/2026-12-30-batch2/filterbanks/`. The
  code measures the peak, so it is the formula's range that is limited.)
- **C7. The octave modulation bank is a cosine bank.** The texture
  model's `OctaveModulationFilterbank` (7 bands, one octave apart, up to
  100 Hz) is bit-identical to a cosine bank on log2 frequency with spacing
  one octave and no edge filters: largest difference 0, no response
  differs in any bit.
- **C9. What a wrong "tight" would cost.** The tight path multiplies
  each frequency by `s / c` instead of 1, so the error it makes is the
  ripple in `s` and no more: a ripple of 1e-12 gives an error of 7.0e-13
  of the peak, 1e-6 gives 7.0e-7, 1e-2 gives 7.0e-3. The tolerance in
  D5 therefore bounds the loss to about 1e-12 of the peak.
- **C10. A small lower bound costs little on unmodified coefficients.**
  The canonical dual divides by `s`, so round-off in the bands is
  amplified where `s` is small. With one rounding step in the bands, the
  error is 3.4e-15 of the peak at `B/A` = 1e2, 3.5e-13 at 1e6, 3.2e-11
  at 1e10 and 3.3e-10 at 1e12, which is the point (`A <= 1e-12 B`)
  where synthesis refuses. So for unmodified coefficients the loss to
  guard against is a wrong "tight", not a poorly conditioned frame. C11
  shows this does not carry over to masked coefficients. (Corrected
  2026-12-30: this claim used to end without the words "for unmodified
  coefficients", and said "just above" the refusal point.)
- **C11. With masked coefficients a poorly conditioned frame costs a
  lot.** The dual divides by `s`, so whatever a mask leaves in the bands
  at frequencies where `s` is small is multiplied by up to `B / A`. With
  an ideal binary mask on 1 s of noise in noise at 16 kHz (keep a band
  sample where the target's band is the stronger), 30 bare 4th-order
  gammatones from 100 to 6000 Hz on the ERB scale (`A / B` = 7.9e-5 on the
  DFT grid) give a masked output 1.70 times the target's RMS, with 76% of
  its power above 6.5 kHz, where the bank barely reaches. The cosine bank
  with flat edges gives 0.89 times, with 18% above 6.5 kHz, about the
  share of white noise there. Such a bare bank is a frame and synthesis
  accepts it. Measured once, on noise, with one mask; other masks and
  sounds will give other numbers.
- **C8. Measuring `s` is cheap.** For 5 s at 44.1 kHz and 32 filters,
  computing `max |s - 1|` takes 5% of the time of one synthesis (4% in an
  earlier run; timings vary by machine and run).

## The proposed design

### One class, built by functions

```python
bank = so.cosine_filterbank(30, 50, 8000)                    # today's ERBFilterbank(30, 50, 8000)
bank = so.cosine_filterbank(30, 125, 8000, scale="octave")   # today's OctaveFilterbank
bank = so.cosine_filterbank(f_lo=125, f_hi=8000, spacing=1/6, scale="octave")  # bands per octave
bank = so.cosine_filterbank(centers=[200, 450, 1000, 2400], scale="erb")       # any centers
bank = so.gammatone_filterbank(30, 50, 8000, phase="causal")
bank = so.morlet_filterbank(30, 50, 8000, cycles=6)
bank = so.Filterbank(scale, knots, filter_type)              # the general form
```

(Noted 2026-12-30.) As built, the first and last of `centers` are `f_lo`
and `f_hi`, where the edge filters take over, so the `centers=` line gives
two bands, at 450 and 1000 Hz (the docstring and
`test_explicit_centers_follow_the_gaps` say so). A requested `spacing` is
rounded so that whole gaps fit between `f_lo` and `f_hi`: 1/12 and 1/3
octave from 100 to 8000 Hz become 0.9982 times that.

`Filterbank` is one frozen class holding three things:

- a **scale**: the frequency axis the centers are spaced on (ERB number,
  octaves, mel, linear), with its two conversions taken from `core/utils`
  (one copy of each formula);
- the **centers**, in scale units (C4), with `cfs` giving them in Hz;
- a **filter type**: the response of one filter as a function of its center
  (cosine of a given width, gammatone of a given order, bandwidth factor
  and phase, Morlet of a given number of cycles), plus whether the bank
  has edge filters.

The factories choose sensible arguments and return a `Filterbank`, as
`pure_tone` returns a `Sound`. There is no subclass per scale or per filter
type. The old one-line `so.subbands(sound)` was dropped in audit sitting 8
(Cho, 2026-10-03): the docs teach `so.cosine_filterbank(...).analyze(sound)`,
which shows the bank.

The third part was first called a "shape". Cho renamed it "filter type"
(`filter_type`, `FilterType`) on 2026-10-03, because "shape" reads as an
array's shape everywhere else in NumPy code.

### Tightness is measured

`frame_bounds(n, fs)` already computes `s` for the non-tight banks; it
now does so for every bank. Synthesis measures `s` on the grid the
coefficients live on. When `max |s - c| <= 1e-12 c` for a constant `c`,
it takes the tight path (as built, `_constant_gain` in `frames/filterbank.py`
takes it when every `s` is within 1e-12 of 1, or when the spread
`max s - min s` is within 1e-12 of `max s`, and the D13 test uses the
spread; the three can disagree only for a bank whose ripple sits near
1e-12, and none of the banks checked does; noted 2026-12-30): re-filter, divide by `c` only when `c != 1`. C1
shows today's cosine banks pass with three orders of magnitude to spare,
and since the tight path is the same arithmetic as today's, texture
output stays bit-identical. The cost is about 5% of a synthesis (C8);
caching `s` per grid length and rate, as the ringing time is cached
already, removes it from repeated syntheses such as texture iterations.
`bank.is_tight(n, fs)` reports the result, so the claim "cosine banks are
tight" becomes a test instead of an attribute.

### Edge filters and what `f_lo`, `f_hi` mean

Every factory reads `f_lo` and `f_hi` the same way: the frequencies where
the edge filters' flat part ends. The `n_bands` bandpass centers lie
strictly inside, at the interior points of `n_bands + 2` equally spaced
points from `f_lo` to `f_hi` on the scale. This is today's cosine
convention. For gammatone and Morlet banks it is also exactly where
today's edge filters already put their corners (one spacing outside the
outermost centers), so only the arguments move, not the geometry.

`edges=True` is the default. Cosine banks keep their flat lowpass and
highpass, which is what makes them tight. Other filter types keep today's
raised-cosine edges at the level `sqrt(s_floor)`. `edges=False` gives the
bare bank (a cochleagram with no edge bands), which may not be a frame;
`synthesize` refuses then, as today. A bare bank that is a frame but a
poorly conditioned one is accepted, and C11 shows it amplifies what a
mask leaves where the bank barely reaches; the `synthesize` and
`gammatone_filterbank` docstrings say to keep the edges when coefficients
will be changed (added 2026-12-30).

### Other properties

- `spacing` and `scale.unit` exist on every bank with uniform centers, so
  `Envelopes.modulation_spectrum` checks for uniform centers instead of
  for two attributes with a `getattr` fallback.
- Ripples are defined in octaves. `ripples.render` checks
  `bank.scale.name == "octave"` instead of `isinstance(bank,
  OctaveFilterbank)`.
- `envelope_peak_delay` (used by `plot_envelopes(align="peak")`) is
  measured from each filter's impulse response, with parabolic
  interpolation between samples, and cached like the ringing time. This is
  one copy that works for every filter type; the gammatone formula stays as a
  test oracle (C6 shows the two agree to within about a sample).

### Subbands go back with `to_sound`

`Subbands.synthesize()` is renamed `Subbands.to_sound()`, matching
`STFT.to_sound()` and the views, so every coefficient object in sonore
goes back to a sound the same way. The frame's own `bank.synthesize(coefs)`
stays (it is the `Frame` contract). A search finds 14 lines that call it in `src/`,
`docs/` and `tests/`; the vocoder idiom becomes
`(speech.envelopes() * carrier.tfs()).to_sound()`.

### Masks become views

A mask is a set of gains on a frame's coefficients. It holds no sound:
many target–masker pairs give the same mask, and none can be read back
from it. That is the definition of a view in `docs/design/philosophy.md`
("Views may discard information"), so `Mask` moves to `views/mask.py` as
a `View`:

- `discards`: "A mask holds gains between 0 and 1 for a frame's
  coefficients, not the coefficients themselves: it has no level or phase
  of any sound."
- `back_to_sound`: "Multiply a frame's coefficients by it and go back from
  those: `(mask * stft).to_sound()`."
- `mask.to_sound()` and `mask.synthesize()` refuse with that message.
- A mask applies to any coefficients on its grid: `STFT`, `TVSTFT` and
  now `Subbands`. `ideal_binary_mask(target, masker)` and
  `ideal_ratio_mask` accept any matching pair. For complex coefficients the
  power is `|X|^2`. For subbands, which are real and oscillate, it is the
  Hilbert envelope squared, so the mask does not flicker at twice each
  band's frequency.
- `Mask.__mul__` is removed. The audit (sitting 7) showed it is dead:
  `mask * stft` already reaches `STFT.__rmul__`.

The docstrings cite where the masks come from:

- The ideal binary mask as the goal of computational auditory scene
  analysis: Wang (2005).
- The local SNR criterion `lc_db`, and its use with listeners: Brungart,
  Chang, Simpson & Wang (2006).
- Ratio masks: Srinivasan, Roman & Wang (2006). The form
  `(S^2 / (S^2 + N^2))^beta` with `beta = 0.5` as the default: Wang,
  Narayanan & Wang (2014), who found 0.5 best and note it resembles the
  square-root Wiener filter.

### Gabor frames stay as they are

`GaborFrame` and `TVGaborFrame` keep their classes (Cho agreed 2026-10-03,
sitting 7). An STFT is a filterbank too: decimated, with identical filters
spaced linearly in frequency. `TVGaborFrame` adapts the window across
time, the general filterbank adapts the filters across frequency, and the
nonstationary Gabor transform (Balazs et al., 2011) does either with one
set of formulas. That would give complex ERB and constant-Q spectrograms
with far fewer coefficients than an undecimated bank, and one copy of the
frame algebra. It is the direction, not this redesign: what this design
does now is avoid anything that would block it later, chiefly by keeping
`hop` out of `Filterbank` rather than fixing it at one sample for every
band in the API.

### Modulation banks, later

C7 shows the texture model's octave modulation bank is a cosine bank on
log2 frequency without edges, bit for bit. It could be built by the same
factory once that exists. The modulation banks filter envelopes for the
texture statistics and are not frames, so this redesign only records the
equivalence; moving them is a separate step, with the texture
bit-identity check.

## Citations

The cosine filters cite McDermott & Simoncelli (2011) alone. They used
this construction on the ERB scale for sound texture, which is why sonore
has it, but the idea is older. Filters whose squared responses sum to one
are called power complementary, and raised-cosine filters of this kind
are the radial filters of the steerable pyramid (Simoncelli & Freeman,
1995; Portilla & Simoncelli, 2000). The docstring will name the
construction and credit both. Where it first appeared is not settled here.

| Source | Status on 2026-10-03 |
|---|---|
| Wang (2005), "On ideal binary mask as the computational goal of auditory scene analysis", in Divenyi (Ed.), *Speech Separation by Humans and Machines*, pp. 181–197, Springer. doi:10.1007/0-387-22794-6_12 | Bibliographic details checked |
| Brungart, Chang, Simpson & Wang (2006), JASA 120(6), 4007–4018. doi:10.1121/1.2363929 | Bibliographic details checked on Crossref; the LC wording not read in the paper |
| Srinivasan, Roman & Wang (2006), "Binary and ratio time-frequency masks for robust speech recognition", Speech Communication 48(11), 1486–1501. doi:10.1016/j.specom.2006.09.003 | Checked |
| Wang, Narayanan & Wang (2014), "On training targets for supervised speech separation", IEEE/ACM TASLP 22(12), 1849–1858 | Checked, including `beta = 0.5` |
| Balazs, Dörfler, Jaillet, Holighaus & Velasco (2011), "Theory, implementation and applications of nonstationary Gabor frames", J. Comput. Appl. Math. | Checked against the PDF: 236, 1481–1496, doi:10.1016/j.cam.2011.09.011 (the PDF does not show the issue number) |
| McDermott & Simoncelli (2011), "Sound texture perception via statistics of the auditory periphery: evidence from sound synthesis", Neuron | Checked against the PDF: 71, 926–940. Their Experimental Procedures describe half-cosine filters equally spaced on the ERB scale, with lowpass and highpass filters at the ends so that "the summed squared frequency response of the filter bank was constant across frequency" |
| Portilla & Simoncelli (2000), "A parametric texture model based on joint statistics of complex wavelet coefficients", IJCV 40(1), 49–71 | Checked against the reprint: the radial filter is `H(r) = cos(π/2 · log2(2r/π))` on its transition band, a half cosine on a log2 scale |
| Simoncelli & Freeman (1995), "The steerable pyramid: a flexible architecture for multi-scale derivative computation", ICIP | Checked against the reprint: Proc. 2nd IEEE ICIP, vol. III, 444–447; its "flat system response" constraint is that the squared responses sum to one, and the result is a tight frame |

Cho supplied the four PDFs on 2026-10-03. The last four rows were checked
against them, and the cosine docstring credits all three sources. The
steerable pyramid gives the requirement and the log2 cosine; where the
cosine construction first appeared is still not settled here.

## Decisions

Each has a recommendation.

- **D1. One `Filterbank` class** holding a scale, centers on the scale and
  a filter type; `CosineFilterbank`, `ERBFilterbank`, `OctaveFilterbank`,
  `BandpassFilterbank`, `GammatoneFilterbank` and `MorletFilterbank` are
  removed, with no aliases. Recommended.
  *What came of it (2026-12-12):* built; filter types are `Cosine`, `Gammatone` and
  `Morlet`.
- **D2. Factories** `so.cosine_filterbank`, `so.gammatone_filterbank`,
  `so.morlet_filterbank`, each with a `scale=` argument (defaults: ERB,
  ERB, octave). Recommended. *What came of it (2026-12-12):* built.
- **D3. Scales** as small objects named by a string (`"erb"`, `"octave"`,
  `"mel"`, `"linear"`), built from the `core/utils` conversions.
  Recommended. The alternative, passing two functions, is more general
  but loses the name and unit that ripples and modulation spectra need.
  *What came of it (2026-12-12):* built, later made public as `so.FrequencyScale`,
  with `so.cents_scale` added for music.
- **D4. Centers stored on the scale** (C4); uniform centers use today's
  formula and others the gap formula (C2, C3). Recommended; needed for
  bit-identity. *What came of it (2026-12-12):* built; outputs stayed bit for bit
  identical.
- **D5. Tightness measured** with a relative tolerance of 1e-12 on a
  constant `s`, cached per grid; the `tight` attribute goes. Recommended.
  *What came of it (2026-12-12):* `Filterbank.is_tight(n_samples, fs)`.
- **D6. Cosine width** as an argument, `width=1` by default, with the
  bank reporting `s = width` when `2 * width` is a whole number (C5).
  Optional; recommended only because it costs one argument and makes the
  redundant cosine banks used in later texture work a one-liner. Say no
  and it stays out. *What came of it (2026-12-12):* built, `width=1.0` by default.
- **D7. `f_lo` and `f_hi` mean the same for every filter type**: where the edge
  filters' flat part ends, bandpass centers inside. Recommended.
  *What came of it (2026-12-12):* built.
- **D8. `envelope_peak_delay` measured** for every bank, the gammatone
  formula kept as a test. Recommended. *What came of it (2026-12-12):* built, as a
  `Filterbank` property.
- **D9. `Subbands.synthesize` renamed `to_sound`**, no alias.
  Recommended (Cho asked for it, sitting 7). *What came of it (2026-12-12):* built.
- **D10. `Mask` becomes a `View`** in `views/mask.py`, applies to `STFT`,
  `TVSTFT` and `Subbands`, uses Hilbert-envelope power for subbands, and
  loses the dead `__mul__`. Recommended (Cho approved the idea, sitting 7).
  *What came of it (2026-12-12):* `so.Mask` in `views/mask.py`.
- **D11. Citations** as in the table above, after the open ones are
  checked. Recommended. *What came of it (2026-12-12):* the table records what was
  checked; one origin, of the cosine construction, is still open.
- **D12. Out of scope now**: the nonstationary Gabor transform, a
  per-band hop, and moving the modulation banks. Recommended.
  *What came of it (2026-12-12):* the nonstationary Gabor transform, with a hop per
  band, was built on 2026-10-28 as `so.DecimatedFilterbank`.
- **D13. Tightness is tested widely, and a wrong "tight" cannot pass
  silently** (Cho, 2026-10-03). Three guards:
  1. `is_tight` and the tight path are decided only from `s` measured on
     the grid the coefficients live on, never from the kind of bank. By
     C9 the most the tight path can then lose is the 1e-12 tolerance.
  2. A test sweep over kinds of bank and centers: cosine banks on every
     scale with uniform and random centers, widths 0.75 to 2.5, edges on
     and off; gammatone and Morlet banks; rates from 8 to 96 kHz, odd
     and even lengths, `f_hi` at and beyond Nyquist. For each, the test
     checks `is_tight` against `s` computed independently in the test,
     and checks that `to_sound` reconstructs the input to within 1e-12
     (the test's tolerance is an absolute 1e-11; noted 2026-12-30).
     Banks that must not be tight (cosine widths 0.75, 1.25 and 1.75,
     gammatone, Morlet, a cosine bank with one center nudged without
     the gap formula) must report so.
  3. Synthesis refuses when the bank is not a frame on that grid, as
     today (`A <= 1e-12 B`), naming the bounds. Analysis still works.

  *What came of it (2026-12-12):* all three guards are in `tests/frames/`.

## Plan

As a stack of PRs:

1. `Filterbank`, scales, factories and measured tightness, with every
   call site moved (`texture/stats.py`, `views/envelopes.py`,
   `views/modulation.py`, `sources/ripples.py`, `spatial/reverb.py`,
   `spatial/binaural.py`, the gallery scripts) and the filterbank tests
   ported, keeping the dense-matrix oracle tests. Texture synthesis is
   hashed against main before and after and must match bit for bit, as
   must the cochleagrams, ripples and modulation spectra.
2. `Subbands.to_sound` and masks as views, with the mask citations.
3. Documentation: the CHANGELOG, README source links, and the gallery
   pages' text patched in place (no regenerated images).

The audit's sitting 8 then reads the new file.
