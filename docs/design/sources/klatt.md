# A Klatt-style formant synthesizer

What sonore would need to synthesize speech from formant parameters in the
manner of Klatt (1980): voiced and noise sources, formant resonators in
cascade and parallel, radiation, and parameter tracks. It sets out what
sonore already has, what is missing, how it relates to the WORLD-style
synthesis in roadmap item 2, and an order for doing it.

Status: D1–D6 accepted by Cho 2026-10-02, all as recommended. Built as
`so.resonator`, `so.antiresonator` and `so.klatt_synthesize` (see "As
built" below), with the gallery page `docs/gallery/voice/formants.py` (Formant synthesis).
That page has since moved: its examples are now the section "Synthesis by
rule" of `docs/gallery/voice/sourcefilter.py` (checked 2026-12-30).

This is the document rewritten on 2026-12-12 to the writing rule (see
"Writing" in `philosophy.md`); no claim, decision, option or number changed. The text as accepted is
kept at
[commit ffa9708](https://github.com/choyun1/sonore/blob/ffa9708/docs/design/sources/klatt.md).

## In short

**The problem.** With a harmonic source that follows an F0 track, sonore
was close to a formant synthesizer in the manner of Klatt (1980), the
classic way to make speech stimuli whose acoustics are set exactly, but
it had no resonators, no noise source for frication and aspiration, and
no table of parameter tracks.

**What was decided.** Build it before the WORLD envelope work (D1), with
filter coefficients interpolated at every sample (D2) from tracks given
as times and values (D3), Klatt's own glottal spectrum first and a pulse
model later (D4), Klatt's parameter names (D5), and no formant tracking
for now (D6).

**What came of it (2026-12-12).** Built as `so.resonator`, `so.antiresonator` and
`so.klatt_synthesize`, with the Formant synthesis gallery page. A vowel
matches source × formants × radiation to 1e-6 dB (C6). The LF pulse came
next (`sources/glottal-source.md`), and formant tracking later with LPC
(`views/lpc.md`).

## Terms

- **Formant**: a resonance of the vocal tract, given by its frequency
  (F1, F2, …, in Hz) and bandwidth (B1, B2, …, in Hz).
- **Resonator** and **antiresonator**: the second-order filters with one
  pole pair or one zero pair that Klatt uses for formants and nasal zeros
  (C1).
- **Cascade** and **parallel**: formant resonators in series (for vowels,
  where the formant levels follow from their frequencies) or side by side
  with a level each, `A2`–`A6` (for fricatives).
- **Radiation**: the lips' effect on the spectrum, a first difference,
  rising 6 dB per octave.
- **RGP**: Klatt's low-pass that shapes the impulse-train voicing into a
  glottal spectrum; **KLGLOTT88** and **LF**: later pulse models.
- **AV**, **AF**, **AH**: the levels of voicing, frication and
  aspiration, in dB, where 60 dB gives each source RMS 1 at the lips.
- **KlattGrid**: Praat's version of the Klatt synthesizer, whose
  time–value tracks D3 follows.

## Why

Cho's observation: once the time-varying harmonic source
(`sources/harmonic-source.md`) and the F0 tracker (`views/f0.md`) exist, sonore is close
to a Klatt-like synthesizer, and mostly lacks the voiceless parts. That is
right, and the gap is smaller than it looks: the voiced source is the
harmonic source with Klatt's glottal spectrum as its amplitudes (C4), and the
rest is one small time-varying filter (C1, C3), a noise source (C5), and a
table of parameter tracks.

A formant synthesizer suits sonore's purpose. Every control is something a
reader can name and see on a spectrogram (F1, a bandwidth, the frication
level), so it teaches the source-filter model directly; and it is the classic
way to make speech stimuli whose acoustics are set exactly, such as vowel and
/ba/–/da/–/ga/ continua. Neural vocoders sound better but have no such
controls; they are out of scope (see "Newer parametric models" below).

## How the claims are verified

As in the other design documents, each claim is numbered and tagged:

- **[paper]**: read from Klatt (1980), quoted or paraphrased.
- **[check]**: a number printed by `tools/check_klatt_claims.py`. The script
  uses only NumPy and SciPy, shares no code with sonore, and holds a small
  prototype of the pieces described here. It runs in about a second. The
  numbers come from NumPy 2.4.6 and SciPy 1.17.1.

## Klatt (1980) in brief [paper]

- 39 control parameters, up to about 20 of them varied to match an
  utterance (Klatt: "one might wish to vary as many as 20"),
  updated every 5 ms; 10 kHz sampling.
- Each formant is a second-order digital resonator
  y[n] = A x[n] + B y[n−1] + C y[n−2], with C = −exp(−2π BW T),
  B = 2 exp(−π BW T) cos(2π F T) and A = 1 − B − C. An antiresonator (for
  the nasal zero) inverts it: A′ = 1/A, B′ = −B/A, C′ = −C/A, applied to the
  input.
- The voicing source is an impulse train at F0 shaped by low-pass
  resonators: RGP (F = 0, BW = 100 Hz), described as falling about
  12 dB/octave above 50 Hz, an antiresonator RGZ, and RGS for
  quasi-sinusoidal voicing (AVS).
- The noise source is a pseudo-random Gaussian generator, low-pass filtered
  by y[n] = x[n] + y[n−1]. While voicing is on, the noise is amplitude
  modulated by a square wave at F0, 50% deep.
- Aspiration (AH) goes through the cascade branch with voicing; frication
  (AF) goes through a parallel branch of six resonators with their own
  amplitudes (A2–A6) and a bypass (AB). Parallel formant outputs are
  combined with alternating signs. (Corrected 2026-12-30: this bullet used
  to say that a first difference removes low frequencies from the higher
  formants' input. In Klatt's listing the first difference is taken of the
  voicing, not the frication: "EXCITE FORMANTS R2'-R4' WITH FRIC NOISE
  PLUS FIRST-DIFF. VOICING", with `Y2P=A2*A2PAR*(UFRIC+UGLOT1)+…`,
  `UGLOT1=UGLOT-UGLOTL` and `UFRIC=AFRIC*NOISE`; R5' and R6' get `UFRIC`
  alone, R1' is "EXCITED BY VOICING ONLY", and the outputs are summed as
  `ULIPSF=Y1P-Y2P+Y3P-Y4P+Y5P-Y6P+YN-ABPAR*UFRIC`, so the bypass is
  subtracted. Fig. 6 shows the same: AF joins after the FIRST DIFF box.)
- Radiation is a first difference, p[n] = u[n] − u[n−1].
- The paper notes that sudden large parameter changes can cause clicks, and
  discusses quantizing the pitch period to whole samples.
- Parameters for copy synthesis were set by matching a natural utterance's
  spectrograms and spectra; the synthesizer does no analysis itself.

KLSYN88 (Klatt & Klatt, 1990) adds a better glottal source (KLGLOTT88,
with open quotient and spectral tilt controls), flutter and other voice
quality controls; these are from that paper's description and were not
re-read for this document.

## What sonore has, and what is missing

| Klatt piece | sonore today | Missing |
|---|---|---|
| Voiced source, F0 track | `so.harmonic_complex` on an F0 contour (landed as PR #45 in place of the proposed `harmonic_source`), `so.f0_track` | Klatt's glottal spectrum as amplitudes: a one-line callable (C4) |
| Glottal pulse shape, voice quality | nothing | KLGLOTT88 or LF; later (D4) |
| Aspiration and frication noise | `so.gaussian_noise` (fixed level, optional tilt) | Noise with an amplitude track, F0-synchronous modulation when voiced (C5) |
| Formant resonators | Fixed filters only (`butter_filter`, `bandpass`); the cepstrum checker builds a fixed all-pole /a/ by hand | A resonator and antiresonator whose F and BW follow tracks (C1, C3) |
| Cascade and parallel branches | nothing | Assembly; alternating signs in the parallel branch (C2) |
| Radiation | nothing named | A first difference (C5, C6) |
| Parameter tracks | `F0Track` (proposed then; as built, each parameter is a number or a `(times, values)` pair, noted 2026-12-30) | A table of named tracks at 5 ms time windows |
| Voicing gate | in `harmonic_complex` (5 ms Hann ramps) | Reused for AV |

## Claims

**C1. Klatt's resonator is exactly the filter it claims to be.** [check] At
16 kHz, F = 500 Hz, BW = 60 Hz has gain 1 at 0 Hz, its peak 0.88 Hz from F
and its −3 dB width 0.18 Hz from BW; F = 3500, BW = 200 gives 1, 0.38 Hz
and 0.07 Hz. The formulas carry over unchanged from 10 kHz to any sampling
rate, so sonore need not fix one. (Amended 2026-12-30.) This holds when BW
is small next to F and F is well below Nyquist; "exactly" in the heading
is too strong. At 16 kHz, F = 250, BW = 300 peaks 50 Hz below F and is
339 Hz wide; Klatt's own F6 default (4900 Hz, BW 1000) at his 10 kHz
peaks at Nyquist, 100 Hz above F, and is 340 Hz wide. The `resonator`
docstring already says F and BW are the peak and width only when BW is
much smaller than F.

**C2. The parallel branch matches the cascade only with alternating signs.**
[check] Five /a/ formants, each parallel resonator's gain set to the
cascade's gain at its peak: summed with the same sign, the parallel response
differs from the cascade by up to 15.5 dB between 100 and 4000 Hz (spurious
zeros between formants); with alternating signs, by 0.15 dB. Klatt
alternates them for this reason, though he reports that even his parallel
configuration has "notches between formant peaks" (Fig. 12), so the
parallel branch is reserved for frication, where formant levels are set one
by one. Since 2026-12-30 the check matches what is built: every parallel
formant gets the same undifferenced input. Before that, the built branch
differenced the input of formants 2–6 but not formant 1, which departed
from the cascade by up to 17 dB on /a/.

**C3. Updating every 5 ms is clean if the filter state is carried.**
[check] A /da/-like transition (F1 300 → 700 Hz and F2 1700 → 1200 Hz over
40 ms) on a 120 Hz voiced source, first 60 ms: with coefficients held for
each 5 ms time window and the state carried across updates, the power above 5 kHz
is −95 dB re total; interpolating coefficients every sample gives −108 dB.
Restarting the filter at each update instead gives −29 dB: clicks every
5 ms. So Klatt's update, held for each time window, is enough for listening, and per-sample
interpolation is a cheap refinement (D2).

**C4. Klatt's voiced source is the harmonic source with RGP's spectrum.**
[check] RGP falls 11.6 dB/octave between 400 and 3200 Hz. At 125 Hz and
16 kHz (128 samples per period), an impulse train through RGP and the
harmonic source with amplitudes |RGP(k F0)| have the same harmonic levels
to 9e-12 dB (harmonics 1–49); only the phases differ. The harmonic source
is better where the period is not a whole number of samples: at 230 Hz and
16 kHz, whole-sample impulses make each period 69 or 70 samples, an error
of up to 0.81%, which the paper itself flags; the accumulated phase of the
harmonic source has none. So sonore needs no impulse-train source.
(Amended 2026-12-30.) This is RGP alone. Klatt's normal voicing is "an
impulse train through RGP and RGZ" (p. 976), and RGZ (F 1500, BW 6000 in
Table I) lifts the spectrum by about 2 dB at 3 kHz at 10 kHz. sonore's
`SS = 1` leaves RGZ out ("As built"), so it is slightly duller above
2 kHz than Klatt's source.

**C5. The noise path is flat after radiation.** [check] Klatt's integrator
(here slightly leaky, 0.99, to stay bounded) makes white noise fall 5.7 dB
from the 1–2 kHz octave to the 2–4 kHz octave; the radiation difference
brings it back to 0.02 dB. While voiced, 50% square-wave modulation at F0
puts a line at F0 in the noise's power envelope 43 dB above its
neighbors: the noise carries the pitch, as breathy voice does. The 43 dB
is for the checker's 2^18 samples; a line rises above a noise floor as
the analysis gets longer (37 dB at 2^16 samples, 49 dB at 2^20), so it
shows only that the line is there.

**C6. Source and filter separate exactly.** [check] A 100 Hz harmonic
source with RGP amplitudes, through five cascade /a/ formants and the
radiation difference: harmonics 1–39 equal source × formants × radiation to
1e-11 dB. A reader can change the source and the filter independently and
predict the result from the product, which is the lesson the gallery page
would teach.

**C7. What equal levels equalize.** [check] (Added 2026-12-31, issue
#351.) At 60 dB the voiced source has RMS 1 at the lips, and so does a
noise where voicing is off. While voicing is on, the 50% F0-synchronous
modulation lowers the noise power by 2.04 dB (the mean of 1² and 0.5²,
10 log10 0.625). After the formants, the two differ by an amount that
depends on F0: white noise of unit power comes out with the mean of |H|²
over frequency, the harmonics with |H| at their own frequencies. Computed
in closed form through the checker's /a/ (730, 1090, 2440, 3400 and
4500 Hz) with the impulse source, unvoiced noise re voicing is −0.70 dB at
90 Hz, +0.15 at 100, +0.28 at 110, −1.39 at 125, −2.42 at 150 and −0.02 at
200 Hz. The review's measurement through `klatt_synthesize` (five seeds,
see As built) gave the same pattern within 0.3 dB. No calibration of the
source can remove the F0 dependence, because it comes from the filter
acting on lines rather than on a flat spectrum.

## Proposed design

Layers follow `layout.md`:

- **signals**: `resonator(sound, f, bw)` and `antiresonator(...)`, Klatt's
  difference equations with F and BW given as a number, a per-sample array,
  or a 5 ms track (held or interpolated, D2). Plain arrays in and out. A
  noise source with an amplitude track and optional F0-synchronous
  modulation, beside `harmonic_complex`.
- **stimuli** (as built, `klatt_synthesize(duration, fs, params=None, *,
  rng, **kw)` in `sources/klatt.py`, and no steady-vowel helper; the
  sketch here was the proposal): `klatt_synthesize(params, fs)` assembling the cascade
  (voicing and aspiration), the parallel branch (frication, alternating
  signs, first difference for the upper formants, bypass) and radiation
  (the first difference here was a misreading of Klatt; see "As built"),
  from a parameter table: a mapping of Klatt's names (F0, AV, AH, AF, F1–F6,
  B1–B6, A2–A6, AB, FNP, FNZ…) to tracks at 5 ms time windows, with defaults for
  everything not given (D3). Helpers for the classic cases: a steady vowel
  from (F1, F2, F3), and a two-endpoint continuum.
- **gallery**: a "Formant synthesis" page: one vowel built up step by step
  (source, each formant, radiation, with spectra), the vowel triangle, a
  /ba/–/da/–/ga/ continuum, a fricative, breathy voice; each with its
  parameter tracks drawn over its spectrogram.

### Relation to WORLD-style synthesis (roadmap item 2)

Both are pulse-plus-noise source-filter synthesizers and share three
pieces: the harmonic source, the voicing gate and the noise source. They
differ in the filter. WORLD's is a smooth spectral envelope measured from a
recording (CheapTrick) and an aperiodicity measured with it; Klatt's is a
handful of formant numbers set by hand or by rule. So Klatt synthesis needs
no analysis at all, and can be built and checked first. Copy synthesis of a
recording with Klatt (fitting formant tracks to it) would need a formant
tracker, which sonore does not have; it is not part of this proposal (D6).

### Newer parametric models

Cho asked about newer versions of the idea. The ones that keep named,
interpretable controls:

- **KLSYN88** (Klatt & Klatt, 1990): Klatt's own update; a glottal flow
  model with open quotient and spectral tilt for voice quality.
- **LF model** (Fant, Liljencrants & Lin, 1985): the most widely used
  parametric glottal flow derivative; four parameters per period. Either
  this or KLGLOTT88 could replace RGP (D4). Proposed in
  `sources/glottal-source.md`, which also records what of the citation could be
  checked.
- **KlattGrid** (Weenink, 2009): Praat's reimplementation, with each
  parameter a tier of time–value points rather than fixed 5 ms time windows. That
  form fits sonore, whose tracks are already functions of time (D3).
- **DDSP** (Engel, Hantrakul, Gu & Roberts, ICLR 2020): a harmonic
  oscillator plus filtered noise, the same sound model as the harmonic
  source plus a noise source, with a neural network choosing the controls.
  Its novelty is the learned control, not the synthesizer, so sonore can
  offer the synthesizer and leave the estimation out; keeping the code in
  plain array operations would keep that door open.

Sample-by-sample neural vocoders have no such controls and stay out.

## Order

1. Land the harmonic source (PR #45, done: `harmonic_complex` on a contour).
2. `resonator` and `antiresonator` in signals, with tests against C1 and C3.
3. The noise source with amplitude tracks and F0-synchronous modulation.
4. `klatt_synthesize` with the parameter table, cascade and parallel.
5. The gallery page.
6. Later: KLGLOTT88 or LF voice quality (D4), then the WORLD envelope and
   aperiodicity work, which reuses steps 1 and 3.

Steps 2–5 do not depend on the F0 tracker (Klatt's F0 is a parameter set
by hand), only on the harmonic source.

## Decisions

All six were accepted as recommended (Cho, 2026-10-02).

- **D1.** Do it, as a part of roadmap item 2 placed before the WORLD
  envelope work (recommended), or after it? *What came of it (2026-12-12):* built
  first.
- **D2.** Hold coefficients for 5 ms time windows as Klatt did, or interpolate
  per sample (recommended: per sample, C3 shows it costs nothing in sound
  and avoids a fixed hop in the API)? *What came of it (2026-12-12):* per sample,
  with `lfilter` when the values are constant.
- **D3.** Parameter tracks as Klatt-style 5 ms tables, or as time–value
  points like KlattGrid (recommended: time–value points, sampled to the
  sample rate, which also accept a 5 ms table)? *What came of it (2026-12-12):*
  `(times, values)` pairs.
- **D4.** Glottal source: RGP-shaped harmonics first, with KLGLOTT88 or LF
  later (recommended), or a pulse shape from the start? *What came of
  it (2026-12-12):* RGP first; LF added as `SS = 3` (`sources/glottal-source.md`);
  KLGLOTT88 was not built.
- **D5.** Keep Klatt's parameter names (F1, B1, AV, AF…) as the public
  names (recommended: they are what the literature and Praat use), or
  descriptive names? *What came of it (2026-12-12):* Klatt's names.
- **D6.** Leave formant tracking (copy synthesis) out for now
  (recommended)? *What came of it (2026-12-12):* left out here; `so.formant_track`
  came later with LPC (`views/lpc.md`).

## As built

What changed from the proposal above while writing the code:

- `resonator` and `antiresonator` live in `core.processing` and take a
  `Sound`, like the other filters there. A track is a `(times, values)`
  pair, interpolated to every sample (D2, D3); constant values run through
  `scipy.signal.lfilter`, changing ones through a per-sample loop (about
  0.06 s per second of sound at 44.1 kHz when written; on 2026-12-30 one
  `so.resonator` with a moving F1 took about 0.007 s per second of noise
  at 44.1 kHz, and a whole `klatt_synthesize` call about 0.3 s, timed by
  hand in the cloud container).
- The noise source is not a public function: it is three lines inside
  `klatt_synthesize` (white Gaussian noise, the F0-synchronous modulation),
  and can move to `signals` when the WORLD work needs it.
- Radiation is applied to the voiced source before the cascade, and the
  noises are left white, instead of integrating the noise and differencing
  everything at the end. (Klatt's own program does the same: its listing
  differences the voicing, `UGLOT=UGLOT2-UGLOTX`, and notes that low-passing
  and high-passing the noise "cancel one another"; so this matches the
  program, not only the paper's description.) With fixed formants the two are the same filter
  (the difference commutes with them, C6); this way no integrator can
  drift.
- Levels: at 60 dB every source has RMS 1 as it leaves the lips, before
  the formants, so equal values mean equal source levels (aspiration and
  voicing at 60 dB come out within 0.5 dB of each other through an /a/
  with the impulse source; a lax LF source comes out quieter, because its
  energy sits at F0, where the cascade passes little). (Amended
  2026-12-30.) The 0.5 dB holds at some F0s only: averaged over five
  seeds, aspiration re voicing through the /a/ is −0.9 dB at 90 Hz, 0.0 at
  100, +0.1 at 110, −1.6 at 125, −2.6 at 150 and −0.2 at 200 Hz, because
  the voiced level depends on where the harmonics fall against the
  formants. While voicing is on, the 50% modulation lowers the noise RMS
  by 2.0 dB, so a noise at 60 dB has RMS 1 only where unvoiced. Measured by
  the review script `checks.py` (section F) in the project notes.
  *What came of it (2026-12-31):* issue #351 asked whether to change
  the calibration. The code is unchanged and its docstring now says
  what 60 dB equalizes and what it does not, with the numbers of C7, which
  `tools/check_klatt_claims.py` computes. Changing the sound was the other
  option (raising the noise by 2.0 dB while voiced); it was not taken
  because no source calibration removes the F0 dependence, and the 2.0 dB
  is the effect of Klatt's own modulation.
  Each parallel formant is scaled to unit gain at its own frequency, so
  `A2`–`A6` are peak levels. The output is normalized to RMS 1, like the
  generators.
- The parallel branch follows Klatt's program since 2026-12-30: frication
  reaches formants 2–6 as white noise, the outputs are summed with
  alternating signs (F2 negative, F3 positive, and so on), and the bypass
  is subtracted. Klatt's parallel F1 is excited by voicing only, and his
  code zeroes that input when the cascade is used; voicing always goes
  through the cascade here, so `A1` would excite nothing and a nonzero
  `A1` raises an error. Until then the code differenced the frication
  going into formants 2–6, sent frication to formant 1 and added the
  bypass, and its docstring called this "as in Klatt's". That made
  frication through F2–F6 rise 6 dB per octave relative to Klatt's. The
  change was found by an adversarial review (a fresh Claude reviewer, so
  still Claude checking Claude) and decided by Cho on 2026-12-30.
- Klatt's Table III amplitudes do not carry over as levels (2026-12-30).
  Rendered before /a/ at 16 kHz with the /a/ at AV 60, Table III's /f/
  (AB 57) comes out 11 dB below the vowel and /θ/ (A6 28, AB 48) 19 dB
  below, and Cho heard them as /h/ followed by /s/, and as /s/. With AB
  (and A6) lowered so that each is 26 dB below the vowel, 15 dB lower for
  /f/ and 7 dB lower for /θ/, Cho heard /f/ and /θ/. The 26 dB was a guess,
  tried on one listener; synthesizing at Klatt's 10 kHz or before /i/ did
  not help. sonore's 60 dB means a source with RMS 1 at the lips, which is
  not Klatt's level scale, so his amplitudes are a starting point. The
  files are made by `render_variants.py` in the project notes
  (`notes/design-doc-review/2026-12-30-batch2/klatt/`).
- A default formant at or above Nyquist is dropped (F5 at a sampling rate
  of 9 kHz or below); one given explicitly raises an error.
- Klatt's quasi-sinusoidal voicing (AVS, RGS) and RGZ are left out (D4).

`tests/sources/test_klatt.py` checks the vowel against source × formants ×
radiation (C6, to 1e-6 dB), the parallel levels, the source calibration,
and the continuum; `tests/core/test_processing.py` checks the library
resonator's peak and −3 dB width at F = 500, BW = 60 to ±1 Hz (C1) and, for C3, only that a moving formant
leaves less than −80 dB above 5 kHz; it does not compare held with
interpolated coefficients (corrected 2026-12-30).

## Listening examples

`/mnt/project-files/notes/klatt/make_examples.py` (project files, not the
repository) uses the checker's prototype to write six short 16 kHz files
beside itself: /a/, /i/, /u/, a breathy /a/ (aspiration 12 dB below
voicing), /da/ (burst, then F1 rising and F2 falling over 60 ms) and /sa/
(150 ms of frication through high parallel formants, then /a/). Parameters
were set by hand and are rough. They are not claims.

## References

- Klatt, D. H. (1980). Software for a cascade/parallel formant synthesizer.
  *JASA* 67(3), 971–995. doi:10.1121/1.383940.
- Klatt, D. H., & Klatt, L. C. (1990). Analysis, synthesis, and perception
  of voice quality variations among female and male talkers. *JASA* 87.
  doi:10.1121/1.398894.
- Fant, G., Liljencrants, J., & Lin, Q. (1985). A four-parameter model of
  glottal flow. *STL-QPSR*.
- Weenink, D. (2009). The KlattGrid speech synthesizer. *Interspeech 2009*.
- Engel, J., Hantrakul, L., Gu, C., & Roberts, A. (2020). DDSP:
  Differentiable digital signal processing. *ICLR 2020*.
