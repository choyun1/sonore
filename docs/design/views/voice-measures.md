# Voice measures: jitter, shimmer, harmonics-to-noise ratio and cepstral peak prominence

Status: **accepted by Cho 2026-12-21: D1 to D10 as recommended. Built
the same day** (`src/sonore/views/periods.py`, `F0Track.hnr`,
`Cepstrum.peak_prominence`; tests in `tests/views/test_periods.py`,
`test_f0.py` and `test_cepstrum.py`). AI-assisted (Claude). Written to the
rule in philosophy.md, "Writing: every claim says what it means". The text
as accepted is at commit
[11f4d77](https://github.com/choyun1/sonore/blob/11f4d77e606a46253185e83aa36989418db5e12f/docs/design/views/voice-measures.md);
building it changed how a period's amplitude is read, and with it the
shimmer numbers of C1 and C2 (see "What came of it").

## In short

**The problem.** The gallery page "What is a voice" defines jitter, shimmer
and the harmonics-to-noise ratio (HNR) and then says sonore computes none
of them: jitter and shimmer need a mark on every glottal cycle, and sonore
marks no cycles. Its cepstral peak prominence (CPP) and H1–H2 are computed
in the page's own code, not in the library. Voice researchers expect these
four measures in any voice analysis, and the program they compare against
is Praat, which is GPL-licensed, so sonore cannot copy its code.

**What is proposed.** Each measure written from its published definition,
built on what sonore already has, with Praat used only as an outside check
in a `tools/` script:

- **Period marks** (new): one mark per glottal cycle, found by waveform
  matching (Titze & Liang, 1993) along the voiced stretches of an
  `F0Track`. A one-way view, `PeriodMarks`, made by `so.period_marks`
  (D2, D3).
- **Jitter and shimmer**: methods of `PeriodMarks`, in the variants the
  Praat manual defines (local, RAP, PPQ5, APQ3 and so on), with Praat's
  default rules for which periods count (D4, D5).
- **HNR**: read from the F0 tracker's periodicity score `r` as
  `10 log10(r / (1 - r))`, Boersma's (1993) formula, so no new analysis is
  needed (D6).
- **CPP and its smoothed form CPPS**: a method of `Cepstrum`, which moves
  the gallery page's code into the library (D7).

**What the measurements say** (all printed by
`tools/check_voice_measures_claims.py`, details under "Claims").

- On synthetic sustained /a/ vowels with known cycle lengths, the
  prototype's local jitter is within 3% of the true value at 110 Hz (0.32,
  0.64 and 1.33% measured against 0.31, 0.64 and 1.31% true) and within
  11% at 220 Hz. Praat is within 3% at 110 Hz; at 220 Hz it reads 0.11%
  on a voice with no jitter, which puts it 27% high at 0.5% jitter and 11%
  high at 1% (C1). These two pitches are not typical: swept from 90 to
  250 Hz in 10 Hz steps, the reading of `so.period_marks` is 0.49 to 1.23
  times the true jitter (median of five voices at each F0), and Praat's
  0.53 to 1.09 times, with the two going up and down together (C8). So a
  jitter reading on a synthetic vowel can be off by tens of percent at
  either program, depending on the pitch; 110 Hz happens to be one of the
  pitches where both are close.
- Against the laryngograph of the FDA database's male talker, on the
  5,963 cycles both mark, the prototype's period lengths are a median
  0.38% off, and its local jitter on those cycles is 1.89% against the
  laryngograph's 1.97% (C5). The female talker's laryngograph marks give
  2.7% where the prototype gives 1.2%, and this note could not tell which
  is right (C5, D10).
- HNR from the tracker's score agrees with Praat's within 0.3 dB, and both
  with the set HNR within 0.6 dB, from 0 to 30 dB (C3). Jitter lowers both
  by about 6 dB per doubling, as Boersma (1993) predicts: 1% jitter with
  no noise reads about 22 dB (C3).
- The prototype's CPPS is within 0.5 dB of Praat's CPPS from 0 to 20 dB
  HNR, and about 2.6 dB below it at 30 dB, for reasons not found (C4).
- Shimmer depends on how a period's amplitude is read. Read as the RMS
  over one period centered on its mark, it is within 7% of the shimmer put
  into clean synthetic vowels; read as the peak, it is within 1.5% of
  Praat's at 110 Hz, and both peak and Praat read 14 to 29% high. In
  noise 10 dB below the vowel, peak shimmer reads 9.1% where the truth is
  5.4%, and RMS 4.6% (C1, C2, D5).

**What came of it (2026-12-21).** Cho accepted D1 to D10 as recommended.
Built: `so.period_marks` → `so.PeriodMarks` with `.jitter(kind)` and
`.shimmer(kind, amplitude=)`, `F0Track.hnr`, `Cepstrum.peak_prominence`.
Its jitter equals the prototype's on every C1 voice (largest difference 0,
printed by the checker). Two changes from the plan: (a) a period's
amplitude is now read over the period's length centered on its first
mark, not between its two marks; the marks sit on peaks, so the old window
held two peaks and took the larger, which made peak shimmer read about 35%
low at 110 Hz; the C1 and C2 tables were measured again. (b)
`PeriodMarks` has no `plot`, since a picture of marks needs the sound;
it has `periods()` and `amplitudes()` instead of the attributes sketched
under "The proposed design". `peak_prominence` smooths over time centered,
where the prototype averaged the preceding windows, and leaves out windows
of digital silence (NaN); its CPPS is within 0.4 dB of Praat's from 0 to
20 dB HNR and 0.8 dB below at 30 dB (C4).

**What came of it (2026-12-21, PR #316).** The gallery page "What is a
voice" now measures jitter, shimmer and HNR on both talkers, takes its CPP
from `Cepstrum.peak_prominence`, and plays the vowel of "hod" at three
jitter levels. On that vowel at 200 Hz with 60 Hz F1 bandwidth, 3% jitter
reads 1.95% and the tracker voices 77% of the time windows; with F1 and F2
widened to 250 and 375 Hz it reads 2.98% for 2.99% set, so the formants'
ringing, which lasts about one period, is what lowers it. At 110 Hz the
same level reads 2.74% for 3.02% set.

**What came of it (2026-12-30).** An adversarial review (a fresh Claude
reviewer, so still Claude checking Claude) found that C1's two pitches
were not typical. C8 now sweeps F0 from 90 to 250 Hz: the reading of
`so.period_marks` is 0.49 to 1.23 times the closure-to-closure jitter,
Praat's 0.53 to 1.09 times. The claims that waveform matching measures
jitter "as well as Praat" and "within 3% at 110 Hz" now carry that limit
here, in the `period_marks` docstring and on "What is a voice". The
review also corrected the variance of the closure intervals (0.635 σ², not
0.55 σ²) under "Test sounds and settings", and C2's guess that 120 Hz
reads low by chance.

**How sources are marked.** [measured]: printed by
`tools/check_voice_measures_claims.py` on 2026-12-12 on the cloud container
(NumPy 2.x, parselmouth 0.4.7 with Praat 6.1.38). [paper]: stated in the
cited work and read there; Boersma (1993) and Hillenbrand, Cleveland &
Erickson (1994) were read in full from copies Cho supplied on 2026-12-12,
the others only in their abstracts where marked. [manual]: stated in the
Praat manual's pages, read on 2026-12-12. [inference]: my
reasoning, with its basis given. [proof]: a short argument given here.

## Terms

- **Glottal cycle, period, period mark.** One opening and closing of the
  vocal folds is a *glottal cycle*; its length is a *period* `T_i`. A
  *period mark* is a time placed at the same point of every cycle (here, a
  peak of the waveform), so that the difference of neighboring marks is a
  period.
- **Closure, laryngograph.** The *closure* is the instant the vocal folds
  meet, which excites the vocal tract most strongly. A *laryngograph*
  (electroglottograph) measures the electrical contact between the folds
  through two electrodes on the neck. Its signal rises fastest at
  closure, so its peaks of slope mark cycles without any vocal tract in
  the way. The FDA database (Bagshaw, CSTR, Edinburgh) records it beside
  the speech.
- **Jitter** is cycle-to-cycle change in period length, **shimmer** the
  same in amplitude. Both are averages of absolute differences between
  neighboring cycles, as a share of the mean (definitions under "The
  measures").
- **HNR.** The harmonics-to-noise ratio: the power of the periodic part of
  a sound over the power of the rest, in dB. 20 dB means the periodic part
  has 100 times the power of the noise.
- **Periodicity score.** For each time window `so.f0_track` reports a
  `score`: the normalized correlation between a stretch of the sound two
  periods long (at least 16.7 ms) and the same stretch one period later
  (`views/f0.md`). 1 for a perfectly periodic sound, near 0 for noise.
- **Cepstrum, quefrency.** The cepstrum is the inverse Fourier transform
  of the log magnitude spectrum of a time window (`so.Cepstrum`). Its
  variable, the *quefrency*, is a time: a voice with period `T0` puts a
  peak near quefrency `T0`.
- **CPP, CPPS.** Cepstral peak prominence: the height, in dB, of that peak
  above a straight line fitted to the cepstrum (Hillenbrand, Cleveland &
  Erickson, 1994). CPPS is the same with the cepstra first smoothed over
  time and quefrency (Hillenbrand & Houde, 1996).
- **Time window, hop.** A short stretch of sound analyzed as a unit, one
  every hop. Not a frame (philosophy.md).
- **Sustained vowel.** One vowel held steady for a few seconds, the
  material clinical voice reports measure jitter, shimmer and HNR on. In
  running speech the intonation and the starts and ends of voicing add to
  every one of them.

## The measures

With `T_i` the `i`-th of `N` consecutive periods and `A_i` its amplitude,
the Praat manual pages "Voice 2. Jitter" and "Voice 3. Shimmer" define, in
words [manual]:

| Name | Definition |
|---|---|
| jitter, local | `mean |T_i − T_(i−1)|` over `mean T_i` |
| jitter, local absolute | `mean |T_i − T_(i−1)|`, in seconds |
| jitter, RAP (relative average perturbation) | `mean |T_i − (T_(i−1) + T_i + T_(i+1)) / 3|` over `mean T_i` |
| jitter, PPQ5 (five-point period perturbation quotient) | the same with the mean of five neighbors |
| jitter, DDP | `mean |(T_(i+1) − T_i) − (T_i − T_(i−1))|` over `mean T_i`; the manual says it is three times RAP |
| shimmer, local | `mean |A_i − A_(i−1)|` over `mean A_i` |
| shimmer, local dB | `mean |20 log10(A_i / A_(i−1))|` |
| shimmer, APQ3, APQ5, APQ11 | `mean |A_i − (mean of A over 3, 5 or 11 neighbors)|` over `mean A_i` |
| shimmer, DDA | as DDP, for amplitudes; three times APQ3 |

The names RAP (Koike, 1973) and PPQ, APQ come from the clinical
literature and from Kay's MDVP program, whose names the manual gives
beside Praat's [manual]. Koike (1973) measured each period's distance from
a smoothed trend of the pitch; the three-point mean above is the Praat
manual's form [paper, abstract only; manual].

The manual also says which periods count [manual]: periods between a
floor and a ceiling (Praat's voice report defaults are 0.1 ms and 20 ms),
and a pair of neighbors only when the longer is at most 1.3 times the
shorter ("maximum period factor"); for shimmer also amplitudes within a
factor 1.6 of each other. The checker uses these rules and these values.

The manual does not say how the amplitude of a period is taken. The
checker tries two, each read over the period's length centered on its
first mark: the largest absolute sample, refined by a parabola through it
and its neighbors ("peak"), and the RMS ("RMS"). Centered, because the
marks sit on peaks of the waveform: a window from one mark to the next
holds two peaks and takes the larger, which is how the first version of
this note measured it (its numbers are in the accepted text).

**HNR** (Boersma, 1993, equations 3 and 4) [paper]: for a periodic sound
`H` plus uncorrelated white noise `N`, the autocorrelation normalized by
its value at lag 0 has a local maximum at the period `T0` of height `r =
r_H(0) / r_x(0)`, the periodic part's share of the power, and `1 − r` is
the noise's share, so

`HNR = 10 log10(r / (1 − r))` dB.

Boersma estimates `r` from a Hanning-windowed stretch, dividing the
stretch's autocorrelation by the window's own (his equation 9), and says
the window should hold at least six periods of the lowest F0 for HNR (80
ms at 75 Hz) and three for pitch; with six periods the worst-case HNR his
method can report for a perfectly periodic pulse train is 29 dB (his
Table 1) [paper]. This is the method Praat's `To Harmonicity (ac)` is
named for; the checker uses `To Harmonicity (cc)`, which the manual calls
the preferred one [manual]. sonore's F0 tracker scores each candidate the
same way in principle but not in detail: the normalized correlation
between a stretch two periods long and the same stretch one period later,
with no window, so a perfectly periodic sound scores 1 whatever the number
of periods (`views/f0.md`). Its docstring already states that the score
is about `s / (1 + s)` for a periodic-to-noise power ratio `s`, which is
Boersma's relation. Hillenbrand, Cleveland & Erickson (1994) used the same
quantity under another name, RPK: the Pearson correlation between the
signal and a copy delayed by the autocorrelation peak's lag, in 30 ms
windows every 10 ms, with the period searched from 3.3 to 16.7 ms
[paper].

**CPP** (Hillenbrand, Cleveland & Erickson, 1994, p. 772–773) [paper]: a
linear regression line relating quefrency to cepstral magnitude, computed
between 1 ms and the largest quefrency, and the CPP is the difference
between the cepstral peak and the line's value directly below it. They
made it every 10 ms with a 25.6 ms window on signals sampled at 20 kHz,
averaged it over all analysis windows of a signal, and did not check that
the peak was at the true period ("fully automatic"). The text read does
not say over which quefrencies the peak is searched or which log the
cepstrum takes. The gallery page "What is a voice" writes the same
measure as a formula: the cepstrum of one time window in dB, `C(q)`; the
least-squares line `Ĉ(q)` over quefrencies above 1 ms; and `CPP = C(q*) −
Ĉ(q*)` at the largest peak `q*` between `1/F_max` and `1/F_min`.
**CPPS** smooths `C` first, over time windows and over quefrency
(Hillenbrand & Houde, 1996). That paper was not read for this note, so
the checker uses Praat's defaults for both smoothing widths, 20 ms and
0.5 ms [manual, the "Get CPPS" command's argument list as parselmouth
shows it].

## How the prototype marks periods

In `tools/check_voice_measures_claims.py`, `period_marks`:

1. `so.f0_track` gives the voiced stretches and the approximate period at
   every time.
2. In each voiced stretch, the first mark is the largest positive sample
   in the first period.
   *What came of it (2027-01-01):* a stretch voiced from the sound's
   first sample lost its marks when that sample lay less than half a
   period in, where no period centered on it fits (#367). The first fix
   searched from half a period in instead, which on the "What is a voice"
   gallery page's vowels, fading in over 20 ms, put the marks on another
   part of the cycle and read the jitter low (0.21% for 0.30% set at
   110 Hz). Now such a mark moves to the largest sample one period later,
   within `search`, which is the same point of the next cycle; the page
   reads 0.30% again, and C8's numbers do not change
   (`tests/views/test_periods.py`).
3. From a mark `m`, with `T` the tracked period there, the next mark is
   `m + L`, where `L` is the shift within `0.8 T` to `1.2 T` at which one
   period of the waveform centered on `m` best matches the same stretch
   `L` later (largest normalized correlation), refined between samples by
   a parabola through the correlation at the best whole-sample shift and
   its two neighbors. Each period is therefore one matched shift, which is
   waveform matching as Titze & Liang (1993) compared it with
   zero-crossing and peak-picking methods [paper, abstract only].
4. A stretch ends one half period after the last voiced time window.

The window centered on the mark, rather than starting at it, was chosen
among four on synthetic vowels like those of C1, at 110 and 220 Hz, jitter
sd 1%, four voices each [measured, an exploratory run on 2026-12-12 that
the checker does not repeat]: a one-period window starting at the mark
read local jitter 15% low at 110 Hz, a two-period window centered on the
mark 40% low, a half-period window 7 to 13% high, and the one-period
centered window within 1% at 110 Hz and 3 to 8% at 220 Hz.

## Test sounds and settings

- **Synthetic sustained /a/.** An LF glottal flow derivative (`so.lf_pulse`,
  Rd 1) cycle by cycle, each cycle stretched to its own length and
  scaled to its own peak excitation, made at 80 kHz and decimated to 20
  kHz, through five formant resonators at 730, 1090, 2440, 3400 and 4500
  Hz (the /a/ of `tools/check_glottal_source_claims.py`). 2 s long, at F0
  110 Hz and 220 Hz. Cycle lengths and amplitudes are perturbed
  independently by Gaussian amounts with standard deviations 0.5, 1 and
  2% (lengths) and 3, 5 and 10% (amplitudes). Five voices per setting.
- **The true jitter** of a synthetic voice is computed from the times of
  its closures, not from the cycle lengths put in. A cycle stretched to
  length `T_i` has its closure at the fraction `te = 0.65` of the cycle
  (for Rd 1, found numerically), so the time between closures is `(1 −
  te) T_i + te T_(i+1)`, a mix of two neighbors whose local jitter is
  about 0.56 times that of the `T_i` [proof: for independent `T_i`, the
  differences of the mix have variance `te² + (1 − 2te)² + (1 − te)²`
  = 0.635 times `σ²`, against 2 `σ²` for the `T_i`, and √(0.635 / 2) =
  0.56; corrected 2026-12-30 from 0.55, an arithmetic slip that did not
  change any measured number]. Closures are what a laryngograph sees. A
  mark on the waveform sees the closures through the formants' ringing,
  and C8 shows that its jitter can differ from the closures' by tens of
  percent depending on F0, for Praat too. The true shimmer is that of
  the peak excitations put in.
- **Noise.** White noise added at −30, −20 and −10 dB relative to the
  vowel's power (C2), or at a set HNR for a steady vowel without jitter
  (C3, C4).
- **FDA database** (Bagshaw, CSTR; supplied by Cho on 2026-10-01, no
  license, kept in the project's files and not in the repository): 50
  sentences each from a male (rl) and a female (sb) talker, speech and
  laryngograph at 20 kHz. Its `.fx` files hold one point per laryngograph
  cycle, at the middle of each period, with F0 = 1/period; the checker
  turns them back into whole-sample marks and moves each to the steepest
  rise of the laryngograph signal within 0.5 ms (C5).
- **Praat.** parselmouth 0.4.7 (Praat 6.1.38): `To PointProcess (periodic,
  cc)` with pitch floor 60 Hz and ceiling 500 Hz, then `Get jitter (...)`
  and `Get shimmer (...)` with the rules above; `To Harmonicity (cc)` with
  10 ms steps, floor 60 Hz, silence threshold 0.1 and 1 period per
  window (the manual's defaults except the floor), `Get mean`; `To
  PowerCepstrogram` (60 Hz, 2 ms, 5000 Hz, pre-emphasis from 50 Hz) and
  `Get CPPS` with its defaults. Praat is run as a program, never read: no
  Praat source was opened for this note.

## Claims

**C1. Jitter on synthetic vowels** [measured]. Mean over five voices, local
jitter in %:

| F0, jitter sd | true | prototype | Praat |
|---|---|---|---|
| 110 Hz, 0% | 0 | 0.002 | 0.002 |
| 110 Hz, 0.5% | 0.314 | 0.322 | 0.316 |
| 110 Hz, 1% | 0.637 | 0.641 | 0.657 |
| 110 Hz, 2% | 1.309 | 1.332 | 1.337 |
| 220 Hz, 0% | 0 | 0.006 | 0.113 |
| 220 Hz, 0.5% | 0.323 | 0.297 | 0.412 |
| 220 Hz, 1% | 0.631 | 0.594 | 0.702 |
| 220 Hz, 2% | 1.244 | 1.109 | 1.219 |

So at 110 Hz both are within 3% of the true value. At 220 Hz the prototype
reads 6 to 11% low, and Praat reads 0.11% on a voice with no jitter at all,
which puts it 27% high at 0.5%, 11% high at 1% and 2% low at 2%. What this supports: waveform matching
guided by `so.f0_track` measures jitter on clean sustained vowels as well
as Praat does at these two pitches, with a lower floor on high voices.
Its limits: these are synthetic voices with one vocal tract and no change
of F0 beyond the jitter, and the two pitches are not typical: C8 shows
both readings moving by tens of percent between nearby pitches.

**C1, shimmer** [measured]. Local shimmer in %, same voices:

| F0, shimmer sd | true | prototype, peak | prototype, RMS | Praat |
|---|---|---|---|---|
| 110 Hz, 0% | 0 | 0.09 | 0.17 | 0.03 |
| 110 Hz, 3% | 3.42 | 3.97 | 3.42 | 3.95 |
| 110 Hz, 5% | 5.47 | 6.62 | 5.59 | 6.62 |
| 110 Hz, 10% | 11.21 | 13.02 | 11.12 | 12.82 |
| 220 Hz, 0% | 0 | 0.10 | 0.20 | 0.07 |
| 220 Hz, 3% | 3.38 | 4.05 | 3.35 | 4.11 |
| 220 Hz, 5% | 5.50 | 7.07 | 5.85 | 7.08 |
| 220 Hz, 10% | 11.15 | 13.56 | 11.00 | 14.30 |

RMS shimmer is within 7% of the shimmer put in at both pitches (3.35 to
11.12% against 3.38 to 11.21%). Peak shimmer reads 16 to 29% high, and
within 1.5% of Praat's at 110 Hz and 5% at 220 Hz; Praat reads 14 to 29%
high. [inference] A cycle's peak in the waveform is its own response plus
what is left of the previous cycles' ringing, which adds to some peaks and
takes from others, so the peaks vary more than the pulses that made them;
the RMS over a whole period averages that out. That the peak reading
agrees so closely with Praat suggests Praat reads a peak too, but its
manual does not say. Shimmer measured on a waveform is a property of the
waveform, comparable between recordings analyzed the same way. Tests check
the peak reading where it is exact (D8).

**C2. In noise** [measured]. 120 Hz, jitter sd 1%, shimmer sd 5%, five
voices:

| noise | true jitter | prototype | Praat | true shimmer | prototype, peak | prototype, RMS | Praat |
|---|---|---|---|---|---|---|---|
| −30 dB | 0.638 | 0.483 | 0.553 | 5.59 | 5.73 | 4.83 | 5.43 |
| −20 dB | 0.620 | 0.470 | 0.535 | 5.62 | 6.02 | 4.60 | 5.31 |
| −10 dB | 0.624 | 0.508 | 0.542 | 5.36 | 9.10 | 4.64 | 6.37 |

Jitter holds up in noise down to −10 dB for both, but on these voices both
read low even at −30 dB, the prototype by 20 to 25%, against 1% at 110 Hz
in C1. C8 shows why: the reading depends on F0, and 120 Hz is a pitch
where both read low even without noise (0.85 and 0.77 of the truth).
(Written 2026-12-21 as "not found; the voices are different random
draws"; corrected 2026-12-30.) Peak shimmer rises with noise (5.7 to 9.1%), more
than Praat's (5.4 to 6.4%); RMS shimmer stays between 4.6 and 4.8%, 14 to
18% below the truth on these voices, since the RMS averages the noise over
a whole period. What this means: RMS is the safer amplitude in noisy
recordings and on clean ones the closer to the source; peak is the one to
set beside Praat's.

**C3. HNR from the tracker's score** [measured]. A steady 150 Hz /a/
without jitter plus white noise at a set HNR; the mean over voiced time
windows of `10 log10(r / (1 − r))` against Praat's mean HNR:

| set HNR | from the score | Praat (cc) | share of time windows voiced |
|---|---|---|---|
| 0 dB | 0.41 | 0.58 | 0.33 |
| 5 dB | 5.23 | 5.20 | 0.95 |
| 10 dB | 10.17 | 9.87 | 0.95 |
| 20 dB | 19.99 | 19.98 | 0.96 |
| 30 dB | 29.83 | 29.86 | 0.96 |

Both are within 0.6 dB of the set value everywhere (0.4 dB for the score),
and within 0.3 dB of each other. At 0 dB the tracker calls two thirds of the time windows
unvoiced (its threshold is a score of 0.5, which is HNR 0 dB), so the mean
is over the third it voices. What this supports: HNR needs no new analysis
in sonore, only the formula applied to the score already computed. Its
limit: the score's window is two periods long, so this is a short-time HNR
that follows the voice window by window, and a mean over a recording is a
mean of those, not Yumoto's average over many periods (C6).

*What came of it (2026-12-31):* the score now removes each stretch's
mean before the correlation, so a DC offset no longer counts as periodic
(#366). The table's rows from 5 to 30 dB move by at most 0.01 dB. At 0 dB
the tracker voices none of the time windows instead of a third, so that
row has no mean: 0 dB is the voicing threshold itself, where a small
change in the score moves many time windows across it.

**C3, with jitter** [measured]. The same vowel with jitter (cycle-length
sd as in C1) and no noise, three voices each, mean HNR in dB:

| jitter sd | from the score | Praat (cc) |
|---|---|---|
| 0.25% | 33.97 | 34.85 |
| 0.5% | 27.97 | 28.83 |
| 1% | 22.06 | 22.88 |
| 2% | 16.09 | 16.87 |

Both fall by about 6 dB for each doubling of the jitter, a slope of about
−1 in dB per dB of jitter, which Boersma (1993, section 7) gives as the
theoretical value and measured as −0.95 for pulse trains [paper]. The
score reads 0.8 to 0.9 dB below Praat throughout. What this means: an HNR
counts jitter as noise, so a voice with 1% jitter and no breath noise at
all has an HNR of about 22 dB, and HNR alone cannot tell the two apart.

**C4. CPP and CPPS** [measured]. The same vowels, the prototype's CPP
(median over time windows, 40 ms Hann windows every 5 ms, peak searched
from 60 to 330 Hz), its CPPS (mean, smoothed over 20 ms and 0.5 ms), and
Praat's CPPS, in dB:

| HNR | CPP | CPPS | Praat CPPS | `peak_prominence` CPPS |
|---|---|---|---|---|
| 0 dB | 15.45 | 8.01 | 8.10 | 7.70 |
| 5 dB | 16.85 | 11.15 | 10.94 | 10.98 |
| 10 dB | 18.09 | 13.31 | 12.89 | 13.13 |
| 20 dB | 20.46 | 15.78 | 16.14 | 16.07 |
| 30 dB | 22.27 | 15.92 | 18.54 | 17.72 |

The last column is the library's `Cepstrum.peak_prominence` with the same
widths, on `so.STFT` with 40 ms windows every 5 ms, smoothing over time
centered on each window (the prototype averages the preceding ones).

Unsmoothed CPP changes by 7 dB over 30 dB of HNR, CPPS by 8 to 10 dB. The
prototype's CPPS is within 0.5 dB of Praat's up to 20 dB HNR and levels
off above it, where Praat's keeps rising; the cause was not found. Praat
fits its line by a robust method and sonore's prototype by least squares,
which is one candidate [inference, untested]. What this means: a CPPS in
sonore can be compared with Praat's up to about 20 dB HNR, but values above about 16 dB should not be
compared across the two.

**C5. FDA laryngograph** [measured]. Prototype marks on the speech,
compared with laryngograph marks period by period (each prototype period
matched to the laryngograph period that starts nearest it, after removing
the median time between the two kinds of mark in each sentence):

| | male rl | female sb |
|---|---|---|
| periods matched | 5,963 | 14,680 |
| share more than 20% off | 0.17% | 0.63% |
| median period error, % of the laryngograph period | 0.38 | 0.92 |
| 90th percentile | 2.0 | 3.8 |
| local jitter on the same matched cycles, laryngograph | 1.97% | 2.70% |
| local jitter on the same matched cycles, prototype | 1.89% | 1.16% |
| median over 50 sentences, laryngograph `.fx` marks | 3.02% | 3.08% |
| median over 50 sentences, laryngograph marks refined | 2.98% | 3.14% |
| median over 50 sentences, prototype | 1.96% | 1.17% |
| median over 50 sentences, Praat | 2.33% | 1.62% |
| correlation over sentences with the laryngograph, prototype | 0.27 | 0.40 |
| correlation over sentences with the laryngograph, Praat | 0.65 | 0.45 |

For the male talker the prototype's marks agree with the laryngograph's
closely enough that jitter on the cycles both mark differs by 4%. For the
female talker the two differ by a factor of 2.3 on the same cycles. Moving
the `.fx` marks to the laryngograph's steepest rise did not lower its
jitter (3.08 to 3.14%), so the laryngograph marks of this talker carry
irregularity that the speech does not show, or the rise was found at the
wrong peak (female laryngograph signals can have two peaks of slope per
cycle [inference]). This note could not tell which, so it does not use the
female talker to set any number (D10).

Over whole sentences, Praat's jitter follows the laryngograph's from
sentence to sentence better than the prototype's (correlation 0.65 against
0.27 for the male talker). On running speech each sentence's jitter is
dominated by where voicing starts and stops and by creaky stretches, and
Praat decides which cycles to keep by its own voicing analysis, which
agrees more with the laryngograph's than `so.f0_track` does in those
places [inference; the voicing difference itself was not measured here].
What this means for sonore: jitter on sentences says little about a voice
(all three readings put a normal male voice at 2 to 3%, above MDVP's
pathology threshold of 1.04% that the manual quotes), and sonore's
docstrings should say jitter and shimmer are meant for sustained vowels.

**C6. What each measure drops** [inference]. Period marks keep one time
and one amplitude per cycle and drop the waveform. Jitter and shimmer keep
one number each per stretch and drop the order in which cycles varied
(a slow drift and a fast alternation of the same size give the same local
jitter only if their neighbor differences match). HNR from the score keeps
one number per time window and drops where in frequency the noise is;
`harmonic_aperiodicity` keeps that. CPP keeps one number per time window
and drops both the pitch and the spectrum. Hillenbrand, Cleveland &
Erickson (1994, p. 773) left jitter, shimmer and HNR out of their study
for reasons that apply here too: they are dominated by the low
frequencies, which carry most of a voice's energy, while breathy noise is
strongest at mid and high frequencies; jitter is heard as roughness
rather than breathiness; and the landmarks they need are hard to find
automatically in noisy voices [paper].

**C7. Cost** [measured once by hand on the cloud container, not in the
checker]. On the FDA sentence rl001 (1.5 s at 20 kHz), `so.f0_track` took
0.55 s and the prototype's marking, a plain Python loop with one
correlation per cycle, took 0.017 s for 89 marks. So marking adds about 3%
to the tracking it needs, and batching the loop in the library is not
worth doing for speed.

**C8. Jitter across F0** [measured, added 2026-12-30]. The vowels of C1
with jitter sd 1%, no shimmer and no noise, at F0 from 90 to 250 Hz in 10
Hz steps, five voices each. Local jitter read, divided by the
closure-to-closure jitter (median of the five voices):

| F0 [Hz] | 90 | 100 | 110 | 120 | 130 | 140 | 150 | 160 | 170 |
|---|---|---|---|---|---|---|---|---|---|
| `so.period_marks` | 0.85 | 1.07 | 1.07 | 0.85 | 1.18 | 1.05 | 0.94 | 1.23 | 1.07 |
| Praat | 0.88 | 0.98 | 1.01 | 0.77 | 1.08 | 1.03 | 0.94 | 1.07 | 1.09 |

| F0 [Hz] | 180 | 190 | 200 | 210 | 220 | 230 | 240 | 250 |
|---|---|---|---|---|---|---|---|---|
| `so.period_marks` | 0.69 | 0.84 | 1.03 | 0.93 | 0.90 | 0.79 | 0.49 | 0.54 |
| Praat | 0.67 | 0.74 | 1.04 | 0.94 | 1.09 | 0.91 | 0.53 | 0.57 |

*What came of it (2026-12-31):* with the score's mean removed (#366), the
`so.period_marks` reading at 120 Hz is 0.86 (0.79 to 0.88 over the five
voices) instead of 0.85; the other F0s are unchanged.

The five voices at one F0 agree closely (most spreads are under 0.1; the
checker prints the smallest and largest), so the swings come from the
pitch, not from chance. Both methods swing together, which suggests that
the closure-to-closure jitter is not exactly what a mark on the waveform
can see once the formants ring from one cycle into the next [inference;
not tested beyond this sweep]. What this changes: C1's "within 3% at 110
Hz" is true at 110 Hz and should not be read as an accuracy for voices in
general; on these vowels a jitter reading is good to within a few tens of
percent, and above about 230 Hz both read about half. Its limit: one
vowel, one pulse shape, one jitter level.

## Next to what sonore already has

- `so.f0_track` gives the voiced stretches and the period guess the marks
  need, and its score is already the HNR (C3).
- `so.harmonic_aperiodicity` gives the share of noise per frequency band.
  "What is a voice" already relates it to HNR by `HNR = 10 log10((1 − a²)
  / a²)`. It stays the frequency-resolved measure; the score's HNR is the
  broadband one.
- `so.Cepstrum` gives the cepstrum CPP is read from. sonore's cepstrum is
  that of the natural log of the magnitude; Praat's power cepstrogram uses
  the log of the power. The two differ by a constant factor at every
  quefrency, which adds the same number of dB to the peak and to the line,
  so the prominence is the same [proof].
- The page "What is a voice" computes CPP and H1–H2 in its own code. With
  D7 its CPP comes from the library; H1–H2 stays in the page (D9).

## The proposed design

A new module `views/periods.py`:

```python
marks = so.period_marks(sound, track)        # track from so.f0_track(sound)
marks.times          # list of arrays, one per voiced stretch [s]
marks.periods        # list of arrays [s]
marks.amplitudes     # list of arrays, one per period
marks.jitter("local")                       # a number per channel
marks.jitter("rap"); marks.jitter("ppq5"); marks.jitter("ddp"); marks.jitter("local, absolute")
marks.shimmer("local"); marks.shimmer("local, dB"); marks.shimmer("apq11")
marks.plot(ax)                               # marks over the waveform
```

(As built, `PeriodMarks` holds the field `time` and has the methods
`periods()` and `amplitudes()`, and no `plot`; see "What came of it".)

with `period_floor=0.0001, period_ceiling=0.02, period_factor=1.3,
amplitude_factor=1.6` as keyword arguments of `jitter` and `shimmer`,
Praat's defaults, so numbers can be set beside Praat's.

On existing classes:

```python
track.hnr                                   # (n_channels, n_windows), dB, NaN where unvoiced
so.Cepstrum(stft).peak_prominence(f_lo=60, f_hi=330)                     # CPP per time window
so.Cepstrum(stft).peak_prominence(smooth_time=0.02, smooth_quefrency=0.0005)  # CPPS
```

## Decisions at a glance

| Decision | Accepted (as recommended) | What came of it (2026-12-21) |
|---|---|---|
| D1. Which measures | Jitter (5 kinds), shimmer (6 kinds), HNR, CPP and CPPS | Accepted 2026-12-21; built |
| D2. How to mark periods | Waveform matching guided by `so.f0_track` | Accepted 2026-12-21; built as `so.period_marks` |
| D3. What kind of object | A one-way view `PeriodMarks`, made by `so.period_marks` | Accepted 2026-12-21; built, without `plot` |
| D4. Jitter and shimmer API | Methods with Praat's names and Praat's default rules | Accepted 2026-12-21; `PeriodMarks.jitter`, `PeriodMarks.shimmer` |
| D5. Amplitude of a period | Peak by default, `amplitude="rms"` as the option | Accepted 2026-12-21; built, read over a centered period |
| D6. HNR | `F0Track.hnr` from the score | Accepted 2026-12-21; `F0Track.hnr` |
| D7. CPP | `Cepstrum.peak_prominence`, smoothing optional | Accepted 2026-12-21; `Cepstrum.peak_prominence` |
| D8. Tests | Against synthetic truth, never against Praat | Accepted 2026-12-21; built |
| D9. Out of scope | Composite indices, GNE, MDVP's NHR, corrected H1–H2, streaming | Accepted 2026-12-21 |
| D10. Gallery and the female laryngograph | A second PR; the female talker stays out of every bound | Accepted 2026-12-21; gallery in PR #316 |

## Decisions

- **D1. Which measures.** Recommended: jitter (local, local absolute, RAP,
  PPQ5, DDP), shimmer (local, local dB, APQ3, APQ5, APQ11, DDA), HNR, CPP
  and CPPS. These are what Praat's voice report gives, and the variants
  cost one line each once marks exist. Alternative:
  local jitter and shimmer only, which keeps the API smaller but leaves
  readers who compare with a paper's RAP or APQ11 to compute it
  themselves.
- **D2. How to mark periods.** Recommended: waveform matching from mark to
  mark, guided by the `F0Track`, one period centered on the mark, refined
  by a parabola (C1, C5). Alternatives: (a) peak picking, each mark at the
  largest sample of each cycle, which Titze & Liang (1993) found less
  precise and which a first version of the prototype showed to be noise
  sensitive: with each mark moved to its cycle's largest sample, local
  jitter read 1.79% where the truth was 0.62%, at 120 Hz in noise at −10
  dB [measured, a run on 2026-12-12 of that version, which the checker
  no longer contains]; (b) glottal
  closure detection from the speech (methods such as DYPSA or SEDREAMS),
  which marks closures directly but is a larger piece of work with its own
  literature, and is not needed for jitter, where only differences of
  marks matter.
- **D3. What kind of object.** Recommended: `PeriodMarks`, a `View` with
  `discards` saying it keeps one time and one amplitude per cycle, made by
  `so.period_marks(sound, track)`, a function whose result is the class,
  as `so.f0_track` makes `F0Track` (philosophy.md, constructors and
  factories). The track is required, not computed inside, so the caller
  chooses its settings and sees its voicing. Alternative: the track made
  inside when not given, which is shorter to call and hides the choice.
- **D4. Jitter and shimmer API.** Recommended: methods
  `PeriodMarks.jitter(kind="local", ...)` and `.shimmer(kind="local",
  ...)` with the kinds named as in the Praat manual (literature names,
  kept as is), and Praat's rules and defaults as keywords. Values pooled
  over all voiced stretches of a channel, as Praat does over a selection.
  Alternative: free functions `so.jitter(marks)`, which separates the
  numbers from the marks but adds two names to the top level.
- **D5. Amplitude of a period.** Recommended: peak (the largest absolute
  sample between marks, refined by a parabola) by default, because on clean
  voices at 220 Hz it is within 2 to 5% of Praat (C1); at 110 Hz both
  amplitudes read about half of Praat's value, and
  `amplitude="rms"` as an option for noisy recordings (C2: 3.9% against
  7.9% at −10 dB). Alternative: RMS by default, the more robust and less
  comparable choice. Either way the docstring says shimmer is a property of
  the waveform, not of the source (C1). *What came of it (2026-12-21):*
  accepted and built. The numbers earlier in this paragraph are those of
  the accepted text, measured with the amplitude read between two marks. With the amplitude read over a centered period, peak
  shimmer is within 1.5 to 5% of Praat's and RMS shimmer within 7% of the
  truth on clean vowels (C1), which supports the same split: peak to set
  beside Praat, RMS for the source and for noise.
- **D6. HNR.** Recommended: a property `F0Track.hnr`, `10 log10(score / (1
  − score))` where voiced and NaN where not (C3). No new parameters.
  Alternatives: (a) Yumoto, Gould & Baer's (1982) average over periods
  between period marks, which needs a sustained vowel and marks; (b) a
  method on `harmonic_aperiodicity`'s result, which already holds the
  noise share per band. (a) is left out, (b) is a line of arithmetic the
  gallery page already shows.
- **D7. CPP.** Recommended: `Cepstrum.peak_prominence(f_lo=60, f_hi=330,
  *, smooth_time=None, smooth_quefrency=None)` returning one value per
  channel and time window, the line fitted by least squares above 1 ms.
  Setting both smoothing widths gives CPPS. Defaults `f_lo` and `f_hi` are
  Praat's CPPS peak search range [manual], since Hillenbrand, Cleveland &
  Erickson (1994) do not state theirs; the gallery page uses 60 to 400 Hz
  and would pass its own. The method returns every time window, voiced or
  not; how to summarize is the caller's, and the docstring says that the
  paper took the mean over all windows. Alternative: a robust line fit as Praat
  offers, which may explain C4's gap above 20 dB HNR; not tried.
- **D8. Tests.** Recommended: jitter on synthetic vowels against the
  closure-to-closure truth (within 5% at 110 Hz, from C1; C8 later showed
  that this bound holds at 110 Hz but not at, say, 120 or 130 Hz, so it
  tests the code against a known reading, not an accuracy for all
  pitches); jitter 0 within
  0.01% on a voice without jitter; shimmer only on a sound where the
  amplitude of a period is exact (a train of identical clicks with set
  gains, no ringing); HNR within 0.5 dB of the set value from 5 to 30 dB;
  CPP equal to the gallery page's own computation on the same STFT; Praat
  only in `tools/`. Praat's numbers are never a test bound, since Praat is
  not ground truth (C1, C2).
- **D9. Out of scope for now.** Composite clinical indices (AVQI, DSI,
  ABI), which are regressions onto listeners' ratings and so a listener
  model, which Cho has put aside; GNE (glottal-to-noise excitation);
  MDVP's NHR, whose exact definition is the program's; the formant
  correction of H1–H2 (Hanson, 1997; Iseli, Shue & Alwan, 2007), which
  needs F1 and its bandwidth per time window and is its own item; voice
  breaks, which are runs of unvoiced windows in an `F0Track`; streaming.
  One paper is still unread: Hillenbrand & Houde (1996), whose CPPS
  smoothing settings this note took from Praat instead.
- **D10. Gallery, and the female laryngograph.** Recommended: a second PR
  for "What is a voice": its "Not in sonore" for jitter and shimmer
  becomes the measured values on the two talkers, with a sentence that
  running speech inflates them (C5), HNR joins the table, its CPP comes
  from `peak_prominence`, and one listening example, a sustained vowel at
  three jitter levels, each with its plain explanation and "Listen for"
  line. The female talker's laryngograph disagreement (C5) stays an open
  question: no test bound or page number uses it until it is understood.

## References

- Boersma, P. (1993). Accurate short-term analysis of the fundamental
  frequency and the harmonics-to-noise ratio of a sampled sound. *IFA
  Proceedings* 17, 97–110. Read in full (copy supplied by Cho).
- Boersma, P. & Weenink, D. Praat: doing phonetics by computer. Manual
  pages "Voice 2. Jitter", "Voice 3. Shimmer" and "Harmonicity", read
  2026-12-12 at fon.hum.uva.nl/praat/manual/.
- Hillenbrand, J., Cleveland, R. A. & Erickson, R. L. (1994). Acoustic
  correlates of breathy vocal quality. *J. Speech Hear. Res.* 37(4),
  769–778. doi:10.1044/jshr.3704.769. Read in full (copy supplied by
  Cho).
- Hillenbrand, J. & Houde, R. A. (1996). Acoustic correlates of breathy
  vocal quality: dysphonic voices and continuous speech. *J. Speech Hear.
  Res.* 39(2), 311–321. doi:10.1044/jshr.3902.311 (from the publisher's
  URL, not checked at doi.org). Not read for this note.
- Koike, Y. (1973). Application of some acoustic measures for the
  evaluation of laryngeal dysfunction. *Studia Phonologica* 7, 17–23.
  Abstract read in the Kyoto University repository.
- Titze, I. R. & Liang, H. (1993). Comparison of F0 extraction methods for
  high-precision voice perturbation measurements. *J. Speech Hear. Res.*
  36(6), 1120–1133. doi:10.1044/jshr.3606.1120. Abstract read.
- Yumoto, E., Gould, W. J. & Baer, T. (1982). Harmonics-to-noise ratio as
  an index of the degree of hoarseness. *J. Acoust. Soc. Am.* 71(6),
  1544–1550. doi:10.1121/1.387808.
- Hanson (1997) and Iseli, Shue & Alwan (2007) as in `docs/references.md`.
