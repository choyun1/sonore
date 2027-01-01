# Adaptive tuning: tuning a score chord by chord without drifting

Status: **proposed 2027-01-01, waiting for Cho's answers to D1 to D9.** No library code yet;
this note adds only a measurement script, `tools/measure_adaptive_tuning.py`, whose printout
gives every number below. Ticket: [#401](https://github.com/choyun1/sonore/issues/401).
AI-assisted (Claude), written to the rule in philosophy.md, "Writing: every claim says what it
means". Nothing here has been heard by Cho yet, and no number here comes from a listening test.

## In short

**The problem.** A keyboard gives each note one pitch, so every tuning on the Tuning page gives
something up: equal temperament makes every third beat, and just intonation on F makes the
chords that lean toward other keys sour. Singers and string players tune each chord as it
comes. Cho's description of what they do (2027-01-01): the chords pull toward just intervals,
the melodic steps of each voice must not become "wonky", and the key is held, usually by the
bass keeping to the scale while the others tune to it. PR #397 adds a first step to the page,
"just, tuned to the bass", in which every upper note is just against the bass and nothing else.
It leaves 8 colored chords where the upper voices clash with each other, and its melodic steps
are up to 33 cents away from their equal-tempered size (table 1).

**What is proposed.** A library function that takes a score (voices as note names and lengths)
and returns a frequency for every note, offline. At each moment a note starts, it solves one
small weighted least-squares problem, the method of Stange, Wick & Hinrichsen (2018), with
three kinds of spring: every pair of sounding notes toward its just size, each voice's new note
toward an equal-tempered step from its previous note, and the bass toward equal temperament so
the key cannot drift. The second and third are this note's additions to the paper, taken from
Cho's description. The weight of the melodic springs decides how the compromise sounds, and
table 1 shows that it trades chord purity for melodic evenness smoothly. The other published
method, Sethares's descent on a roughness measure, is not recommended: with the page's tone its
roughness does not have a low point at the just major or minor third, and a descent from equal
temperament on the chorale's chords moves most notes by 2 cents or less (table 3).

## Terms

- **Cent.** One hundredth of an equal-tempered semitone; an octave is 1200 cents. An interval of
  frequency ratio r is 1200 log2(r) cents.
- **Just interval, 5-limit.** An interval whose frequency ratio is a ratio of small whole
  numbers built from the primes 2, 3 and 5, such as 3:2 (fifth, 702.0 cents), 5:4 (major third,
  386.3 cents), and 6:5 (minor third, 315.6 cents).
- **Equal temperament (ET).** Twelve equal semitones of 100 cents, with A4 = 440 Hz here.
- **Pitch of a note, λ.** How far a note lies from its equal-tempered pitch, in cents: the
  paper's λ (Stange et al., equation 5). Every tuning below is a λ for each note.
- **Spelled interval.** An interval named by its letters as well as its semitones. C–G♯ (an
  augmented fifth, just size 25:16) and C–A♭ (a minor sixth, 8:5) are both 8 semitones, but
  their just sizes differ by 41 cents, so the tuner needs the note names, not MIDI numbers.
- **Syntonic comma.** 81:80, 21.5 cents: the difference between four just fifths and two
  octaves plus a just major third. It is why a progression tuned just chord by chord can end
  away from where it started.
- **Drift.** A change in where the key sits over a piece: the same written note, or the final
  tonic chord, ending at a different pitch from the start.
- **Spring, weight.** A term w (d − t)² in a sum to be minimized, where d is an interval or a
  pitch and t its target. The weight w says how hard the spring pulls. The paper draws these as
  springs or as resistors in a network (Stange et al., Figure 2).
- **Moment.** A beat, or part of a beat, on which at least one voice starts a note. The
  chorale has 76.
- **Roughness.** Here, Sethares's measure of sensory dissonance: a sum, over every pair of
  partials, of a curve fitted to Plomp and Levelt's ratings of two pure tones (Sethares 2002,
  equations 1 and 2).

## The two methods, as published

**Stange, Wick & Hinrichsen (2018)** [paper, arXiv v3, the copy Cho sent]. At each moment the
pitches λ of the sounding notes minimize the sum of weighted squared differences between every
pair's interval and its just size (their equation 9). The minimum is one linear solve,
λ = −A⁻¹b (equation 13). A alone cannot be inverted, because the sum only sees differences, so
a weak spring ties every note to the reference pitch (appendix A, equation A.1). Their section 4
adds a memory: each new note is also pulled toward a just interval from notes that have stopped
sounding, with a weight that decays over τ_M ≈ 3 s (equations 15 to 17), and a slow shift of
all pitches back toward the reference to undo drift (equation 21). Their section 5 lets some
intervals take one of two just sizes (Table 3: the major second 9:8 or 10:9, the minor seventh
9:5 or 16:9, among others) and keeps the set of choices with the lowest total. They describe
their software (Just Intonation, gitlab.com/tp3/JustIntonation) but the paper gives no
evaluation: "A systematic evaluation of the tuning method is beyond the scope of this article"
(section 7). The software's license was not found, so the prototype here is written from the
paper only.

**Sethares (1994, 2002)** [paper]. Each note is a set of partials, the roughness of the sounding
notes is the sum of the pair curve over every pair of partials (Sethares 2002, equations 1, 2,
and 4, with a = 3.5, b = 5.75, d* = 0.24, s1 = 0.021, s2 = 19), and the fundamentals move down
its gradient until it is flat (equations 5 and 6). The real-time program Adaptun replaces the
gradient with a random-perturbation estimate (SPSA) and keeps pitches from wandering with an
unheard "context", a fixed set of partials such as every octave of C that also enters the sum
(section 4 and Example 3). Sethares reports that, without it, a held note re-adapts each time
the others change and "its pitch slowly and noticeably wanders", which gives "an unpleasant
'wavy' or 'slimy' sound" (section 5.2).

**Hermode Tuning** is a commercial system by Werner Mohrlok, with patents applied for from 1988
by his account. His own description (Mohrlok, "The Hermode Tuning system", a 16-page note on
Sethares's site) gives its main rule: tune each recognized chord just, then shift it so that
the deviations of its notes from equal temperament sum to about zero. It describes the chord
structures it recognizes and its modes in prose and examples, not as a complete algorithm, so
it is not an option here. Its centering rule is, however, what the paper's weak spring does:
with the same weak weight on every note of a chord that starts together, the pair springs
cancel in the sum of the gradient, and the chord's mean λ is exactly zero (the "last" column of
table 1 is 0.0 for that run).

## How the numbers were made

`python tools/measure_adaptive_tuning.py` (2027-01-01, the cloud container, NumPy, SciPy 1.18.1)
reads the chorale's notes (`ICH_BINS` in `docs/gallery/music/temperament.py`, parsed as a
literal, the page not run) and prototypes both methods in its own code. It shares no code with
the page or with sonore. Its tuning "just, tuned to the bass" reproduces PR #397's: the chorale
rendered through PR #397's page code with the script's frequencies differs from the page's own
render by at most 3.1e-5, one step of 16-bit audio (a scratch comparison, not kept).

The least-squares runs use weight 1 for every pair spring and these spelled just sizes: the
5-limit table PR #397 uses, with the major second free to be 9:8 or 10:9 and the minor seventh
9:5 or 16:9, as in the paper's Table 3. The augmented unison is 25:24 and the diatonic semitone
16:15, told apart by spelling. Time is 0.85 s per beat, the page's tempo, without the stretches
at the line ends. Every figure in the tables is in cents.

**What table 1 measures**, for each tuning:

- *vert*: root-mean-square distance, over every pair of notes sounding on a beat, of the pair's
  interval from its nearest just size. *outer*: the same over pairs that include the soprano or
  the bass, the pairs Cho heard as standing out (PR #397).
- *melod*, *m.max*: root-mean-square and largest distance of each voice's melodic steps from
  their equal-tempered size. This stands in for "the melodic steps stay natural"; whether
  singers' steps sit near equal-tempered sizes was not looked up, so the measure is this note's
  assumption.
- *F max*: the largest distance of any F, the keynote, from equal temperament. *last*: the mean
  λ of the final chord. *spread*: the largest difference in λ between two appearances of the
  same written note. Together these say whether the key drifts and how far one note moves
  around.

## What the measurements say

**Table 1. The chorale in eleven tunings** [measured, section 1 of the printout].

| Tuning | vert | outer | melod | m.max | F max | last | spread |
|---|---|---|---|---|---|---|---|
| Equal temperament | 10.8 | 10.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Just keyboard on F | 5.5 | 5.7 | 11.6 | 33.2 | 0.0 | −2.9 | 0.0 |
| Just, tuned to the bass (PR #397) | 4.2 | 3.5 | 13.5 | 33.2 | 15.6 | −2.9 | 31.3 |
| Paper: pairs only, weak spring 0.01 on every note | 2.2 | 2.2 | 10.4 | 24.8 | 11.2 | 0.0 | 23.4 |
| Paper: pairs, memory 1 over 3 s, weak spring 0.01 | 3.9 | 3.9 | 9.1 | 24.9 | 5.1 | −1.4 | 7.1 |
| The same, held notes solved again (spring 1 to where they were) | 4.3 | 4.3 | 9.7 | 25.9 | 8.8 | −1.4 | 14.7 |
| Pairs, melodic 0, bass fixed to ET | 2.7 | 2.8 | 12.6 | 37.8 | 15.6 | −2.9 | 33.2 |
| Pairs, melodic 0.25, bass fixed | 3.1 | 3.2 | 10.1 | 30.0 | 16.1 | −2.8 | 31.9 |
| Pairs, melodic 1, bass fixed | 4.7 | 4.9 | 7.1 | 19.0 | 14.5 | −2.3 | 28.6 |
| Pairs, melodic 4, bass fixed | 7.5 | 7.6 | 3.5 | 9.7 | 9.8 | 0.3 | 23.7 |
| Pairs, melodic 1, bass spring 4, weak spring 0.01 | 4.1 | 4.1 | 6.9 | 17.3 | 13.7 | −0.7 | 28.2 |

What it shows, and its limits:

- **Every least-squares run keeps the key.** No F in any run lies more than 16.1 cents from
  equal temperament, and the final chord's mean is within 3 cents of it. The chorale is 48
  beats long and stays near F major, so this says nothing yet about a piece that modulates far
  or runs a long chain of commas.
- **Solving all pairs at once beats tuning to the bass on chords.** With the bass fixed and no
  melodic springs, the pairs are 2.7 cents from just in root-mean-square, against 4.2 for PR
  #397's rule, which tunes each note against the bass only.
- **The melodic weight is a smooth trade.** Raising it from 0 to 4 moves the chords from 2.7 to
  7.5 cents from just and the melodic steps from 12.6 to 3.5 cents from equal-tempered,
  largest step 37.8 to 9.7. At weight 1 both are about halfway: chords 4.7, steps 7.1, largest
  step 19.0. Which point sounds right is a question for listening (D3); equal temperament itself
  is the end of this line, chords 10.8 and steps 0.
- **The paper's memory holds written notes together.** With it, the largest spread of one
  written note falls from 23.4 to 7.1 cents, at a cost of 1.7 cents on the chords. Its melodic
  steps stay 9.1 cents from equal-tempered, because the memory pulls melodic intervals toward
  just sizes, not toward equal-tempered ones. Re-solving held notes makes every measure worse
  here (row 6 against row 5) and adds glides, which Sethares heard as "wavy" (above).
- **Cost.** The paper's pairs-only run made 129 solves, counting every choice of second and
  seventh sizes, in 9 ms in all [measured once, the cloud container]. Cost is not a concern for
  a chorale.

**Table 2. Roughness of two notes of the page's tone** [measured, section 2]. The upper note is
swept 40 cents either side of the just size, with the lower note at F3 and then A4. "Low point"
is where the roughness is lowest in that window; "ET / just" is the roughness at the
equal-tempered size divided by that at the just size.

| Tone, pair weight | Interval | Low point, F3 | ET / just, F3 | Low point, A4 | ET / just, A4 |
|---|---|---|---|---|---|
| page (1/n^1.5), v1 v2 | major third | 426.3 (window edge, none inside) | 0.971 | 426.3 (none inside) | 0.944 |
| page, v1 v2 | minor third | 355.6 (none inside) | 1.036 | 355.6 (none inside) | 1.126 |
| page, v1 v2 | fifth | 702.0 | 1.019 | 702.0 | 1.261 |
| page, min(v1, v2) | major third | 426.3, local low at 386.3 | 1.005 | 386.3 | 1.086 |
| 8 equal harmonics, min(v1, v2) | major third | 386.3 | 1.067 | 386.3 | 1.177 |

With the page's tone and the pair weight v1 v2 that Sethares (2002) writes, the roughness of a
major or minor third keeps falling as the interval widens toward the next consonance: there is
no low point at 5:4 or 6:5 to descend into, and at the major third the equal-tempered size is
less rough than the just one (ratio below 1). The harmonics that would coincide at a just third
(the fifth of the lower note and the fourth of the upper) have amplitudes 0.089 and 0.125, too
weak against the two fundamentals a third apart. The strongest form of the method found here
uses min(v1, v2), the weighting in Sethares's later writing, which lets weak partials count
more, and a brighter tone: then every interval has its low point at the just size. The fifth
and sixth have low points at just in every case. (Sethares's later book was not read for this
note; the min form is taken from how the measure is commonly stated, so it is an assumption.)

**Table 3. Roughness of the chorale's chords** [measured, section 3]. For each beat, each
tuning's roughness divided by equal temperament's (median, then range), and a descent from
equal temperament with the bass held (L-BFGS-B on the roughness, each note free within ±50
cents; an offline stand-in for Sethares's step-by-step descent, which also stops at the nearest
low point).

| Tone, pair weight | Just keyboard | Tuned to bass | Paper, pairs only | Descent: notes moved (median) | Descent: pairs from just, before → after |
|---|---|---|---|---|---|
| page, v1 v2 | 0.990 (0.951–1.090) | 0.981 (0.953–1.030) | 0.986 (0.951–1.009) | 0.0; 28 of 144 ran to ±50 | 10.8 → 26.3 |
| page, min(v1, v2) | 0.972 (0.924–1.131) | 0.963 (0.924–1.041) | 0.964 (0.922–0.999) | 2.0; 14 of 144 ran to ±50 | 10.8 → 15.9 |
| 8 equal harmonics, min | 0.948 (0.892–1.087) | 0.936 (0.885–1.072) | 0.936 (0.884–0.999) | 1.9; 2 of 144 ran to ±50 | 10.8 → 10.6 |

This confirms the chorale thread's finding: with the page's tone, the tunings differ in this
roughness by a few percent per chord, and some just chords score rougher than equal temperament.
A descent from equal temperament leaves most notes where they are, sends some a long way (the
widening thirds above), and does not bring the chords nearer to just in any of the three forms.
Whether a difference of a few percent in this measure can be heard was not tested. It rules out
Sethares's method as the way to reach what Cho described, not as a measure of roughness.

## Options

**O1. Least squares, chord by chord** (recommended). One linear solve per moment, with springs
chosen to match what Cho described. Its behavior is predictable: each spring has a target in
cents that a reader can check, and when the targets agree (a major triad) the solve returns
them exactly. It needs note spelling for the just sizes. Its limits: squared error spreads a
conflict over every interval instead of letting one give way, and the weights are a choice,
not a measurement.

**O2. Roughness descent** (Sethares). Its best form is that it needs no table of just sizes
and works for inharmonic tones, where just ratios do not apply (Sethares 2002, section 6). For
the page's harmonic tone, tables 2 and 3 show that its low points are not at the just thirds,
and that a descent from equal temperament does not move the chords toward just. It also has
local minima, so the answer depends on the start, and it costs a numerical optimization per
chord: the whole printout, most of it these descents, takes about 8 s on the cloud container,
against 9 ms for O1's solves (timed once with the shell's `time`).

**O3. Both**: least squares to tune, roughness as a measure reported beside it. Table 3 shows
that the measure barely separates the tunings for this tone, so it would add a number that
does not help choose one. Not recommended now.

## Decisions

- **D1. Method.** Recommended: O1, least squares chord by chord, written from Stange, Wick &
  Hinrichsen (2018). O2 is not built, for the reasons under O2; a roughness measure can be a
  separate proposal if it is wanted on its own.
- **D2. Which springs, and how the key is held.** (a) The paper's: all pairs, a memory of past
  notes over 3 s, and a weak spring on every note toward equal temperament (table 1, row 5).
  (b) All pairs, a melodic spring per voice toward the equal-tempered step, and the bass fixed
  to equal temperament (rows 7 to 10), as Cho described singers and string players working.
  (c) As (b), with the bass held by a strong spring instead of fixed and a weak spring on
  every note, so the bass can bend a little (row 11). Recommended: (b), with the anchored voice
  an argument, the lowest voice by default, so a piece can be anchored on the voice that holds
  the tonic instead, as Cho mentioned. (c) is a weight away from (b) and can be offered later.
  The paper's memory is left out because its melodic pull is toward just steps, the opposite of
  what Cho asked for, and (b) holds the key without it.
- **D3. Default melodic weight.** Recommended: 1, the middle of table 1's trade, with the weight
  an argument. This is a guess until Cho has listened to weights 0, 1, and 4 (samples in the
  pull request). Cho's ear, not a number here, should set it.
- **D4. Notes held while others move.** Recommended: a held note keeps its pitch, and only new
  notes are solved, as PR #397's rule does. Re-solving held notes made every measure in table 1
  worse and makes held notes glide, the "wavy" sound Sethares reports.
- **D5. Just sizes.** Recommended: spelled 5-limit intervals, the table PR #397 uses, with the
  two alternatives of the paper's Table 3 that the chorale needs (major second 9:8 or 10:9,
  minor seventh 9:5 or 16:9) chosen per moment by the lowest total, and a `ratios=` argument to
  replace or extend the table, for example with the 7:4 seventh that barbershop singers are
  known for (not measured here). Spelling replaces the paper's table of alternatives for the
  semitone: C–C♯ is 25:24 and C–D♭ 16:15 because the letters say which. The paper's example of
  a chord that cannot be just, C–E–G♯ (section 3.1, using 8:5 for 8 semitones), is exactly just
  when spelled, because C–G♯ is then 25:16 = (5:4)². The prototype, run by hand on that chord
  with the paper's weak spring, returns two major thirds of 386.36 cents, within 0.05 cents of
  5:4: the weak spring on every note pulls each λ slightly toward zero and so narrows every
  interval a little, in the paper's formulation as here. With the bass fixed instead (D2 b),
  no spring pulls against a chord that can be just.
- **D6. Where it lives and what it looks like.** Recommended: a function in a new module
  `src/sonore/core/tuning.py`, beside the note helpers of `core/utils.py`, exported as
  `so.adaptive_tuning(parts, *, a4=440.0, anchor="bass", melodic=1.0, ratios=None)`. `parts`
  maps a voice name to a list of (note name, length in beats), the shape the page's
  `read_voice` produces without its fermata flag; the result maps each voice to a NumPy array
  of frequencies in Hz, one per note. It needs no tempo, because without the paper's memory
  only the order of onsets matters. A `Score` class is not proposed: one function with plain
  inputs serves the page, and a class can come if a second use needs one.
- **D7. Tests and checker.** Recommended tests: a major triad comes out exactly just; the bass
  stays exactly on equal temperament; a very large melodic weight returns equal temperament;
  a minor seventh takes 16:9 or 9:5 as the lower total says. Recommended checker:
  `tools/check_adaptive_tuning_claims.py`, which minimizes the same sum of springs with a
  general-purpose minimizer instead of the linear solve, shares no code with the library, and
  compares every note's frequency on the chorale; it also reprints table 1's recommended row.
- **D8. On the Tuning page.** Recommended: after PR #397 merges, a sixth menu choice for the
  chorale, "just, with the voices tuned together" or a name Cho prefers, in a separate PR with
  the page's usual colored chords and "Listen for" text. Before that, Cho listens to the
  samples in this note's pull request and answers D3.
- **D9. Out of scope for now.** Real-time or MIDI use; the paper's continuous drift
  compensation and its recognition time τ_R (section 4.1), which only matter for notes that
  change pitch while sounding; weighting springs by loudness; the paper's memory (D2); Sethares's
  roughness tuning (D1); Hermode Tuning, whose rules are not published in full.

## References

- Mohrlok, W. The Hermode Tuning system. Undated note, hosted at
  https://sethares.engr.wisc.edu/paperspdf/hermode.pdf.
- Sethares, W. A. (1994). Adaptive tunings for musical scales. *Journal of the Acoustical
  Society of America*, 96(1), 10–19. (Cited through Sethares 2002; not read for this note.)
- Sethares, W. A. (2002). Real-time adaptive tunings using Max. *Journal of New Music
  Research*, 31(1). https://sethares.engr.wisc.edu/paperspdf/adaptun2002.pdf
- Stange, K., Wick, C., & Hinrichsen, H. (2018). Playing music in just intonation: A
  dynamically adaptive tuning scheme. *Computer Music Journal*, 42(3), 47–62.
  https://doi.org/10.1162/comj_a_00478. Read as arXiv:1706.04338v3 ("... A dynamically
  adapting tuning scheme"), whose section and equation numbers this note cites.
