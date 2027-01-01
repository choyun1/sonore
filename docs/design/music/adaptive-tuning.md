# Adaptive tuning: tuning a score chord by chord without drifting

Status: **D1 to D9 accepted by Cho on 2027-01-01, as recommended below; D1 to D8 built the
same day (`so.adaptive_tuning`, and the Tuning page's sixth choice).** The same day Cho listened to thirteen
takes and called take 12 "acceptable" (see "What listening changed"); the settings below are
take 13's, which adds one fix to take 12. The measurement script
`tools/measure_adaptive_tuning.py` prints every number in the tables; the library is checked
by `tools/check_adaptive_tuning_claims.py`. Ticket: [#401](https://github.com/choyun1/sonore/issues/401).
AI-assisted (Claude), written to the rule in philosophy.md, "Writing: every claim says what it
means". Which takes sounded better is Cho's judgment by ear on 2027-01-01, not a listening test.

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
toward a natural step from its previous note, and the bass toward equal temperament so the key
cannot drift. The second and third are this note's additions to the paper, taken from Cho's
description. Table 1 shows that the weight of the melodic springs trades chord purity for
melodic evenness smoothly. Cho's listening then set the details: melodic springs of weight 4,
chords on the beat weighted 4 times, the bass on a spring rather than fixed, leaps and half
steps between letters pulled toward their just sizes while other steps keep equal-tempered
sizes, unisons and octaves weighted 100 times, and, in take 14, every note of the keynote's
pitch class pulled toward equal temperament with weight 4 (table 1b). The other published
method, Sethares's descent on a roughness measure, is not recommended. Its result depends on
the tone the roughness is computed for: with the page's own tone its roughness has no low point
at a just third and the descent widens the thirds, and with the unit-amplitude tone Sethares's
program uses it reaches just on 36 of the chorale's 48 beats but lands elsewhere on the rest
(table 3). It also has no direct way to keep melodic steps even or to hold the key.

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
(section 4 and Example 3). For speed, Adaptun sets every partial's amplitude to one and computes
the curve's width at a nominal 500 Hz for every pair (section 3.3: "the amplitude parameters
v1 and v2 are set to unity"). The prototype here keeps the curve's width at each pair's real
frequency, so it does not model the nominal 500 Hz. Sethares reports that, without it, a held note re-adapts each time
the others change and "its pitch slowly and noticeably wanders", which gives "an unpleasant
'wavy' or 'slimy' sound" (section 5.2).

**Hermode Tuning** is a commercial system by Werner Mohrlok, with patents applied for from 1988
by his account. His own description (Mohrlok, "The Hermode Tuning system", a 16-page note on
Sethares's site) gives its main rule: tune each recognized chord just, then shift it so that
the deviations of its notes from equal temperament sum to about zero. It describes the chord
structures it recognizes and its modes in prose and examples, not as a complete algorithm, so
it is not an option here. Its centering rule is close to what the paper's weak spring does,
but not the same. With the same weak weight on every note of a chord whose notes all start
together, the pair springs cancel in the sum of the gradient and the mean λ over the notes is
exactly zero (the "last" column of table 1 is 0.0 for that run). Hermode centers the pitch
classes instead, one value per class in Mohrlok's diagram 01, so a doubled note counts once:
the chorale's last chord comes out F +2.93 (twice), C +4.88, and A −10.73 cents, a mean of −0.97
per pitch class, where Hermode's rule would give about F +3.9, C +5.9, A −9.8. And only 41 of
the 76 moments have every note new; where notes are held, nothing centers the chord.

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

**Table 1. The chorale in twelve tunings** [measured, section 1 of the printout].

| Tuning | vert | outer | melod | m.max | F max | last | spread |
|---|---|---|---|---|---|---|---|
| Equal temperament | 10.8 | 10.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Just keyboard on F | 5.5 | 5.7 | 11.6 | 33.2 | 0.0 | −2.9 | 0.0 |
| Just, tuned to the bass (PR #397) | 4.2 | 3.5 | 13.5 | 33.2 | 15.6 | −2.9 | 31.3 |
| Paper: pairs only, weak spring 0.01 on every note | 2.2 | 2.2 | 10.4 | 24.8 | 11.2 | 0.0 | 23.4 |
| Paper's form: pairs, memory weight 1 over 3 s, weak spring 0.01 | 3.9 | 3.9 | 9.1 | 24.9 | 5.1 | −1.4 | 7.1 |
| The same, held notes solved again (spring 1 to where they were) | 4.3 | 4.3 | 9.7 | 25.9 | 8.8 | −1.4 | 14.7 |
| Pairs, melodic 0, bass fixed to ET | 2.7 | 2.8 | 12.6 | 37.8 | 15.6 | −2.9 | 33.2 |
| Pairs, melodic 0.25, bass fixed | 3.1 | 3.2 | 10.1 | 30.0 | 16.1 | −2.8 | 31.9 |
| Pairs, melodic 1, bass fixed | 4.7 | 4.9 | 7.1 | 19.0 | 14.5 | −2.3 | 28.6 |
| Pairs, melodic 4, bass fixed | 7.5 | 7.6 | 3.5 | 9.7 | 9.8 | 0.3 | 23.7 |
| Pairs, melodic 10⁴, bass fixed | 15.8 | 16.6 | 0.0 | 0.0 | 13.7 | −2.9 | 15.6 |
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
  step 19.0. Which point sounds right is a question for listening (D3). The end of this line is
  not equal temperament: each voice's first note has no melodic spring and is tuned just to the
  bass, so with a very large weight every voice keeps its first note's offset for the whole
  piece, and the chords end up farther from just than in equal temperament (weight 10⁴: chords
  15.8, steps 0.0, table 1's row 11; the adversarial review found this).
- **The paper's memory holds written notes together.** With it, the largest spread of one
  written note falls from 23.4 to 7.1 cents, at a cost of 1.7 cents on the chords. Its melodic
  steps stay 9.1 cents from equal-tempered, because the memory pulls melodic intervals toward
  just sizes, not toward equal-tempered ones. The paper gives no value for the memory weight,
  and its equations weight pair springs by 1/4 and memory springs by 1/2 (equations 9 and 17),
  so "memory weight 1" is this script's choice, and its memory springs use only the first just
  size of an interval. Re-solving held notes makes every measure but *last* worse here (row 6
  against row 5) and adds glides, which Sethares heard as "wavy" (above).
- **Cost.** The paper's pairs-only run made 129 solves, counting every choice of second and
  seventh sizes, in 7 to 22 ms in all over three runs [measured once, the cloud container]. Cost is not a concern for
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
| 8 equal harmonics (Adaptun's unit amplitudes) | major third | 386.3 | 1.067 | 386.3 | 1.177 |

With the page's tone and the pair weight v1 v2 that Sethares (2002) writes, the roughness of a
major or minor third keeps falling as the interval widens toward the next consonance: there is
no low point at 5:4 or 6:5 to descend into, and at the major third the equal-tempered size is
less rough than the just one (ratio below 1). The harmonics that would coincide at a just third
(the fifth of the lower note and the fourth of the upper) have amplitudes 0.089 and 0.125, too
weak against the two fundamentals a third apart. Adaptun's own setting, every amplitude one
(Sethares 2002, section 3.3), is the strongest form found here: then every interval has its
low point at the just size, and v1 v2 and min(v1, v2) are the same. The min(v1, v2) rows use a
weighting often given for Sethares's measure, which lets weak partials count more; its source
in Sethares's writing was not checked for this note. The fifth and sixth have low points at
just in every case.

**Table 3. Roughness of the chorale's chords** [measured, section 3]. For each beat, each
tuning's roughness divided by equal temperament's (median, then range), and a descent from
equal temperament. In the descent every note of one pitch class moves together, so doubled
notes stay in unison or octaves, the bass's pitch class is held, and each other class may move
±50 cents. Without that tie, exactly coinciding partials of doubled notes make a corner in the
roughness at the start, where a gradient method stops at once; the first version of the
script had that fault, and the adversarial review found it. Both minimizers (Powell, which needs no
gradient, and L-BFGS-B) stop at a nearby low point, as Sethares's step-by-step descent does;
the table gives Powell's, and L-BFGS-B's differ by at most 2 cents RMS and 3 beats.

| Tone, pair weight | Just keyboard | Tuned to bass | Paper, pairs only | Descent: pairs from just, before → after | Descent: beats within 1 cent of just |
|---|---|---|---|---|---|
| page, v1 v2 | 0.990 (0.951–1.090) | 0.981 (0.953–1.030) | 0.986 (0.951–1.009) | 10.8 → 34.3 | 10 of 48 |
| page, min(v1, v2) | 0.972 (0.924–1.131) | 0.963 (0.924–1.041) | 0.964 (0.922–0.999) | 10.8 → 14.5 | 30 of 48 |
| 8 equal harmonics (Adaptun) | 0.948 (0.892–1.087) | 0.936 (0.885–1.072) | 0.936 (0.884–0.999) | 10.8 → 8.5 | 36 of 48 |

This confirms the chorale thread's finding for the page's tone: the tunings differ in this
roughness by a few percent per chord, some just chords score rougher than equal temperament,
and the descent moves the thirds away from just (34.3 cents RMS after, the widening thirds of
table 2). With Adaptun's unit amplitudes the descent does find just on 36 of the 48 beats, so
the method works as Sethares describes when its roughness is computed for that tone, whatever
tone is then played. On the other 12 beats it stops at another low point, and the chords end
8.5 cents from just in RMS, against 2.2 for the paper's least squares. Whether a difference of
a few percent in this measure can be heard was not tested.

## What listening changed (2027-01-01)

Cho listened to the takes on a private page (linked from the pull request), each rendered with
PR #397's page code, with only the frequencies changed. Each take after 6 changed one thing in
answer to what Cho heard. Table 1b gives each take's numbers [measured, section 1b of the
printout]. *vert* is as in table 1. *>10* is the number of whole beats where some pair is more
than 10 cents from just. *oct* is the largest distance of any unison or octave from pure, at
any moment. *steps* and *s.max* are the root-mean-square and largest distances of steps of one
or two semitones from their equal-tempered size. *F max* is as in table 1.

**Table 1b. The takes Cho heard, in order.**

| Take | vert | >10 | oct | steps | s.max | F max |
|---|---|---|---|---|---|---|
| 6: melodic 4, bass fixed | 7.5 | 29 | 8.3 | 3.5 | 9.7 | 9.8 |
| 7: + beat chords ×4 | 4.7 | 9 | 10.8 | 6.4 | 18.6 | 14.4 |
| 9: + bass on a spring of 4, weak pull 0.1 on every note | 3.7 | 5 | 10.8 | 6.2 | 16.5 | 12.4 |
| 11: + leaps pulled toward just | 3.7 | 5 | 11.0 | 6.3 | 16.5 | 14.5 |
| 12: + half steps between letters toward 16:15 | 3.2 | 5 | 11.4 | 8.1 | 20.8 | 15.5 |
| 13: + unisons and octaves ×100 | 3.0 | 5 | 0.8 | 8.5 | 20.9 | 15.1 |
| 14: + every F pulled toward ET with weight 4 | 3.2 | 5 | 0.7 | 8.2 | 21.7 | 10.3 |

What Cho heard, and what each change answered:

- **Take 6** "sounds pretty good, except some chords notable beat, like the second one". In
  chord 2 (B♭ major) the D–F third was 14.7 cents narrow: the melodic springs of the soprano
  and alto, coming from chord 1, outweighed the chord. Take 7 makes intervals sounding on a
  whole beat pull 4 times as hard as those between beats, following Cho's earlier finding
  (PR #397) that clashes on the beat stand out and passing notes do not. The D–F third fell to
  5.9 cents narrow.
- **Take 7** "seems better, though there are some beating ones, like at 30 s". In bar 10 the
  upper voices had drifted about 10 cents sharp of the bass, which was fixed to equal
  temperament, so F major had a third 9 cents wide and A major over C♯ a clash of 16 cents. In
  take 9 the bass is pulled toward equal temperament by a spring of weight 4, and every note by
  one of 0.1, so all four voices can settle together (D2, option c).
- **Takes 9 and 10: "chord 2 is still problematic".** The soprano's leap A–F into chord 2
  must be a just major third, 16 cents narrower than equal temperament's, for both chords to be
  just. The melodic spring pulled it toward 400 cents. In take 11, leaps of three semitones or
  more are pulled toward their just size, since a leap of a third, fourth, or fifth is itself a
  consonant interval. Chord 2 came within 0.8 cents of just in every pair.
- **Take 11: "chord at 22 sec is bad".** The tenor's half step A–B♭ on a half beat, under a
  held D and F, needs to be 16:15 (112 cents) for B♭ major to be just. In take 12, a half step
  between two letters is pulled toward 16:15, while a half step on one letter (C–C♯) and whole
  steps still pull toward equal temperament. That chord came within 1.1 cents of just. Steps
  became less even (largest 20.8 cents from equal-tempered, against 16.5).
- **Take 12: "ok it's acceptable so we move on- 34 s one shimmers too".** Just after the fermata at
  34 s the soprano and alto share middle C, 5.8 cents apart, about one beat per second. In take
  13, unisons and octaves pull 100 times as hard as other intervals; the paper advises "a high
  weight factor to intervals with simple fractional ratios" (section 3.2). Every unison and
  octave is now within 0.8 cents of pure, and little else moved. Cho: "ok that's fixed, how
  about chord at 30 s".
- **Take 13, 30 s.** The chord is G, B, and D over a held F (bar 10, beat 3), a dominant
  seventh, whose six intervals cannot all be 5-limit just; three pairs stay 7 to 11 cents off.
  A trial with the 4:5:6:7 sizes of the harmonic seventh for dominant sevenths did not reach
  them (still 11.2 cents off), because the seventh is the held bass, which would have to fall
  about 30 cents against the bass and melodic springs; it was not kept. Cho accepted leaving
  it ("alright fine, let's move on"), so take 13's settings stand.
- **Take 13 on the page: "in my hearing, bad chords: bar 7 beat 1, bar 8 beat 4, bar 9 beat
  3"** (bars as printed on the page's score). The last is the same seventh chord. The first
  two measured close to just: bar 7, beat 1 (D minor, at 21.9 s) has every pair within 1 cent
  of just, and bar 8, beat 4, within 5.4. What they share is the keynote: their Fs are 15.1
  and 13.7 cents above equal temperament, the two sharpest Fs in the piece. A just D minor
  chord whose D is held near equal temperament puts its F a syntonic comma's worth above where
  the F major chords put it. That the Fs were what Cho heard is a guess, tested only by
  listening: take 14 adds a spring of weight 4 on every F toward equal temperament, bringing
  those Fs to 10.3 and 8.8 cents and moving the two chords to 3.2 and 7.2 cents from just; a
  weight of 16 (Fs at 5.4 and 4.3, chords 5.7 and 9.2 from just) was rendered beside it. Cho:
  "pull 4 seems better". This is the pull on "someone [who] has the tonic" in Cho's first
  description, given to the pitch class instead of to one voice.

Limits: these settings were tuned by ear on one chorale, in one tone, by one listener. The 5
beats still more than 10 cents from just are four seventh chords and one diminished chord,
which no 5-limit tuning can make just in every pair.

## Options

**O1. Least squares, chord by chord** (recommended). One linear solve per moment, with springs
chosen to match what Cho described. Its behavior is predictable: each spring has a target in
cents that a reader can check, and when the targets agree (a major triad) and the key is held
by fixing the bass rather than by a weak spring on every note, the solve returns them
exactly. It needs note spelling for the just sizes. Its limits: squared error spreads a
conflict over every interval instead of letting one give way, and the weights are a choice,
not a measurement.

**O2. Roughness descent** (Sethares). Its best form: roughness computed with unit amplitudes,
as Adaptun does, with doubled notes tied. It needs no table of just sizes, and it works for
inharmonic tones, where just ratios do not apply (Sethares 2002, section 6). Table 3 shows it
reaching just on 36 of 48 beats in that form. Against it: computed for the page's own tone it
moves the thirds away from just; on a quarter of the beats it stops at another low point, so
the answer depends on the start; it has no term for melodic steps, and holds the key only
through an unheard context; and it costs a numerical optimization per chord: the whole
printout, most of it these descents, takes about 8 s on the cloud container,
against tens of milliseconds for O1's solves (timed once with the shell's `time`).

**O3. Both**: least squares to tune, roughness as a measure reported beside it. Table 3 shows
that the measure barely separates the tunings for this tone, so it would add a number that
does not help choose one. Not recommended now.

## Decisions

- **D1. Method.** Accepted 2027-01-01: O1, least squares chord by chord, written from Stange, Wick &
  Hinrichsen (2018). O2 is not built, for the reasons under O2; a roughness measure can be a
  separate proposal if it is wanted on its own.
  *What came of it (2027-01-01):* built as recommended: the least squares is written from
  the paper in `src/sonore/core/tuning.py`, and no roughness code was added.
- **D2. Which springs, and how the key is held.** (a) The paper's: all pairs, a memory of past
  notes over 3 s, and a weak spring on every note toward equal temperament (table 1, row 5).
  (b) All pairs, a melodic spring per voice toward the equal-tempered step, and the bass fixed
  to equal temperament (rows 7 to 11), as Cho described singers and string players working.
  (c) As (b), with the bass held by a strong spring instead of fixed and a weak spring on
  every note, so the bass can bend a little (row 12). Recommended, changed after listening: (c),
  with the bass spring's weight 4 and the pull on every note 0.1, as in takes 9 to 13. Fixing
  the bass let the upper voices drift against it in bar 10 (take 7). The anchored voice is an
  argument, the lowest voice by default, so a piece can be anchored on the voice that holds the
  tonic instead, as Cho mentioned.
  The paper's memory is left out because its melodic pull is toward just steps, the opposite of
  what Cho asked for, and (b) holds the key without it.
  *What came of it (2027-01-01):* the keynote spring of take 14 was added after Cho heard the
  page: `keynote=` names the key's pitch class (no pull when it is not given, since a score
  does not say its key) and `keynote_weight=4.0` is its weight.
  *What came of it (2027-01-01):* built as (c): `anchor_weight=4.0` on the anchored voice
  and a fixed pull of 0.1 on every new note, which is not an argument (D6 lists none for it).
  The anchored voice defaults to the one whose notes are lowest on average rather than to a
  voice named "bass", so parts with other names work without an argument.
- **D3. Weights and melodic targets.** Recommended, from listening (take 13): melodic springs
  of weight 4, pair springs on a whole beat weighted 4 times those between beats, unisons and
  octaves weighted 100 times, and melodic targets as follows: steps of one or two semitones and
  half steps on one letter pull toward equal-tempered sizes, and leaps of a third or more and
  half steps between two letters pull toward just sizes. Each weight is an argument. The first
  recommendation, melodic weight 1 with no other weighting, is replaced: Cho preferred weight 4
  (take 6 over take 5), and the other settings each answered a chord Cho heard.
  *What came of it (2027-01-01):* built as recommended (`melodic=4.0`, `beat_weight=4.0`,
  `octave_weight=100.0`); the rule for melodic targets is fixed, not an argument.
- **D4. Notes held while others move.** Recommended: a held note keeps its pitch, and only new
  notes are solved, as PR #397's rule does. Re-solving held notes made every measure in table 1
  but the last chord's mean worse and makes held notes glide, the "wavy" sound Sethares reports.
  *What came of it (2027-01-01):* built as recommended.
- **D5. Just sizes.** Recommended: spelled 5-limit intervals, the table PR #397 uses, with the
  two alternatives of the paper's Table 3 that the chorale needs (major second 9:8 or 10:9,
  minor seventh 9:5 or 16:9) chosen per moment by the lowest total, and a `ratios=` argument to
  replace or extend the table, for example with the 7:4 seventh that barbershop singers are
  known for (not measured here). Spelling replaces the paper's table of alternatives for the
  semitone: C–C♯ is 25:24 and C–D♭ 16:15 because the letters say which. The paper's example of
  a chord that cannot be just, C–E–G♯ (section 3.1, using 8:5 for 8 semitones), is exactly just
  when spelled, because C–G♯ is then 25:16 = (5:4)². The prototype, run by hand on that chord
  with the paper's weak spring, returns two major thirds of 386.36 cents, 0.05 cents wider than
  5:4: the weak spring on every note pulls each λ slightly toward zero, so every interval moves
  a little toward its equal-tempered size, in the paper's formulation as here. With the bass
  fixed instead (D2 b), no spring pulls against a chord that can be just. With the
  recommended settings (D2 c, D3), a C major chord C3–E4–G4 on a beat comes out 0.20 cents wide
  in its third and 0.07 in its fifth (checked by hand in the prototype), because the pull of 0.1
  on every note acts as the paper's weak spring does.
  *What came of it (2027-01-01):* built as recommended; the table is public as
  `so.JUST_RATIOS`, and `ratios=` takes one ratio or a sequence of alternatives per key.
  After take 14 it also takes `keynote=None` and `keynote_weight=4.0` (D2).
- **D6. Where it lives and what it looks like.** Recommended: a function in a new module
  `src/sonore/core/tuning.py`, beside the note helpers of `core/utils.py`, exported as
  `so.adaptive_tuning(parts, *, a4=440.0, anchor="bass", anchor_weight=4.0, melodic=4.0,
  beat_weight=4.0, octave_weight=100.0, ratios=None)`. `parts`
  maps a voice name to a list of (note name, length in beats), the shape the page's
  `read_voice` produces without its fermata flag; the result maps each voice to a NumPy array
  of frequencies in Hz, one per note. It needs no tempo, because without the paper's memory
  only the order of onsets matters. "On the beat" means a whole number of beats from the first
  note, which fits the chorale's one-beat pickup; a piece that starts on a part of a beat would
  need an offset argument. A `Score` class is not proposed: one function with plain
  inputs serves the page, and a class can come if a second use needs one.
  *What came of it (2027-01-01):* built, except that the anchor defaults to the lowest voice
  (D2). Onsets are added as fractions, so "on the beat" is exact for lengths such as 1/3.
- **D7. Tests and checker.** Recommended tests: a major triad comes out exactly just; the bass
  stays exactly on equal temperament; with a very large melodic weight every melodic step is
  equal-tempered (not equal temperament overall, since each voice keeps its first note's
  offset);
  a minor seventh takes 16:9 or 9:5 as the lower total says. Recommended checker:
  `tools/check_adaptive_tuning_claims.py`, which minimizes the same sum of springs with a
  general-purpose minimizer instead of the linear solve, shares no code with the library, and
  compares every note's frequency on the chorale; it also reprints table 1's recommended row.
  *What came of it (2027-01-01):* `tests/core/test_tuning.py` and the checker are built.
  The major triad is tested to within 0.25 cents of just, not exactly, because of the pull of
  0.1 on every note (D5). Because the bass is on a spring (D2 c), the test that it stays on equal temperament
  uses a very large `anchor_weight`; the test of the minor seventh checks that the result
  equals the result with one of its two sizes alone. The checker agrees with the library on
  all 221 notes of the chorale within 2e-6 cents, reprints the C major chord's 0.20 and 0.07
  cents (D5), and reprints table 1b's row for take 13 from the library's frequencies.
- **D8. On the Tuning page.** Recommended: after PR #397 merges, a sixth menu choice for the
  chorale, "just, with the voices tuned together" or a name Cho prefers, in a separate PR with
  the page's usual colored chords and "Listen for" text. Before that, Cho listens to the
  samples in this note's pull request and answers D3.
  *What came of it (2027-01-01):* built after PR #397 merged, as "just, with the voices tuned
  together", in a pull request after this one. The page's usual rule, a pair with an outer
  voice more than 16 cents from its equal-tempered size, would have colored 3 of its chords,
  each with a pair within 1.3 cents of just, and none of the chords that beat. For this choice
  alone the page colors instead the chords on a beat with such a pair more than 10 cents from
  just: 5 chords (four dominant sevenths and B–D–F), while no other chord on a beat has one
  more than 7.7 cents from just (take 14). The other choices keep the rule Cho set by ear.
  `tools/check_chorale_claims.py` checks both rules. The section's heading became "Tuning a
  Bach chorale", and the old anchor forwards to it.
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
