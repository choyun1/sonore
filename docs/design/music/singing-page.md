# The singing voice: a gallery page for singers and voice students

Status: **D1 to D8 accepted by Cho on 2027-01-02, as recommended below, including the section
changes made after reading Practical Vocal Acoustics.** No page yet.
Ticket: [#413](https://github.com/choyun1/sonore/issues/413). The
voice the page would use was chosen by Cho by ear on 2027-01-01, over nine rounds of test
sounds on a private listening page (see "The voice Cho chose"). Every number about real singers
and the synthetic voice comes from `tools/measure_singing.py`, which reads a local copy of
VocalSet; numbers about where harmonics cross formants are arithmetic shown in the text. Written
with AI assistance (Claude), to the rule in philosophy.md, "Writing: every claim says what it
means". Which take sounded better is Cho's judgment by ear, not a listening test.

## In short

**The problem.** The gallery has almost nothing on singing: a few sung vowels inside the
Fusion, Timbre, and phase-vocoder pages. Cho wants the gallery to be useful to voice students
and speech-language pathology students (project note, 2027-01-01), and asked for a singer page
in the Music group that leans on the work of Ken Bozeman, Ian Howell, and Ingo Titze. The risk
is the one the organ and piano tones ran into: if the voice does not sound like singing, a
singer will not trust the page.

**What is proposed.** A page, "The singing voice", in the Music group, with five sections, each
answering a question singers already ask, and each built from sonore's Klatt synthesizer with
its Liljencrants-Fant source, so that one thing can change while everything else stays put
(D1 to D3). The voice is the one Cho chose by ear. Measured against six trained singers in
VocalSet, its vibrato rate and width and its 2 to 4 kHz peak lie inside their range, but from
5 to 8 kHz it is 77 to 132 dB weaker than theirs (table 2). Part of that is the synthesizer's
unit-gain resonators in series, and part is not yet accounted for: seventeen added resonators
above F5 still leave it 9 to 52 dB short. The cause is in the synthesizer, and
`docs/design/sources/klatt-higher-poles.md` proposes the fix (D4). Short clips of the real singers, credited, would sit beside the synthetic ones
where a comparison helps (D5).

## Terms

- **Formant, F1, F2, ...** A resonance of the vocal tract, numbered from the lowest; its
  frequency is written fF1 or just F1 here, in Hz.
- **Harmonic, H1, H2, ...** The components of a sung tone, at whole multiples of the sung
  pitch f0: H1 = f0, H2 = 2 f0, and so on.
- **Cent.** One hundredth of an equal-tempered semitone.
- **Vibrato rate and extent.** The number of pitch wobbles per second (Hz), and half the swing
  from the lowest to the highest pitch of one wobble, in cents ("±80 cents").
- **Singer's formant.** A peak in a classical singer's spectrum near 2.5 to 3.5 kHz, made by
  F3, F4, and F5 lying close together (Sundberg, 1995).
- **Acoustic registers** (Bozeman's term). Ranges of pitch with a similar color because of
  where the harmonics fall against F1: open timbre when F1 lies above H2, close timbre when F1
  lies between H1 and H2, and whoop timbre when H1 meets F1 (Bozeman, 2018 handout; 2013,
  pp. 21-24).
- **Turning over, or closing.** The change in color as H2 rises above F1, which Bozeman calls
  "the primary acoustic registration event of male voices" (2013, p. 23).
- **Breathy, flow, and pressed phonation.** Bozeman's three modes of phonation (2013,
  pp. 5-6): breathy has too much airflow, a steep fall of the upper harmonics, and often breath
  noise; pressed has too much glottal resistance and strong upper harmonics; flow is the
  balance between them, with a fall he puts at "about twelve decibels per octave".
- **Onset.** How a sung note begins: breathy (breath noise first), balanced (voice and breath
  together), or hard (the voice switching on at once, as after a glottal stop).
- **Rd.** Fant's single shape parameter of the LF glottal pulse, from pressed (0.3) to lax
  (2.7); see `docs/design/sources/glottal-source.md`.
- **Third-octave band level.** Power summed over a band one third of an octave wide, in dB.

## The voice Cho chose

The listening page went through nine rounds on 2027-01-01. What Cho changed, in order:

1. The phrase is G3 A3 B3 C4 D4 B3 G3 ("use C♯ instead of D on the way down, and move
   everything down a whole tone"), with every moving note 0.55 s long ("the top note is held
   a bit too long") and the last note 1.6 s.
2. The onset is balanced with a small scoop (take 4c): voice and breath noise rise together
   over 60 ms, and the pitch starts 50 cents flat and reaches the note in about 100 ms. The
   first round had an unplanned breathy onset: the breath noise was on at full level while the
   voice faded in, so for about 15 ms each note began with an "h". Cho heard "something about
   the onset doesn't sound right" before the cause was found.
3. The vibrato narrows to nothing over the last 0.2 s of the phrase, while the level falls over
   0.3 s (takes 7d and 7f, judged dry because "hard to tell with reverb").
4. After the comparison with VocalSet (table 1), the vibrato widened from ±50 to ±80 cents and
   the singer's formant grew (Rd 0.5, F3 to F5 bandwidths 60, 70, and 90 Hz): take 8b, "sounds
   good".
5. The room, when one is used, is `so.synth_ir(0.7, fs, drr_db=8)`: 0.82 to 0.83 s between
   500 and 1000 Hz (from `so.band_rt60s(0.7, freqs)`), with the direct sound 8 dB above the reverberation. The first hall had no direct
   sound at all (`synth_ir` without `drr_db` returns the tail alone), which Cho heard as
   "watery, too far away".

The vibrato is 5.5 Hz with rate and extent each wandering by about 8%, and it grows in over its
first 0.2 s. Breath noise follows the voice 24 dB below it. F1 and F2 are 600 and 1000 Hz, F3
to F5 are 2500, 2700, and 2950 Hz. These are hand-set estimates for a dark "ah", not values
fitted to a singer.

What came of it (2027-01-02): two more rounds changed the voice the page uses. Round 10 rebuilt
the voice with `klatt_synthesize(higher_resonances=True)` (klatt-higher-poles.md) in four
versions; Cho said "all 4 could be fine, just different voice sounds", and the page uses 10d:
F3 to F5 at 2500, 3000, and 3500 Hz with bandwidths 100, 120, and 150 Hz, and Rd 0.3. Measured
as in table 1, its strongest band from 2 to 4 kHz is 14.5 dB below its strongest below 1.5 kHz,
at the soft edge of the singers' 6 to 14.4 dB. Round 11 made the way down mirror the way up,
G3 A3 B3 C4 D4 C4 B3 A3 G3, on Cho's ask; Cho: "Yes that works".

What came of it (2027-01-02, later): after seeing the built page, Cho asked for a section on
upper and lower voices. It sits after "Turning over" and sings the phrase at two pitches (G3 and
a fifth higher) with two tract lengths (17.5 and 14.6 cm, formants scaled by their ratio), so
that pitch and tract length can be heard apart. It has not had a listening round before going on
the page.

What came of it (2027-01-02, round 12): Cho heard the 0.3 s fade at the end of each line as a
bit long. Of fades over 0.3, 0.15, and 0.08 s on the baritone's scale, Cho chose 0.15 s ("12b
seems best"), and every synthetic sound on the page now ends that way.

What came of it (2027-01-02, page rebuilt around the chart demos): Cho found that the vowel chart
with the four voice types covered much of what other sections showed. Cho chose to center the
page on those demos, so the "ee" and "oo" on C4, C5, and C6 (and its picture of harmonics against
each vowel's resonances), the phrase at two pitches with two tract lengths, the three demos of
Bozeman's strategies after the turn, and the recorded baritone's scale were cut, with their points
kept as text. Vibrato and phonation each became one demo with a menu, and the one-note demo now
offers three notes and five vowels. The page has eight demos.

What came of it (2027-01-02, second pass): Cho asked what the dry-versus-room comparison was for,
found the orchestra demo too long with unpleasantly loud noise, found the chart of where H1 and H2
cross F1 confusing, and saw the table of turning notes as numbers no one would read. The voice is
now played dry only; the chart and table are gone, since the scales show the crossings; the
section on vowels losing their identity became the paragraph after the scales, with the two
recorded singers; and the orchestra demo plays only the rising half of the phrase, as a menu of the
two voices, 6 dB softer than the rest of the page, with the orchestra still 6 dB above the voice.
The page has seven demos.

## How it compares with trained singers

VocalSet (Wilkins, Seetharaman, Wahl & Pardo, 2018) has 20 trained singers, CC BY 4.0. The
project holds six of them, chosen by the instrument-tones work: men 4 and 8 (listed as basses,
man 4 with a question mark), man 6 (baritone), woman 4 (soprano), and women 5 and 8
(mezzo-sopranos).

**Table 1. Vibrato.** From an F0 track (`so.f0_track`, 5 ms hop). Pitch in cents minus its
0.4 s running mean; rate from the upward zero crossings, extent as half the median
peak-to-trough swing. The measure is biased, and the script prints by how much on ideal pitch
contours set to ±80 cents [check: `tools/measure_singing.py`, calibration]. On one held note
the rate reads exactly and the extent reads ±87, ±72, and ±71 cents at 4.5, 5.5, and 6.5 Hz,
because the running mean passes part of a slow wobble. On notes changing every 0.5 s the
running mean cannot follow the steps: a scale reads rates up to 0.6 Hz off and extents of ±87
to ±98, and an arpeggio reads rates 1.1 to 2.4 Hz low and extents of ±142 to ±197. So the held
tones are the reference below; the scale and arpeggio columns are kept only to show the bias on
real voices (arpeggios read slower and wider than scales for every woman). Forte long tones
held without vibrato read as tracker jitter, a fast rate and a few cents, so runs under 20
cents are left out; man 6 held almost all of his straight.

| Singer | Held forte tones (runs) | Scales | Arpeggios |
|---|---|---|---|
| man 4 | 4.96 Hz, ±79 cents (15) | 5.31 Hz, ±74 | 4.95 Hz, ±84 |
| man 6 | 6.60 Hz, ±46 cents (2) | 6.21 Hz, ±73 | 5.86 Hz, ±73 |
| man 8 | 4.95 Hz, ±48 cents (12) | 4.51 Hz, ±68 | 4.61 Hz, ±71 |
| woman 4 | 6.19 Hz, ±74 cents (15) | 6.23 Hz, ±91 | 4.77 Hz, ±104 |
| woman 5 | 5.26 Hz, ±98 cents (15) | 6.07 Hz, ±87 | 5.06 Hz, ±115 |
| woman 8 | 5.41 Hz, ±66 cents (15) | 5.42 Hz, ±76 | 5.00 Hz, ±97 |

The synthetic voice is set to 5.5 Hz and ±80 cents, each wandering by about 8%; through its
phrase the same measure reads 5.14 Hz and ±83 cents, the stepping-note bias again. Compared on
held tones, its rate lies inside the singers' 4.96 to 6.60 Hz and its extent inside their ±46
to ±98 cents, toward the wide end for a man: two of the three men held narrower vibratos (±46,
±48) and one about the same (±79). The take-8b widening from ±50 to ±80 was chosen after the
first version of this table, which pooled scales and arpeggios and so over-read the singers'
extents. Cho chose 8b by ear, and section 4's demonstration spans ±40 to ±100 cents anyway.

**Table 2. Spectrum.** Long-term spectrum of one forte long tone on "a" per singer, over frames
within 20 dB of the loudest, in third-octave bands relative to the strongest band below 1.5 kHz.
One tone per singer, so these are rough. [check: `tools/measure_singing.py`]

| Singer | Strongest band 2–4 kHz | 5 kHz | 6.3 kHz | 8 kHz |
|---|---|---|---|---|
| man 4 | −13.5 dB | −37 | −30 | −32 |
| man 6 | −8.6 dB | −41 | −43 | −41 |
| man 8 | −6.0 dB | −41 | −34 | −33 |
| woman 4 | −10.4 dB | −32 | −32 | −39 |
| woman 5 | −14.4 dB | −31 | −26 | −27 |
| woman 8 | −13.3 dB | −35 | −30 | −31 |
| synthetic (8b) | −14.3 dB | −118 | −144 | −159 |

What this shows: the 2 to 4 kHz peak is inside the singers' range, and from 5 to 8 kHz the
synthetic voice has almost nothing: 77 to 87 dB below the singers at 5 kHz, 101 to 118 dB at
6.3 kHz, and 118 to 132 dB at 8 kHz. Part of the cause [proof]: each of Klatt's resonators has
unit gain at 0 Hz and falls 12 dB per octave well above its own frequency, so the cascade falls
steeply at high frequencies. Most of that fall comes from F1 and F2, which a real vocal tract
also has (the adversarial review computed −63.5 dB at 5 kHz from F1 and F2 against −21.6 dB
from F3 to F5). A real tract also has resonances above F5, each of which lifts the spectrum
below and around it; the cascade has none. Adding them does not close the gap (D4), so
something else, such as the source's own spectral slope, contributes and has not been
measured. Nobody has listened for this gap except as part of the whole voice, which Cho found
acceptable in 8b; it would show most on the brightest sounds (pressed onsets, high soprano
notes, the ring in section 3).

## Decisions

**D1. Where and what.** A page "The singing voice" in the Music group, after Timbre. Options:
(a) its own page; (b) sections added to the Voices pages, which are about speech. Recommended:
(a), because the questions and the audience differ; the page links to "What is a voice?" and
the source-filter page for the physics rather than repeating it.

**D2. Sections.** Recommended, in this order, each opening with a sound and a plain question:

1. *Why do vowels lose their identity on high notes?* One vowel, formants held still, sung up
   a scale: at low pitches many harmonics outline F1 and F2; as the pitch rises they spread
   apart and the vowel drifts (Bozeman's "passive vowel modification"). A spectrum with the
   harmonics and the fixed formant curve under each note. The instrument-tones work
   (issue #388) found a real case: on VocalSet's "oo", Cho heard the bass on C3 clearly as "oo"
   but the soprano on C5 (523 Hz) as ambiguous, in the recording itself. That thread's
   explanation is that C5 lies above the vowel's first resonance, which this note has not
   measured. The section would play the recorded, the rebuilt, and the rule-built voice side
   by side, using the same singers and takes as that work.
2. *What is "turning over"?* Bozeman's acoustic registers on a baritone "ah" with F1 = 600 Hz:
   H2 meets F1 at f0 = 300 Hz (about D4), so a scale from A3 to F4 crosses it. Three versions:
   F1 held still (the passive turn), F1 following H2 upward (what Bozeman calls yell), and F1
   raised by opening the vowel so that it stays between H1 and H2, which Bozeman says trained
   men tend to prefer (2013, pp. 27-29). An earlier draft had F1 lowered before the crossing
   as a male "cover"; Bozeman describes lowering F1 as the strategy of treble voices, which
   reach whoop timbre sooner (p. 28), so it moves to the treble case. Then the treble case: the
   soprano on A5 whose F1 rises to meet H1 (whoop timbre, which Bozeman calls F1/H1 tracking by
   vowel opening, pp. 30-36; round-1 take 2, about 5 dB louder after F1 moves, a number from the test-sound
   script in the project notes that the page's own checker would measure again).
3. *How does a singer carry over an orchestra?* The baritone with and without the singer's
   formant, alone and against noise shaped like an orchestra's long-term spectrum (see D6).
   Bozeman calls the cluster "most characteristic of male voices", and of women only below
   about D5, above which the strong fundamental carries the voice instead (2013, p. 17 and
   p. 32), so the section uses the baritone and says so.
4. *What makes a vibrato sound right?* Rate and extent changed one at a time around the
   chosen 5.5 Hz and ±80 cents, with table 1's singers as the reference, and a straight tone
   for contrast. Bozeman writes that a synthesizer's uniform vibrato cycles make the pitch
   wobble "more apparent and distracting than in a real voice", where small cycle-to-cycle
   variation helps a "singleness of pitch" (2013, p. 97, about the Madde synthesizer). The
   chosen voice already varies its rate by about 8%; the section would add a perfectly regular
   vibrato beside it, and a VocalSet singer (D5), so a listener can compare the three. That
   the variation is what makes the difference is Bozeman's account, not something measured
   here.
5. *Breathy, flow, and pressed.* The three onsets Cho has heard (takes 4a, 4c, 4d), then
   the same vowel held with Rd from pressed to lax and breath noise from none to strong, named
   with Bozeman's three modes of phonation (see Terms).

The page would also say once what its synthesizer cannot do. Its source and its vocal tract
do not affect each other: the formants only filter the pulses and never change them. In a real
voice they interact, and Bozeman lists the same limit for the Madde synthesizer, which can
therefore model pressed phonation only in part (2013, p. 97). So the page's yell and whoop
demonstrations reproduce where the harmonics fall against F1, and not the changes in the
glottal pulse that Bozeman ties to them: mode one and pressing in the yell, mode two and flow
in the whoop (pp. 22-24).

The coordinator's first draft of these questions came from general knowledge. Sections 1, 2,
3, 4, and 5 now follow Bozeman's 2018 handout and the pages of *Practical Vocal Acoustics* that
were read (see References); reading notes with page numbers are in the project notes
(`notes/singing-voice/sources/bozeman-pva-ch5-notes.md`). Bozeman's accounts are teaching
descriptions. Where the page gives a number, such as the pitch at which a vowel turns over,
the number comes from the page's own script, and Bozeman's chart of F1 by voice type (p. 125),
which he calls deliberately approximate (p. 124), is cited only as his chart. Titze's and Howell's own writing has not been
read; the page cites only what has been.

**D3. How the sounds are made.** Options: (a) every demonstration synthesized, as above;
(b) demonstrations cut from VocalSet recordings; (c) VocalSet recordings changed by sonore's
source-filter resynthesis (`so.source_filter_synthesize`). Recommended: (a). Each section
changes one thing while the rest stays fixed, which only synthesis guarantees; (c) is the
strongest alternative, since it keeps a real voice, but moving one formant in a resynthesized
voice also moves whatever the envelope estimate got wrong, and Cho's listening has only
checked the synthetic voice.

**D4. The missing energy above 4 kHz.** Cho chose on 2027-01-01 to find the cause before the
page is built (ticket #415). The cause is in the synthesizer: its five resonators, run at
44.1 kHz instead of Klatt's 10 kHz, lose the effect of the vocal tract's resonances above F5.
`docs/design/sources/klatt-higher-poles.md` proposes an option of `klatt_synthesize` that adds
them. This page would use it, with F3 to F5 set again, since the added resonances also raise the
2 to 4 kHz peak. What the first draft measured for adding resonances by hand is kept in
`tools/measure_singing.py`, rows "+4 poles" and "+17 poles".

**D5. Real singers on the page.** Options: (a) none; (b) one short credited VocalSet clip per
section where it helps (the "oo" on C3 and C5 in section 1, a scale through the passaggio in
section 2, a straight and a vibrato tone in section 4). The instrument-tones work found that
these singers scoop into notes by up to 166 cents and swell for up to 1.2 s before settling; a
clip would be cut where the page needs it, and the page would say where. Recommended: (b). CC BY 4.0 allows it with credit; the clips are
small; and a reader can hear what the synthetic voice leaves out.

**D6. The orchestra in section 3.** Options: (a) noise shaped to a published orchestra
long-term spectrum (Sundberg's figures; not yet read); (b) noise shaped to the long-term
spectrum of a public-domain orchestral recording, measured by a script in `tools/`; (c) a
short public-domain orchestral excerpt itself. Recommended: (b), because the shape is then
measured and reproducible without copying a figure, and noise keeps the demonstration about
the spectrum rather than the music.

**D7. Room.** Demonstrations dry, as Cho judged the ending; the one full phrase at the top of
the page also in the 0.8 s room (`so.synth_ir(0.7, fs, drr_db=8)`).

**D8. Math.** Per the plan Cho agreed for math-heavy pages (project note, 2027-01-01): each
section opens with a sound and plain words; the one formula a section needs (harmonic k at
k·f0; the crossing pitch f0 = F1/2; vibrato as f0(t) = f̄ · 2^(E sin(2π r t)/1200)) is said in
words first, and longer derivations fold under "Show mathematical detail".

## Adversarial review (2027-01-01)

One fresh Claude agent, given only this note, its script, the data, the synthesizer's code, and
the cited sources, tried to break it. This is still Claude checking Claude. It reproduced every
number in tables 1 and 2, confirmed the voice types against VocalSet's readme, the quotations
of Bozeman's registers, the H2 = F1 arithmetic (600/2 = 300 Hz, 36 cents above D4), and the
room's RT60. It raised nine points; all were fixed:

1. The vibrato measure is biased by note changes, and the first draft called the bias a fixed
   7% reading error. Fixed: the script now prints a calibration on ideal contours, reports
   scales and arpeggios apart, and adds held forte tones, which table 1 now uses as the
   reference.
2. The extent reading depends on the rate even on a held note (±87 at 4.5 Hz to ±71 at 6.5 Hz
   for a set ±80). Fixed: stated with table 1.
3. The first draft said the synthetic extent was "in the men's range" when it was above all
   three. Fixed by the held-tone comparison, which puts it toward the wide end for a man.
4. The first draft blamed the missing energy above 4 kHz on the fall above F5 and recommended a
   higher-pole correction. The review showed most of the cascade's fall comes from F1 and F2,
   and that seventeen added poles still leave a gap. Fixed: the cause is now called partly
   unexplained, the seventeen-pole test is in the script, and D4 recommends building the page
   with the limit stated and a separate ticket.
5. The argument against added poles (they lift the ring) applies to a correction too. Fixed in
   D4.
6. The gap sizes were understated. Fixed from the script's output.
7. `synth_ir` was written without its required `fs`. Fixed.
8. The soprano's "+4.8 dB" and the room's RT60 did not come from this note's script. Fixed: the
   first is now marked as coming from the test-sound script, the second names `band_rt60s`.
9. The vibrato measure reads straight tones as fast, tiny wobbles. Fixed: held runs under 20
   cents are left out, and section 4 will not reuse the measure on mixed material.

## References

- Bozeman, K. (2018). The essentials of acoustic voice pedagogy: an update. NATS national
  conference handout. Read in full (8 slides).
- Bozeman, K. (2013). *Practical Vocal Acoustics: Pedagogic Applications for Teachers and
  Singers*. Pendragon (Vox Musicae 9). Read from Cho's photos of pages 5-7, 17, 20-36, 97,
  and 124-127 (2027-01-02); other chapters not read.
- Fant, G. (1995). The LF-model revisited. STL-QPSR 36(2-3), 119-156. Read for the glottal
  source (glottal-source.md).
- Klatt, D. H. (1980). Software for a cascade/parallel formant synthesizer. JASA 67(3),
  971-995. Read for the Klatt design (klatt.md).
- Sundberg, J. (1995). The singer's formant revisited. STL-QPSR 36(2-3), 83-96. Text read for
  the F3 to F5 cluster (F5 − F3 about 1 kHz) and its speech-like comparison values.
- Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B. (2018). VocalSet: a singing voice
  dataset. ISMIR. Data, Zenodo 1442513, CC BY 4.0.
