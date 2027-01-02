# Instrument tones rebuilt from recorded notes

Status: **D1 to D11 accepted by Cho on 2027-01-01, as recommended.** Ticket:
[#388](https://github.com/choyun1/sonore/issues/388). No library or gallery code has changed yet.
A prototype (about 250 lines of NumPy on top of `so.partial_tracks`, `so.f0_track`,
`so.synth_ir` and `so.Sound`, kept in the project's notes, not in this repository) made four
rounds of listening examples, and Cho's verdicts on them are recorded under "What listening
changed". Every number under "Claims" is printed by `tools/check_instrument_tone_claims.py`,
which measures the recordings and the prototype's output with its own heterodyne analysis
and shares no analysis code with the prototype. AI-assisted (Claude), written to the rule in
philosophy.md, "Writing: every claim says what it means". Which rebuilt notes sound better is
Cho's judgment by ear on 2027-01-01, not a listening test. One adversarial review has been
made and answered (see the section of that name).

## In short

**The problem.** The Tuning page plays every note as eight harmonics with amplitudes falling
as 1/n^1.5. Cho, an organist, finds that it "is still not doing it" as an instrument: it is
the same steady tone on every note and in every voice. Two additive piano sketches made for
the Timbre page were "still no good" either. The organ page has no stop sounds at all,
because the spectra of flute and reed stops are unsourced (#329), and the classic
demonstrations 28 and 29 (#328) want real instruments. Playing the recordings themselves
does not work for tuning demonstrations, because a recorded note is at the pitch it was
played at, and retuning a recording by resampling also moves its formants and changes its
length.

**What is proposed.** Measure recorded single notes once, with `so.partial_tracks`, into
each harmonic's amplitude over time, the pitch contour as a ratio to the note's median pitch,
and the noise left over. Then build each note of a score from those measurements at exactly
the frequency the tuning asks for, with the recorded vibrato and level changes kept ("as
played"). The sources are three freely licensed sets: an organ with every pipe sampled
(Piteå School of Music, CC BY-SA 2.5), the IRCAM single notes in TinySOL for strings and
winds (CC BY 4.0), and VocalSet for singers (CC BY 4.0) (D1). Voices keep their formants
when moved in pitch (D6); a singer's scoop and swell at the start are skipped (D7); missing
readings are filled and the contours smoothed at 20 Hz (D8); parts are matched in level
before mixing (D9); a room of about 1 s is added (D10). D4 is the one choice that changes
what sonore is: whether rebuilding a note from its harmonics becomes a public part of the
library (recommended) or stays as gallery code.

## Terms

- **Harmonic.** A sinusoid at a whole-number multiple k of a note's fundamental frequency f0;
  harmonic 1 is the fundamental.
- **Partial track.** What `so.partial_tracks` returns: sinusoids followed through time as
  lists of (time, frequency, amplitude, phase) breakpoints, one every hop (5 ms here).
- **Analysis and resynthesis.** Measuring a recorded sound into parameters (here harmonic
  amplitudes, a pitch contour and a noise spectrum) and building a new sound from them. The
  new sound can differ from the recording in a chosen way (here its pitch) and keep the rest.
- **Rebuilt note.** A note built by this method. "As played" keeps every change over time
  that was measured: the pitch contour (vibrato and drift) and each harmonic's level.
  "Steady" keeps the recorded attack and then holds each harmonic at its median level with no
  pitch change.
- **Pitch contour.** The note's fundamental frequency over time divided by its median, so it
  can be multiplied onto any new center frequency.
- **Residual, noise.** The recording minus its harmonics played back with their measured
  phases: an organ's wind noise, a bow's scrape, a singer's breath. It is stored as a power
  spectrum and a level over time and played as shaped random noise.
- **Spectral envelope.** The curve through the levels of a note's harmonics plotted against
  frequency. For a voice, its peaks are the formants (resonances of the vocal tract), which
  stay at the same frequencies when the singer changes pitch.
- **Cent.** One hundredth of an equal-tempered semitone; an interval of frequency ratio r is
  1200 log2(r) cents. ET is equal temperament with A4 = 440 Hz.
- **Heterodyne analysis.** The checker's measure of one harmonic: multiply the recording by
  exp(−2πi k f0 t), which moves harmonic k to 0 Hz, and average over four periods. Twice the
  magnitude is the harmonic's amplitude, and the phase's slope its offset from k f0 (Moorer,
  1977; the method Grey, 1977, used for his timbre studies).
- **RT60.** The time a room's sound takes to fall by 60 dB, measured here from the slope
  between −20 and −40 dB of the backward-integrated impulse response, filtered to
  500–1000 Hz.
- **DRR.** Direct-to-reverberant ratio, the level of the direct sound over the level of the
  reverberation, in dB (the `drr_db` argument of `so.synth_ir`).

## Sources and licenses

| Instruments | Set | License | What it holds |
|---|---|---|---|
| Organ | Lars Palo's sample set of the Piteå School of Music organ (Grönlunds, 1989) | CC BY-SA 2.5 | every pipe of 35 stops, 44.1 kHz stereo, WavPack inside a zip `.orgue`; md5 `d9f08974986a96ad3be98444938c06a0` |
| Strings, winds | TinySOL (Cella et al., 2020), Zenodo 3685367 | CC BY 4.0 | IRCAM single notes, every chromatic pitch, pp to ff, 44.1 kHz mono |
| Voices | VocalSet (Wilkins et al., 2018), file `VocalSet11.zip` of Zenodo 1442513 | CC BY 4.0 | 20 trained singers; straight long tones on the vowels a, e, i, o, u, at C and F only |
| Checked, not used | University of Iowa Musical Instrument Samples (2012 strings) | informal ("without restrictions") | no organ; several notes per file; the cello file is out of tune (C10) |

What the licenses mean here, as read by Claude (not legal advice; Cho has not yet been
asked): measurements taken from the organ recordings and any sound built from them are
adaptations of a CC BY-SA work, so they must carry the same license and credit Lars Palo.
That covers stored measurements (D3) and the gallery's rendered audio. sonore's MIT code is
not affected as long as it only reads such data and does not ship it. The CC BY sets need
credit only.

## Claims

Every number here is printed by `tools/check_instrument_tone_claims.py` (run 2027-01-01,
about 1 minute), with the data folders named in its docstring. "The prototype" is the script
that made the listening rounds; the checker measures its saved output, so a claim about
rebuilt notes says what those files measure, not what a future library function will.

**C1. The organ is tuned to ET.** The Principal 8′'s 73 notes lie a median 0.10 cents and at
most 3.29 cents from ET at A4 = 440 Hz (fundamental read as the spectral peak of the middle of
each note, averaged over both microphones). *What it means:* a rebuilt organ note can start
from the recorded pipe at the same note; no retuning larger than a few cents is needed for
ET, and a just or meantone tuning moves each note by its own cents.

**C2. The organ's harmonics are exact multiples.** In the C4 notes of the Principal 8′,
Gedackt 8′ and Trumpet 8′, every harmonic 1 to 10 within 40 dB of the loudest lies at most
0.11 cents from k f0. *What it means:* building the organ from exact harmonics of one contour
loses nothing the checker can measure; beats between notes of a chord come out at the rates
the tuning predicts (C11).

**C3. Single-note spectra are colored by the room and the microphone.** For Principal 8′
notes 57 to 64 (A3 to E4), harmonics 1 to 4, the level of one harmonic differs between the
left and right channels by up to 17.5 dB (note 63, harmonic 4). *What it means:* one
channel's spectrum of one pipe is not the stop's spectrum. The prototype averages the power
of the two channels. A spectrum for the organ page (#329) would also need smoothing across
neighboring notes; this note does not propose how.

**C4. A stopped pipe shows its physics, but only in its strongest harmonics.** In the
Gedackt 8′ C4, harmonic 3 is 16.1 dB below harmonic 1 on the left channel and 13.7 dB below
on the right, while harmonic 2 is 49.0 and 35.8 dB below. Harmonics 4 to 7 lie 28 to 54 dB
below harmonic 1, and whether the odd ones among them are stronger than the even ones
depends on the channel (left: yes; right: no). *What it means:* a stopped pipe favors odd
harmonics, and the recording shows that for harmonic 3 against harmonic 2 on both
microphones. Above that, the room and the microphone decide (C3), so no claim is made. This
is a check that the set and the analysis read the stop correctly, not a new finding.

**C5. TinySOL's notes are in tune and vary little.** Over the eight notes of round 2
(cello C3, viola G3, violin E4 and C5, bassoon C3, oboe E4, B♭ clarinet G4, flute C5), the
fundamental lies at most 9.0 cents from ET, and its standard deviation over the middle 40% of
the note is 0.7 to 10.1 cents: 10.1 for the cello, about 3.5 for the two violins, and under
2 for the viola and the four winds. *What it means:* the cello and violins carry the light
vibrato Cho asked to keep (see "What listening changed"); the viola and winds are nearly
steady. Eight notes are too few to say the whole set is in tune, but since a rebuild sets
its own pitch (D1), a recording's offset from ET does not reach the output.

**C6. Rebuilt "as played" notes keep their harmonic levels.** For the same eight notes, the
mean absolute difference between the recorded and rebuilt level of harmonics 1 to 8, over
the note's middle, is at most 0.11 dB. *What it means:* the analysis and rebuild keep a
note's levels at its own pitch. It does not test a note moved in pitch, because these notes
were rebuilt at their recorded pitch; a claim about moved notes is still to be made (D6).

**C7. The rebuilt cello's level changes match the recording's, within what the random
start phases move.** The mean change of a harmonic's level per 5 ms, over the middle 40% of
the recorded cello C3 segment that the prototype rebuilt, is for harmonics 1 to 8:

| | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 |
|---|---|---|---|---|---|---|---|---|
| recorded [dB] | 0.56 | 0.24 | 0.61 | 0.23 | 0.30 | 0.39 | 2.19 | 0.17 |
| rebuilt, 4 seeds [dB] | 0.48–0.53 | 0.24–0.26 | 0.55–0.61 | 0.19–0.29 | 0.33–0.50 | 0.33–0.51 | 2.24–3.78 | 0.19–0.24 |

No harmonic is rougher than the recording by more than 0.05 dB in all four seeds. The seed
sets each harmonic's random start phase; harmonic 7 reads 2.24 dB with one seed and 3.61 to
3.78 dB with the other three. The likely reason, found by the review below, is in the
measure, not the sound: the heterodyne's four-period average does not fully reject the
strong harmonic 8 while the pitch moves with vibrato, so harmonic 7's reading swings with
the two harmonics' relative phase. The prototype's own amplitude track for harmonic 7
changes by 0.82 dB per hop (review measure). *What it means:* the checker finds no
roughness added by the rebuild beyond what the start phases change. The wobble Cho heard in
round 2 is not measured here directly; Cho's "the blips seem to be gone" was said about the
round-3 set as a whole.

**C8. Singers' entrances scoop and swell.** In the 10 VocalSet takes of the choir, in the
first 0.3 s after the level comes within 10 dB of its steady level, the pitch is up to 123
cents from the note's median (read on harmonic 1 or 2, whichever is stronger, in 40 ms
windows). The level takes up to 0.80 s from that point to come within 3 dB of its steady
level. The pitch's standard deviation over the middle 40% of each take is 4.9 to 16.0 cents.
*What it means:* a recorded singer's first few hundred milliseconds are not at the note's
pitch or level, which is what Cho heard as the "weird entrance" of the bass and tenor in
round 3; D7 skips them. The prototype's own measure, on partial tracks, gave larger values
(166 cents, 1.2 s); the two measures differ in where the entrance is taken to begin.

**C9. Rebuilt voices keep their harmonic levels.** The four solo voices rebuilt at their
recorded pitch, aligned by the time the prototype skipped, differ from the recordings by a
mean of at most 0.07 dB over harmonics 1 to 8. As with C6, this is at the recorded pitch;
and the alignment uses the time the prototype skipped, read from its output, so this claim
is not fully independent of the prototype.

**C10. The Iowa cello is out of tune.** The first note of the Iowa 2012 cello C3–C4 file is
34 cents above ET C3, and the file's other notes are about 30 to 48 cents sharp (review
measure). *What it means:* little, since a rebuild sets its own pitch; some VocalSet takes
kept here are as far off (male6's C4 +38 cents, male4's −34 cents, review measure). It is
recorded because it was the first reason this work looked elsewhere; D1 gives the reasons
that stand.

**C11. The room and the beats.** `so.synth_ir(0.85, drr_db=8)` measures an RT60 of 0.96 s at
500–1000 Hz (its `rt60` argument sets a median over all bands, and the middle bands ring
longer). In ET, the major third C4–E4 beats at 10.4 Hz (harmonic 5 of C4 against harmonic 4
of E4) and C3–E4 at 5.2 Hz (harmonic 5 of C3 against harmonic 2 of E4). *What it means:* a
room of 1 s is what Cho asked for in round 3; the beat rates are what a listener should hear
in a rebuilt ET chord, since the organ's harmonics are exact (C2).

**C12. Recorded takes differ in level.** The four solo VocalSet takes differ in RMS level by
16.3 dB between the loudest and the quietest. *What it means:* mixed at their recorded
levels, the bass disappeared under the tenor (Cho in round 4); D9 matches them.

**C13. The library rebuilds notes at the frequency asked for, with their levels.**
`so.harmonic_tracks` and `HarmonicTracks.to_sound` on the eight TinySOL notes: rebuilt at ET,
each note's spectral peak lies within 0.77 cents of where the recording's lies relative to its
own median pitch (a note with vibrato has its peak slightly off its median); rebuilt at the
recorded pitch, harmonics 1 to 8 differ from the recording by a mean of at most 0.11 dB,
the same as the prototype (C6).

**C14. Voices moved with `keep="envelope"` keep their envelope.** The four solo voices,
moved by −5, +4, +3 and −3 semitones from their settled point: the heterodyne levels of the
moved note's harmonics (those within 40 dB of the loudest, up to harmonic 12) follow the
recording's harmonic levels read at k times the new frequency, linear in dB between them,
within a mean of 0.16 dB in the worst voice. *What it means:* the formula of D6 is carried
out as written. Whether a voice moved that far still sounds like the singer is a listening
question (D6).

**C15. Longer and shorter notes add no level steps to speak of.** The largest change in the
10 ms RMS level of the cello between neighboring blocks, past the attack and before the
ending, is 2.40 dB in the recording, 2.58 dB rebuilt at its own length, 2.47 dB made 2 s
long, and 2.76 dB made 14 s long (the recording is 7.35 s), so the crossfades in the
measurements add at most about 0.2 dB to the steps the rebuild already has.

## What listening changed

Cho listened on 2027-01-01, on private listening pages made for this work.

- **Round 1, organ** (Principal 8′, Gedackt 8′, Trumpet 8′ at C4; a triad in ET and just;
  the page's 1/n^1.5 tone for comparison). Cho: the rebuilt notes "sound good", and "I like
  the wind noise". Cho then asked for string quartet, woodwind, and voice or choir notes.
- **Round 2, strings and winds** (the notes of C5; solo notes and chords, "as played" and "steady").
  Cho: the chords "sound pretty good"; the solo strings wobbled, worst on the cello, and the
  clarinet and flute had a blip each. Cho likes "the light vibrato", and "steady sounds too
  synthetic". The wobble came from readings where a harmonic's peak was missed (the amplitude
  dropped to zero for one 5 ms hop) and from window-to-window pitch jitter up to 9.5 cents
  (prototype measures); this led to D5 and D8.
- **Round 3, voices added.** Cho: the blips are gone; the bass and tenor entrances were off
  pitch and soft (C8); the reverberation was too much, "try 1 s". This led to D7 and D10.
- **Round 4.** Cho: the bass was missing from the four-voice chord (C12), which led to D9.
  Cho then asked for the choir on "oo". Cho: it sounded "closer to 'oh' or 'uh'"; on a closer
  listen, "bass is clearly 'oo' in both recorded and rebuilt, maybe soprano is a bit
  ambiguous". The soprano's C5 (523 Hz) lies above the first formant of "oo" (about 300 to
  400 Hz; an estimate from textbook values, not measured here), so no harmonic of that note
  sits on it. If that is the cause, the recorded soprano has the same limit and the rebuild
  only keeps it; Cho's remark did not say whether the recorded soprano sounded ambiguous too. The rebuilt "oo" voices match their recordings within
  2 dB on harmonics 1 to 8 (prototype measure).
- **Round 5, made with the library** (2027-01-01). Cho: the tenor and soprano "sound fine at
  8 st and below" (moved down 3, 5 and 8 semitones with `keep="envelope"`); no blips in the
  clarinet with any smoothing; a click in the rebuilt cello near 2 to 3 s with every
  smoothing (less at 20 Hz), heard twice in the 14 s note, which repeats that stretch. The
  click came from the analysis: the cello's fundamental is 20 dB or more below its strongest
  harmonics, and each hop's first pitch was taken from the fundamental alone, so a stray peak
  up to 8% off the note gave harmonics 14 to 17 the wrong numbers for a hop (C16). After the
  fix, Cho heard the 1 s cello, cut in its steady part with an 80 ms fade, as "a bit
  clipped"; short notes now cross into the recorded ending instead, and Cho said "it works".

Cho also remarked that this is close to the commercial sample sets built by resynthesis about
a decade ago. That is Cho's comparison, not a measured one.

## The prototype, as a design

1. **Measure a note** (`analyze`). A coarse `so.f0_track` gives the note's pitch. Then
   `so.partial_tracks` runs with a Kaiser window of 6/f0 seconds, clipped to 0.02–0.12 s, a
   5 ms hop and a −90 dB floor. Harmonic k at each hop is the loudest breakpoint within f0/4
   of k times the pitch at that hop; up to 40 harmonics below 0.45 fs are kept. The pitch at
   each hop is the amplitude-weighted mean of frequency/k over harmonics 1 to 6 (so a weak
   fundamental, as in the oboe and bassoon, does not matter), and the contour is that pitch
   divided by its median over the steady part. Hops where a harmonic was
   not found are filled by interpolating over time, and the amplitudes and the contour are
   low-passed at 20 Hz (Butterworth, forward and backward) (D8). The residual is the
   recording minus the harmonics played back with their phases; its Welch power spectrum and
   its RMS over time are stored.
2. **Rebuild it** (`rebuild(note, frequency, mode=..., keep=..., skip=..., fade_in=...)`).
   The phase is the running sum of 2π·frequency·contour(t)/fs, and harmonic k is its
   amplitude track times cos(k·phase + a random start phase). `keep="envelope"` reads each
   harmonic's level off the measured envelope at k·frequency instead of taking harmonic k's
   own level (D6). Noise is shaped random noise with the stored spectrum, moved with the
   pitch for instruments and left in place for voices. `skip` starts later in the recording,
   and `fade_in` adds a raised-cosine onset (D7).
3. **Mix** (`make_round2.py`, `make_round3.py`): pad or trim parts to one length, match each
   part's RMS (D9), add them, and convolve with `so.synth_ir(0.85, drr_db=8)` (D10).

## Decisions at a glance

| | Question | Recommended |
|---|---|---|
| D1 | Which recordings | Piteå organ, TinySOL, VocalSet |
| D2 | What is stored per note | harmonic amplitudes, pitch contour, noise spectrum and level |
| D3 | Where measured notes live | in the repository, under the gallery, with a license note per set |
| D4 | Library or gallery code | a public view, `so.HarmonicTracks`, built on `PartialTracks` |
| D5 | How a note is rebuilt | "as played" by default; "steady" as an option |
| D6 | Moving a voice in pitch | keep the spectral envelope; find the limit by listening |
| D7 | Singers' entrances | skip to where pitch and level settle, then a 60 ms fade-in |
| D8 | Missing readings and jitter | fill gaps, low-pass contours at 20 Hz; test simpler versions |
| D9 | Levels in a chord | match each part's RMS |
| D10 | Room | `synth_ir(0.85, drr_db=8)`, about 1 s |
| D11 | Notes of any length, and order of work | cut long notes, loop short ones; Tuning page first |

## Decisions

**D1. Which recordings.**
(a) The three sets in "Sources". (b) Iowa MIS for strings and winds. (c) A commercial or
non-free set. Recommended: (a). Iowa has no organ, and its files hold several notes each, which must be
cut apart before measuring; TinySOL gives one note per file at every chromatic pitch and
several dynamics, with a standard license. Iowa's tuning is not a reason: its cello is about
35 cents sharp (C10), but a rebuild sets its own pitch, and its winds measure within 23
cents of ET (review measure). A non-free set could not be credited or shared with the
pages. The best form of (b) is that Iowa's terms ask for nothing, not even credit, and its
winds are usable; it stays the fallback if TinySOL lacks an instrument. VocalSet's limits are
that straight tones exist only on C and F, and long takes drift 25 to 50 cents (prototype
measure), so the choir uses 2 to 4 s takes.

**D2. What is stored per note.** For each harmonic up to 40 (or 0.45 fs), its amplitude
every 5 ms; the pitch contour every 5 ms; the note's median f0; the start and end of its
steady part; the residual's power spectrum and its level every 5 ms. Not stored: harmonic
phases (the rebuild gives each harmonic a random start phase, and no listening round has
shown a need for more), and inharmonicity (C2 finds none in harmonics 1 to 10 of the C4 of three organ stops; TinySOL's strings and
winds are checked only through C6 and Cho's ear). As float32, a 3 s note with 40 harmonics
takes about 100 KB before compression (an estimate: 600 hops × 42 values × 4 bytes).

**D3. Where measured notes live.**
(a) In this repository, under `docs/gallery/data/instrument-tones/`, one compressed file per
note with a `SOURCE.md` and a license note per set, and a script in `tools/` that remakes
them from the downloaded sets. (b) Downloaded and measured when the gallery is built. (c)
Inside the sonore wheel. Recommended: (a). The gallery already commits 69 MB of rendered
audio, and the measurements for a chorale's notes are a few MB (an estimate from D2). The
best form of (b) keeps all share-alike data out of the repository; against it, Zenodo
answered HTTP 429 to downloads from the cloud for long stretches while this work was done,
so the build would depend on a server that refuses at times. (c) would put CC BY-SA data in
an MIT package, which the license note in "Sources" advises against.

**D4. Library or gallery code.** Cho asked how much of this uses sonore. Today: analysis uses
`so.f0_track` and `so.partial_tracks`, the room uses `so.synth_ir`, and everything else
(picking harmonics out of the partials, filling and smoothing, the residual, the rebuild) is
about 250 lines of NumPy in the prototype.
(a) Keep it as gallery code, in one module the music pages import.
(b) Make it public: a view `so.HarmonicTracks`, made by `so.harmonic_tracks(sound, f0=...)`
from a sound's partial tracks, holding the arrays of D2, with
`to_sound(frequency=None, mode="as played", keep="harmonics", skip=0, fade_in=0,
duration=None)`. Like sonore's other one-way views, its docstring says what it drops:
phases, partials that are not harmonics, and the noise's fine structure.
Recommended: (b). It follows the pattern sonore already has (measure a view, then
`to_sound`), it puts the signal processing where it gets tests and a checker, and it avoids
adding to what ticket #336 already lists as a problem (gallery code re-deriving library
work). sonore-sketch's rule that its sound comes from sonore also means an instrument tab
there could only use this through (b). The best form of (a) is that it stays small, can
change after every listening round without a release, and commits sonore to nothing; a
middle way is to keep it in the gallery until the Tuning page's tones are accepted (D11) and
then move it into the library with its checker. The measured notes themselves (D3) stay out
of the library either way.

  *What came of it (2027-01-01):* built as (b) in `views/harmonics.py`:
  `so.harmonic_tracks(sound, f_lo=, f_hi=, n_harmonics=40, hop_dur=0.005, smooth_hz=20.0)`
  returns `HarmonicTracks`, whose `to_sound(frequency, mode=, keep=, duration=, skip=,
  fade_in=, release=, crossfade=, noise=, seed=)` does D5 to D8 and D11's lengths, and whose
  `settled()` gives D7's skip. A sound with several channels is measured on all of them (each
  harmonic's amplitude is the RMS over channels, as the prototype did for the organ's two
  microphones). `smooth_hz=None` fills gaps without low-passing, for D8's open question. The
  rebuilt sound differs from the prototype's by up to 2% of its peak on the cello, because
  the library interpolates the pitch contour in log frequency so crossfades stay in tune;
  C13 to C15 check the library.

**D5. How a note is rebuilt.** (a) "As played": the recorded contour and levels over time.
(b) "Steady": the recorded attack, then median levels and a fixed pitch. Recommended: (a) by
default, because Cho found (b) "too synthetic" on strings and winds and likes the light
vibrato. (b) stays as an option: an organ pipe has no vibrato, and steady levels keep the
beats of a chord easy to hear, which is what the Tuning page is about. Which of the two the
Tuning page's organ should use is left to a listening round.

**D6. Moving a voice in pitch.** (a) Keep the spectral envelope: harmonic k of the new note
takes the level the measured envelope has at k times the new frequency, by linear
interpolation in dB between the measured harmonics, and the noise stays in place. (b) Move
the harmonics with the pitch, as for instruments. Recommended: (a) for voices, because
formants stay put when a singer changes pitch, and (b) for instruments, whose body
resonances move less audibly over a few semitones (an assumption; not measured). VocalSet's
straight "a" tones of these six singers are only at C3, C4 and F4 for the men, C4, C5 and
F5 for female4, and C5 and F5 for female5 and female8 (review measure). So some notes, such
as G3 to G4 in the women's voices, are 5 or more semitones from any take, and the choir
already moves the tenor by 5 semitones and one alto by 8 (female8, C5 to E4), which Cho did
not single out. How far a voice can move before it sounds wrong is untested; a listening
round with moves of 0, 3, 5 and 8 semitones would set the limit, and other VocalSet singers
or vowels could fill gaps.

  *What came of it (2027-01-02):* Cho heard a tenor and a soprano moved down 3, 5 and 8
  semitones in round 5 and said they "sound fine at 8 st and below"; moves up to 8
  semitones down are accepted. Moves up were not played.

**D7. Singers' entrances.** (a) Skip to the first point where the pitch stays within 25 cents
of the median for 100 ms and the level is within 3 dB of steady, then fade in over 60 ms
with a raised cosine. (b) Keep the recorded entrance. (c) Replace the entrance with a
made-up onset. Recommended: (a), which the prototype did in round 4 (skipping 0.29, 1.21,
0.20 and 0.26 s for the solo bass, tenor, alto and soprano). (b) is what Cho heard as
"weird" (C8). (c) is what the singing-voice page does with rules; here it would mix a rule
into a recording, and no listening has asked for it. The 25-cent, 100 ms and 3 dB settings
are the prototype's choices, not tuned by listening.

**D8. Missing readings and jitter.** Fill hops where a harmonic was not found by
interpolating over time, then low-pass every amplitude track and the contour at 20 Hz
(second-order Butterworth run forward and backward, so its gain is 1/(1 + (f/20)^4)).
Recommended as built, since round 3 with this change was the first where Cho heard no
blips. What is not known: round 2 had neither gap filling nor smoothing, so gap filling
alone may have been enough, and no cutoff other than 20 Hz was tried. A lower cutoff would
also keep vibrato: at 10 Hz the same filter passes 5 Hz at −0.5 dB and 6 Hz at −1.1 dB. The
vibrato rates that matter are 4.6 to 6.0 Hz for VocalSet singers (the singing-voice page's
measure); for the TinySOL strings no rate was measured reliably. Which of these simpler
versions is enough can be settled by listening to the cello and clarinet with gap filling
only, and with 10 Hz smoothing.

  *What came of it (2027-01-02):* the round-5 cello click turned out to be a numbering fault,
  not too little smoothing (C16, fixed). Cho has not yet compared the three smoothings again
  without it, so 20 Hz stays the default.

**D9. Levels in a chord.** Match every part's RMS before mixing. Recommended: it is what made
Cho's bass audible (C12). Whether an ensemble wants equal RMS or equal loudness (the bass's
fundamental sits where the ear is less sensitive) has not been tested; equal RMS is the
simpler rule, and Cho's ear accepted it.

**D10. Room.** `so.synth_ir(0.85, drr_db=8)`, measuring 0.96 s at 500–1000 Hz (C11).
Recommended: it is the 1 s Cho asked for. The singing-voice page settled on
`synth_ir(0.7, drr_db=8)` (about 0.8 s) for one voice; the two pages can each keep their own.

**D11. Notes of any length, and the order of work.** A recorded note has its own length, and
a score asks for others. (a) Cut a note that is long enough and end it with a release fade;
when a note is too short, repeat a stretch of its steady part's measurements with a
crossfade in the measurements, not in the audio, so the vibrato stays continuous. (b) Stretch
the measurements in time, which slows the vibrato. (c) Choose for each note the recording
nearest in length. Recommended: (a). The release fade's length (the prototype's "steady"
mode uses 80 ms) is set by listening. Order: first the Tuning page, offering rebuilt organ,
strings and voices beside the 1/n^1.5 tone for the chorale and the chords; then organ stop
sounds for the organ page (#329), which also needs C3's smoothing across notes; demonstrations
28 and 29 (#328) after that. A piano has no source here yet.

  *What came of it (2027-01-02):* built as (a) in `HarmonicTracks.to_sound(duration=)`, with a
  0.1 s crossfade in the measurements. Cho heard a 14 s cello (the recording is 7.35 s)
  without a seam once the click was fixed. A note shorter than its attack plus its recorded
  ending was first cut in its steady part with the 80 ms fade, which Cho heard as clipped at
  1 s; it now plays the attack, crosses into the recorded ending and cuts that ending short
  with the fade, which Cho accepted ("it works") on the cello at 0.6, 1 and 1.5 s and the
  violin and clarinet at 1 s.

## How this relates to the singing-voice page

The thread building the singing-voice page makes its voice from rules: a Klatt source and
filter, with the onset, vibrato and the 2–4 kHz "ring" set by hand and then by Cho's ear.
It measured VocalSet singers to set those rules: vibrato of 4.6 to 6.0 Hz and ±70 to ±100
cents, and a 2–4 kHz band 6 to 14 dB below the strongest low band. Cho chose its version 8b,
with ±80 cents and the ring 14 dB below. This note rebuilds recorded singers instead.

The two are separate ways to the same end and do not share code. They share data: this work
downloaded VocalSet and copied six singers (male4, male6, male8, female4, female5, female8)
to the project's shared files, which is where the singing-voice page's measurements came
from, and the choir here uses the same six singers. A rule-built voice can be changed in
any way a rule allows (a vowel VocalSet lacks, a pitch no singer sang, a singer's formant
switched off), which a rebuilt voice cannot. A rebuilt voice keeps whatever the singer did
that no rule describes. A gallery page could play the two side by side; neither thread has
proposed that yet.

## Adversarial review (2027-01-01)

A fresh Claude agent, given only this note, its checker, the prototype, the rebuilt files and
the recordings, was asked to break it and to back every objection with a number, a command
or a quotation. It reproduced every number the checker printed. It found, and this version
fixes:

1. C7 first reported harmonics 5 and 7 of the rebuilt cello as rougher than the recording.
   With other random start phases harmonic 7 reads 2.24 to 3.78 dB, so the finding was the
   measure's, and the recorded side had been measured over a different span. The checker now
   measures the same segment and four seeds (C7 rewritten; the suggested side-lobe cause was
   dropped).
2. C4 reported odd harmonics 4.4 dB above even ones on the summed channels; per channel it is
   +5.9 dB left and −5.8 dB right. C4 now claims only what holds on both channels.
3. D6 said every note is within 4 semitones of a recorded take; the women's takes have no F3
   or F4, and the choir already moves voices by 5 and 8 semitones. D6 now leaves the limit to
   listening.
4. D1 rejected Iowa partly as out of tune, but a rebuild sets its own pitch, some kept
   VocalSet takes are as far off, and Iowa's winds are within 23 cents. D1 and C10 now give
   only the reasons that stand.
5. D8 judged other cutoffs without testing them and cited C5 for a vibrato rate it does not
   measure. D8 now states the filter's gain, what was not tried, and the listening that
   would settle it.
6. Wording: C5 overstated how many notes carry vibrato; C6 and C9 are at the recorded pitch
   only, and C9 uses the prototype's skip times; D2 overstated what C2 covers; C7 used a
   remark about blips as if it were about the cello. All corrected.

No point is disputed. The reviewer could not reach Zenodo to check the two CC BY 4.0
licenses; they were read from the Zenodo records when the sets were downloaded. This is
still Claude checking Claude, and does not replace Cho's review.

## References

- Cella, C.-E., Ghisi, D., Lostanlen, V., Lévy, F., Fineberg, J., and Maresz, Y. (2020).
  OrchideaSOL: a dataset of extended instrumental techniques for computer-aided
  orchestration. *Proceedings of the International Computer Music Conference.* TinySOL is its
  subset of ordinary single notes, Zenodo record 3685367.
- Grey, J. M. (1977). Multidimensional perceptual scaling of musical timbres. *Journal of the
  Acoustical Society of America* 61, 1270–1277. doi:10.1121/1.381428
- Moorer, J. A. (1977). Signal processing aspects of computer music: a survey. *Proceedings
  of the IEEE* 65(8), 1108–1137.
- Palo, L. Piteå School of Music organ, GrandOrgue sample set. familjenpalo.se/vpo/download/,
  CC BY-SA 2.5.
- Wilkins, J., Seetharaman, P., Wahl, A., and Pardo, B. (2018). VocalSet: a singing voice
  dataset. *Proceedings of the 19th International Society for Music Information Retrieval
  Conference*, 468–474. Zenodo record 1442513.
- University of Iowa Electronic Music Studios. Musical Instrument Samples.
  theremin.music.uiowa.edu/MIS.html
