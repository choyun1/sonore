# The Klatt synthesizer's missing high frequencies

Status: **H1 to H3 accepted by Cho on 2027-01-02, as recommended below (H1 option d, the
internal rate).** H4 lists where the option could be turned on later; each of those is still a
separate choice for Cho. No library code yet. Ticket:
[#415](https://github.com/choyun1/sonore/issues/415). Found while building the singing-voice
page (`docs/design/music/singing-page.md`, D4). Cho asked on 2027-01-01 to find the cause
before that page is built. The cascade numbers come from `tools/measure_klatt_high_frequencies.py`
(NumPy only; it shares no code with sonore). The singing-voice numbers come from
`tools/measure_singing.py`. Written with AI assistance (Claude), to the rule in philosophy.md,
"Writing: every claim says what it means".

## In short

**The problem.** `so.klatt_synthesize` builds a vowel from five formant resonators in series,
each with its gain fixed at 1 at 0 Hz, as in Klatt (1980). A real vocal tract keeps resonating
above the fifth formant, about every 1 kHz for an adult male tract, and each of those resonances
lifts the spectrum below it. Klatt's synthesizer ran at 10 kHz. There, as Gold and Rabiner (1968)
showed, a digital resonator's response repeats every 10 kHz, and the repeats stand in for the
missing resonances. sonore runs the same five resonators at any rate, and at 16, 22.05, or
44.1 kHz the repeats lie far above the formants and stand in for nothing. For Klatt's neutral
vowel, the cascade at 44.1 kHz is 16 dB below the same cascade at 10 kHz at 3 kHz, and 31 dB
below at 4 kHz. At 16 kHz, the rate of the gallery's voice pages and of sonore-sketch's Draw
speech tab, it is 11 and 22 dB below (table 1).

**What is proposed.** An option of `klatt_synthesize` that builds the tract's resonances above
F5, at a uniform tube's resonance frequencies, in the same cascade (H1 to H3). Built up to
Nyquist, they bring the neutral vowel's cascade within 0.2 dB of a lossy analog tube from 50 Hz
to 7 kHz at 16, 22.05, and 44.1 kHz for a 17.5 cm tract (table 2). No analog higher-pole
correction is needed on top, because the digital response's own repeats stand in for the
resonances above Nyquist; adding Fant's correction overshoots, by up to 17 dB at 44.1 kHz and
53 dB at 16 kHz (table 1). That only works when the repeats land on the tube's resonances: for a
shorter tract (600 Hz spacing) at 16 kHz the error is 9.3 dB. Running the cascade at an internal
rate that is a multiple of twice the spacing makes it exact at any tract length (0.1 dB), and is
the recommended form (H1). The option is off by default, so no existing sound changes (H3).
Where to turn it on is a later choice for Cho, listed in H4.

## Terms

- **Resonator, pole.** Klatt's second-order digital resonator, `so.resonator`: one formant, with
  gain 1 at 0 Hz. Each one is a pair of poles of the transfer function.
- **Cascade.** Resonators in series; the vowel's formant levels then follow from the formant
  frequencies alone.
- **Higher poles.** The resonances of the vocal tract above the ones a synthesizer builds.
- **Higher-pole correction.** A fixed filter that stands in for the higher poles' effect below
  them. Fant derived it for analog synthesizers (Gold & Rabiner 1968, eq. 6, give the
  first-order form exp((f/F1)² Σ 1/(2n − 1)²) over the missing n).
- **Uniform tube.** A lossless tube closed at one end, whose resonances lie at odd multiples of
  c/(4L), 500 Hz for a 17.5 cm tract. Between its resonances its gain is 1 (0 dB) at even
  multiples of 500 Hz, which makes it a clean reference.
- **Nyquist.** Half the sampling rate, the highest frequency a digital sound holds.

## How the claims are verified

- **[check]** is a number printed by a script named beside it.
- **[source]** is a published work; the References section says how far each was read.

## What the measurements show

**Table 1. Gain of the cascade for Klatt's neutral vowel** (F1 to F5 at 500, 1500, 2500, 3500,
and 4500 Hz, with KLATT_DEFAULTS bandwidths), in dB, at frequencies halfway between the tube's
resonances, where a lossless uniform tube has 0 dB. [check:
`tools/measure_klatt_high_frequencies.py`]

| | 1 kHz | 2 kHz | 3 kHz | 4 kHz | 5 kHz | 6 kHz | 7 kHz |
|---|---|---|---|---|---|---|---|
| fs 10 kHz (Klatt's rate) | −0.0 | −0.1 | −0.3 | −0.4 | | | |
| fs 16 kHz | −1.2 | −4.8 | −11.5 | −22.3 | −41.9 | −60.8 | −69.3 |
| fs 22.05 kHz | −1.5 | −6.0 | −14.2 | −27.2 | −49.8 | −72.5 | −85.9 |
| fs 44.1 kHz | −1.7 | −6.9 | −16.2 | −30.9 | −55.7 | −81.0 | −97.7 |
| fs 16 kHz, resonances to Nyquist | −0.0 | −0.1 | −0.3 | −0.4 | −0.5 | −0.5 | −0.6 |
| the same, plus Fant's correction | +1.1 | +4.2 | +9.5 | +16.9 | +26.6 | +38.5 | +52.6 |
| fs 44.1 kHz, resonances to Nyquist | −0.1 | −0.3 | −0.7 | −1.2 | −1.7 | −2.3 | −2.9 |
| the same, plus Fant's correction | +0.3 | +1.4 | +3.0 | +5.4 | +8.6 | +12.6 | +17.3 |

"Resonances to Nyquist" adds resonators at 5.5, 6.5, 7.5 kHz and so on, below 0.95 of Nyquist,
each with F5's bandwidth (250 Hz). At 10 kHz the five built resonators and their repeats (at
10 kHz − F, 10 kHz + F, ...) put poles exactly where the tube's are (10 − 4.5 = 5.5 kHz and so
on), which is Gold and Rabiner's point [source]. At higher rates the same happens when the
resonances are built right up to Nyquist, so a correction for the ones above Nyquist counts them
twice. Gold and Rabiner's own System 2, ten digital resonators at 20 kHz with no correction, is
this case, and they found it "extremely close to the reference system" [source].

**Table 2. When the repeats land right.** Worst difference in dB, on a 5 Hz grid from 50 Hz to
7 kHz, between the digital cascade (the tube's resonances built below the stated top, F1 to F5
with KLATT_DEFAULTS bandwidths and the rest with F5's) and analog resonators at every odd
multiple of the spacing with the same bandwidths. [check: `tools/measure_klatt_high_frequencies.py`]

| Tract | Sampling rate | Resonances built | Worst error |
|---|---|---|---|
| 500 Hz spacing (17.5 cm) | 16 kHz | to Nyquist | 0.1 dB |
| 500 Hz spacing | 22.05 kHz | below 0.95 of Nyquist | 10.9 dB |
| 500 Hz spacing | 22.05 kHz | to Nyquist | 0.2 dB |
| 500 Hz spacing | 44.1 kHz | below 0.95 of Nyquist | 2.3 dB |
| 500 Hz spacing | 44.1 kHz | to Nyquist | 0.0 dB |
| 500 Hz spacing | 44 kHz, a multiple of 1 kHz | to Nyquist | 0.1 dB |
| 600 Hz spacing (14.6 cm) | 16 kHz | to Nyquist | 9.3 dB |
| 600 Hz spacing | 43.2 kHz, a multiple of 1.2 kHz | to Nyquist | 0.1 dB |

The rows of table 1 marked "resonances to Nyquist" stop below 0.95 of Nyquist, which is why the
44.1 kHz row there is 2.9 dB low at 7 kHz. A repeat of a resonance at F lies at fs − F, which
is another odd multiple of the spacing only when fs is a multiple of twice the spacing; 16, 22.05,
and 44.1 kHz happen to come out well for 500 Hz and 16 kHz does not for 600 Hz.

**In a sung vowel.** The singing page's voice (take 8b, F3 to F5 drawn together near 2.5 to
3 kHz, 44.1 kHz) has its third-octave bands at 5, 6.3, and 8 kHz 118, 144, and 159 dB below its
strongest band under 1.5 kHz, where six trained singers in VocalSet are 26 to 43 dB below [check:
`tools/measure_singing.py`]. Tested in the project notes (`notes/singing-voice/hf2.py`, not yet a
`tools/` script): F3 to F5 spread to 2.5, 3.0, and 3.5 kHz with wider bandwidths, fifteen more
resonances from 4.5 to 18.5 kHz, and a more pressed source (Rd 0.3) bring these bands to −37,
−48, and −57 dB. That is inside the singers' range at 5 kHz and 6 to 31 dB short above it. Part of that
shortfall is still the cascade: those resonances stop at 18.5 kHz, below Nyquist, and the
adversarial review found that adding the missing 19.5 to 21.5 kHz ones lifts 5, 6.3, and 8 kHz by
about 3, 5, and 9 dB. The rest lies elsewhere: candidates are the LF source's slope, the
singer's real spectrum above 4 kHz (where Gold and Rabiner note that "the crossmodes of the
vocal tract are of significance"), and breath noise. None is measured yet. Adding
the resonances to take 8b's tight cluster, unchanged, lifts its 2 to 4 kHz peak from −14 to
about +5 dB, above every singer, so the singing voice's formants need setting again with the
option on.

**What the glottal source contributes.** The LF source at Rd 0.5, differenced for radiation,
falls only about 14 dB from the 1 kHz to the 5 kHz third-octave band (22 dB per harmonic;
measured in the project notes on a steady 196 Hz tone),
so the source is not the main cause of the gap below 5 kHz.

## Decisions

**H1. What to add.** Options: (a) resonators at a uniform tube's resonance frequencies above
F5, built up to Nyquist at the output rate; (b) a fixed analog higher-pole correction alone
(Fant); (c) resonators mirroring F1 to F5 about multiples of 10 kHz, which reproduces what
Klatt's 10 kHz synthesizer did; (d) the cascade run at an internal rate that is a multiple of
twice the tube's spacing (40 kHz for 17.5 cm, for example), with the tube's resonances built up
to that rate's Nyquist, and the result resampled to the output rate. Recommended: (d). Table 2
shows it is within 0.1 dB of the tube whatever the tract length and output rate, and it makes a
document sound the same at any rate, which matters for sonore-sketch, where each document has
its own `fs`. (a) is simpler and, for the default 17.5 cm tract, within 0.2 dB at 16, 22.05, and
44.1 kHz, but off by 9.3 dB for a 14.6 cm tract at 16 kHz; it is the fallback if (d)'s
resampling costs too much (not yet measured). (b) cannot make the resonances themselves, and on
top of (a) it overshoots (table 1). (c) is faithful to Klatt below 5 kHz, and at an internal
10 kHz with resampling it is exactly Klatt's own response, but it holds nothing real above 5 kHz:
on the singing voice it put mirrored formant clusters near 6.3 and 8 kHz and a dip at 5 kHz
(hf4.py in the project notes). It stays the right tool for speech stimuli that must match
Klatt's own synthesizer.

**H2. Where the added resonances lie.** Options: (a) fixed at odd multiples of 500 Hz (a
17.5 cm tract) above F5; (b) the same, with a tract length parameter, so a shorter (child's,
woman's) tract spaces them wider; (c) each one a parameter track like F1 to F5. Recommended:
(b), with 17.5 cm as the default. (c) adds dozens of parameters that nobody will set. The first
added resonance must sit above F5 by at least a bandwidth, or it merges with F5 and raises its
level, as happened with the singing voice's tight cluster. F5 can be a track, and in
sonore-sketch's Draw speech tab it can be dragged up to 8 kHz (`app/draw_speech/model.js`), so
the rule is: at each sample, leave out any added resonance less than one bandwidth above F5. A
resonance switched on and off by that rule would click, so it fades in and out over a few
milliseconds; this rule is untested.

**H3. How it is switched on.** Options: (a) a keyword argument of `klatt_synthesize`, off by
default (for example `higher_poles=False`, and a tract length); (b) on by default, rewriting every
sound made with it; (c) a separate function. Recommended: (a). Every existing gallery sound and
sonore-sketch document stays the same until someone turns it on, and the docstring says why one
would.

*What came of it (2027-01-02):* built as `klatt_synthesize(higher_resonances=True,
tract_length=0.175)`, with H1 (d), H2 (b), and H3 (a). Three details were settled while
building it. (1) The internal rate is a multiple of four times the spacing, not two: at a
multiple of two, a resonance falls exactly at Nyquist (23 and 45 kHz for 17.5 cm), where a
resonator cannot be built, and leaving it out tilted the spectrum by about 1 dB below 7 kHz at
22.05 kHz. (2) The added resonances start at the tube's sixth (5.5 kHz for 17.5 cm), because
F1 to F5 stand for the first five; starting just above F5 would give a singer's low F3-F5
cluster (top at 2.95 kHz) two extra resonances below 5 kHz. (3) The rule for a moving F5 was
built as a cross-fade over 5 ms. With the tube's own F1 to F5, noise through the cascade follows
a lossy analog tube in every third-octave band from 125 Hz to 6.3 kHz within 1 dB at 16, 22.05,
and 44.1 kHz, and for a 14.6 cm tract at 16 kHz (`tests/sources/test_klatt.py`; a 40 s
estimate in the project notes put the spread at 0.2 dB).

**H4. Where to turn it on later** (each a separate choice for Cho, each a change in what people
hear, with a CHANGELOG entry and, in sonore-sketch, new fingerprints):

- The singing-voice page: yes, needed (it is why this was found).
- Gallery, "What is a voice?" (`docs/gallery/voice/whatisavoice.py`, 16 kHz) and "Source and
  filter" (`docs/gallery/voice/sourcefilter.py`, 16 kHz; its "Synthesis by rule" section is the
  old Formant synthesis page): their Klatt vowels lose 11 dB at 3 kHz and 22 dB at 4 kHz against
  Klatt's own rate. Both pages also build five-formant cascades by hand with `so.resonator`
  (sourcefilter.py lines 217 to 238, whatisavoice.py lines 395 and 502) and draw the tract's
  response as a product of five resonators (sourcefilter.py line 1438, whatisavoice.py lines
  134 to 143). An option of `klatt_synthesize` does not reach those; they would need the same
  resonances added by hand, or a public helper.
- Gallery, Timbre (`docs/gallery/music/timbre.py`, 44.1 kHz): its sung vowels, with their own
  formants, lose 17 to 18 dB at 3 kHz and 33 to 35 dB at 4 kHz (review's computation).
- Gallery, Streams (`docs/gallery/demos/streams.py`, 22.05 kHz): short Klatt syllables, 14 dB
  at 3 kHz and 27 dB at 4 kHz.
- sonore-sketch, the Draw speech tab (`src/sonore_sketch/draw_speech.py`; each document has
  its own `fs`, 16 kHz in the examples) and its "syllables" example source
  (`src/sonore_sketch/sources.py`). Every tab that can take "syllables" or a Draw
  speech document as its source inherits it: Erase spectrogram, Quilt sound, Erase modulation,
  Match texture and Draw voice (through `quilt_sound.SOURCES`), Draw room (`draw_room.py`, whose
  shipped example uses "syllables" at 16 kHz), and Draw path (`draw_path.py`). Old saved documents
  must keep opening and sounding the same, so a document would need to record the option.

The losses named are for the neutral vowel, from table 1, unless a page's own formants are
named; the review computed each page's own and found them within about 1 dB, except Timbre.

## Adversarial review (2027-01-01)

One fresh Claude agent, given only this note, its scripts, the synthesizer, Gold and Rabiner's
text, and the affected files, tried to break it. This is still Claude checking Claude. It
reproduced table 1 and the singing numbers, and found the 16 kHz row with resonances within
0.1 dB of a lossy analog tube on a dense grid. It raised nine points; all were fixed:

1. The first draft built resonances only below 0.95 of Nyquist, which fails at 22.05 kHz
   (10.9 dB) and explains the 2.9 dB at 44.1 kHz. Fixed: table 2, built to Nyquist.
2. "Repeats cover the resonances above Nyquist" holds only when fs is a multiple of twice the
   spacing; a 600 Hz spacing at 16 kHz is 9.3 dB off. Fixed: table 2, and H1 now recommends an
   internal rate (option d), which the review proposed as the strongest form.
3. The claim that the singing test's cascade was within 3 dB of a tube was wrong above 5 kHz.
   Fixed: the missing resonances' share is now stated.
4. Hand-built cascades on two gallery pages were missing from H4. Fixed.
5. Four sonore-sketch tabs were missing from H4. Fixed.
6. H2 had no rule for an F5 drawn above the added resonances. Fixed, with the rule marked
   untested.
7. Gold and Rabiner put cross-modes above 4 kHz, not 5, and their System 2 supports the fix.
   Fixed.
8. H1 judged the "do what Klatt did" options only at their weakest. Fixed: (d) is the
   internal-rate form and is now recommended.
9. 11 dB, not 12, at 3 kHz for 16 kHz. Fixed.

## References

- Gold, B., & Rabiner, L. R. (1968). Analysis of digital and analog formant synthesizers.
  IEEE Transactions on Audio and Electroacoustics, AU-16(1), March 1968. Read: the introduction, the
  comparison of systems 1 to 4, and the higher-pole correction section (eqs. 6 and 7), through
  an OCR text of the reprint.
- Klatt, D. H. (1980). Software for a cascade/parallel formant synthesizer. JASA 67(3),
  971–995. Read for `klatt.md`.
- Fant, G. (1960). *Acoustic Theory of Speech Production*. Mouton. Not read; its higher-pole
  correction is used here only in the first-order form Gold and Rabiner give.
- Wilkins, J., Seetharaman, P., Wahl, A., & Pardo, B. (2018). VocalSet: a singing voice
  dataset. ISMIR. Data, Zenodo 1442513, CC BY 4.0.
