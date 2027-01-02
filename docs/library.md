# What is in sonore

This page describes sonore in more detail than the
[README](https://github.com/choyun1/sonore#readme): the kinds of stimuli and
analyses it was written for, the conventions every function follows, and each
module with the public names it holds. The
[API reference](https://choyun1.github.io/sonore/api/) documents each name, and
the [listening gallery](https://choyun1.github.io/sonore/gallery/) shows them
at work.

## What it is for

- **Psychophysical stimuli.** Pure tones, harmonic complexes with any phase
  scheme (cosine, sine, alternating, random, Schroeder±), band-limited square,
  sawtooth, and pulse trains, all on a fixed F0 or following any F0 contour
  (an `F0Track`, or window times and values) without aliasing, chirps, band-limited and spectrally tilted noise, and iterated rippled noise. Everything is reproducible from a seed.
- **Binaural and spatial hearing.** Exact fractional ITDs, ILDs, interaurally correlated noise, Oscor, Phasewarp, windowed ITD/ILD/coherence analysis
  (broadband or per band), and rendering of static or moving sources through
  measured HRIRs (PKU-IOA, downloaded on first use, or any SOFA file), with
  each ear's delay sliding continuously so a source can change distance
  (level, travel time, Doppler) in a room.
- **Synthetic speech.** A Klatt-style cascade/parallel formant synthesizer
  (Klatt, 1980) driven by named parameter tracks (F0, formant frequencies
  and bandwidths, voicing, and aspiration and frication levels), for vowels,
  consonant continua, and breathy voice with every acoustic cue set exactly.
- **Speech in noise.** Speech-shaped noise from a long-term average spectrum,
  mixing at a target SNR, and ideal binary and ratio masks with exact resynthesis.
- **Cochlear-implant and envelope/TFS studies.** A perfect-reconstruction ERB
  filterbank, Hilbert envelopes and fine structure, and a channel vocoder.
- **Spectrotemporal modulation.** Moving ripples, sums of ripples, and
  dynamic moving ripples, specified as patterns in time and log-frequency and
  rendered on tone, harmonic, noise, or low-noise carriers (or any sound's
  fine structure), plus a modulation spectrum in cycles/octave to verify them.
- **Time and pitch manipulation.** A phase vocoder (Gordon & Strawn, 1985) with
  phase locking: time-stretch without changing pitch, pitch-shift without
  changing duration, and oscillator-bank resynthesis with arbitrary frequency
  remapping (e.g. shifting a harmonic complex to make it inharmonic).
- **Rooms.** Synthetic impulse responses with frequency-dependent decay from the
  statistics of real rooms (Traer & McDermott, 2016), with a controllable DRR
  and decorrelated binaural tails, plus the paper's "unnatural" variants
  (time-reversed and linear decays; inverted, exaggerated, and reduced frequency
  dependence) and a per-band RT60 measurement. A room's RT60 is one number or
  a curve over frequency, such as one drawn by hand.
- **Sound textures.** The texture model of McDermott & Simoncelli (2011):
  measure a recording's envelope, modulation, and correlation statistics, and
  synthesize new samples that share them. A clean-room implementation with
  analytic gradients; every deviation from the MATLAB toolbox is documented
  (`so.texture.DIFFERENCES_FROM_TOOLBOX`).
- **Teaching and demos.** One-call overview plots (waveform, spectrum,
  spectrogram, modulation spectrum) next to an audio player.

sonore is not an experiment runner, does not calibrate to dB SPL, and has no
models of the ear or of perception; the README's [Related projects](https://github.com/choyun1/sonore#related-projects) lists tools for those.

## Conventions

- **Sounds.** `Sound` = immutable `(n_samples, n_channels)` float array + `fs`. Operations return new Sounds.
- **Arithmetic.** `a + b` mixes, `a * b` multiplies sample-wise, `2 * a` scales, mono broadcasts to stereo.
- **Bands and envelopes.** A filterbank's output (`Subbands`) is a collection of Sounds, and so is its fine structure (`.tfs()`). Envelopes are *not* sounds: a `TemporalEnvelope` is its own type, non-negative, often at a low sampling rate, and applied to sounds by multiplication. It holds one envelope, or one per band of the filterbank it keeps; the banded case is what the field calls a **cochleagram**. A `SpectralEnvelope` is the other meaning of the word: power over frequency with the harmonics smoothed away, on a grid of time windows, whatever estimator made it. The Hilbert decomposition is literal: `sb == sb.envelopes() * sb.tfs()`.
- **Levels.** `a + 6*dB`, `a - 3*dB`. Adding a bare number is an error, so it can't be mistaken for a DC offset. dB is always `20*log10(amplitude)`.
- **Time.** `snd[0.1:0.5]` slices by seconds; `snd.data` for samples.
- **Randomness.** Every stochastic function takes `rng=` (a seed or `np.random.Generator`).
- **Binaural.** Positive ITD = right ear leads; positive ILD = right ear louder.
- **Space.** Meters, head-centered, x = right, y = front, z = up. `hcc` = (distance cm, elevation °, azimuth ° clockwise from front).
- **Threads.** The large FFTs (filterbanks, Hilbert envelopes, resampling) use every available core. Results don't depend on it; when running several jobs in parallel, `so.set_fft_workers(1)` (also as a `with` block) keeps them from competing.
- **Plots.** Every plotting function takes an optional `ax` and returns it; global matplotlib settings are never touched.

## Modules

The folders follow meaning. `core` holds `Sound` and the processing that
needs no analysis; `sources` makes sounds from parameters; `frames` are
analyses with an exact inverse, and `views` are one-way analyses together
with the routes back to sound they have (the channel vocoder, the phase
vocoder; a voice's views go back through `sources.source_filter`); `spatial` and `texture` are topics built on
those. Imports between modules never form a cycle, and `core` imports
nothing above it at module level. `plotting` is called from every object's
`.plot()`. docs/design/layout.md has the diagram.
Most names are also at the top level as `so.name`; the texture ones are
under `so.texture` and `sonore.texture.synth`.

| Module | Contents |
|---|---|
| [`core.sound`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/sound.py) | `Sound`, `load` |
| [`core.units`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/units.py) | `dB`, `Decibels` |
| [`core.utils`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/utils.py) | `rms`, `amp_to_db`, `power_to_db`, `db_to_amp`, `db_to_power`, `freq_to_erb`, `erb_to_freq`, `freq_to_mel`, `mel_to_freq` (HTK or Slaney mel) |
| [`core.tuning`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/tuning.py) | `adaptive_tuning` (a frequency for every note of a score, tuned chord by chord: chords pulled toward spelled 5-limit just intervals, each voice's steps kept near equal-tempered sizes, one voice holding the key; least squares after Stange, Wick & Hinrichsen 2018; checked in `tools/check_adaptive_tuning_claims.py`), `JUST_RATIOS` |
| [`core.fft`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/fft.py) | `set_fft_workers`, `fft_workers` (threads for the large FFTs; default every available core; results identical for any setting) |
| [`core.stream`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/stream.py) | `stream`, `blocks`, `Streamable`, `SlidingWindowStream` (views computed one block of sound at a time, equal to the analysis of the whole sound: `GaborFrame`, `Cepstrum`, `MFCC`, the time-domain gammatone `Filterbank`, `EnvelopePooling`, `ModulationSpectrogramStream`, `F0TrackStream`) |
| [`core.live`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/live.py) | `live_blocks` (blocks from a microphone or sound card for any stream; the `live` extra), `DroppedSamplesError` |
| [`core.processing`](https://github.com/choyun1/sonore/blob/main/src/sonore/core/processing.py) | `pad`, `truncate`, `concat`, `splice` (segments of a sound in a new order, joined with cross-fades aligned by cross-correlation), `mix`, `normalize`, `match_fs`, `match_channels`, `relative_db`, `bandpass`, `butter_filter`, `amplitude_modulate`, `resonator`, and `antiresonator` (Klatt's formant and antiformant; frequency and bandwidth may glide, with no clicks) |
| [`sources.waveforms`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/waveforms.py) | `silence`, `pure_tone`, `harmonic_complex`, `schroeder_complex`, `square_wave`, `sawtooth_wave`, `pulse_train`, `linear_chirp`, `exponential_chirp`, `gaussian_noise`, `correlated_noise`, `iterated_ripple_noise`, `glottal_source` (Liljencrants-Fant glottal pulses on a fixed F0 or a contour, shape set by Fant's Rd, which may change over time; no aliasing), `lf_harmonics` (the pulse's Fourier coefficients in closed form), `lf_pulse` (one period, to draw) |
| [`sources.klatt`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/klatt.py) | `klatt_synthesize` (a Klatt-style cascade/parallel formant synthesizer: harmonic voicing with Klatt's glottal spectrum or LF pulses (`SS`, `RD`), aspiration and frication noise modulated at F0, nasal pole and zero, formants 1-5 in cascade and 1-6 in parallel, and radiation; every parameter a number or a `(times, values)` track), `klatt_continuum` (evenly spaced parameter sets between two endpoints), `KLATT_DEFAULTS` |
| [`sources.source_filter`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/source_filter.py) | `source_filter_synthesize` (a voice from an F0 track, a spectral envelope, and an aperiodicity: harmonics carrying the periodic part of the envelope plus white noise shaped to the rest; reads any F0 track and any envelope; checked in `tools/check_voice_recipe_claims.py`) |
| [`sources.ripples`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/ripples.py) | `Ripple`, `RippleSum`, `DynamicRipple`, `ripple_sound`; patterns can also be any function `f(t, x)` of time and octaves, and `pattern.render(filterbank, dur, fs)` gives their `TemporalEnvelope` on that filterbank |
| [`sources.gaussian_spectrogram`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/gaussian_spectrogram.py) | `gaussian_spectrogram` (a random spectrogram whose levels correlate exponentially in time and frequency, after McDermott, Wrobleski & Oxenham, 2011; returns a `TemporalEnvelope`, heard through `to_sound`) |
| [`sources.events`](https://github.com/choyun1/sonore/blob/main/src/sonore/sources/events.py) | `event_train` (copies of one event at random times, levels, and pitches, each drawn from a distribution, with a rate that can change over time; from single events to a texture) |
| [`frames.frame`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/frame.py) | `Frame` (invertible analyses: `analyze`, `synthesize` as least squares, `frame_bounds`, `energy`, `adjoint`) |
| [`frames.filterbank`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/filterbank.py) | `Filterbank` (one class for every undecimated bank: a frequency scale, centers on it, and a filter shape; canonical dual, tightness measured), `cosine_filterbank` (perfect-reconstruction cosine banks on the ERB, octave, mel, or linear scale, any centers), `gammatone_filterbank` (exact gammatone responses, causal or zero-phase; `envelope_peak_delay` gives each filter's latency), `morlet_filterbank` (Morlet wavelets); all add edge filters by default so synthesis is exact on the whole band, and `edges=False` gives the bare bank for cochleagrams. `subbands`, `Subbands` (a collection of Sounds: `.envelopes()`, `.tfs()`, `.to_sound()`). `DecimatedFilterbank` (any bank with each band kept at its own rate, exact; on the semitone cosine bank, a decimated constant-Q transform), `DecimatedSubbands` (its complex coefficients, one sequence per band, with `.times`, `.db`, `.plot()`, `.to_sound()`) |
| [`frames.gabor`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/gabor.py) | `GaborFrame` (the STFT as a frame; any window, zero-padded FFTs), `TVGaborFrame` (a Gabor frame whose window changes over time, from an explicit schedule, `from_function`, or `pitch_adaptive` from an F0 track; exact inverse; coefficients are a `TVSTFT`), `STFT` (a `GaborFrame` analysis: exact inverse, fast Griffin-Lim), `TVSTFT` (a `TVGaborFrame` analysis) |
| [`views.mask`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/mask.py) | `Mask` (gains for the coefficients of an `STFT`, `TVSTFT`, or `Subbands`; multiply and go back with `.to_sound()`), `ideal_binary_mask`, `ideal_ratio_mask` |
| [`views.view`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/view.py) | `View` (the base of every view: a `discards` sentence saying what it drops, and a `synthesize` and a `to_sound` that raise `NotInvertibleError` with that reason and the route back to sound, if any; views with a canonical route back override `to_sound`) |
| [`views.spectra`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectra.py) | `Spectrum` (a power spectral density in dB re 1 per Hz; `.to_sound` with a noise, a sound's phase, or the minimum phase as carrier), `long_term_spectrum`, `tandem_power` (TANDEM-STRAIGHT-style pitch-adaptive power, after Kawahara et al., 2011; magnitude only, a `TFPower`), `reassigned_spectrogram` (Kodera et al., 1978; Auger & Flandrin, 1995: spectrogram cells moved to their reassigned time and frequency, binned for display; not invertible; the window may be Hann, Gaussian, or Kaiser), `synchrosqueeze` → `SynchrosqueezedSTFT` (Oberlin et al., 2015: each STFT coefficient moved to the bin of its reassigned frequency at a hop of one sample; `.to_sound` sums it back to the sound exactly, `.around` keeps a band that may follow an F0 track) |
| [`views.temporal_envelope`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/temporal_envelope.py) | `TemporalEnvelope` (one envelope, or one per band of a filterbank it keeps, i.e. a cochleagram; `env * snd` modulates, band by band through the filterbank when it has one; `.plot()`, `.modulation_spectrum()`, `env * subbands`, `.to_sound(carrier)`); `channel_vocode` (the channel vocoder of cochlear-implant simulations, after Shannon et al., 1995: band envelopes, lowpassed at any cutoff, on a carrier of noise, tones at the band centers, or any sound) |
| [`views.modulation`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/modulation.py) | `ConstantQModulationFilterbank`, `OctaveModulationFilterbank` (circular, analytic output optional), `HannModulationFilterbank` (Hann-windowed complex kernels of a whole number of cycles, defined in time: constant Q or one fixed window, centered or causal), `ModulationSpectrum` (linear-frequency from an STFT, or `.octave()` in cycles/octave; one made from envelopes can be edited with `.with_gain()` and heard with `.to_sound(carrier=...)`, the carrier supplying the modulation phase and fine structure; `.from_blobs()` draws a target from `ModulationBlob`s at a chosen rms depth, or in dB at a chosen spread, which can go deeper) |
| [`views.modspectrogram`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/modspectrogram.py) | `ModulationSpectrogram` (a modulation spectrum per time window: power, local mean, and depth for every acoustic band and modulation rate, from any filterbank's `TemporalEnvelope`, with a `valid` mask; `.plot()` as rate against time, one band, or band against time at one rate; `.at(t)`, `.slices(t)`, `.animate()`; not invertible) |
| [`views.cepstrum`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/cepstrum.py) | `Cepstrum` (the real cepstrum of an `STFT` or `TVSTFT`: rectangular liftering with a fixed or per-time-window cutoff, the cepstral envelope, resynthesis with the original phase, exact when unliftered, or the minimum phase, and classic cepstral F0 after Noll, 1967) |
| [`views.mfcc`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/mfcc.py) | `MFCC` (mel-frequency cepstral coefficients of a `Sound`, with the usual speech settings, or of any `STFT` or `TVSTFT`: HTK or Slaney mel, height- or area-normalized triangles straight in mel or in Hz, the mel spectrogram, deltas, the smoothed envelope the coefficients keep, and `.plot()`; reproduces Kaldi's and librosa's numbers to rounding error; not invertible) |
| [`views.lpc`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/lpc.py) | `LPC` (linear prediction of each time window of a `Sound` or an `STFT`, by the autocorrelation method and `levinson`: the all-pole envelope, as a `SpectralEnvelope` too, and every resonance from the roots; `.plot()`; not invertible), `formant_track` → `FormantTrack` (F1 to F3 every 5 ms: Praat's recipe for candidates, within a few hertz of Praat's own, and a Viterbi tracker; `.track(n)` gives the `(times, values)` that `klatt_synthesize` takes; `.plot()`) |
| [`views.f0`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/f0.py) | `f0_track` → `F0Track` (F0 every 5 ms with a voiced/unvoiced decision: candidates from YIN's difference function, refinement by the instantaneous frequency of the harmonics up to 1.5 kHz, a periodicity score, a Viterbi pass; `.plot()`; checked against laryngograph F0), `scale_f0` (a pitch change on any F0 contour, with a range factor) |
| [`views.timbre`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/timbre.py) | `log_attack_time` and `attack_segment` (the attack by Peeters et al.'s weakest-effort method), `spectral_centroid` (magnitude spectrum by default, as the paper) and `spectral_flux` → `DescriptorTrack` (one value per 5.8 ms, with `.median` and `.iqr`); timbre descriptors written from Peeters et al. (2011), checked in `tools/check_timbre_claims.py` |
| [`views.chroma`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/chroma.py) | `chroma` → `Chroma` (the power in each of the 12 pitch classes per 0.05 s time window, from a cosine filterbank with one band per semitone, A1 to A8, the octaves added together); `Chroma.to_sound(fs, octaves=...)` plays each pitch class as a Shepard tone, with `octaves` saying how the power spreads over octaves; checked in `tools/check_chroma_claims.py` |
| [`views.spectral_envelope`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/spectral_envelope.py) | `pitch_adaptive_envelope` → `SpectralEnvelope` (CheapTrick, written from Morise's 2015 paper; within 0.01 dB of WORLD's at the paper's `q1`), `warp_frequency` (formants moved along frequency on any envelope or aperiodicity, by a ratio, a ratio over time, or any frequency map), `SpectralEnvelope` (any envelope as power on a grid of time windows and frequencies, labelled by the `method` that made it: CheapTrick, or `Cepstrum.envelope_view()`, `MFCC.envelope_view()`, and `LPC.envelope_view()`), `TimeFrequencyGrid` (the Protocol for anything on such a grid that the synthesizers read) |
| [`views.aperiodicity`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/aperiodicity.py) | `band_aperiodicity` → `Aperiodicity` (D4C, written from Morise's 2016 paper, with its measured 8 dB bias corrected), `harmonic_aperiodicity` (the share of noise, by fitting the harmonics) |
| [`views.partials`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/partials.py) | `partial_tracks` → `PartialTracks` (spectral peaks linked into partials, McAulay & Quatieri, 1986; by default reassigned peaks with a Kaiser window, cropped at the hop, as in Fitz & Haken, 2002; `peaks="parabolic"` for McAulay & Quatieri's own; a table of breakpoints; `.to_sound` plays one sinusoid per partial, with cubic phase, or with `time_scale` and `freq_map`) |
| [`views.harmonics`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/harmonics.py) | `harmonic_tracks` → `HarmonicTracks` (one recorded note as harmonics of one pitch contour, from `partial_tracks`, with the noise left over; `.to_sound` rebuilds it at any frequency and length, "as played" with its vibrato or "steady", with `keep="envelope"` to hold a voice's formants in place; `.settled` finds where a singer's entrance has settled) |
| [`views.periods`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/periods.py) | `period_marks` → `PeriodMarks` (one mark per glottal cycle in the voiced stretches of an `F0Track`, by waveform matching after Titze & Liang, 1993; `.jitter(kind)` and `.shimmer(kind)` in the variants the Praat manual defines, written from its definitions; checked against synthetic vowels, Praat, and a laryngograph in `tools/check_voice_measures_claims.py`; on synthetic vowels its jitter reads 0.5 to 1.2 times the true value depending on F0, as Praat's does). The harmonics-to-noise ratio is `F0Track.hnr` and the cepstral peak prominence `Cepstrum.peak_prominence` |
| [`views.phasevocoder`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/phasevocoder.py) | `time_stretch`, `pitch_shift` (identity phase locking), `pv_analyze` → `PVAnalysis` (instantaneous frequency; oscillator-bank `to_sound` with `time_scale` and `freq_map`) |
| [`views.quilting`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/quilting.py) | `quilt` (the sound quilts of Overath et al., 2015: segments of a sound in a new order, each chosen so that its join changes the cochleagram as much as the sound itself did there; written from the paper's methods) |
| [`views.envelope_peaks`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/envelope_peaks.py) | `envelope_peaks` → `EnvelopePeaks` (how big a sound's pops are: the largest envelope value in each 5 ms bin above 300 Hz and 2 kHz, and the power-law exponent of their upper tail by the Hill estimator, with its uncertainty; `.plot()`) |
| [`spatial.binaural`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/binaural.py) | `apply_itd_ild`, `simple_bir`, `interaural_cues`, `oscor`, `phasewarp` |
| [`spatial.spatialization`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/spatialization.py) | `HRIRSet` (PKU-IOA, SOFA; onset-aligned interpolation), `spatialize`, `move_sound` (paths as functions of time, continuous ear delays, room tail), `hcc_trajectory` and other trajectories, coordinate conversions, and `distance_gain_db` |
| [`spatial.hrir_data`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/hrir_data.py) | `load_hrirs`: public HRIR databases (PKU-IOA) downloaded on first use, checksum-verified, and cached |
| [`spatial.reverb`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/reverb.py) | `synth_ir` (natural rooms, or the paper's atypical `decay_shape` / `rt60_profile` / `drr_profile` variants; `rt60` is a number or a curve `(freqs, rt60s)`), `band_rt60s`, `measure_rt60` |
| [`texture.stats`](https://github.com/choyun1/sonore/blob/main/src/sonore/texture/stats.py) | `TextureModel`, `TextureStats` (`.measure`, `.snr`, `.replace` for hybrids, `.save`/`.load`) |
| [`texture.synth`](https://github.com/choyun1/sonore/blob/main/src/sonore/texture/synth.py) | `synthesize` (full loop), `impose_channel`; gradients in [`texture.grad`](https://github.com/choyun1/sonore/blob/main/src/sonore/texture/grad.py) |
| [`plotting`](https://github.com/choyun1/sonore/blob/main/src/sonore/plotting.py) | `overview` and the `plot_*` functions behind each object's `.plot()`; `plot_tf_db` draws any time-frequency level on non-uniform time windows; modulation spectrograms draw invalid cells gray and animate with their sound; cochleagrams take `align="peak"` (draw causal gammatone bands without their latency) and `fscale="linear"` (to match spectrograms) |

## Working with slab and sonore-sketch

[slab](https://github.com/DrMarc/slab) handles calibrated levels in dB SPL,
playback, trial sequences, and adaptive staircases. Its functions for making
sounds overlap with sonore's. Both libraries store samples as an array of
samples × channels, so a sound passes from one to the other in one line:

```python
s = slab.Sound(snd.data, samplerate=snd.fs)  # sonore to slab; then set s.level in dB SPL
snd = so.Sound(s.data, s.samplerate)  # slab to sonore
```

slab reads samples as pascals, so a sonore sound with an RMS of 1 shows as
94 dB SPL until its level is set.

[sonore-sketch](https://choyun1.github.io/sonore-sketch/)
([source](https://github.com/choyun1/sonore-sketch)) is a web page with twelve
tabs. Each tab takes one of sonore's routes back to sound and gives it a
surface to draw on. The tabs are Draw speech (formant tracks for the Klatt
synthesizer), Draw a voice, Draw harmonics, Draw spectrogram, Erase
spectrogram, Draw modulation, Erase modulation, Draw path (a sound moving
around the listener), Draw a room, Scatter events, Quilt a sound, and Match a
texture. It runs sonore in the browser, so nothing needs to be installed.
