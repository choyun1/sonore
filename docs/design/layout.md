# Package layout

This page describes the package as it is; it was rewritten on 2026-12-12 to
the writing rule (see "Writing" in `philosophy.md`). The rewrite also brought
the module lists up to date with the code: WORLD's code was removed (PR #241),
`envelopes` became `temporal_envelope`, and modules added since were listed.
The earlier text is kept at
[commit ffa9708](https://github.com/choyun1/sonore/blob/ffa9708/docs/design/layout.md).

## In short

**What this page is for.** It tells a reader which folder holds which code
and which imports are allowed, so that a new module goes in the right place
and a new import does not tangle the package.

**What holds.** sonore's code sits in six folders by meaning (what the code
is about), not by import order. Two rules, checked by `tests/test_layers.py`,
keep the imports in order: the imports made when a module loads form no
cycle, and `core` loads nothing from outside `core`.

## Terms

- **Module-level import:** an import that runs when the module loads. An
  import inside a function runs only when the function is called.
- **Cycle:** modules that import each other, directly or through others, so
  that none of them can load first.
- **Back import:** an import inside a function that points from a lower
  module to a higher one; it would close a cycle if it ran at load time.

## Folders

The folders follow meaning (docs/design/layout/sound-first.md has the reasons;
docs/design/layout/reorganization.md the earlier step):

| Folder | Modules | What it is |
|---|---|---|
| `core` | `sound`, `units`, `utils`, `tuning`, `fft`, `processing`, `stream`, `live` | `Sound`, decibels, numeric helpers and frequency scales, a tuning for every note of a score, FFT sizes and threads, processing that needs no analysis (padding, mixing, filters, level changes), cutting a sound into blocks for streaming views, and live input |
| `sources` | `waveforms`, `klatt`, `ripples`, `events`, `gaussian_spectrogram`, `source_filter` | sounds made from parameters alone: tones, noises, chirps and the LF source, Klatt's formant synthesizer, spectrotemporal ripples, event trains, sounds with a chosen Gaussian spectrogram, and a voice rebuilt from an F0 track, a spectral envelope and an aperiodicity |
| `frames` | `frame`, `filterbank`, `gabor` | invertible analyses and their coefficients, with exact least-squares resynthesis of changed coefficients |
| `views` | `view`, `spectra`, `timbre`, `chroma`, `temporal_envelope`, `envelope_peaks`, `mask`, `modulation`, `modspectrogram`, `cepstrum`, `mfcc`, `lpc`, `f0`, `spectral_envelope`, `aperiodicity`, `phasevocoder`, `partials`, `periods`, `quilting` | one-way analyses, each saying what it drops (`periods`: one mark per glottal cycle, with jitter and shimmer), with the routes back to sound they have: the channel vocoder (in `temporal_envelope`), the phase vocoder, the synchrosqueezed STFT (in `spectra`) and partials; and sound quilts, made from a sound through its cochleagram |
| `spatial` | `binaural`, `spatialization`, `hrir_data`, `reverb` | two ears, heads and rooms |
| `texture` | `stats`, `grad`, `synth` | sound texture statistics and synthesis |

## Plotting

`plotting.py` holds the `plot_*` functions and `overview`, and is imported only
inside `.plot()` methods.
Every view and every analysis result that is not a view (`Sound`, `STFT`,
`TVSTFT`, `Subbands`) has `.plot()`; a view with no single picture keeps
`View.plot`, which refuses with its `no_plot` sentence naming what to plot
instead (docs/design/layout/plotting.md).

## Imports

Import order is kept module by module, not by folder: `sources/ripples`
imports frames and views, and views import `core`. `tests/test_layers.py`
fails when the module-level imports form a cycle, or when `core` imports
anything outside `core` at module level.

![Import graph](layout.svg)

The diagram is drawn from the source by `python tools/draw_layout.py`, and
`tests/test_layers.py` fails when it is out of date. Each module sits one row
above the highest module it imports at module level, so gray arrows point
down; the color is its folder.

The red dashed arrows are imports inside a function that point back up. They
exist so that calls chain in a notebook: `Sound.envelope()` and
`Subbands.envelopes()` return a `TemporalEnvelope`, and `STFT * mask`,
`TVSTFT * mask` and `Subbands * mask` take a `Mask`; `Sound * dB` is
refused with a hint. None of them runs at import, so they close no cycle
there; all of them are listed by name in the test,
so a new one has to be added there on purpose. Every `.plot()` reaches into
`plotting` the same way.

`so.source_filter_synthesize` sits in `sources` and imports the views it
reads (`spectral_envelope`) at module level, which is allowed because views
never import it back. It reads an F0 track as `.t` and `.f0`, an envelope as
`env(t, f)` or a grid, and an aperiodicity as its grid, rather than checking
their types, as `harmonic_complex` and `klatt_synthesize` do.

## Names

A name with a leading underscore is internal to sonore: it may be imported
between sonore's modules, across folders too (`Envelopes` builds on the
filterbank's `_PaddedBands`), but it is never part of the API, never in
`__all__`, and may change without notice. Only names without an underscore are for users.

`import sonore as so` re-exports the public names from every folder, so
code written against `so.` doesn't need to know where anything lives. The
texture names stay under `so.texture`; synthesis is `sonore.texture.synth`.
