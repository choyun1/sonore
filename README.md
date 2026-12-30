<h1><a href="https://choyun1.github.io/sonore/gallery/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/choyun1/sonore/main/docs/logo/sonore-banner-mark-dark.svg"><img alt="sonore gallery" src="https://raw.githubusercontent.com/choyun1/sonore/main/docs/logo/sonore-banner-mark-light.svg" height="56"></picture></a><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/choyun1/sonore/main/docs/logo/sonore-banner-name-dark.svg"><img alt="sonore" src="https://raw.githubusercontent.com/choyun1/sonore/main/docs/logo/sonore-banner-name-light.svg" height="56"></picture></h1>

[![tests](https://github.com/choyun1/sonore/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/choyun1/sonore/actions/workflows/tests.yml) [![PyPI](https://img.shields.io/pypi/v/sonore)](https://pypi.org/project/sonore/) [![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/sonore/) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23086165.svg)](https://doi.org/10.5281/zenodo.23086165)

sonore is a Python library for making, changing and analyzing the sounds used
in hearing research, such as tones, harmonic complexes, shaped noises, voices,
sound textures, binaural cues, and rooms. It is written for students, teachers,
and researchers, including people who are new to Python, and it is meant to be
used in Jupyter notebooks, where a sound on the last line of a cell plays.

The name comes from Pierre Schaeffer's *objet sonore*, a sound taken as a
thing in its own right and studied for how it is heard. The logo is drawn from
the spectrogram of
[sonore saying its own name](https://choyun1.github.io/sonore/gallery/sourcefilter.html#d-fl1)
with its formant synthesizer.

<!-- Contents: one entry per ## section, in order (tests/test_docs.py checks it). -->
<table><tr><td>

<small><b>Contents</b><br>
1&ensp;Using it<br>
&emsp;1.1&ensp;[An example](#an-example)<br>
&emsp;1.2&ensp;[Install](#install)<br>
&emsp;1.3&ensp;[Status](#status)<br>
&emsp;1.4&ensp;[Sounds, frames and views](#sounds-frames-and-views)<br>
&emsp;1.5&ensp;[What is in the library](#what-is-in-the-library)<br>
&emsp;1.6&ensp;[Related projects](#related-projects)<br>
2&ensp;The project<br>
&emsp;2.1&ensp;[Contributing and open work](#contributing-and-open-work)<br>
&emsp;2.2&ensp;[How sonore was developed](#how-sonore-was-developed)<br>
&emsp;2.3&ensp;[License and citation](#license-and-citation)</small>

</td></tr></table>

## An example

The code below mixes a 1 kHz tone with noise whose level is 5 dB higher than
the tone's. In sonore, a change of level is written in decibels, as in
`noise + 5 * dB`.

```python
import sonore as so
from sonore import dB

fs = 44100
tone = so.pure_tone(1.0, fs, 1000).ramp(10e-3) - 30 * dB
noise = so.gaussian_noise(1.0, fs, rng=0).ramp(10e-3) - 30 * dB
tone + (noise + 5 * dB)  # the tone at -5 dB signal-to-noise ratio
```

The figure shows the spectrogram of the result. You can
[listen to it](https://choyun1.github.io/sonore/#tone-in-noise) on sonore's
website, which has three more examples of this kind.

![Spectrogram of a 1 kHz tone in noise](https://raw.githubusercontent.com/choyun1/sonore/main/docs/landing/tone-in-noise.png)

There are several ways to try sonore without installing it:

- The [website](https://choyun1.github.io/sonore/) has a code cell that runs
  sonore in the browser through Pyodide.
- The [listening gallery](https://choyun1.github.io/sonore/gallery/) has about
  thirty pages on topics such as streaming, pitch, voices, textures, and
  spatial hearing. Each page plays its sounds next to plots of the same audio
  and the code that made them.
- The [Colab tutorial](https://colab.research.google.com/github/choyun1/sonore/blob/main/docs/notebooks/start.ipynb)
  introduces sonore in a notebook.
- [sonore-sketch](https://choyun1.github.io/sonore-sketch/) is a separate web
  page where you can draw speech, a spectrogram, or a modulation spectrum and
  hear the sound sonore makes from the drawing.

## Install

```bash
pip install "sonore[notebook]"
```

sonore needs Python 3.11 or later. The optional extras are `sofa` (reading
HRIR files), `play` (playback through sounddevice), `live` (microphone input),
and `dev` (the tests and linters). To pass sonore sounds to a PsychoPy
experiment, see [Playing sonore sounds in PsychoPy](https://github.com/choyun1/sonore/blob/main/docs/psychopy.md).

## Status

sonore has not reached version 1.0, so its API may change between releases
without warning. It has not yet been fully validated for research use, so
please check any result you rely on against an independent implementation.
Changes in each release are listed in
[CHANGELOG.md](https://github.com/choyun1/sonore/blob/main/CHANGELOG.md).

## Sounds, frames and views

A `Sound` in sonore is an object holding its samples and its sampling rate. An
analysis maps those samples to other numbers. Some analyses keep all the
information, so the samples can be recovered exactly; sonore calls them
frames, like the STFT with its phases. Others discard some of it to make the
rest explicit, like a spectrogram's magnitudes or a pitch track; sonore calls
them views, and each one states what it discards. A source is a function that
makes a `Sound` from parameters, such as an F0 or a list of formants.

```python
snd = so.harmonic_complex(1.0, 44100, 200)   # a source: a sound from parameters
stft = so.STFT(snd)                          # a frame: all of the sound, as time-frequency coefficients
stft.to_sound()                              # the same samples back
spectrum = so.Spectrum.from_sound(snd)       # a view: the level at each frequency
print(spectrum.discards)                     # prints what this view discards
spectrum.to_sound(1.0, 44100)                # a noise with the same spectrum
```

## What is in the library

The package's folders follow the same division. The
[API reference](https://choyun1.github.io/sonore/api/) has one page per folder,
and [docs/library.md](https://github.com/choyun1/sonore/blob/main/docs/library.md)
lists every module, the conventions the library follows, and the kinds of
studies it was written for.

| Folder | What it holds |
|---|---|
| [`core`](https://choyun1.github.io/sonore/api/core.html) | `Sound`, levels in decibels, mixing, filtering and other processing, and streaming of analyses one block at a time |
| [`sources`](https://choyun1.github.io/sonore/api/sources.html) | tones, harmonic complexes, noises, glottal pulses, a Klatt-style formant synthesizer, spectrotemporal ripples, and event trains |
| [`frames`](https://choyun1.github.io/sonore/api/frames.html) | filterbanks on the ERB, octave, mel, or linear scale, and Gabor frames (the STFT), each with an exact inverse |
| [`views`](https://choyun1.github.io/sonore/api/views.html) | spectra, envelopes, modulation spectra, cepstra, MFCCs, linear prediction, F0 and formant tracks, voice measures, the phase vocoder, and sound quilts |
| [`spatial`](https://choyun1.github.io/sonore/api/spatial.html) | interaural time and level differences, HRIR rendering of static and moving sources, and synthetic room impulse responses |
| [`texture`](https://choyun1.github.io/sonore/api/texture.html) | the texture statistics and synthesis of McDermott & Simoncelli (2011) |

sonore does not run experiments, calibrate levels to dB SPL, or model the ear
or perception.

## Related projects

These tools do what sonore leaves out, or overlap with it:

- [slab](https://github.com/DrMarc/slab) handles calibrated levels, playback,
  and adaptive staircases, and stores sounds the same way as sonore
  ([converting between them](https://github.com/choyun1/sonore/blob/main/docs/library.md#working-with-slab-and-sonore-sketch)).
- [PsychoPy](https://www.psychopy.org/) runs experiments.
- The [Auditory Modeling Toolbox](https://amtoolbox.org/) (MATLAB/Octave),
  [torch_amt](https://github.com/StefanoGiacomelli/torch_amt) (PyTorch) and
  [brian2hears](https://brian2hears.readthedocs.io/) model the auditory system.
- [MoSQITo](https://github.com/Eomys/MoSQITo) computes loudness, sharpness,
  roughness, and other sound quality metrics.
- [Parselmouth](https://github.com/YannickJadoul/Parselmouth) (Praat in
  Python) and [pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder)
  (WORLD) analyze and synthesize speech.
- [librosa](https://librosa.org/) analyzes music and audio,
  [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) simulates rooms
  from their geometry, and [pyfar](https://pyfar.org/) and
  [sofar](https://github.com/pyfar/sofar) handle acoustics data and SOFA files.

## Contributing and open work

[CONTRIBUTING.md](https://github.com/choyun1/sonore/blob/main/CONTRIBUTING.md)
explains how to report a problem or propose a change. Planned work is listed in
the [open issues](https://github.com/choyun1/sonore/issues), and finished
roadmap items are in
[docs/roadmap-done.md](https://github.com/choyun1/sonore/blob/main/docs/roadmap-done.md).
The works sonore implements or cites are listed in
[docs/references.md](https://github.com/choyun1/sonore/blob/main/docs/references.md).

A full clone is large (about 340 MB), mostly because of the gallery's audio
and figures. The commands below fetch only the code and the tests:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/choyun1/sonore
cd sonore
git sparse-checkout set src tests tools
pip install -e ".[dev]"
```

## How sonore was developed

sonore began as sigtools, the code I (Adrian Cho) wrote in graduate school to
make psychoacoustic stimuli
([migrating from sigtools](https://github.com/choyun1/sonore/blob/main/docs/migrating-from-sigtools.md)).
The 0.2 redesign and everything since were developed together with Claude,
Anthropic's AI assistant, in chat sessions during 2026.

Claude wrote most of the code, tests, documentation, and gallery since 0.2,
drafted the design documents, ran the numerical checks and profiling, and
looked up and checked citations. I decided what sonore is for and what goes in
it, including its API conventions and architecture, chose the texture
recordings, and set the working rules: implement from the papers, verify
every claim numerically, document every deviation and data choice, and write a
design document before large features. I reviewed and applied each patch. The
rules are written out in
[docs/design/philosophy.md](https://github.com/choyun1/sonore/blob/main/docs/design/philosophy.md).

I have not read every line by hand. A code audit went through every module of
`src/sonore`, one sitting per module
([issue #48](https://github.com/choyun1/sonore/issues/48)). For each module,
Claude wrote a reading guide listing every claim the code makes, the test
behind it, the lines no test runs, and what happened when the code was
deliberately broken. I read the guide and parts of the code, and each sitting
fixed the bugs it found and the gaps in the tests. Beyond the audit, sonore is
checked by its test suite, by finite-difference and dense-matrix checks of the
mathematics, by cross-checks against independent implementations (listed in
[docs/references.md](https://github.com/choyun1/sonore/blob/main/docs/references.md#reference-implementations)),
and by listening to the gallery. I am responsible for sonore's correctness. If
something is wrong, please open an issue.

## License and citation

MIT; see [LICENSE](https://github.com/choyun1/sonore/blob/main/LICENSE). `pitch_adaptive_envelope`
(CheapTrick) and `band_aperiodicity` (D4C) are written from Morise's papers, not ported from WORLD's
code, and sonore's F0 tracker is its own, not WORLD's. If sonore is useful in your research, please cite
it using [CITATION.cff](https://github.com/choyun1/sonore/blob/main/CITATION.cff); the
*Cite this repository* button in the GitHub sidebar gives the same citation in APA and BibTeX.

Every release is archived on Zenodo. The all-versions DOI
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23086165.svg)](https://doi.org/10.5281/zenodo.23086165)
always points to the latest version. Each version also has its own DOI; cite the version you used.

- 0.11.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25502777.svg)](https://doi.org/10.5281/zenodo.25502777)
- 0.10.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23770426.svg)](https://doi.org/10.5281/zenodo.23770426)
- 0.9.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23745468.svg)](https://doi.org/10.5281/zenodo.23745468)
- 0.8.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23463707.svg)](https://doi.org/10.5281/zenodo.23463707)
- 0.7.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23358082.svg)](https://doi.org/10.5281/zenodo.23358082)
- 0.6.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23289306.svg)](https://doi.org/10.5281/zenodo.23289306)
- 0.5.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23148920.svg)](https://doi.org/10.5281/zenodo.23148920)
- 0.4.0: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23114390.svg)](https://doi.org/10.5281/zenodo.23114390)
- 0.3.1: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23086166.svg)](https://doi.org/10.5281/zenodo.23086166)
