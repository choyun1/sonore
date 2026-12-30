# Playing sonore sounds in PsychoPy

sonore makes and analyzes sounds, and [PsychoPy](https://www.psychopy.org/)
runs experiments: it shows the screen, takes responses and plays the sounds.
This page shows how to hand a sonore sound to PsychoPy, either as samples in
memory or as a WAV file.

**In short.** Turn every stimulus of the experiment down by the same number
of decibels, enough that the loudest peak of the loudest stimulus stays
below 1. Then pass the samples to PsychoPy together with their sampling
rate, or save them as WAV files. sonore itself needs no change for this.

Every number on this page comes from
[`tools/measure_psychopy_handoff.py`](../tools/measure_psychopy_handoff.py),
run on 2026-12-30 with PsychoPy 2026.2.5 (its default sound backend,
psychtoolbox 3.0.19) and sonore 0.11.0 on Python 3.12 under Linux. That
machine has no sound card, so the script stands in a virtual one that writes
what it receives to a file: two channels of 32-bit integer samples at
48 kHz. The script reads that file back and compares it with what was sent.
What could not be tested is listed [at the end](#what-has-not-been-tested).

## Installing

PsychoPy 2026.2 runs on Python 3.10 to 3.12 and sonore needs Python 3.11 or
later, so use Python 3.11 or 3.12. In a fresh environment:

```bash
pip install psychopy sonore
```

The two installed together without conflicts on Python 3.12. The PsychoPy app
brings its own Python, and its package manager should be able to install
sonore from PyPI, but that route has not been tried.

## Why sounds are turned down first

sonore scales the sounds it makes to an RMS of 1, so that levels can be
compared and changed in decibels (`snd - 10*dB`). PsychoPy, like a sound
card, expects samples between -1 and 1. A sound at RMS 1 goes past that: a
pure tone peaks at 1.41, a second of white noise at 4.7, and the speech
recordings in `docs/speech/` at 6.1 to 13.2.

Samples beyond 1 are clipped, without a warning. A 1 kHz tone at RMS 1,
played in both ears, reached the virtual sound card with 22,000 of its
48,000 samples cut off at full scale, which is heard as distortion. So the sound has to come down
before PsychoPy plays it.

Turn **every stimulus of an experiment down by the same amount**. One
shared reduction keeps the level differences you designed: two tones 6 dB
apart, both turned down 20 dB, arrived 6.000 dB apart. Scaling each sound
to its own peak (`snd.normalize(peak=0.9)` or `so.normalize(sounds,
peak=0.9)`) would make every stimulus peak at the same value and erase
those differences.

The reduction is set by the loudest peak in the whole stimulus set:

```python
import numpy as np
import sonore as so
from sonore import dB

fs = 48000
stimuli = {
    "tone": so.pure_tone(0.5, fs, 1000).ramp(0.01),
    "softer tone": so.pure_tone(0.5, fs, 1000).ramp(0.01) - 10 * dB,
    "noise": so.gaussian_noise(0.5, fs, rng=1).ramp(0.01),
}

# One reduction for the whole set, in whole decibels, so that the
# loudest peak ends up at 0.9 or below.
loudest_peak = max(snd.peak for snd in stimuli.values())
reduction = np.ceil(20 * np.log10(loudest_peak / 0.9))
ready = {name: (snd - reduction * dB).to_stereo() for name, snd in stimuli.items()}
```

Write the reduction down with the experiment: it ties the numbers in your
code to the level the listener hears once the equipment is calibrated
(see [Levels in dB SPL](#levels-in-db-spl)).

## Route 1: pass the samples

`snd.data` is a NumPy array with one row per sample and one column per
channel, which is the layout PsychoPy takes.

```python
from psychopy import core, sound

tone = sound.Sound(ready["tone"].data, sampleRate=ready["tone"].fs)
tone.play()
core.wait(tone.duration)
```

When no sound device is chosen in PsychoPy's preferences (Hardware, audio
device), PsychoPy uses the first one it finds and logs a warning saying so;
choose the headphones there so the sound goes where you expect.

**Always pass `sampleRate=snd.fs`.** Without it, PsychoPy assumes the
samples are at the sound card's rate. A 1 kHz tone made at 44.1 kHz and
played on the 48 kHz device without `sampleRate` came out at 1088 Hz and
0.459 s instead of 0.5 s, with no error. With `sampleRate` given, PsychoPy
resampled it and it came out at 1000 Hz and 0.5 s. Making the stimuli at the
sound card's rate (often 48 kHz) avoids the resampling altogether.

Measured on the virtual device, a 48 kHz array went through unchanged
(within 2e-8, the precision of 32-bit floats). A mono sound was played the
same in both ears. A two-channel sound, such as one from `so.move_sound` or
`so.apply_itd_ild`, keeps its channels: the first column is the left ear.

PsychoPy's `hamming` option, on by default, ramps the notes PsychoPy makes
itself; it did not change the samples of an array. Put onset and offset
ramps on in sonore, with `snd.ramp(duration)`, as in the example above.

## Route 2: save WAV files

```python
from pathlib import Path

Path("stimuli").mkdir(exist_ok=True)
for name, snd in ready.items():
    snd.save(f"stimuli/{name}.wav", subtype="FLOAT")
```

Then give PsychoPy the file name, in code with `sound.Sound("stimuli/tone.wav")`
or in the Builder's Sound component. A WAV file carries its own sampling
rate, which PsychoPy read: a 44.1 kHz file played on the 48 kHz device came
out at the right pitch and length.

`subtype="FLOAT"` keeps the samples exactly. Without it, `save` writes
16-bit integers, which changed the samples by up to 3e-5 (the 16-bit step)
and clip anything beyond 1. `save` warns when a sound peaks above 1, so the
warning is a sign that the reduction is too small.

Files suit the Builder and let others rerun the experiment with exactly the
same stimuli. Passing samples suits stimuli that are made fresh on each
trial, such as a new noise sample every time.

## A complete experiment

[`docs/examples/psychopy_ripple_detection.py`](examples/psychopy_ripple_detection.py)
is a whole experiment to run once both packages are installed. Each trial
plays two sounds, and one of them carries a spectrotemporal ripple made
with `so.Ripple` and `so.ripple_sound`. The listener presses 1 or 2 for the
interval with the ripple. PsychoPy runs the window, the keys, a 2-down 1-up
staircase on the ripple's depth, and the data file. sonore makes the sounds,
and every sound gets the same 20 dB reduction, so the ripple depth is the
only thing that changes from trial to trial.

[`tools/measure_psychopy_ripple_example.py`](../tools/measure_psychopy_ripple_example.py)
runs the script with no person, screen or sound card. The keys come from a
simulated listener whose 70.7% point is at -12.7 dB. In two runs on
2026-12-30, the staircase finished after 16 trials, with a threshold of
-13.0 dB in the first. Every sound PsychoPy was given ran at 48 kHz, peaked
below 0.5, matched the script's sound to within 2e-8, and had its two intervals
within 0.05 dB of each other in RMS. Whether the task feels right to a
listener can only be judged by running it.

## Levels in dB SPL

The reduction fixes the level in the computer, not the level at the ear,
which also depends on the computer's volume setting and the headphones. To
know the level in dB SPL, fix the volume, play a calibration tone made the
same way as the stimuli (for example a 1 kHz tone at RMS 1, turned down by
the same reduction), and measure it with a sound level meter and an
artificial ear or coupler. Every stimulus is then that many decibels above
or below the tone, as sonore's `so.relative_db` reports.
[slab](https://github.com/DrMarc/slab) has tools for calibrated levels.

## What has not been tested

The measurements above show what PsychoPy hands to a sound card. These were
not tried and need a real computer:

- Listening on real headphones or speakers, on macOS or Windows.
- The PsychoPy app and its package manager, and the Builder's Sound
  component.
- PsychoPy's other sound backend (sounddevice), and anything about timing
  or latency.
- A sound card with more than two channels: the virtual one reported 128,
  and PsychoPy then refused a two-channel sound until the script told it
  the device had two. The same may happen with a multichannel audio
  interface.

To try it, run Route 1 on a computer with headphones, starting with the
volume low: you should hear a short 1 kHz tone, smooth at onset and offset.
