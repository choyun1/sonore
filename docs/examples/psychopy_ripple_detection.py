"""Ripple detection: a small PsychoPy experiment with stimuli from sonore.

On each trial the listener hears two sounds, one after the other. Both are
log-spaced tones with random phases (the classic ripple carrier). In one of
them, chosen at random, the tones' levels are modulated by a spectrotemporal
ripple drifting at 4 Hz with 2 cycles per octave; the other is flat. The
listener presses 1 or 2 for the interval that had the ripple. One PsychoPy
staircase lowers the ripple's modulation depth after two correct answers in
a row and raises it after each wrong one (2-down 1-up), which converges on
the depth detected 70.7% of the time (Levitt, 1971, J. Acoust. Soc. Am.
49, 467-477). The settings and their
reasons are below, and the script prints them when it starts, then each
trial, the reversals and the threshold.

sonore makes the sounds and PsychoPy runs everything else: the window, the
keys, the staircase and the data file. As docs/psychopy.md explains, every
sound is turned down by the same REDUCTION_DB before PsychoPy plays it, so
the ripple depth is the only thing that changes from trial to trial.

Run it, with headphones on and the volume low to start with:

    pip install psychopy sonore          # Python 3.11 or 3.12
    python psychopy_ripple_detection.py

It takes a few minutes and writes the trials to a CSV file next to
this script. Press Escape to stop early.
"""

import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from psychopy import prefs

# PsychoPy's default sound library, psychtoolbox, opens a device with all of
# its channels. On Linux with PipeWire or PulseAudio the shared devices
# report 32 or 128 channels, so psychtoolbox refuses a two-channel sound,
# and the first device it finds is the sound card itself, already in use,
# which crashed it on one laptop. PsychoPy's sounddevice library plays a
# two-channel sound on those shared devices; on Linux it needs the system's
# PortAudio library (portaudio on Arch, libportaudio2 on Debian and Ubuntu).
AUDIO_LIBRARY = "sounddevice" if sys.platform.startswith("linux") else "ptb"
prefs.hardware["audioLib"] = [AUDIO_LIBRARY]

from psychopy import core, data, event, logging, sound, visual  # noqa: E402

# PsychoPy logs a warning for every sound when no speaker is named in its
# preferences, and prints its log after the results; show only errors.
logging.console.setLevel(logging.ERROR)

import sonore as so  # noqa: E402
from sonore import dB  # noqa: E402

FS = 48000  # make the sounds at the sound card's rate, so PsychoPy does not resample
INTERVAL_DURATION = 0.5  # seconds per sound
GAP_DURATION = 0.4  # silence between the two sounds
RAMP_DURATION = 0.01  # raised-cosine onset and offset
RIPPLE_RATE = 4.0  # Hz; positive drifts downward in frequency
RIPPLE_DENSITY = 2.0  # cycles per octave
F_LO, F_HI = 250.0, 8000.0  # the carrier's frequency range

# The sounds come out of sonore at RMS 1 and their peaks reach about 5, so
# 20 dB down keeps every sample below 1. The same reduction for every
# sound keeps the two intervals equally loud.
REDUCTION_DB = 20.0

# One staircase on the modulation depth m in dB, 20*log10(m), as ripple
# thresholds are usually reported: 0 dB is full modulation (m = 1). Until
# the first reversal it steps down after every correct answer (PsychoPy's
# initial rule), to reach the threshold region quickly; from then on it is
# 2-down 1-up. Steps are 4 dB until the first reversal and 2 dB after. It
# stops at the eighth reversal, and the threshold is the mean depth at the
# last six, leaving out the first two, made while still homing in.
START_DEPTH_DB = -2.0
STEP_SIZES_DB = [4.0, 2.0]
N_REVERSALS = 8
REVERSALS_FOR_THRESHOLD = 6
MIN_DEPTH_DB, MAX_DEPTH_DB = -40.0, 0.0

# The terminal shows each trial as it is answered, so the experiment fills
# the screen to keep it out of the listener's sight. Set False to test the
# script in a window.
FULL_SCREEN = True


def ripple_interval(depth: float, rng: np.random.Generator) -> so.Sound:
    """One 0.5 s sound: a ripple of linear modulation depth ``depth``
    (0 is flat), with fresh carrier phases every time."""
    pattern = so.Ripple(RIPPLE_RATE, RIPPLE_DENSITY, depth=depth, phase=rng.uniform(0, 2 * np.pi))
    snd = so.ripple_sound(pattern, INTERVAL_DURATION, FS, f_lo=F_LO, f_hi=F_HI, rng=rng)
    return snd.ramp(RAMP_DURATION)


def trial_sound(depth: float, ripple_interval_number: int, rng: np.random.Generator) -> so.Sound:
    """Both intervals and the gap between them as one sound, so their timing
    is fixed by the samples rather than by two separate play calls."""
    intervals = [ripple_interval(0.0, rng), ripple_interval(0.0, rng)]
    intervals[ripple_interval_number - 1] = ripple_interval(depth, rng)
    gap = so.silence(GAP_DURATION, FS)
    quiet = (so.concat([intervals[0], gap, intervals[1]]) - REDUCTION_DB * dB).to_stereo()
    if quiet.peak >= 1:
        raise RuntimeError(f"peak {quiet.peak:.2f} would clip; raise REDUCTION_DB")
    return quiet


def print_design() -> None:
    print("Ripple detection, two intervals, one with the ripple (chance is 50%)")
    print(f"  ripple: {RIPPLE_RATE:g} Hz, {RIPPLE_DENSITY:g} cyc/oct, tones {F_LO:g} to {F_HI:g} Hz")
    print(f"  sounds: {INTERVAL_DURATION:g} s each, {GAP_DURATION:g} s apart, {REDUCTION_DB:g} dB down")
    print(
        f"  staircase: one, on depth 20*log10(m), starting at {START_DEPTH_DB:g} dB; 1-down 1-up until "
        f"the first reversal, then 2-down 1-up (70.7% correct)"
    )
    print(
        f"  steps: {STEP_SIZES_DB[0]:g} dB until the first reversal, {STEP_SIZES_DB[1]:g} dB after; "
        f"depth kept between {MIN_DEPTH_DB:g} and {MAX_DEPTH_DB:g} dB"
    )
    print(f"  stops after {N_REVERSALS} reversals; threshold = mean of the last {REVERSALS_FOR_THRESHOLD}")
    print(f"  sound library: {AUDIO_LIBRARY}")
    print("The lines below show where each ripple was: keep this terminal out of the listener's sight.\n")


def print_results(staircase: data.StairHandler, rows: list[dict]) -> str:
    """Print the run's summary and return the line shown on screen."""
    n_correct = sum(row["correct"] for row in rows)
    print(f"\ntrials: {len(rows)}, correct: {n_correct} ({100 * n_correct / max(len(rows), 1):.0f}%)")
    print("reversals (trial: depth):")
    used_from = len(staircase.reversalIntensities) - REVERSALS_FOR_THRESHOLD
    for index, (trial_index, depth_db) in enumerate(
        zip(staircase.reversalPoints, staircase.reversalIntensities, strict=True)
    ):
        note = "  (in threshold)" if index >= used_from and used_from >= 0 else ""
        print(f"  {index + 1}. trial {trial_index + 1}: {depth_db:.1f} dB{note}")
    reversals = staircase.reversalIntensities[-REVERSALS_FOR_THRESHOLD:]
    if len(reversals) < REVERSALS_FOR_THRESHOLD:
        message = "Stopped before the staircase finished."
    else:
        threshold_db = float(np.mean(reversals))
        spread_db = float(np.std(reversals, ddof=1))
        message = f"Threshold: {threshold_db:.1f} dB (modulation depth {10 ** (threshold_db / 20):.2f})"
        print(f"{message}, standard deviation across those reversals {spread_db:.1f} dB")
    return message


def show(window: visual.Window, text: str) -> None:
    visual.TextStim(window, text=text, height=0.07, wrapWidth=1.6).draw()
    window.flip()


def wait_for_key(keys: list[str]) -> str:
    key = event.waitKeys(keyList=keys + ["escape"])[0]
    if key == "escape":
        raise KeyboardInterrupt
    return key


def main() -> None:
    rng = np.random.default_rng()
    out_path = Path(__file__).with_name(f"ripple_detection_{datetime.now():%Y%m%d_%H%M%S}.csv")
    staircase = data.StairHandler(
        startVal=START_DEPTH_DB,
        stepType="lin",
        stepSizes=STEP_SIZES_DB,
        nUp=1,
        nDown=2,
        applyInitialRule=True,
        nReversals=N_REVERSALS,
        minVal=MIN_DEPTH_DB,
        maxVal=MAX_DEPTH_DB,
    )
    print_design()
    # Full screen, because this terminal prints each trial, including where
    # the ripple was, and the listener should not see it.
    window = visual.Window(fullscr=FULL_SCREEN, size=(900, 600), color="black", units="height")
    rows = []
    try:
        show(
            window,
            "Each trial has two sounds.\nOne of them wobbles.\n\n"
            "Press 1 or 2 for the one that wobbled.\n\nPress space to start.",
        )
        wait_for_key(["space"])
        for depth_db in staircase:
            ripple_interval_number = int(rng.integers(1, 3))
            stimulus = trial_sound(10 ** (depth_db / 20), ripple_interval_number, rng)
            show(window, "+")
            core.wait(0.5)
            # hamming=False: the ramps are already in the sound, and the
            # sounddevice library would otherwise fade the edges again.
            played = sound.Sound(stimulus.data, sampleRate=stimulus.fs, hamming=False)
            played.play()
            core.wait(stimulus.duration)
            show(window, "1 or 2?")
            answer = int(wait_for_key(["1", "2"]))
            correct = answer == ripple_interval_number
            n_reversals_before = len(staircase.reversalIntensities)
            staircase.addResponse(int(correct))
            reversal = len(staircase.reversalIntensities) > n_reversals_before
            print(
                f"trial {len(rows) + 1:2d}: depth {depth_db:6.1f} dB, ripple in {ripple_interval_number}, "
                f"answered {answer}, {'correct' if correct else 'wrong'}{', reversal' if reversal else ''}"
            )
            rows.append(
                {
                    "depth_db": depth_db,
                    "ripple_interval": ripple_interval_number,
                    "answer": answer,
                    "correct": int(correct),
                    "reversal": int(reversal),
                }
            )
            show(window, "Correct" if correct else "Wrong")
            core.wait(0.4)
    except KeyboardInterrupt:
        pass
    finally:
        with out_path.open("w", newline="") as file:
            fields = ["depth_db", "ripple_interval", "answer", "correct", "reversal"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    message = print_results(staircase, rows)
    print(f"Trials saved to {out_path}")
    show(window, message + "\n\nPress any key to close.")
    event.waitKeys()
    window.close()
    core.quit()


if __name__ == "__main__":
    main()
