"""Ripple detection: a small PsychoPy experiment with stimuli from sonore.

On each trial the listener hears two sounds, one after the other. Both are
log-spaced tones with random phases (the classic ripple carrier). In one of
them, chosen at random, the tones' levels are modulated by a spectrotemporal
ripple drifting at 4 Hz with 2 cycles per octave; the other is flat. The
listener presses 1 or 2 for the interval that had the ripple. PsychoPy's
staircase lowers the ripple's modulation depth after two correct answers in
a row and raises it after each wrong one (2-down 1-up), which converges on
the depth detected 70.7% of the time (Levitt, 1971).

sonore makes the sounds and PsychoPy runs everything else: the window, the
keys, the staircase and the data file. As docs/psychopy.md explains, every
sound is turned down by the same REDUCTION_DB before PsychoPy plays it, so
the ripple depth is the only thing that changes from trial to trial.

Run it, with headphones on and the volume low to start with:

    pip install psychopy sonore          # Python 3.11 or 3.12
    python psychopy_ripple_detection.py

It takes about five minutes and writes the trials to a CSV file next to
this script. Press Escape to stop early.
"""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from psychopy import core, data, event, sound, visual

import sonore as so
from sonore import dB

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

# The staircase works on the modulation depth m in dB, 20*log10(m), as
# ripple thresholds are usually reported: 0 dB is full modulation (m = 1).
START_DEPTH_DB = -2.0
STEP_SIZES_DB = [4.0, 2.0]  # larger steps until the second reversal
N_REVERSALS = 8
REVERSALS_FOR_THRESHOLD = 6  # the threshold averages the last six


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
        nReversals=N_REVERSALS,
        minVal=-40.0,
        maxVal=0.0,
    )
    window = visual.Window(size=(900, 600), color="black", units="height")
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
            played = sound.Sound(stimulus.data, sampleRate=stimulus.fs)
            played.play()
            core.wait(stimulus.duration)
            show(window, "1 or 2?")
            answer = int(wait_for_key(["1", "2"]))
            correct = answer == ripple_interval_number
            staircase.addResponse(int(correct))
            rows.append(
                {
                    "depth_db": depth_db,
                    "ripple_interval": ripple_interval_number,
                    "answer": answer,
                    "correct": int(correct),
                }
            )
            show(window, "Correct" if correct else "Wrong")
            core.wait(0.4)
    except KeyboardInterrupt:
        pass
    finally:
        with out_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["depth_db", "ripple_interval", "answer", "correct"])
            writer.writeheader()
            writer.writerows(rows)

    reversals = staircase.reversalIntensities[-REVERSALS_FOR_THRESHOLD:]
    if len(reversals) == REVERSALS_FOR_THRESHOLD:
        threshold_db = float(np.mean(reversals))
        message = f"Threshold: {threshold_db:.1f} dB (modulation depth {10 ** (threshold_db / 20):.2f})"
    else:
        message = "Stopped before the staircase finished."
    print(message, f"\nTrials saved to {out_path}")
    show(window, message + "\n\nPress any key to close.")
    event.waitKeys()
    window.close()
    core.quit()


if __name__ == "__main__":
    main()
