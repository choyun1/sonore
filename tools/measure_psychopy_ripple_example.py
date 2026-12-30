"""Run docs/examples/psychopy_ripple_detection.py from start to finish
without a person, a screen or a sound card, and measure what it played.

This runs sonore and PsychoPy, so it measures rather than checks a formula.
It needs Linux with ALSA and Xvfb, and a Python with both packages, as
tools/measure_psychopy_handoff.py describes:

    xvfb-run -a /tmp/psychopy-env/bin/python tools/measure_psychopy_ripple_example.py [ptb]

On Linux the script plays through PsychoPy's sounddevice library, which
needs the system's PortAudio (libportaudio2 on Debian and Ubuntu); pass
``ptb`` to run it with psychtoolbox instead. PsychoPy's window needs GLU
(libglu1-mesa).

ALSA's default device writes what it receives (two channels, 32-bit, 48 kHz)
to a file that is emptied as it goes, so PsychoPy plays through a real
device driver with no sound card. (ALSA's plain null device made
psychtoolbox stall when PsychoPy closed a finished sound.)

What a sound card receives from PsychoPy was measured on its own, sample by
sample, by tools/measure_psychopy_handoff.py. This script reads the copy
PsychoPy keeps of each sound instead, because a device with no clock plays
faster than real time and a long run of it cannot be recorded faithfully.

Keys are pressed by a simulated listener whose chance of picking the
rippled interval rises from 50% (guessing) to 100% along a logistic curve in
depth (dB) centered at SIMULATED_MIDPOINT_DB. A 2-down 1-up staircase should
settle near the depth this listener gets right 70.7% of the time.

What it measures:

- whether the script runs to its end, and how many trials it takes;
- the staircase's threshold against the simulated listener's 70.7% point
  (one run of a random staircase, so expect a few dB either way);
- for each trial, what PsychoPy was given to play: its sampling rate and
  the device's, its peak (must stay below 1), how far it is from the sound
  the script made, and the RMS of each interval, which should be equal for
  the flat and the rippled one because every sound is turned down by the
  same amount.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "docs" / "examples" / "psychopy_ripple_detection.py"
DEVICE_FS = 48000
SIMULATED_MIDPOINT_DB = -12.0  # depth the simulated listener gets right 75% of the time
SIMULATED_SLOPE_DB = 2.0  # logistic spread


def use_file_sound_card(workdir: Path) -> None:
    """Make ALSA's default device write what it gets to a file, before
    psychtoolbox loads. The device has no clock and takes silence as fast as
    it can, so a thread empties the file every half second to keep it from
    filling the disk; what it held is not needed here."""
    device_file = workdir / "device.raw"
    (workdir / ".asoundrc").write_text(
        f"""
pcm.!default {{
    type plug
    slave {{ pcm "record_to_file"; format S32_LE; channels 2; rate {DEVICE_FS} }}
}}
pcm.record_to_file {{ type file; slave.pcm "null"; file "{device_file}"; format "raw" }}
"""
    )
    os.environ["HOME"] = str(workdir)

    def keep_emptying():
        while True:
            time.sleep(0.5)
            if device_file.exists():
                os.truncate(device_file, 0)

    threading.Thread(target=keep_emptying, daemon=True).start()
    import psychtoolbox.audio as ptb_audio

    real_get_devices = ptb_audio.get_devices

    # ALSA's file device reports 128 channels; say 2, like headphones.
    def two_channel_default(*args, **kwargs):
        devices = [d for d in real_get_devices(*args, **kwargs) if d["DeviceName"] == "default"]
        for device in devices:
            device["NrOutputChannels"] = 2
            device["DefaultSampleRate"] = float(DEVICE_FS)
        return devices

    ptb_audio.get_devices = two_channel_default


def correct_probability(depth_db: float) -> float:
    return 0.5 + 0.5 / (1 + np.exp(-(depth_db - SIMULATED_MIDPOINT_DB) / SIMULATED_SLOPE_DB))


def main() -> None:
    workdir = Path(tempfile.mkdtemp())
    use_file_sound_card(workdir)

    spec = importlib.util.spec_from_file_location("ripple_example", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    if len(sys.argv) > 1:  # e.g. ptb, to try the library the script does not pick on Linux
        example.AUDIO_LIBRARY = sys.argv[1]
        example.prefs.hardware["audioLib"] = [sys.argv[1]]
    example.__file__ = str(workdir / EXAMPLE.name)  # write its CSV here, not in docs/

    rng = np.random.default_rng(1)
    handed_over = []
    current = {}
    real_trial_sound = example.trial_sound

    def recorded_trial_sound(depth, ripple_interval_number, sound_rng):
        stimulus = real_trial_sound(depth, ripple_interval_number, sound_rng)
        handed_over.append(stimulus)
        current.update(depth_db=20 * np.log10(depth), ripple=ripple_interval_number)
        return stimulus

    def simulated_keys(keyList=None, **kwargs):
        if keyList and "1" in keyList:
            if rng.random() < correct_probability(current["depth_db"]):
                return [str(current["ripple"])]
            return [str(3 - current["ripple"])]
        return ["space"]

    played_clips = []
    real_sound = example.sound.Sound

    def recorded_sound(*args, **kwargs):
        played = real_sound(*args, **kwargs)
        # psychtoolbox keeps an AudioClip; the sounddevice library keeps an array
        clip = getattr(played, "clip", None)
        samples = clip.samples if clip is not None else played.sndArr
        played_clips.append((np.array(samples), played.sampleRate))
        return played

    example.trial_sound = recorded_trial_sound
    example.sound.Sound = recorded_sound
    example.event.waitKeys = simulated_keys
    example.core.quit = lambda: None
    example.main()

    # The listener's 70.7% point, from the logistic above.
    target = 0.707
    seventy_point = SIMULATED_MIDPOINT_DB - SIMULATED_SLOPE_DB * np.log(0.5 / (target - 0.5) - 1)
    print(f"\ntrials: {len(handed_over)}")
    print(f"simulated listener's 70.7% point: {seventy_point:.1f} dB")

    gap = int(example.GAP_DURATION * DEVICE_FS)
    interval = int(example.INTERVAL_DURATION * DEVICE_FS)
    print(f"sounds PsychoPy was given: {len(played_clips)}")
    print(f"sampling rates PsychoPy was told: {sorted({rate for _, rate in played_clips})}")
    print(f"largest peak: {max(np.abs(clip).max() for clip, _ in played_clips):.3f}")
    changes = [
        np.abs(clip - sent.data).max() for (clip, _), sent in zip(played_clips, handed_over, strict=True)
    ]
    print(f"largest change between the script's sound and PsychoPy's copy: {max(changes):.1e}")
    level_gaps = []
    for clip, _ in played_clips:
        first, second = clip[:interval], clip[interval + gap :]
        level_gaps.append(20 * np.log10(np.sqrt(np.mean(first**2)) / np.sqrt(np.mean(second**2))))
    print(f"RMS of the first interval minus the second: {min(level_gaps):+.3f} to {max(level_gaps):+.3f} dB")
    print(f"CSV: {sorted(p.name for p in workdir.glob('*.csv'))}")
    shutil.rmtree(workdir)


if __name__ == "__main__":
    main()
