"""What reaches the sound card when a sonore sound is played with PsychoPy:
the numbers docs/psychopy.md quotes.

This script runs sonore and PsychoPy, so it measures what they do rather
than checking a formula. It needs Linux with ALSA, and a Python that has
both packages (PsychoPy 2026.2 supports Python 3.11 and 3.12):

    uv venv -p 3.12 /tmp/psychopy-env
    VIRTUAL_ENV=/tmp/psychopy-env uv pip install psychopy -e .
    /tmp/psychopy-env/bin/python tools/measure_psychopy_handoff.py

No sound card is needed, or used. Each case runs in its own process whose
HOME holds an ``.asoundrc`` that makes ALSA's default device a file: the
device takes 32-bit integer samples, two channels at 48 kHz, as a pair of
headphones on a typical interface would, and writes them to disk. The
script reads that file back, so it sees the samples after PsychoPy's own
handling (resampling, channel layout) and after the conversion from float
to integer that a real sound card also does. What it cannot show is the
analog side: the volume of the computer and the headphones, which decide
the level in dB SPL and are calibrated with a sound level meter.

ALSA's file device reports 128 output channels, as PipeWire's and
PulseAudio's shared devices report 128 or 32. PsychoPy's default sound
library, psychtoolbox, opens a device with all of its channels; the
subprocess tells it that the device has two, except in one case that shows
what happens otherwise. Two cases use PsychoPy's other library,
sounddevice, which needs the system's PortAudio (libportaudio2).

The cases, all with a 1 kHz tone of 0.5 s made by ``so.pure_tone`` (RMS 1,
peak 1.41):

- the tone 20 dB down, passed as a NumPy array with ``sampleRate=snd.fs``;
- the same with PsychoPy's default ``hamming=True``, which ramps generated
  notes but not arrays;
- the same through the sounddevice library, with ``hamming=False`` and
  with its default;
- psychtoolbox opening all 128 channels;
- the same, mono instead of stereo;
- the same written to a WAV file (32-bit float and 16-bit) and opened by
  name;
- the tone made at 44.1 kHz, as an array with and without ``sampleRate``,
  and as a WAV file;
- the tone at RMS 1 with no reduction, whose peaks are above 1;
- two tones 6 dB apart, both turned down by the same 20 dB.

It also prints the peaks of sonore sounds scaled to RMS 1 (a tone, white
noise, and each speech recording in docs/speech/), which set how far a
stimulus set has to be turned down.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import sonore as so
from sonore import dB

ROOT = Path(__file__).resolve().parent.parent
DEVICE_FS = 48000
TONE_FREQ = 1000.0
TONE_DURATION = 0.5

ASOUNDRC = """
pcm.!default {{
    type plug
    slave {{
        pcm "record_to_file"
        format S32_LE
        channels 2
        rate {fs}
    }}
}}
pcm.record_to_file {{
    type file
    slave.pcm "null"
    file "{path}"
    format "raw"
}}
"""

# Runs in the subprocess. Arguments: case name, path of the sound to play
# (.npy for an array, otherwise a sound file), its sampling rate.
PLAYER = f"""
import sys
import numpy as np
import psychtoolbox.audio as ptb_audio

real_get_devices = ptb_audio.get_devices


def two_channel_default(*args, **kwargs):
    devices = [d for d in real_get_devices(*args, **kwargs) if d["DeviceName"] == "default"]
    for device in devices:
        device["NrOutputChannels"] = 2
        device["DefaultSampleRate"] = float({DEVICE_FS})
    return devices


case, path, fs = sys.argv[1], sys.argv[2], float(sys.argv[3])
if case != "ptb, 128 channels":
    ptb_audio.get_devices = two_channel_default

from psychopy import prefs  # noqa: E402

if case.startswith("sounddevice"):
    prefs.hardware["audioLib"] = ["sounddevice"]

from psychopy import core, sound  # noqa: E402

if path.endswith(".npy"):
    samples = np.load(path)
    if case == "no sampleRate":
        stimulus = sound.Sound(samples, hamming=False)
    elif case in ("default hamming", "sounddevice, default hamming"):
        stimulus = sound.Sound(samples, sampleRate=fs)
    else:
        stimulus = sound.Sound(samples, sampleRate=fs, hamming=False)
else:
    stimulus = sound.Sound(path)
stimulus.play()
core.wait(2 * stimulus.duration + 0.5)
"""


class PlaybackRefused(RuntimeError):
    """PsychoPy raised an error instead of playing."""


def play_and_record(case: str, snd: so.Sound, workdir: Path, as_file: str | None = None) -> np.ndarray:
    """Play ``snd`` through PsychoPy into the file device; return what the
    device received, from its first to its last nonzero sample."""
    raw_path = workdir / "device.raw"
    raw_path.unlink(missing_ok=True)
    (workdir / ".asoundrc").write_text(ASOUNDRC.format(fs=DEVICE_FS, path=raw_path))
    if as_file is None:
        sound_path = workdir / "sound.npy"
        np.save(sound_path, snd.data)
    else:
        sound_path = workdir / as_file
        subtype = "FLOAT" if as_file.endswith("float.wav") else "PCM_16"
        snd.save(sound_path, subtype=subtype)
    environment = dict(os.environ, HOME=str(workdir))
    result = subprocess.run(
        [sys.executable, "-c", PLAYER, case, str(sound_path), str(snd.fs)],
        env=environment,
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        errors = [line for line in result.stderr.splitlines() if "Error" in line or "Exception" in line]
        last_line = errors[-1] if errors else result.stderr.strip().splitlines()[-1]
        raise PlaybackRefused(last_line)
    # The null device has no clock, so it keeps taking silence before and
    # after the sound for as long as the stream is open.
    received = np.fromfile(raw_path, dtype="<i4").reshape(-1, 2) / 2.0**31
    sounding = np.flatnonzero(np.abs(received).max(axis=1) > 0)
    if len(sounding) == 0:
        raise RuntimeError(f"{case}: the device received only silence")
    return received[sounding[0] : sounding[-1] + 1]


def spectral_peak(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples[:, 0] * np.hanning(len(samples))))
    return float(np.argmax(spectrum) * DEVICE_FS / len(samples))


def describe(case: str, received: np.ndarray, sent: so.Sound | None = None) -> None:
    level = 20 * np.log10(np.sqrt(np.mean(received**2)))
    at_full_scale = int(np.sum(np.abs(received) > 1 - 2.0**-30))
    line = (
        f"{case:<34s} {len(received) / DEVICE_FS:6.4f} s  peak {np.abs(received).max():6.4f}  "
        f"RMS {level:6.2f} dB  {spectral_peak(received):5.0f} Hz  {at_full_scale:5d} samples at full scale"
    )
    if sent is not None and len(received) == len(sent):
        line += f"  largest change {np.abs(received - sent.to_stereo().data).max():.1e}"
    print(line)


def main() -> None:
    tone = so.pure_tone(TONE_DURATION, DEVICE_FS, TONE_FREQ)
    quiet = (tone - 20 * dB).to_stereo()
    tone_44k = so.pure_tone(TONE_DURATION, 44100, TONE_FREQ)
    print(f"sent: a {TONE_FREQ:g} Hz tone of {TONE_DURATION} s; the device runs at {DEVICE_FS} Hz\n")

    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        describe("array, 20 dB down", play_and_record("array", quiet, workdir), quiet)
        describe("array, default hamming", play_and_record("default hamming", quiet, workdir), quiet)
        mono = tone - 20 * dB
        describe("sounddevice library", play_and_record("sounddevice", quiet, workdir), quiet)
        describe(
            "sounddevice, default hamming",
            play_and_record("sounddevice, default hamming", quiet, workdir),
            quiet,
        )
        try:
            play_and_record("ptb, 128 channels", quiet, workdir)
            print("psychtoolbox on all 128 channels: played")
        except PlaybackRefused as error:
            print(f"psychtoolbox on all 128 channels: refused ({error})")
        describe("mono array, 20 dB down", play_and_record("mono", mono, workdir), mono)
        describe("WAV file, 32-bit float", play_and_record("wav", quiet, workdir, "quiet_float.wav"), quiet)
        describe("WAV file, 16-bit", play_and_record("wav", quiet, workdir, "quiet_16.wav"), quiet)
        quiet_44k = (tone_44k - 20 * dB).to_stereo()
        describe("44.1 kHz array, sampleRate given", play_and_record("array", quiet_44k, workdir))
        describe("44.1 kHz array, no sampleRate", play_and_record("no sampleRate", quiet_44k, workdir))
        describe("44.1 kHz WAV file", play_and_record("wav", quiet_44k, workdir, "quiet_44k_float.wav"))
        describe("array at RMS 1, no reduction", play_and_record("array", tone.to_stereo(), workdir), tone)

        softer = (tone - 6 * dB - 20 * dB).to_stereo()
        louder_received = play_and_record("array", quiet, workdir)
        softer_received = play_and_record("array", softer, workdir)
        difference = 20 * np.log10(
            np.sqrt(np.mean(louder_received**2)) / np.sqrt(np.mean(softer_received**2))
        )
        print(f"\ntwo tones 6 dB apart, both 20 dB down: {difference:.3f} dB apart at the device")

    print("\npeaks of sonore sounds scaled to RMS 1:")
    print(f"  pure tone      {tone.peak:5.2f}")
    print(f"  white noise    {so.gaussian_noise(1.0, DEVICE_FS, rng=0).peak:5.2f}  (1 s)")
    speech_peaks = [
        so.load(path).normalize().peak for path in sorted((ROOT / "docs" / "speech").glob("*.flac"))
    ]
    count = len(speech_peaks)
    print(f"  speech         {min(speech_peaks):5.2f} to {max(speech_peaks):.2f}  ({count} recordings)")
    needed = 20 * np.log10(max(speech_peaks))
    print(f"  turning the loudest recording's peak down to 1 takes {needed:.1f} dB")


if __name__ == "__main__":
    main()
