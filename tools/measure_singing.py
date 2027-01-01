"""Measurements behind docs/design/music/singing-page.md.

Prints, for six trained singers in VocalSet and for the page's synthetic
baritone (the voice Cho chose on 2027-01-01, take 8b):

1. vibrato rate and extent, from an F0 track of arpeggios and scales sung
   with vibrato;
2. the long-term spectrum of one forte long tone on "a" per singer, in
   third-octave bands, relative to the strongest band below 1.5 kHz.

VocalSet (Wilkins, Seetharaman, Wahl & Pardo, 2018; Zenodo 1442513,
CC BY 4.0) is not shipped with sonore. Pass the folder that holds the six
singers' folders as laid out in the VocalSet zip
(SINGER/long_tones/forte/*.wav and so on):

    python tools/measure_singing.py PATH/TO/VOCALSET

Takes about two minutes.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import sonore as so

fs = 44100
control_step = 0.002  # seconds between control points of the synthetic voice
SINGERS = ["male4", "male6", "male8", "female4", "female5", "female8"]
# The synthetic baritone's vowel "ah": F1 and F2 of a dark "ah", and F3 to F5
# drawn together near 2.5 to 3 kHz with narrow bandwidths, the singer's
# formant (page take 8b).
BARITONE_AH = dict(F1=600, B1=70, F2=1000, B2=80, F3=2500, B3=60, F4=2700, B4=70, F5=2950, B5=90)
PHRASE = [
    (55, 0.55),
    (57, 0.55),
    (59, 0.55),
    (60, 0.55),
    (62, 0.55),
    (59, 0.55),
    (55, 1.6),
]  # G3 A3 B3 C4 D4 B3 G3


def smooth_noise(n_points, correlation_points, generator):
    """Slowly wandering noise with standard deviation 1, for vibrato drift."""
    white = generator.standard_normal(n_points + 4 * correlation_points)
    kernel = np.hanning(2 * correlation_points + 1)
    wander = np.convolve(white, kernel, mode="same")[
        2 * correlation_points : 2 * correlation_points + n_points
    ]
    return wander / wander.std()


def vibrato_cents(times, rate_hz, extent_cents, onset_delay, generator):
    """Sinusoidal pitch wobble whose rate and extent drift by about 8%.

    The wobble fades in over onset_delay seconds, as many singers start a
    note nearly straight and let the vibrato grow.
    """
    n_points = len(times)
    correlation_points = int(0.4 / control_step)
    rate = rate_hz * (1 + 0.08 * smooth_noise(n_points, correlation_points, generator))
    extent = extent_cents * (1 + 0.08 * smooth_noise(n_points, correlation_points, generator))
    phase = 2 * np.pi * np.cumsum(rate) * control_step
    fade_in = np.clip(times / onset_delay, 0, 1) if onset_delay > 0 else np.ones(n_points)
    return extent * fade_in * np.sin(phase)


def amplitude_db(linear):
    """Klatt's AV scale: 60 dB is full level, 0 dB or less is off."""
    return np.maximum(60 + 20 * np.log10(np.maximum(linear, 1e-6)), 0.0)


def onset_phrase(notes, formants, rd, onset, glide=0.07, release=0.3, vibrato_extent=50, vibrato_fade=0.0):
    """The legato line with one of four onsets on its first note.

    In round 1 the level rose from 20 to 60 dB on a square-root curve in
    80 ms while the aspiration stayed at 38 dB throughout, so for the first
    15 ms or so the noise was louder than the voice: an unplanned breathy
    start. Here the aspiration follows the voicing 24 dB down, except in the
    breathy onset, where it leads on purpose.

    - "breathy": aspiration alone for 100 ms, then voicing rises in 80 ms.
    - "balanced": voicing and aspiration rise together in 60 ms.
    - "balanced_scoop": the same, with the pitch starting 50 cents flat and
      reaching the note in about 100 ms.
    - "hard": voicing switches on in 8 ms, like a glottal-stop onset.
    """
    duration = sum(length for _, length in notes)
    times = np.arange(0, duration + control_step, control_step)
    starts = np.cumsum([0] + [length for _, length in notes[:-1]])
    pitch = np.full_like(times, float(notes[0][0]))
    for (midi, _), start in zip(notes[1:], starts[1:], strict=True):
        ramp = np.clip((times - start + glide / 2) / glide, 0, 1)
        ramp = 0.5 - 0.5 * np.cos(np.pi * ramp)
        pitch = np.where(times >= start - glide / 2, pitch + ramp * (midi - pitch), pitch)
    voice_start = 0.1 if onset == "breathy" else 0.0
    rise = {"breathy": 0.08, "balanced": 0.06, "balanced_scoop": 0.06, "hard": 0.008}[onset]
    if onset == "balanced_scoop":
        pitch = pitch - 0.5 * np.exp(-np.clip(times, 0, None) / 0.035)
    generator = np.random.default_rng(11)  # the same vibrato in every version
    cents = vibrato_cents(np.clip(times - voice_start, 0, None), 5.5, vibrato_extent, 0.2, generator)
    if vibrato_fade > 0:
        # Cho heard the full vibrato carrying on to the very end as odd
        # (round 3); here its width shrinks to nothing over the last
        # vibrato_fade seconds, as the level dies away.
        cents = cents * np.clip((duration - times) / vibrato_fade, 0, 1)
    f0 = 440.0 * 2 ** ((pitch - 69) / 12) * 2 ** (cents / 1200)
    attack = np.clip((times - voice_start) / rise, 0, 1)
    attack = 0.5 - 0.5 * np.cos(np.pi * attack)
    ending = np.clip((duration - times) / release, 0, 1)
    swell_db = -4 * (2 * times / duration - 1) ** 2
    voicing = attack * np.sqrt(ending) * 10 ** (swell_db / 20)
    if onset == "breathy":
        breath = np.clip(times / 0.06, 0, 1) * np.sqrt(ending) * 10 ** (swell_db / 20)
        aspiration = amplitude_db(0.25 * np.maximum(breath * np.clip(1 - (times - 0.1) / 0.15, 0.25, 1), 0))
    else:
        aspiration = amplitude_db(0.063 * voicing)  # 24 dB below the voicing
    params = dict(SS=3, RD=rd, F0=(times, f0), AV=(times, amplitude_db(voicing)), AH=(times, aspiration))
    params.update(formants)
    return so.klatt_synthesize(duration, fs, params, rng=1)


def voiced_runs(f0, min_points):
    voiced = f0 > 0
    runs, start = [], None
    for i, v in enumerate(np.append(voiced, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_points:
                runs.append((start, i))
            start = None
    return runs


def vibrato(t, f0, hop=0.005):
    """Rate and extent of vibrato in every voiced run of at least 0.6 s.

    Pitch in cents minus a 0.4 s running mean (so note changes and slow
    drift go), then: rate = number of upward zero crossings per second;
    extent = half the median peak-to-trough swing, in cents.
    """
    rates, extents = [], []
    for start, stop in voiced_runs(f0, int(0.6 / hop)):
        cents = 1200 * np.log2(f0[start:stop])
        width = int(0.4 / hop) | 1
        mean = np.convolve(np.pad(cents, width // 2, mode="edge"), np.ones(width) / width, mode="valid")
        wobble = (cents - mean)[width // 2 : -width // 2]  # drop edges the mean can't follow
        if len(wobble) < int(0.4 / hop):
            continue
        ups = np.flatnonzero((wobble[:-1] < 0) & (wobble[1:] >= 0))
        if len(ups) < 3:
            continue
        rate = (len(ups) - 1) / ((ups[-1] - ups[0]) * hop)
        swings = [np.ptp(wobble[a:b]) / 2 for a, b in zip(ups[:-1], ups[1:], strict=True)]
        rates.append(rate)
        extents.append(np.median(swings))
    return rates, extents


def band_levels(data, fs):
    """Long-term spectrum of the loud part of a recording in third-octave
    bands from 100 Hz to 16 kHz, in dB relative to the strongest band below
    1.5 kHz. Frames of 4096 samples every 1024; frames more than 20 dB below
    the loudest are left out."""
    window = 4096
    frames = np.lib.stride_tricks.sliding_window_view(data, window)[::1024] * np.hanning(window)
    loud = np.sqrt(np.mean(frames**2, axis=1))
    frames = frames[loud > 0.1 * loud.max()]
    power = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(window, 1 / fs)
    centers = 100 * 2 ** (np.arange(0, 23) / 3)
    bands = np.array(
        [power[(freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum() for c in centers]
    )
    level = 10 * np.log10(bands + 1e-30)
    return centers, level - level[centers < 1500].max()


def f0_of(data, fs, singer):
    f_lo, f_hi = (70, 500) if singer.startswith("male") else (150, 1100)
    track = so.f0_track(so.Sound(data, fs), f_lo=f_lo, f_hi=f_hi)
    return np.asarray(track.t), np.ravel(track.f0)


def report(name, rates, extents, centers, levels):
    ring = levels[(centers >= 2000) & (centers <= 4000)].max()
    high = [levels[np.argmin(np.abs(centers - c))] for c in (5000, 6300, 8000)]
    print(
        f"{name:10s} vibrato {np.median(rates):4.2f} Hz +-{np.median(extents):3.0f} cents "
        f"({len(rates):2d} runs)  "
        f"2-4 kHz peak {ring:+5.1f} dB  5 / 6.3 / 8 kHz {high[0]:+4.0f} {high[1]:+4.0f} {high[2]:+4.0f} dB"
    )


def calibration():
    """Read the vibrato measure on ideal pitch contours of known rate and
    extent (no drift, no tracker), held or stepping through notes. The
    running mean cannot follow note changes and passes part of a slow
    wobble, so the measure is biased; this prints by how much."""
    hop = 0.005
    print("Calibration on ideal contours, set extent +-80 cents (reads: rate Hz, extent cents)")
    patterns = {
        "held 3 s": [(0, 3.0)],
        "scale, 0.5 s notes": [(step, 0.5) for step in (0, 2, 4, 5, 7, 9, 11, 12)],
        "arpeggio, 0.5 s notes": [(step, 0.5) for step in (0, 4, 7, 12, 7, 4, 0)],
    }
    for name, notes in patterns.items():
        cells = []
        for rate in (4.5, 5.5, 6.5):
            times = np.arange(0, sum(length for _, length in notes), hop)
            semitones = np.concatenate([np.full(int(round(length / hop)), step) for step, length in notes])
            semitones = semitones[: len(times)]
            cents = 100 * semitones + 80 * np.sin(2 * np.pi * rate * times)
            rates, extents = vibrato(times, 200 * 2 ** (cents / 1200))
            cells.append(f"set {rate} Hz -> {np.median(rates):.2f} Hz +-{np.median(extents):.0f}")
        print(f"  {name:22s} " + "   ".join(cells))


def main(vocalset):
    vocalset = Path(vocalset)
    calibration()
    print("Vibrato from scales and from arpeggios sung with vibrato (all vowels), reported apart because the")
    print("measure's bias depends on the note pattern; spectrum from one forte long tone on 'a'.")
    for singer in SINGERS:
        by_kind = {}
        for kind in ("scales", "arpeggios"):
            rates, extents = [], []
            for path in sorted((vocalset / singer / kind / "vibrato").glob("*.wav")):
                data, rate_hz = sf.read(path)
                r, e = vibrato(*f0_of(data, rate_hz, singer))
                rates += r
                extents += e
            by_kind[kind] = (rates, extents)
        data, rate_hz = sf.read(next((vocalset / singer / "long_tones" / "forte").glob("*_a.wav")))
        report(f"{singer} sc", *by_kind["scales"], *band_levels(data, rate_hz))
        rates, extents = by_kind["arpeggios"]
        print(f"{singer + ' ar':10s} vibrato {np.median(rates):4.2f} Hz +-{np.median(extents):3.0f} cents")
        # Forte long tones: one held note, where the measure is least biased.
        # Some singers hold them straight, which reads as tracker jitter
        # (a fast rate and a few cents), so runs under 20 cents are left out.
        rates, extents = [], []
        for path in sorted((vocalset / singer / "long_tones" / "forte").glob("*.wav")):
            data, rate_hz = sf.read(path)
            for r, e in zip(*vibrato(*f0_of(data, rate_hz, singer)), strict=True):
                if e >= 20:
                    rates.append(r)
                    extents.append(e)
        if rates:
            print(
                f"{singer + ' lt':10s} vibrato {np.median(rates):4.2f} Hz +-{np.median(extents):3.0f} cents "
                f"({len(rates)} of the held runs)"
            )
        else:
            print(f"{singer + ' lt':10s} no vibrato over 20 cents in the forte long tones")
    voice = onset_phrase(PHRASE, BARITONE_AH, 0.5, "balanced_scoop", vibrato_extent=80, vibrato_fade=0.2)
    data = voice.data[:, 0]
    rates, extents = vibrato(*f0_of(data, fs, "male"))
    report("synthetic", rates, extents, *band_levels(data, fs))
    # The same voice with more resonators in series above F5, added after
    # the synthesizer: the cascade is linear and in series, so this is the
    # same as adding them inside it. First four (3.7 to 6.8 kHz), then
    # seventeen 1 kHz apart from 3.7 to 19.7 kHz, a stand-in for the poles a
    # higher-pole correction replaces.
    for name, poles in [
        ("+4 poles", [(3700, 200), (4600, 250), (5600, 300), (6800, 400)]),
        ("+17 poles", [(3700 + 1000 * k, 200 + 25 * k) for k in range(17)]),
    ]:
        extended = voice
        for frequency, bandwidth in poles:
            extended = so.resonator(extended, frequency, bandwidth)
        report(name, rates, extents, *band_levels(extended.data[:, 0], fs))
    print("(The synthetic vibrato is set to 5.5 Hz and +-80 cents, each wandering by about 8%.)")


if __name__ == "__main__":
    main(sys.argv[1])
