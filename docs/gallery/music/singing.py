"""The singing voice: what a trained voice does with its harmonics and resonances, heard on a
synthetic singer.

This script is the gallery page https://choyun1.github.io/sonore/gallery/singing.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/music/singing.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # The singing voice
#
# A sung note is made the way a spoken vowel is. The vocal folds give a buzz with harmonics at
# whole multiples of the pitch, and the throat and mouth, the vocal tract, pass some of those
# harmonics more strongly than others at its resonances, the formants. What changes in singing
# is that the pitch is held, moves over a wide range, and is often high enough that only a few
# harmonics are left for the formants to work on. Voice teachers describe much of trained
# singing as managing where the harmonics fall against the formants. This page follows the
# account of Kenneth Bozeman's *Practical Vocal Acoustics* (2013), and plays each idea on a
# synthetic voice that changes one thing at a time, beside a few short recordings of trained
# singers from the VocalSet collection (Wilkins et al., 2018).
#
# The pages [What is a voice?](whatisavoice.html) and [The source-filter model](sourcefilter.html)
# explain the buzz and the formants for speech. Here, **H1, H2, H3, ...** are the harmonics, at one,
# two, three times the sung pitch $f_0$, and **F1, F2, ...** are the formants, numbered from the
# lowest.

# %% [aside] A note on symbols
# Voice scientists do not all write these the same way. In 2015, Titze and 21 coauthors, Bozeman
# among them, proposed writing the sung pitch as $f_o$ (the letter o, for oscillation, not a zero)
# and the harmonics' frequencies as $2f_o$, $3f_o$, and so on, without an H, because H1 has been
# used for both a harmonic's frequency and its amplitude. They also proposed telling a resonance of
# the vocal tract, $f_{R1}$, apart from a formant, F1, which was first defined as a peak in the
# spectrum of the sound that leaves the mouth (Titze et al., 2015). This page keeps H1 and F1, the
# symbols of Bozeman's *Practical Vocal Acoustics* (2013), which it follows, and calls the
# synthesizer's resonance settings F1, F2, and so on, as the Klatt synthesizer does.

# %% [setup]
import os
import urllib.request

import matplotlib.pyplot as plt
import numpy as np

import sonore as so

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 100})


def fetch(path):
    """A file from the sonore repository, by its path there: the local copy when this runs from
    the repository root, otherwise downloaded from GitHub to the same relative path."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/choyun1/sonore/main/" + path, path)
    return path


def finish(snd):
    """How every sound in the gallery is played: 5 ms ramps, RMS 0.1, peak at most 0.95."""
    snd = snd.ramp(5e-3).normalize(rms=0.1)
    return snd.normalize(peak=0.95) if snd.peak > 0.95 else snd


# %%
FS = 44100
STEP = 0.002  # spacing of the synthesizer's control points [s]
GAP = 0.4  # silence before and between sounds [s]

# The chosen baritone "ah" (listening round 10, take d): formant frequencies and bandwidths [Hz].
BARITONE_AH = dict(F1=600, B1=70, F2=1000, B2=80, F3=2500, B3=100, F4=3000, B4=120, F5=3500, B5=150)
RD = 0.3  # the LF source's shape: 0.3 is pressed, 2.7 lax; Cho chose 0.3 by ear
LINE = ["G3", "A3", "B3", "C4", "D4", "C4", "B3", "A3", "G3"]  # Cho's phrase (round 11)


def midi(note):
    """A note name as a MIDI number (60 = C4), so pitch glides are straight lines in semitones."""
    return 69 + 12 * np.log2(so.note_to_freq(note) / 440)


def wander(n, generator):
    """Slowly wandering noise with standard deviation 1, correlated over about 0.4 s: the drift
    of a sung vibrato's rate and width."""
    width = int(0.4 / STEP)
    white = generator.standard_normal(n + 4 * width)
    slow = np.convolve(white, np.hanning(2 * width + 1), mode="same")[2 * width : 2 * width + n]
    return slow / slow.std()


def sing(
    notes,
    formants=BARITONE_AH,
    rd=RD,
    vibrato_rate=5.5,
    vibrato_extent=80,
    drift=0.08,
    onset="scoop",
    breath_db=-24,
    tract_length=0.175,
    last=1.6,
    length=0.55,
    release=0.15,  # Cho heard 0.3 s as too long and chose 0.15 s over 0.08 s (round 12)
    with_params=False,
):
    """A legato line on one vowel.

    ``notes`` are note names, each ``length`` seconds long except the last, which lasts ``last``
    seconds. Between notes the pitch glides over 70 ms. A formant in ``formants`` may be a
    function of the note's frequency, without the vibrato, to make it follow the pitch.
    ``vibrato_extent`` is in cents either side of the note; the vibrato grows in over 0.2 s,
    narrows to nothing over the last 0.2 s, and its rate and width drift by ``drift`` (a
    fraction). ``onset`` is "scoop" (voice and breath rise together over 60 ms and the pitch
    slides up from 50 cents below), "balanced" (the same, on pitch), "breathy" (breath noise for
    100 ms before the voice), or "hard" (the voice switches on in 8 ms). ``breath_db`` is the
    level of the breath noise against the voice. The line dies away over its last ``release``
    seconds.
    """
    durations = [length] * (len(notes) - 1) + [last]
    duration = sum(durations)
    t = np.arange(0, duration + STEP, STEP)
    starts = np.cumsum([0.0] + durations[:-1])
    pitch = np.full_like(t, midi(notes[0]))
    for note, start in zip(notes[1:], starts[1:], strict=True):
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - start + 0.035) / 0.07, 0, 1))
        pitch = np.where(t >= start - 0.035, pitch + ramp * (midi(note) - pitch), pitch)
    note_hz = 440 * 2 ** ((pitch - 69) / 12)  # the written notes, which formants may follow
    if onset == "scoop":
        pitch = pitch - 0.5 * np.exp(-t / 0.035)
    voice_start = 0.1 if onset == "breathy" else 0.0
    generator = np.random.default_rng(11)  # the same vibrato in every version
    rate = vibrato_rate * (1 + drift * wander(len(t), generator))
    extent = vibrato_extent * (1 + drift * wander(len(t), generator))
    vibrato = extent * np.sin(2 * np.pi * np.cumsum(rate) * STEP)
    vibrato *= np.clip((t - voice_start) / 0.2, 0, 1) * np.clip((duration - t) / 0.2, 0, 1)
    f0 = 440 * 2 ** ((pitch - 69) / 12 + vibrato / 1200)
    rise = 0.008 if onset == "hard" else 0.06 if onset != "breathy" else 0.08
    attack = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - voice_start) / rise, 0, 1))
    ending = np.sqrt(np.clip((duration - t) / release, 0, 1))
    swell = 10 ** (-4 * (2 * t / duration - 1) ** 2 / 20)  # a 4 dB swell to the middle of the line
    voicing = attack * ending * swell
    breath = 10 ** (breath_db / 20) * voicing
    if onset == "breathy":  # breath first, then falling back as the voice comes in
        breath = 0.25 * np.clip(t / 0.06, 0, 1) * np.clip(1 - (t - 0.1) / 0.15, 0.25, 1) * ending * swell

    def decibels(linear):  # the synthesizer's level scale: 60 is full level, 0 or less is off
        return np.maximum(60 + 20 * np.log10(np.maximum(linear, 1e-6)), 0.0)

    params = dict(SS=3, RD=rd, F0=(t, f0), AV=(t, decibels(voicing)), AH=(t, decibels(breath)))
    for name, value in formants.items():
        params[name] = (t, value(note_hz)) if callable(value) else value
    snd = so.klatt_synthesize(
        duration, FS, params, rng=1, higher_resonances=True, tract_length=tract_length
    )
    return (snd, params) if with_params else snd


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def nearest_note(freq):
    number = round(69 + 12 * np.log2(freq / 440))
    return f"{NOTE_NAMES[number % 12]}{number // 12 - 1}"


def sequence(sounds):
    """Sounds one after another at the same RMS, with GAP seconds of silence before each.
    Returns the sound and each part's start time."""
    parts, starts, t = [], [], 0.0
    for snd in sounds:
        parts += [so.silence(GAP, FS), snd.normalize(rms=0.1)]
        starts.append(t + GAP)
        t += GAP + snd.duration
    return finish(so.concat(parts + [so.silence(0.2, FS)])), starts


def spectrogram(ax, snd, fmax=8000, floor=70):
    """A spectrogram on a log-frequency axis, 30 ms windows every 5 ms."""
    stft = so.STFT(snd, win_dur=30e-3, hop_dur=5e-3)
    keep = (stft.f >= 80) & (stft.f <= fmax)
    level = stft.db[0][keep]
    ax.pcolormesh(stft.t, stft.f[keep], level, vmin=level.max() - floor, vmax=level.max(), cmap="magma")
    so.plotting.log_frequency_axis(ax)
    ax.set(ylim=(80, fmax), ylabel="Frequency [Hz]")


def label_parts(ax, starts, labels, y):
    for start, label in zip(starts, labels, strict=True):
        ax.text(start + 0.03, y, label, color="w", fontsize=8, va="top")


def band_levels(snd, centers):
    """Power in third-octave bands at ``centers`` [Hz], in dB, over the whole sound."""
    x = snd.data[:, 0]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / snd.fs)
    return np.array(
        [10 * np.log10(spectrum[(freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum())
         for c in centers]
    )


def harmonic_levels(snd, f0, n, window=0.5):
    """Levels [dB] of harmonics 1..n of a steady tone at ``f0``, from the middle ``window``
    seconds with a Hann window, each the strongest bin within 3% of k*f0."""
    middle = len(snd) // 2
    x = snd.data[middle - int(window * FS / 2) : middle + int(window * FS / 2), 0]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    levels = [spectrum[np.abs(freqs - k * f0) < 0.03 * k * f0].max() for k in range(1, n + 1)]
    return 20 * np.log10(np.array(levels))


# %% [markdown]
# ## The voice
#
# The synthetic sounds on this page start from one voice, a baritone singing "ah", made with
# sonore's Klatt formant synthesizer; the later sections change one thing in it at a time. Cho,
# sonore's author, chose its settings by ear. The phrase below climbs a fifth from G3 to D4 and
# comes back down the same way. It is played dry first, then in a synthesized room.

# %% [math] Details about the voice
# The synthesizer is `so.klatt_synthesize` with a Liljencrants-Fant glottal source (Fant's
# $R_d$ = 0.3), and the design note `docs/design/music/singing-page.md` records how its settings
# were chosen. F1 is at 600 Hz and F2 at 1 kHz, a dark "ah", and
# F3, F4, and F5 are drawn together at 2.5, 3.0, and 3.5 kHz to make the peak that singers call
# the singer's formant (Sundberg, 1995). The vibrato is 5.5 times a second, 80 cents either side
# of the note, with rate and width drifting by about 8%; it fades over the last 0.2 s of the
# phrase, and the level dies away over the last 0.15 s. Each note starts with the voice and its
# breath noise, 24 dB below the voice, rising together over 60 ms, and the pitch sliding up into
# the note from 50 cents below. Each note of the phrase lasts 0.55 s, except the last, which
# lasts 1.6 s. Its settings were chosen over twelve rounds of test sounds.
#
# The synthesizer runs with `higher_resonances=True`. A real vocal tract has a resonance about
# every kilohertz, not only the five a Klatt synthesizer sets, and without the ones above F5 the
# synthetic voice had almost nothing above 4 kHz
# (`docs/design/sources/klatt-higher-poles.md`). Measured the same way as six VocalSet singers'
# loud long tones, its strongest band between 2 and 4 kHz is 14.5 dB below its strongest band
# below 1.5 kHz, at the soft edge of the singers' 6 to 14.4 dB, and its bands at 5, 6.3, and
# 8 kHz are 40 to 43 dB below, within the singers' 26 to 43 dB (`tools/measure_singing.py`, which
# needs a copy of VocalSet).
#
# The room's reverberation lasts about 0.8 s at middle frequencies
# (`so.synth_ir(0.7, fs, drr_db=8)`, with the direct sound 8 dB above the reverberation).

# %%
phrase = sing(LINE)
room = so.synth_ir(0.7, FS, drr_db=8, rng=3)

# %% [about]
# This plays the phrase dry, then in the room. The stripes in the spectrogram are the harmonics,
# each wobbling with the vibrato, and the band of energy near 3 kHz is the singer's formant.

# %% [demo sv1] The voice, dry and in a room
sound, starts = sequence([phrase, phrase.convolve(room)])
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, ["dry", "in the room"], 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## Vowels lose their identity on high notes
#
# A vowel is heard from the shape of the spectrum, and the spectrum of a sung note is sampled
# only at its harmonics. On a low note the harmonics are close together and trace out the
# formants. On a high note they are far apart, and a formant that falls between two of them is
# not heard at all. Bozeman notes that a man singing C3 has 32 harmonics within the range of the
# piano keyboard and a soprano singing C6 only four (2013, p. 7), and that once a singer is above
# a vowel's first formant, no harmonic is left to carry it (p. 20).
#
# This section sings "ee" and "oo" on C4, C5, and C6 with a synthetic soprano, with the formants
# of each vowel held fixed at the averages Peterson and Barney (1952) measured for women's speech.
# Real sopranos change their vowels on high notes, as the next section describes; here nothing
# changes but the pitch.

# %%
SOPRANO = dict(F4=4200, B4=200, F5=5400, B5=250)  # F4 and F5 of a 14.6 cm tube (estimates)
VOWELS = {
    "ee": dict(F1=310, B1=60, F2=2790, B2=90, F3=3310, B3=150) | SOPRANO,
    "oo": dict(F1=370, B1=60, F2=950, B2=90, F3=2670, B3=150) | SOPRANO,
}
HIGH_NOTES = ["C4", "C5", "C6"]
vowel_notes = [
    # Breath 44 dB below the voice, not the usual 24: on C5 and C6 no harmonic lies near F1, and
    # Cho heard the breath noise there, shaped by F1, as a noise below the pitch (rounds 13-15).
    (vowel, note, sing([note], VOWELS[vowel], last=1.2, tract_length=0.146, breath_db=-44))
    for note in HIGH_NOTES
    for vowel in VOWELS
]
vowel_rows = []  # note, f0, harmonics below 4.2 kHz, harmonics at or below each vowel's F1
for note in HIGH_NOTES:
    f0 = so.note_to_freq(note)
    below_f1 = [int(VOWELS[vowel]["F1"] // f0) for vowel in ("ee", "oo")]
    vowel_rows.append([note, f0, int(4200 // f0), *below_f1])

# %% [markdown]
# The table counts two things for each note. The first is the harmonics below 4.2 kHz, the top of
# the piano keyboard, which Bozeman takes as roughly the range that matters most for a voice's
# timbre (2013, p. 7): the fewer there are, the more coarsely they trace the formants. The second
# is the harmonics at or below each vowel's F1 (310 Hz for "ee", 370 Hz for "oo"). Once the pitch
# is above F1 that count is zero, and no harmonic marks where F1 is; the first harmonic only comes
# through more or less strongly depending on how far above F1 it lies.
#
# {{ markdown_table(
#     ["Note", "Pitch [Hz]", "Harmonics below 4.2 kHz", "At or below F1 of ee", "At or below F1 of oo"],
#     vowel_rows,
#     digits=[None, 0, 0, 0, 0],
# ) }}
#
# At C4 one harmonic lies below each vowel's F1, and more than a dozen outline F2, which is where
# "ee" (2.79 kHz) and "oo" (950 Hz) differ most. At C5 the pitch is already above both first
# formants, but the second harmonic, at 1.05 kHz, still lies near the F2 of "oo", and the fifth,
# at 2.6 kHz, near that of "ee". At C6 the harmonics at 1.0, 2.1, 3.1, and 4.2 kHz fall on
# neither vowel's second formant, so the two vowels differ only in how strongly those few
# harmonics come through.

# %% [about]
# This plays "ee" then "oo" on C4, then on C5, then on C6. On C4 the two vowels are clearly
# different. Listen for how much of that difference is left on C6, and for whether "ee" on C6
# sounds higher than "oo" on the same note. In this "ee" the strongest harmonic is the third, at
# 3.1 kHz near its F2 and F3, with the first 32 dB below it; in the "oo" the first is strongest.

# %% [demo sv2] Ee and oo on C4, C5, and C6
sound, starts = sequence([snd for _, _, snd in vowel_notes])
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, [f"{v} {n}" for v, n, _ in vowel_notes], 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [figure sv3] Harmonics against the resonances of each vowel
resonance = {}  # each vowel's resonance curve: breath noise alone through its formants
for vowel, formants in VOWELS.items():
    noise = so.klatt_synthesize(
        4.0, FS, dict(formants, F0=0, AV=0, AH=60), rng=2, higher_resonances=True, tract_length=0.146
    )
    spectrum = so.STFT(noise, win_dur=40e-3, hop_dur=20e-3)
    resonance[vowel] = (spectrum.f, 10 * np.log10(np.mean(np.abs(spectrum.data[0]) ** 2, axis=1)))
fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey=True, layout="constrained")
for row, (color, vowel) in enumerate(zip(["C0", "C1"], VOWELS, strict=True)):
    freqs, curve = resonance[vowel]
    for ax, note in zip(axes[row], HIGH_NOTES, strict=True):
        f0 = so.note_to_freq(note)
        snd = next(s for v, n, s in vowel_notes if v == vowel and n == note)
        count = int(5000 // f0)
        levels = harmonic_levels(snd, f0, count)
        levels = levels - levels.max()
        ax.plot(freqs, curve - curve.max(), color=color, lw=1)
        ax.vlines(f0 * np.arange(1, count + 1), -60, levels, color="0.3", lw=1.2)
        ax.plot(f0 * np.arange(1, count + 1), levels, "o", color="0.3", ms=3)
        ax.vlines(f0, -60, levels[0], color="C3", lw=2)  # the first harmonic, at the sung pitch
        ax.annotate("H1", (f0, levels[0]), xytext=(3, 4), textcoords="offset points", color="C3", fontsize=8)
        ax.axvline(VOWELS[vowel]["F1"], color=color, ls="--", lw=0.8)
        so.plotting.log_frequency_axis(ax, "x")
        ax.set(xlim=(200, 5000), ylim=(-60, 5))
        ax.grid(ls=":")
        if row == 0:
            ax.set_title(f"{note} ({f0:.0f} Hz)")
        else:
            ax.set_xlabel("Frequency [Hz]")
    axes[row, 0].set_ylabel(f'"{vowel}": level re strongest [dB]')

# %% [markdown]
# The figure has one row for each vowel and one column for each note. The colored curve is the
# vowel's resonance curve, the tract's response to breath noise alone, and the dashed line marks its
# F1. Each gray stem is a harmonic of the sung note, as tall as that harmonic is strong, with the
# strongest drawn at 0 dB; the red stem is the first harmonic, H1, at the sung pitch. On C4 the
# stem tops trace the curve's peaks and valleys. They do not sit on it, because the two are scaled
# separately and the voice's harmonics already weaken with frequency before the tract shapes them.
# On C6 there are four stems below 5 kHz, H1 already lies above
# F1, and in "oo" the second formant at 950 Hz lies below H1.
#
# The two recordings below are trained singers from VocalSet holding "oo" with a straight tone, a
# bass on C3 and a mezzo-soprano on C5 (523 Hz). To Cho's ear the bass is clearly "oo" and the
# mezzo-soprano's vowel is ambiguous; C5 lies above the first formant of "oo" in the averages above,
# but the singer's own formants were not measured for this page.

# %% [about]
# This plays the bass on C3, then the mezzo-soprano on C5, both holding "oo" (VocalSet singers
# male8 and female5, CC BY 4.0). Listen for whether the second still sounds like "oo".

# %% [demo sv4] Two singers holding oo, a bass on C3 and a mezzo-soprano on C5
bass = so.load(fetch("docs/singing/m8_oo_C3.flac")).mono()
mezzo = so.load(fetch("docs/singing/f5_oo_C5.flac")).mono()
sound, starts = sequence([bass, mezzo])
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, ["bass, C3", "mezzo-soprano, C5"], 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## Turning over
#
# Bozeman describes the color of a sung vowel by where its harmonics fall against F1 (2013,
# pp. 20-25). With two or more harmonics at or below F1 the timbre is *open*. When the second
# harmonic rises above F1, which happens a little less than an octave below F1, the timbre
# *closes*, or *turns over*, which he calls "the primary acoustic registration event of male
# voices" (p. 23). When the first harmonic reaches F1, the timbre is *whoop*. Which pitch turns
# over depends on the vowel, because each vowel has its own F1. For the baritone's "ah", with F1
# at 600 Hz, H2 meets F1 when the pitch is 300 Hz, between D4 (294 Hz) and E4 (330 Hz).

# %% [markdown]
# Which pitch turns over, and which reaches whoop, depends on the vowel and on the voice, because
# each vowel has its own F1 and women's are higher than men's. The chart and table below work this
# out for the five vowels singers practice on, /i ɛ ɑ o u/ (as in "heed", "head", "hod", "hoed",
# and "who'd"), from the average formants Hillenbrand et al. (1995) measured in the steady part of
# men's and women's spoken vowels. Sung vowels shift from these, and Bozeman's own chart of sung F1
# by voice type (2013, pp. 124-125) puts them in boxes rather than at single values, so the pitches
# are a guide only: Bozeman puts men's sung F1 for /i/ and /u/ at about E4 to G4 (p. 31), somewhat
# above these speech values, and the baritone on this page sings a darker "ah" than the average,
# with F1 at 600 Hz. These speakers were American, whose /o/ glides toward /u/, so its steady part
# is near, not the same as, the pure vowel singers aim for. A vowel turns over
# where H2 meets F1, at half its F1, and reaches whoop where H1 meets F1.

# %%
# Average F1, F2, and F3 [Hz] of the steady part of spoken vowels, Hillenbrand et al. (1995),
# from their published measurements (45 men, 48 women), keyed by a plain letter for file names.
VOWEL_FORMANTS = {
    "men": {"i": (343, 2323, 3005), "e": (588, 1803, 2604), "a": (756, 1309, 2535),
            "o": (498, 910, 2459), "u": (380, 992, 2355)},
    "women": {"i": (437, 2761, 3378), "e": (727, 2063, 2953), "a": (921, 1524, 2832),
              "o": (555, 1036, 2828), "u": (460, 1106, 2735)},
}
IPA = {"i": "i", "e": "ɛ", "a": "ɑ", "o": "o", "u": "u"}
WORDS = {"i": "heed", "e": "head", "a": "hod", "o": "hoed", "u": "who'd"}
crossing_rows = [
    [voice, f"/{IPA[vowel]}/ ({WORDS[vowel]})", f1, nearest_note(f1 / 2), nearest_note(f1)]
    for voice, vowels in VOWEL_FORMANTS.items()
    for vowel, (f1, _, _) in vowels.items()
]

# %% [markdown]
# {{ markdown_table(["Voice", "Vowel", "F1 [Hz]", "Turns over near (H2 = F1)", "Whoop near (H1 = F1)"],
#                   crossing_rows, digits=[None, None, 0, None, None]) }}

# %% [about]
# In the chart, each gray line is a harmonic rising with the sung pitch, H1 at the pitch itself, H2
# at twice it, and H3 at three times it. Each colored line is the F1 of one vowel. An open circle
# marks where H2 crosses that F1, the turn, and a filled one where H1 crosses it, whoop. Reading
# across, a note sung on a vowel lies below its turn while H2 is still under F1.

# %% [figure sv5] Where H2 and H1 cross the first formant of each vowel
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
ranges = {"men": ("C2", "C5"), "women": ("C3", "C6")}
for ax, (voice, vowels) in zip(axes, VOWEL_FORMANTS.items(), strict=True):
    low, high = (so.note_to_freq(note) for note in ranges[voice])
    pitch = np.geomspace(low, high, 200)
    for n in (1, 2, 3):
        ax.plot(pitch, n * pitch, color="0.5", lw=1)
        where = min(high, 1300 / n)  # label each harmonic where it leaves the top, or at the right
        ax.annotate(f"H{n}", (where, n * where), xytext=(-14, 2), textcoords="offset points",
                    fontsize=8, color="0.3")
    for color, (vowel, (f1, _, _)) in zip(["C0", "C1", "C2", "C3", "C4"], vowels.items(), strict=True):
        ax.axhline(f1, color=color, lw=1.2)
        # /i/ and /u/ lie close together, so the lower of the two is labeled under its line
        below = vowel in ("i", "u") and f1 == min(vowels["i"][0], vowels["u"][0])
        ax.annotate(f"/{IPA[vowel]}/", (low, f1), xytext=(3, -10 if below else 2),
                    textcoords="offset points", fontsize=8, color=color)
        if low <= f1 / 2 <= high:
            ax.plot(f1 / 2, f1, "o", mfc="white", mec=color, ms=6)
        if low <= f1 <= high:
            ax.plot(f1, f1, "o", color=color, ms=6)
    notes = [f"C{octave}" for octave in range(2, 7)] + [f"G{octave}" for octave in range(2, 6)]
    ticks = sorted((so.note_to_freq(n), n) for n in notes if low <= so.note_to_freq(n) <= high)
    ax.set_xscale("log")
    ax.set_xticks([f for f, _ in ticks], [n for _, n in ticks])
    ax.minorticks_off()
    ax.set(xlim=(low, high * 1.15), ylim=(200, 1500), title=f"F1 of {voice}'s spoken vowels",
           xlabel="Sung pitch")
    ax.grid(ls=":")
so.plotting.log_frequency_axis(axes[0], "y")
axes[0].set_ylabel("Frequency [Hz]")

# %% [markdown]
# The demonstration below sings a rising major scale over an octave and a half on each of the five
# vowels, for four voice types, each scale ending near the top of the voice's usual range: bass
# from B♭2 to F4, tenor from F3 to C5, alto from B♭3 to F5, and soprano from F4 to C6. The crossings
# of H2 and H1 with F1 happen high in each range, so the scales keep the top and leave out the
# lowest notes. The basses and tenors use the men's formants above for F1 to
# F3 and the page's upper resonances above them, with the 17.5 cm tract of
# the rest of the page; the altos and sopranos use the women's formants and a 14.6 cm tract.
#
# Each scale is sung three times. In the first the tract holds still, so the vowel's F1 stays where
# it is as the harmonics rise through it. The other two follow what Bozeman describes singers doing
# between turning over and whoop (2013, pp. 27-34). Trained men, he writes, open the vowel so that
# F1 rises and stays above H1 but below H2; here F1 stays a quarter above H1 once H1 comes that
# close. In these ranges that happens for the basses only on /i/ and /u/, whose F1 lies low enough
# for the pitch to reach it, as he says of men (p. 31), and for the tenors on every vowel but /ɑ/.
# The third version for men is the yell, with F1 raised to follow H2 once H2 reaches it, which
# classical singing avoids (p. 21). Trained women either close the vowel to lower F1 onto H1 once H2
# has passed it, reaching whoop early, or keep the vowel's shape until H1 reaches F1; in both cases
# F1 then rises with H1 as the vowel opens (pp. 28-30, 32-34). In the closed version here, F1 starts
# to fall where H2 passes it and meets H1 half an octave above that note instead of a full octave, a
# rate chosen for this demonstration.
#
# Where F1 would come near F2, F2 is raised to stay a quarter above it. Only the formants move; a
# real singer changes more than that. The breath noise is 44 dB below the voice, as in the vowels
# above, so that it does not stand out on high notes where no harmonic lies near F1. The alto uses a
# laxer source than the page's voice (Rd 1.2 in place of 0.3) with its breath 40 dB below, because
# with the pressed source its low notes sounded like a boy's.

# %%
SATB = {"bass": ("Bb2", "men", 0.175), "tenor": ("F3", "men", 0.175),  # lowest note, formants,
        "alto": ("Bb3", "women", 0.146), "soprano": ("F4", "women", 0.146)}  # tract length [m]
STRATEGIES = {  # F1 as a function of F1 held and the written pitch f [Hz], for each version
    "men": {
        "tract held": lambda f1, f: np.full_like(f, f1),
        "vowel opened, F1 above H1": lambda f1, f: np.maximum(f1, 1.25 * f),
        "yell, F1 on H2": lambda f1, f: np.maximum(f1, 2 * f),
    },
    "women": {
        "tract held": lambda f1, f: np.full_like(f, f1),
        # F1 falls from the turn as f1**2 / (2 f), so it meets H1 half an octave above the turn,
        # not a full octave (a rate chosen for this demonstration), and then rises with H1
        "vowel closed, F1 lowered to H1": lambda f1, f: np.maximum(f, np.minimum(f1, f1**2 / (2 * f))),
        "shape kept, F1 on H1 from whoop": lambda f1, f: np.maximum(f1, f),
    },
}
MAJOR = [0, 2, 4, 5, 7, 9, 11]
# An octave and a half: the major scale up to the fifth above its octave (Cho asked for 1.5 octaves)
SCALE_STEPS = MAJOR + [12 + step for step in MAJOR[:5]]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SCALE_NOTE = 0.4  # [s]
SCALE_LAST = 1.0  # [s]


def scale_from(bottom):
    # A scale on a flat key (B-flat, F) is spelled with flats, as a singer would read it.
    names = FLAT_NAMES if "b" in bottom[1:] or bottom[0] == "F" else NOTE_NAMES
    number = round(midi(bottom))
    return [f"{names[(number + s) % 12]}{(number + s) // 12 - 1}" for s in SCALE_STEPS]


def range_label(voice):
    """The voice's button label with its scale's range, such as "Bass (B♭2–F4)"."""
    notes = [note[0] + note[1:].replace("b", "♭") for note in scale_from(SATB[voice][0])]
    return f"{voice.capitalize()} ({notes[0]}–{notes[-1]})"


def vowel_formants(group, vowel, strategy):
    """Formants for one vowel, with F1 set by ``strategy`` from the written pitch, and F2 raised
    to stay a quarter above F1."""
    f1, f2, f3 = VOWEL_FORMANTS[group][vowel]
    close = vowel in ("i", "u")
    upper = dict(F4=3000, B4=120, F5=3500, B5=150) if group == "men" else SOPRANO
    formants = dict(B1=60 if close else 70, B2=90, F3=f3, B3=120) | upper
    if group == "men":  # the page's singer's formant cluster, which lies above F2 of every vowel
        formants |= dict(F3=2500, B3=100)
    formants["F1"] = lambda f: strategy(f1, f)
    formants["F2"] = lambda f: np.maximum(f2, 1.25 * strategy(f1, f))
    return formants


satb_scales = {}  # (voice, vowel) -> notes, {version: sound}
# The source (Rd, breath level [dB]) of each voice. The alto's low notes sounded like a boy with the
# page's pressed source (Rd 0.3). On a test "ah" a laxer source (Rd 1.2) put H1 3 to 6 dB above H2,
# nearer a recorded alto's 7 to 8 dB (VocalSet female4 on C4), and Cho chose it by ear over laxer
# and breathier ones (listening rounds 19 and 20).
SOURCES = {"bass": (RD, -44), "tenor": (RD, -44), "alto": (1.2, -40), "soprano": (RD, -44)}
for voice, (bottom, group, length) in SATB.items():
    notes = scale_from(bottom)
    rd, breath_db = SOURCES[voice]
    for vowel in VOWEL_FORMANTS[group]:
        satb_scales[voice, vowel] = notes, {
            name: sing(notes, vowel_formants(group, vowel, strategy), rd=rd, tract_length=length,
                       breath_db=breath_db, length=SCALE_NOTE, last=SCALE_LAST, with_params=True)
            for name, strategy in STRATEGIES[group].items()
        }

# %% [about]
# Choose a voice with the buttons and a vowel on the chart, where each vowel sits at that voice's F2
# (across, falling to the right) and F1 (down). The three players sing the scale with the tract held
# and in the two other ways described above. While one plays, the picture below the players moves
# with it. The curve is the tract's resonances at that moment, drawn from the synthesizer's settings
# and tilted down by 6 dB per octave above the pitch for the source's fall-off, so it is an outline
# of the spectrum rather than a measurement of it. The stems are the harmonics, numbered, with H1 in
# red; each ends on the outline. The stems use the pitch averaged over one vibrato cycle, so they
# hold still while the sound keeps its vibrato. The dashed line is F1. The spectrogram below it is
# of the version playing, with H1 and H2 of the written notes dashed and F1 as a white line. Watch
# where H2, and then H1, reaches F1 in the held scale, and listen for the change in color there; in
# the other two, see where F1 leaves its place.

# %% [demo sv6] Four voices singing scales on five vowels, tract held and tuned
choices = {}
RESONANCE_STEP = 0.02  # spacing of the rows the page animates from [s]


def resonance_rows(params, duration):
    """The pitch and the five resonances every RESONANCE_STEP, for the moving picture above the
    spectrograms."""
    grid = np.arange(0, duration, RESONANCE_STEP)

    def rows(value):
        return np.interp(grid, *value) if isinstance(value, tuple) else value

    formants = [(rows(params[f"F{n}"]), rows(params[f"B{n}"])) for n in range(1, 6)]
    # The pitch is averaged over one vibrato cycle (1 / 5.5 Hz), so the stems show the mean pitch
    # of each note rather than swinging with the vibrato (Cho found the swing distracting).
    times, pitch = params["F0"]
    width = round(1 / 5.5 / (times[1] - times[0]))
    padded = np.pad(pitch, width // 2, mode="edge")
    mean_pitch = np.convolve(padded, np.ones(width) / width, mode="same")
    mean_pitch = mean_pitch[width // 2 : width // 2 + len(pitch)]
    return np.interp(grid, times, mean_pitch), formants


for (voice, vowel), (notes, versions) in satb_scales.items():
    bottom, group, length = SATB[voice]
    moving = {name: resonance_rows(params, snd.duration) for name, (snd, params) in versions.items()}
    versions = {name: snd for name, (snd, params) in versions.items()}
    written = np.repeat([so.note_to_freq(n) for n in notes], 2)
    edges = np.concatenate([[0], np.repeat(SCALE_NOTE * np.arange(1, len(notes)), 2),
                            [SCALE_NOTE * (len(notes) - 1) + SCALE_LAST]])
    f1 = VOWEL_FORMANTS[group][vowel][0]
    top = 3000 if group == "men" else 4000
    played = {name: finish(snd) for name, snd in versions.items()}
    stfts = [so.STFT(snd, win_dur=40e-3, hop_dur=5e-3) for snd in played.values()]
    keep = stfts[0].f <= top
    loudest = max(stft.db[0][keep].max() for stft in stfts)  # one color scale for all, as played
    figs, axes = {}, {}
    for stft, name in zip(stfts, played, strict=True):
        # one figure per version: the page shows the one whose sound is playing (Cho asked for this)
        figs[name], ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
        axes[name] = ax
        ax.pcolormesh(stft.t, stft.f[keep], stft.db[0][keep], vmin=loudest - 60, vmax=loudest, cmap="magma")
        for n in (1, 2):
            ax.plot(edges, n * written, color="c", lw=0.8, ls="--")
        ax.plot(edges, STRATEGIES[group][name](f1, written), color="w", lw=1.2)
        for i, note in enumerate(notes[::2]):
            ax.text(2 * i * SCALE_NOTE + 0.02, top * 0.97, note, color="w", fontsize=7, va="top")
        ax.set(ylim=(0, top), ylabel="Frequency [Hz]", xlabel="Time [s]",
               title=f"{voice.capitalize()}, /{IPA[vowel]}/: {name}")
    choices[f"{voice}, {vowel}"] = {
        "resonance": {
            name: {"step": RESONANCE_STEP, "f0": f0, "formants": formants, "fmax": top,
                   "title": f"{voice.capitalize()}, /{IPA[vowel]}/, {name}:"}
            for name, (f0, formants) in moving.items()
        },
        "sounds": played,
        "figs": figs,
        "playhead": {name: [axes[name]] for name in played},
    }
menu = "Voice and vowel"
chooser = {  # voice buttons and a vowel chart in place of the menu, each vowel at its F2 and F1
    "rows": {voice: {vowel: VOWEL_FORMANTS[group][vowel][:2] for vowel in IPA}
             for voice, (_, group, _) in SATB.items()},
    "symbols": {vowel: IPA[vowel] for vowel in IPA},
    "labels": {voice: range_label(voice) for voice in SATB},
    "words": WORDS,
}

# %% [markdown]
# High in the soprano scales, /o/ and /u/ become hard to hear as themselves. Once the pitch is
# above a vowel's F1, the harmonics are too far apart to trace the vowel's resonances: at C6 they
# lie about 1050 Hz apart, so only H1, H2, and H3 fall below 3 kHz. In the held version the F1 that
# tells /o/ and /u/ from /ɑ/ lies below H1, where no harmonic excites it, and in the tuned versions
# F1 has risen with H1 toward the F1 of /ɑ/. Bozeman writes that singing so much of
# the time in whoop "medializ[es] and to some extent neutraliz[es] vowel timbre" (2013, p. 33). A
# held scale on one vowel makes this harder than in a song, which has consonants and vowel changes
# to help a listener.

# %% [markdown]
# Bozeman describes what singers do with F1 as they go higher (pp. 21, 27-31). A singer can hold
# the vowel still and let H2 pass F1. A singer can raise F1 with H2 to keep the open color, which is
# a yell, avoided in classical singing. Trained men, he writes, tend instead to open the vowel
# somewhat above the turn, raising F1 enough to keep it above the pitch but below H2. This
# section sings a scale from A3 to F4 on "ah" in the first two ways, then the opening on "ee",
# whose F1 the pitch reaches much sooner.

# %%
SCALE = ["A3", "B3", "C4", "D4", "E4", "F4"]
held = sing(SCALE, last=1.0)
yell = sing(SCALE, BARITONE_AH | dict(F1=lambda f: np.maximum(600, 2 * f)), last=1.0)
turn_rows = [[note, so.note_to_freq(note), 2 * so.note_to_freq(note), max(600, 2 * so.note_to_freq(note))]
             for note in SCALE]

# %% [markdown]
# In the table, H2 passes the held F1 between D4 and E4. In the yell, F1 follows H2 from there up.
# Only F1 moves here; in a real yell, Bozeman writes, the larynx rises, which raises every formant,
# and the voice presses (p. 22), and neither is in this synthesizer.
#
# {{ markdown_table(["Note", "Pitch [Hz]", "H2 [Hz]", "F1 in the yell [Hz]"], turn_rows,
#                   digits=[None, 0, 0, 0]) }}

# %% [about]
# This plays the scale with F1 held at 600 Hz, then with F1 rising with H2 from E4 up. Listen for
# the change in color between D4 and E4 in the first, and how the second stays bright and open.

# %% [demo sv7] A scale through the turn, F1 held and then following H2
sound, starts = sequence([held, yell])
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound, fmax=4000)
for start, version in zip(starts, [held, yell], strict=True):
    t = np.arange(0, version.duration, STEP)
    notes_hz = np.array([so.note_to_freq(SCALE[min(int(x // 0.55), len(SCALE) - 1)]) for x in t])
    ax.plot(start + t, 2 * notes_hz, color="c", lw=1, ls="--")
label_parts(ax, starts, ["F1 held at 600 Hz", "F1 follows H2 (yell)"], 3800)
ax.axhline(600, color="w", lw=0.8, ls=":")
ax.set(xlabel="Time [s]", title="Spectrogram; dashed: H2 of the written note; dotted: 600 Hz")
playhead = [ax]

# %% [markdown]
# The opening is shown on "ee", whose F1 in men's speech is about 270 Hz (Peterson and Barney,
# 1952), below every note of the scale D4 to A4. Bozeman writes that men use this tuning of F1 to
# the first harmonic only for close vowels such as "ee" and "oo", whose F1 lies in their range,
# about E4 to G4, and that untrained men who do not open the vowel there sound thin (2013, p. 31).
# In the first version F1 stays at 270 Hz and the pitch runs above it; in the second F1 rises to
# stay a quarter above the pitch, a ratio chosen for this demonstration.

# %%
HIGH_SCALE = ["D4", "E4", "F#4", "G4", "A4"]
BARITONE_EE = BARITONE_AH | dict(F1=270, B1=60, F2=2290, B2=90)
ee_held = sing(HIGH_SCALE, BARITONE_EE, last=1.0)
ee_opened = sing(HIGH_SCALE, BARITONE_EE | dict(F1=lambda f: np.maximum(270, 1.25 * f)), last=1.0)

# %% [about]
# This plays "ee" from D4 to A4 with F1 held at 270 Hz, then with F1 kept above the pitch. Listen
# for the first growing thin as it rises, and the second keeping more body.

# %% [demo sv8] Ee above its first formant, held and then opened
sound, starts = sequence([ee_held, ee_opened])
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound, fmax=4000)
label_parts(ax, starts, ["F1 held at 270 Hz", "F1 a quarter above the pitch"], 3800)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# Sopranos meet the same problem on every vowel. Women's first formants lie within the treble
# staff, and Bozeman writes that Western classical sopranos sing in whoop timbre much of the
# time, tuning F1 to the first harmonic (2013, pp. 24, 30-33): a closer vowel lowers F1 to meet
# the pitch sooner, and, higher up, opening the vowel raises F1 to keep up with it, up to about
# B♭5 (p. 34). This scale on "ah", from E5 to A5, is sung with F1 held at 850 Hz, the average of
# women's "ah" in Peterson and Barney (1952), and then with F1 following the pitch: lowered below
# 850 Hz on the first notes and raised above it on A5.

# %%
TREBLE_SCALE = ["E5", "F#5", "G#5", "A5"]
SOPRANO_AH = dict(F1=850, B1=80, F2=1220, B2=90, F3=2810, B3=150) | SOPRANO
ah_held = sing(TREBLE_SCALE, SOPRANO_AH, last=1.0, tract_length=0.146)
ah_tuned = sing(TREBLE_SCALE, SOPRANO_AH | dict(F1=lambda f: f), last=1.0, tract_length=0.146)
treble_rows = []  # note, pitch, H1 and whole-note level with F1 tuned, against F1 held [dB]
for i, note in enumerate(TREBLE_SCALE):
    f0 = so.note_to_freq(note)
    middle = slice(int((0.55 * i + 0.12) * FS), int((0.55 * i + 0.42) * FS))  # 0.3 s in each note
    held_part, tuned_part = so.Sound(ah_held.data[middle], FS), so.Sound(ah_tuned.data[middle], FS)
    h1_change = harmonic_levels(tuned_part, f0, 1, 0.3)[0] - harmonic_levels(held_part, f0, 1, 0.3)[0]
    level_change = 10 * np.log10(np.mean(tuned_part.data ** 2) / np.mean(held_part.data ** 2))
    treble_rows.append([note, f0, 850 - f0, h1_change, level_change])

# %% [markdown]
# The table compares the two versions over 0.3 s in the middle of each note, made with the same
# source level: how far F1 moves, the change in the first harmonic's level, and the change in the
# level of the whole note.
#
# {{ markdown_table(
#     ["Note", "Pitch [Hz]", "F1 moved down by [Hz]", "H1, tuned re held [dB]",
#      "Whole note, tuned re held [dB]"],
#     treble_rows,
#     digits=[None, 0, 0, 1, 1],
# ) }}
#
# Tuning F1 to the pitch raises the first harmonic most where F1 moves furthest, on E5 (on A5 it
# moves up 30 Hz instead of down). The whole
# note does not always get louder, because moving F1 down also takes it away from the second
# harmonic. What changes is the balance: with F1 on the pitch the first harmonic dominates, which
# is the "hootier", fuller sound Bozeman describes for whoop timbre (2013, pp. 23-24).

# %% [about]
# This plays a scale from E5 to A5 on "ah" with F1 held at 850 Hz, then with F1 tuned to the
# pitch. The two are played at the same RMS, so listen for the color, fuller and rounder in the
# second, rather than the level.

# %% [demo sv9] A soprano scale, F1 held and then tuned to the pitch
sound, starts = sequence([ah_held, ah_tuned])
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, ["F1 held at 850 Hz", "F1 on the pitch"], 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# For comparison, a VocalSet baritone (male6) sings a scale on "ah" from C3 up to D4 and back with
# a straight tone. It reaches D4, just below where the synthetic "ah" turns, and the recording
# itself says nothing about where this singer's F1 lies.

# %% [about]
# This plays a baritone's scale on "ah" from C3 to D4 and back (VocalSet, male6, CC BY 4.0).

# %% [demo sv10] A baritone singing a scale on ah
sound, starts = sequence([so.load(fetch("docs/singing/m6_scale_ah_straight.flac")).mono()])
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## Higher and lower voices
#
# Singers are grouped into voice types, from bass, baritone, and tenor among men to alto,
# mezzo-soprano, and soprano among women. This section takes up two ways the types differ. One
# is the range of pitches the voice sings. The other is the length of the vocal tract, which
# sets the formants: a shorter tube resonates higher. Bozeman puts women's tracts about 20%
# shorter than men's (2013, p. 32), writes that the singer's formant is placed mainly by tract
# length and so goes with the voice type (p. 17), and gives approximate first formants for each
# type, about a fourth or fifth apart from one category to the next, with sopranos' F1s spanning
# roughly G4 to G5 and basses' C4 to C5 (pp. 26, 124-125). The types overlap: a high baritone may
# have higher formants than a heavy tenor (p. 124).
#
# This section separates the two. The phrase is sung at two pitches, where it was and a fifth
# higher (D4 to A4), and by two tracts: the baritone's 17.5 cm, and one 14.6 cm long, with every
# formant of the same "ah" raised by the ratio of the lengths. The four versions are a long tract
# low, as a baritone; a long tract high, as a tenor; a short tract low, as an alto; and a short
# tract high, as a mezzo-soprano. Nothing else changes: the same glottal source, vibrato, and
# breath.

# %%
SHORT = 0.146  # [m], the shorter tract, as for the soprano above
scale_by = 0.175 / SHORT
SHORT_AH = {name: value * scale_by if name.startswith("F") else value
            for name, value in BARITONE_AH.items()}
LINE_UP = ["D4", "E4", "F#4", "G4", "A4", "G4", "F#4", "E4", "D4"]  # the phrase a fifth higher
VOICE_TYPES = {
    "long tract, low": sing(LINE),
    "long tract, high": sing(LINE_UP),
    "short tract, low": sing(LINE, SHORT_AH, tract_length=SHORT),
    "short tract, high": sing(LINE_UP, SHORT_AH, tract_length=SHORT),
}
semitones = 12 * np.log2(scale_by)
type_rows = [
    [f"{length * 100:.1f} cm", *[formants[f"F{k}"] for k in range(1, 6)], formants["F1"] / 2,
     nearest_note(formants["F1"] / 2)]
    for length, formants in [(0.175, BARITONE_AH), (SHORT, SHORT_AH)]
]

# %% [markdown]
# The table gives the formants of "ah" for each tract and the pitch at which the second harmonic
# meets F1, where "ah" turns over. Shortening the tract by {{ f"{100 * (1 - SHORT / 0.175):.0f}" }}%
# raises every formant by {{ f"{semitones:.1f}" }} semitones, less than the fourth or fifth between
# neighboring categories in Bozeman's chart. Scaled this simply, tract length accounts for only
# part of the difference between the types that his chart shows.
#
# {{ markdown_table(["Tract", "F1 [Hz]", "F2 [Hz]", "F3 [Hz]", "F4 [Hz]", "F5 [Hz]",
#                    "Turning pitch [Hz]", "Nearest note"], type_rows,
#                   digits=[None, 0, 0, 0, 0, 0, 0, None]) }}

# %% [about]
# This plays the phrase four times: long tract low, long tract high, short tract low, and short
# tract high. Listen for how the short tract changes the voice at the same pitch, and for which
# of the two differences, pitch or tract, does more to make the voice sound like a higher type.

# %% [demo sv11] One phrase at two pitches and with two tract lengths
sound, starts = sequence(list(VOICE_TYPES.values()))
fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
spectrogram(ax, sound, fmax=6000)
label_parts(ax, starts, list(VOICE_TYPES), 5600)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# The two can also change separately in one person. Thirty trans men who had taken testosterone
# for at least nine months spoke with an average pitch of 116.8 Hz, close to the 110.6 Hz of cis
# men and far from the 192.5 Hz of cis women, while their vocal tract length, estimated from their
# formants, was 15.7 cm, between the cis women's 15.0 cm and the cis men's 16.9 cm and different
# from both (Hodges-Simeon et al., 2021).
#
# A countertenor and an alto show the same separation the other way round: they sing the same
# notes, but the countertenor does it with a man's vocal tract. The next sound holds one note in
# their shared range, A4, with the two tracts above and nothing else changed.

# %%
countertenor = sing(["A4"], last=2.0)
alto = sing(["A4"], SHORT_AH, tract_length=SHORT, last=2.0)

# %% [about]
# This plays A4 on "ah" with the 17.5 cm tract, as a countertenor, then with the 14.6 cm tract, as
# an alto. Listen for the difference in color at the same pitch.

# %% [demo sv12] One note with a long and a short tract
sound, starts = sequence([countertenor, alto])
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound, fmax=6000)
label_parts(ax, starts, ["17.5 cm tract", "14.6 cm tract"], 5600)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## Carrying over an orchestra
#
# An opera singer is heard over an orchestra without a microphone. Sundberg (1995) reviews the
# account that ties this to the singer's formant, a peak near 3 kHz where the third, fourth, and
# fifth formants lie close together, and Bozeman calls it "most characteristic of male voices",
# and of women only below about D5, above which the voice depends more on F1 and the first
# harmonic (2013, pp. 17, 32). An orchestra's sound is strongest a few hundred hertz up and weaker
# by 3 kHz, so a voice with energy there stands out.
#
# This section measures the orchestra with `tools/measure_orchestra_spectrum.py`, which averages
# the spectrum of the loud passages of a public-domain recording of the first movement of
# Beethoven's Fifth Symphony (performed for Musopen), and plays noise with that spectrum. The
# baritone then sings the phrase over it twice: with the singer's formant, and with F3, F4, and F5
# spread out at 2.5, 3.5, and 4.5 kHz as in speech (Sundberg, 1995), the rest unchanged. The
# orchestra is set 6 dB above the voice in RMS, a level chosen for this demonstration.

# %%
# Third-octave band levels of the orchestra's loud passages [dB re the strongest band], printed
# by tools/measure_orchestra_spectrum.py from the Musopen recording named above.
ORCHESTRA_BANDS = {
    39: -36.5, 50: -32.6, 62: -22.3, 79: -27.3, 99: -14.5, 125: -15.9, 157: -14.5, 198: -10.1,
    250: -13.6, 315: -5.3, 397: 0.0, 500: -10.4, 630: -9.6, 794: -9.8, 1000: -11.6, 1260: -9.7,
    1587: -10.1, 2000: -16.0, 2520: -15.7, 3175: -17.8, 4000: -21.8, 5040: -26.9, 6350: -33.0,
    8000: -41.1, 10079: -46.4,
}


def orchestra_noise(duration, rng=4):
    """White noise given the orchestra's long-term spectrum: each FFT bin scaled by the band
    levels, interpolated on a log-frequency axis (a third-octave band holds more bins the higher
    it is, so the level per bin is the band's level less 10 log10 of its width)."""
    n = int(duration * FS)
    spectrum = np.fft.rfft(np.random.default_rng(rng).standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / FS)
    centers = np.array(list(ORCHESTRA_BANDS))
    widths = centers * (2 ** (1 / 6) - 2 ** (-1 / 6))
    per_hz = np.array(list(ORCHESTRA_BANDS.values())) - 10 * np.log10(widths)
    level = np.interp(np.log(np.maximum(freqs, 1)), np.log(centers), per_hz, left=-80, right=-80)
    return so.Sound(np.fft.irfft(spectrum * 10 ** (level / 20), n), FS)


SPEECH_LIKE = BARITONE_AH | dict(F3=2500, B3=150, F4=3500, B4=200, F5=4500, B5=250)
singer = sing(LINE).normalize(rms=0.1)
speaker = sing(LINE, SPEECH_LIKE).normalize(rms=0.1)
orchestra = orchestra_noise(singer.duration).normalize(rms=0.1 * 10 ** (6 / 20))
BANDS = 1000 * 2 ** (np.arange(-10, 10) / 3)
levels = {name: band_levels(snd, BANDS) for name, snd in
          [("orchestra", orchestra), ("singer's formant", singer), ("speech-like", speaker)]}
low = BANDS < 1500
below = {name: (level[low] - levels["orchestra"][low]).max() for name, level in levels.items()}
carry_rows = [[f"{c:.0f}", levels["singer's formant"][i] - levels["orchestra"][i],
               levels["speech-like"][i] - levels["orchestra"][i]]
              for i, c in enumerate(BANDS) if 1900 < c < 5000]

# %% [markdown]
# The table gives each voice's level against the orchestra's in the third-octave bands from 2 to
# 4 kHz, where the singer's formant lies. Below 1.5 kHz the two voices differ little, since only F3
# to F5 were changed, and neither is more than {{ f"{max(below.values()):.0f}" }} dB
# above the orchestra in any band there. At 2.5 and 3.2 kHz the voice with the
# singer's formant comes within about 2 dB of the orchestra, and the speech-like voice stays 11 to
# 14 dB below it. At 4 kHz, where the speech-like voice has its F5, it is the stronger of the two.
#
# {{ markdown_table(["Band [Hz]", "Singer's formant re orchestra [dB]", "Speech-like re orchestra [dB]"],
#                   carry_rows, digits=[None, 1, 1]) }}

# %% [about]
# This plays the orchestra noise alone, then with the voice with speech-like formants, then with the
# singer's formant, the voice 6 dB below the orchestra each time. Listen for which voice you can
# follow through the noise.

# %% [demo sv13] A voice over orchestra noise with two settings of its upper formants
sound, starts = sequence([orchestra, orchestra + speaker, orchestra + singer])
fig, (ax_s, ax_b) = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[2.2, 1], layout="constrained")
spectrogram(ax_s, sound)
label_parts(ax_s, starts, ["orchestra", "+ speech-like", "+ singer's formant"], 7000)
ax_s.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
for (name, level), color in zip(levels.items(), ["0.4", "C0", "C1"], strict=True):
    ax_b.plot(BANDS, level, color=color, label=name)
so.plotting.log_frequency_axis(ax_b, "x")
ax_b.set(xlabel="Frequency [Hz]", ylabel="Third-octave level [dB]", title="Long-term spectra as mixed")
ax_b.legend(fontsize=7)
ax_b.grid(ls=":")
playhead = [ax_s]

# %% [markdown]
# ## Vibrato
#
# A trained classical voice holds a note with a regular wobble in pitch, a few times a second. In
# six VocalSet singers' held tones, measured by `tools/measure_singing.py`, the men's vibrato ran
# at 4.96 to 6.60 times a second and 46 to 79 cents either side of the note, and the women's at
# 5.26 to 6.19 times a second and 66 to 98 cents. The synthetic voice sits among them, at 5.5 and
# 80. This section holds D4 on "ah" and changes one thing at a time: no vibrato, a vibrato with no
# drift at all, then slower and faster, narrower and wider.
#
# Bozeman writes that a synthesizer's uniform vibrato makes the pitch wobble "more apparent and
# distracting than in a real voice", and that the small variations of a real voice help it keep a
# "singleness of pitch" (2013, p. 97). The second sound below has no drift, so it is the uniform
# vibrato he describes; whether the drift is what makes the difference is his account, and this
# page only lets a listener compare.

# %%
VIBRATOS = {
    "straight": dict(vibrato_extent=0),
    "5.5 Hz, ±80 cents": dict(),
    "the same, no drift": dict(drift=0.0),
    "4 Hz": dict(vibrato_rate=4.0),
    "7.5 Hz": dict(vibrato_rate=7.5),
    "±30 cents": dict(vibrato_extent=30),
    "±150 cents": dict(vibrato_extent=150),
}
vibrato_notes = {name: sing(["D4"], last=1.8, **change) for name, change in VIBRATOS.items()}


def show_vibrato(names):
    """The measured pitch of each held note, in cents from D4, one after another."""
    sound, starts = sequence([vibrato_notes[name] for name in names])
    fig, ax = plt.subplots(figsize=(10, 3.0), layout="constrained")
    track = so.f0_track(sound, f_lo=150, f_hi=450)
    f0 = track.f0[0]
    cents = np.where(f0 > 0, 1200 * np.log2(np.maximum(f0, 1) / so.note_to_freq("D4")), np.nan)
    ax.plot(track.t, cents, color="C0", lw=1)
    for start, name in zip(starts, names, strict=True):
        ax.text(start + 0.05, 190, name, fontsize=8, va="top")
    ax.set(xlim=(0, sound.duration), ylim=(-200, 200), xlabel="Time [s]", ylabel="Cents from D4",
           title="Pitch, measured from the sound (so.f0_track)")
    ax.grid(ls=":")
    return sound, fig, [ax]


# %% [about]
# This plays D4 held with no vibrato, with the chosen vibrato, and with the same vibrato made
# perfectly regular. Listen for whether the straight tone sounds more synthetic, and whether the
# regular wobble stands out more than the drifting one.

# %% [demo sv14] No vibrato, a drifting vibrato, and a regular one
sound, fig, playhead = show_vibrato(["straight", "5.5 Hz, ±80 cents", "the same, no drift"])

# %% [about]
# This plays the chosen vibrato at 4 Hz, 5.5 Hz, and 7.5 Hz. Listen for the slow one turning into
# a wobble and the fast one into a bleat.

# %% [demo sv15] Slower and faster
sound, fig, playhead = show_vibrato(["4 Hz", "5.5 Hz, ±80 cents", "7.5 Hz"])

# %% [about]
# This plays the chosen vibrato 30, 80, and 150 cents either side of the note. Listen for where
# the pitch is heard: the note in the middle of the wobble stays the same in all three.

# %% [demo sv16] Narrower and wider
sound, fig, playhead = show_vibrato(["±30 cents", "5.5 Hz, ±80 cents", "±150 cents"])

# %% [math]
# The pitch of a held note with vibrato is
#
# $$f_0(t) = \bar f \cdot 2^{E(t) \sin\left(2\pi \int_0^t r(\tau)\, d\tau\right) / 1200},$$
#
# where $\bar f$ is the note's frequency, $E(t)$ the extent in cents and $r(t)$ the rate in Hz.
# In the synthetic voice $r(t) = 5.5\,(1 + 0.08\, w_1(t))$ and $E(t) = 80\,(1 + 0.08\, w_2(t))$,
# where $w_1$ and $w_2$ are independent slowly wandering noises with standard deviation 1
# (white noise smoothed by a 0.8 s Hann window), and $E$ also grows in over the first 0.2 s and
# shrinks to nothing over the last 0.2 s. "No drift" sets both 0.08s to 0. Since $E$ is in cents,
# the wobble spans the same musical interval at every pitch.

# %% [markdown]
# The same VocalSet baritone who sang the straight scale above sings it again with vibrato.

# %% [about]
# This plays the baritone's scale on "ah" sung with vibrato (VocalSet, male6, CC BY 4.0).

# %% [demo sv17] The same scale sung with vibrato
sound, starts = sequence([so.load(fetch("docs/singing/m6_scale_ah_vibrato.flac")).mono()])
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## Breathy, flow, and pressed
#
# Bozeman describes three modes of phonation (2013, pp. 5-6). In *breathy* phonation too much air
# flows through vocal folds that close loosely: the upper harmonics fall off steeply and breath
# noise is heard. In *pressed* phonation the folds are squeezed together: the upper harmonics are
# strong and the sound is metallic. *Flow* phonation is the balance, with a strong fundamental and
# a fall of "about twelve decibels per octave" in the harmonics. The synthetic voice sets the
# shape of each glottal pulse with one number, Fant's $R_d$, from pressed (0.3) to lax (2.7), and
# the breath noise with another.
#
# The same three words describe how a note starts. This section first plays the start of the
# phrase with a breathy onset (breath before the voice), a balanced one (both together), and a hard
# one (the voice switching on in 8 ms, as after a closed glottis), then holds "ah" on G3 in the
# three modes.

# %%
onsets = [sing(["G3", "A3"], last=0.8, onset=onset) for onset in ("breathy", "balanced", "hard")]
MODES = {"pressed": (0.3, -30), "flow": (1.0, -24), "breathy": (2.5, -8)}  # Rd, breath [dB]
mode_notes = {name: sing(["G3"], last=1.8, rd=rd, breath_db=breath) for name, (rd, breath) in MODES.items()}
mode_rows = []
for name, (rd, breath) in MODES.items():
    snd = mode_notes[name]
    levels = harmonic_levels(snd, so.note_to_freq("G3"), 2)
    centers = 1000 * 2 ** (np.arange(-10, 10) / 3)
    bands = band_levels(snd, centers)
    # The glottal flow alone, before the tract and the lips: its harmonics' fall per octave,
    # from a straight line fitted to harmonics 2 to 16 against log2 of the harmonic number.
    flow = so.glottal_source(1.0, FS, so.note_to_freq("G3"), rd, flow=True)
    flow_levels = harmonic_levels(flow, so.note_to_freq("G3"), 16)
    slope = np.polyfit(np.log2(np.arange(2, 17)), flow_levels[1:], 1)[0]
    high_re_low = bands[centers > 1900].max() - bands[centers < 1500].max()
    mode_rows.append([name, rd, breath, levels[0] - levels[1], high_re_low, slope])

# %% [markdown]
# The table measures each held note: $H_1 - H_2$, the level of the first harmonic against the
# second; the strongest third-octave band from 2 to 8 kHz against the strongest below 1.5 kHz;
# and the fall per octave of the glottal flow itself, before the vocal tract, over harmonics 2 to
# 16. The three settings follow Fant's scale, on which 0.3 is the tense end and values near 1 are
# modal voice.
#
# {{ markdown_table(
#     ["Mode", "Rd", "Breath re voice [dB]", "H1 − H2 [dB]", "2 to 8 kHz re below 1.5 kHz [dB]",
#      "Flow's fall [dB per octave]"],
#     mode_rows,
#     digits=[None, 1, 0, 1, 1, 1],
# ) }}
#
# $H_1 - H_2$ grows from pressed to breathy, and the flow's harmonics fall more steeply. Bozeman's
# "about twelve decibels per octave" for flow phonation lies between the pressed and the flow
# settings here, so the page's own voice, at $R_d = 0.3$, is as close to his figure as the flow
# setting is. In the breathy note the 2 to 8 kHz band is strong again, but from breath noise, not
# harmonics. These are settings of a synthesizer, not measurements of singers: Bozeman's figure is
# a round number for teaching, and the $R_d$ of a real singer's pulses varies with pitch and
# loudness.

# %% [about]
# This plays the start of the phrase with a breathy, a balanced, and a hard onset. Listen for
# the "h" before the first, and the small click at the start of the last.

# %% [demo sv18] Breathy, balanced, and hard onsets
sound, starts = sequence(onsets)
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, ["breathy", "balanced", "hard"], 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [about]
# This holds "ah" on G3 pressed, in flow, and breathy. Listen for the pressed note's buzz, and for
# the breathy note's hiss over a softer, rounder tone.

# %% [demo sv19] Pressed, flow, and breathy
sound, starts = sequence(list(mode_notes.values()))
fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
spectrogram(ax, sound)
label_parts(ax, starts, list(mode_notes), 7000)
ax.set(xlabel="Time [s]", title="Spectrogram (Hann 30 ms)")
playhead = [ax]

# %% [markdown]
# ## What this synthesizer leaves out
#
# The synthetic voice is a linear source-filter model: the glottal pulses are made first and the
# formants only filter them, so nothing the vocal tract does changes the pulses. In a real voice
# the two interact, and Bozeman lists the same limit for the Madde synthesizer he uses in teaching,
# which for that reason can model pressed phonation only in part (2013, p. 97). So the yell and the
# whoop above reproduce where the harmonics fall against F1, and not the changes in the glottal
# pulse that Bozeman ties to them: pressing and the thicker vocal folds of chest voice in the yell,
# and the thinner folds and freer flow of head voice in the whoop (pp. 22-24). The voice has one
# vowel per line, no consonants, and breath noise that follows the voicing. The recordings on this
# page are there to be compared with it.

# %% [markdown]
# ## References
#
# - Beethoven, L. van (1808). Symphony No. 5 in C minor, Op. 67, first movement. Performed for and
#   released into the public domain by Musopen.
#   [Internet Archive](https://archive.org/details/SymphonyNo.5).
# - Bozeman, K. W. (2013). *Practical Vocal Acoustics: Pedagogic Applications for Teachers and
#   Singers*. Pendragon Press (Vox Musicae 9).
# - Fant, G. (1995). The LF-model revisited. Transformations and frequency domain analysis.
#   *STL-QPSR* 36(2-3), 119-156.
# - Hillenbrand, J., Getty, L. A., Clark, M. J. & Wheeler, K. (1995). Acoustic characteristics of
#   American English vowels. *J. Acoust. Soc. Am.* 97(5), 3099-3111.
#   [doi:10.1121/1.411872](https://doi.org/10.1121/1.411872)
# - Hodges-Simeon, C. R., Grail, G. P. O., Albert, G., Groll, M. D., Stepp, C. E., Carré, J. M. &
#   Arnocky, S. A. (2021). Testosterone therapy masculinizes speech and gender presentation in
#   transgender men. *Scientific Reports* 11.
#   [doi:10.1038/s41598-021-82134-2](https://doi.org/10.1038/s41598-021-82134-2).
# - Klatt, D. H. (1980). Software for a cascade/parallel formant synthesizer. *J. Acoust. Soc. Am.*
#   67(3), 971-995. [doi:10.1121/1.383940](https://doi.org/10.1121/1.383940).
# - Peterson, G. E. & Barney, H. L. (1952). Control methods used in a study of the vowels. *J.
#   Acoust. Soc. Am.* 24(2), 175-184. [doi:10.1121/1.1906875](https://doi.org/10.1121/1.1906875).
# - Sundberg, J. (1995). The singer's formant revisited. *STL-QPSR* 36(2-3), 83-96.
# - Titze, I. R., Baken, R. J., Bozeman, K. W., Granqvist, S., Henrich, N., Herbst, C. T., et al.
#   (2015). Toward a consensus on symbolic notation of harmonics, resonances, and formants in
#   vocalization. *J. Acoust. Soc. Am.* 137(5), 3005-3007.
#   [doi:10.1121/1.4919349](https://doi.org/10.1121/1.4919349).
# - Wilkins, J., Seetharaman, P., Wahl, A. & Pardo, B. (2018). VocalSet: a singing voice dataset.
#   *Proc. ISMIR 2018*, 468-474. Data: [doi:10.5281/zenodo.1193957](https://doi.org/10.5281/zenodo.1193957),
#   CC BY 4.0.
