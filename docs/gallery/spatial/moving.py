"""Moving talkers: three talkers in front of a listener, one of them moving.

This script is the gallery page https://choyun1.github.io/sonore/gallery/moving.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/spatial/moving.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext). It downloads
the PKU-IOA head-related impulse responses at all eight distances (about 104 MB) the first
time it runs.
"""

# %% [markdown]
# # Moving talkers
#
# This page plays three talkers who speak at once, one straight ahead and one 40° to each side.
# The questions behind it are whether the talker ahead is easier to follow when it moves, and how
# that compares with a voice that differs from the other two. Cho & Kidd (2022) studied motion
# among talkers with stimuli like the ones on this page, made with sonore's predecessor sigtools.
# The page also plays a talker walking up to the listener, a buzz passing by with the Doppler
# glide of its pitch, the same buzz on straight paths across the horizontal plane, and a path no
# real source could take. It reports no listening results.
#
# Every sound here is rendered by `so.move_sound` through head-related impulse responses (HRIRs)
# measured on a KEMAR manikin at eight distances from 20 cm to 1.6 m (Qu et al., 2009), so listen
# with headphones. Farther than 1.6 m, distance changes only the travel time and the level. The
# last section explains how the renderer follows each sample's travel time to each ear, so that
# the Doppler shift comes out of the changing delay rather than being added.
#
# [A "cocktail party"](cocktail.html) has two to six talkers walking around the listener for 20 to
# 30 s. For the interaural cues one at a time, see [Binaural cues](binaural.html).

# %% [markdown]
# ## The talkers and the trajectories
#
# The target is the sentence from [Seeing speech](speech.html), read by the male talker and by the
# female talker of [What is a voice](whatisavoice.html). There are two sets of maskers. The male
# maskers are two sentences by a third talker in the CMU ARCTIC corpus, also male (Kominek &
# Black, 2004). The corpus files here hold no other female sentences, so the female maskers are
# the opening seconds of two audiobook passages read by female readers in LibriSpeech (Panayotov
# et al., 2015), cut between words to about the lengths of the male maskers. They are read aloud
# like the sentences, but recorded differently. Sources are in docs/speech/SOURCES.md. Every
# recording is scaled to the same RMS before rendering.
#
# Azimuth is measured clockwise from straight ahead, so $+40°$ is to the right. A talker at
# center azimuth $\theta_0$ that oscillates with amplitude $A$ at rate $f$ follows
#
# $$\theta(t) = \theta_0 + A \sin\!\big(2\pi (f t + \phi)\big),$$
#
# so it swings $A$ to either side of $\theta_0$, $2A$ from one end to the other. Here
# $f = 2$ Hz, as in the experiment, and the start phase $\phi$ decides whether it first moves
# right ($\phi = 0$) or left ($\phi = 1/2$).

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
hrirs = so.load_hrirs(distances="all")  # PKU-IOA KEMAR, 20 cm to 1.6 m; downloaded on first use

# The sentence, read by each of the two talkers, by the CMU ARCTIC speaker names, at 16 kHz.
SPEAKERS = {"Male talker": "bdl", "Female talker": "slt"}
talkers = {
    label: finish(so.load(fetch(f"docs/speech/{speaker}_arctic_a0131.flac")))
    for label, speaker in SPEAKERS.items()
}
fs = 16000


def excerpt(reader, about):
    """The opening of a LibriSpeech passage, about ``about`` [s] long: from its first sound to
    the quietest 20 ms within 0.4 s of that length, so that it ends between words."""
    snd = so.load(fetch(f"docs/speech/librispeech_{reader}.flac"))
    n = int(20e-3 * fs)
    frames = snd.data[: len(snd) // n * n, 0].reshape(-1, n)
    level = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-20)  # dB, per 20 ms
    first = int(np.argmax(level > level.max() - 30))
    near = first + np.arange(int((about - 0.4) / 20e-3), int((about + 0.4) / 20e-3))
    last = int(near[np.argmin(level[near])])
    return so.Sound(snd.data[first * n : last * n], fs)


MASKERS = {
    "male": [so.load(fetch(f"docs/speech/rms_arctic_{n}.flac")) for n in ("a0132", "a0133")],
    "female": [excerpt("1462_170142", 2.8), excerpt("8842_304647", 4.8)],
}
# Equal in RMS, then all padded to the longest, centered in time.
labels, everything = list(talkers), so.normalize([*talkers.values(), *MASKERS["male"], *MASKERS["female"]])
everything = so.match_lengths(everything, align="center")
targets = dict(zip(labels, everything[:2], strict=True))
MASKERS = {"male": everything[2:4], "female": everything[4:6]}
duration = everything[0].duration
TALKING = {
    label: ((duration - snd.duration) / 2, (duration + snd.duration) / 2) for label, snd in talkers.items()
}
CENTERS = (0.0, -40.0, 40.0)  # target ahead, maskers to the left and right [deg]
RATE = 2.0  # oscillations per second


def trajectory(center, amplitude=0.0, phase=0.0):
    """Azimuth over the whole sentence [deg] every 20 ms, for the plots, and the path at 1 m
    that so.move_sound follows, as a function of time."""

    def azimuth(t):
        return center + amplitude * np.sin(2 * np.pi * (RATE * t + phase))

    t = np.arange(0, duration, 0.02)
    return t, azimuth(t), so.hcc_trajectory(100.0, 0.0, azimuth)


LABELS = ("target", "left masker", "right masker")
COLORS = ("#d62728", "#7f7f7f", "#b0b0b0")  # one per talker, in plots and in the view from above


def render(target, amplitude, phase=0.0, maskers=None):
    """The ``target`` talker oscillating with ``amplitude`` [deg] about straight ahead, among
    the ``maskers`` ("male", "female" or None for none), who stand still. Returns the mix, the
    target as rendered on its own, the trajectories' times and each talker's azimuth."""
    t, az_target, path = trajectory(CENTERS[0], amplitude, phase)
    parts = [so.move_sound(targets[target], path, hrirs)]
    azimuths = [az_target]
    for snd, center in zip(MASKERS[maskers] if maskers else [], CENTERS[1:], strict=False):
        _, az, path = trajectory(center)
        parts.append(so.move_sound(snd, path, hrirs))
        azimuths.append(az)
    return so.mix(parts), parts[0], t, azimuths


def scene_of(t, azimuths, labels=LABELS):
    """The talkers for the gallery's view from above, which moves as the sound plays."""
    return [
        {"label": label, "color": color, "t": t, "azimuth": az}
        for az, label, color in zip(azimuths, labels, COLORS, strict=False)
    ]


def draw(where, mix, target_alone, t, azimuths, title, talking, compact=False):
    """Into a figure or subfigure: each talker's azimuth, and the interaural time and level
    differences at the ears, measured in 20 ms windows, of the mix (black) and of the target on
    its own (red). ``talking`` is when the target speaks [s]. Returns the three axes."""
    axes = where.subplots(3, 1, sharex=True)
    for az, label, color in zip(azimuths, LABELS, COLORS, strict=False):
        axes[0].plot(t, az, color=color, lw=1.5, label=label)
    axes[0].axvspan(*talking, color=COLORS[0], alpha=0.08, lw=0, label="target talking")
    axes[0].set(ylim=(-90, 90), yticks=[-80, -40, 0, 40, 80], ylabel="Azimuth [deg]", title=title)
    axes[0].legend(loc="upper right", fontsize=7 if compact else 8, ncols=2 if compact else 4)
    sources = [(mix, "k", "mix")] if len(azimuths) > 1 else []
    for snd, color, label in sources + [(target_alone, COLORS[0], "target alone")]:
        cues = so.interaural_cues(snd, win_dur=20e-3)
        clear = cues.iac > 0.8  # time windows where the two ears are well correlated
        axes[1].plot(cues.t[clear], 1e6 * cues.itd[clear], ".", color=color, ms=2.5, label=label)
        axes[2].plot(cues.t, cues.ild, ".", color=color, ms=2.5, label=label)
    axes[1].set(
        ylim=(-500, 500), ylabel="ITD [µs]", title="Interaural time difference (> 0: right ear first)"
    )
    axes[2].set(
        ylim=(-12, 12), ylabel="ILD [dB]", title="Interaural level difference (> 0: right ear louder)"
    )
    for ax in axes:
        ax.grid(ls=":")
        ax.set_xlim(0, duration)
    for ax in axes[1:]:
        ax.legend(loc="upper right", fontsize=7 if compact else 8, ncols=2, markerscale=3)
    axes[-1].set_xlabel("Time [s]")
    return list(axes)


def show(rendered, title, talking):
    """One talker's demo: ``rendered`` is what render returns."""
    fig = plt.figure(figsize=(10, 6.0), layout="constrained")
    return fig, draw(fig, *rendered, title, talking)


def show_pair(rendered, title, maskers):
    """A column per target talker; ``rendered`` maps each talker's label to what render returns."""
    fig = plt.figure(figsize=(10, 6.6), layout="constrained")
    playhead = {}
    for column, (label, result) in zip(fig.subfigures(1, 2), rendered.items(), strict=True):
        heading = f"{label.split()[0]} target, {maskers} maskers: {title}"
        playhead[label] = draw(column, *result, heading, TALKING[label], compact=True)
    return fig, playhead


def three_talkers(amplitude, phase=0.0, maskers="male", title=""):
    """Both targets, each among the same maskers: the figure, the playhead axes, the sounds and,
    for each target, the talkers seen from above."""
    rendered = {label: render(label, amplitude, phase, maskers) for label in targets}
    fig, playhead = show_pair(rendered, title, maskers)
    sounds = {label: finish(mix) for label, (mix, *_) in rendered.items()}
    scene = {label: scene_of(t, azimuths) for label, (_, _, t, azimuths) in rendered.items()}
    return fig, playhead, sounds, scene


# %% [markdown]
# ## One talker, moving
#
# Alone, a talker swinging 30° to each side twice a second is easy to hear moving. The motion
# reaches the ears as interaural differences that change over time: the sound arrives earlier and
# louder at the ear it moves toward (the cues are measured as on [Binaural
# cues](binaural.html#h-how-the-cues-are-measured)). The cues come from the direction more than
# from the voice, so one talker, the female talker, is enough here. The view from above, beside
# the example, follows the talker as the sound plays.

# %% [about]
# Here the female talker, alone, swings 30° to either side of straight ahead at 2 Hz. The
# interaural time and level differences, measured from the rendered sound in 20 ms windows, follow
# the azimuth. Time differences are drawn only where the two ears are well correlated.

# %% [demo m1] One talker, moving
rendered = render("Female talker", 30.0)
fig, playhead = show(
    rendered, "The female talker alone, swinging 30° to either side", TALKING["Female talker"]
)
scene = scene_of(rendered[2], rendered[3], labels=["female talker"])
sound = finish(rendered[0])

# %% [markdown]
# ## Three talkers
#
# Now the target talks among two maskers. Each demo plays it twice, side by side: on the left the
# male talker is the target, on the right the female talker, saying the same sentence from the
# same place among the same maskers. With two male maskers, the male target is one of three
# similar voices and the female target is the one that differs; with two female maskers it is
# the other way round. Listeners ignore a masker of the other sex far more easily than one of the
# same sex (Brungart, 2001, with two talkers at once), so the target should be easier to follow
# in the right column of the first demo and in the left column of the second. How the two voices
# differ is measured on [What is a voice](whatisavoice.html).
#
# Then the target moves, among the male maskers. Listen for whether motion sets the male target
# apart from the two male maskers, how far it has to move before it does, and whether it adds
# anything for the female target, who already differs. In the mix, the interaural differences at
# any moment come from whichever talker is loudest, so the target's motion shows only in the
# stretches it dominates.

# %% [about]
# Here nobody moves. The target is straight ahead, and two male maskers are 40° to the left and
# right.

# %% [demo m2] Three talkers, standing still
fig, playhead, sounds, scene = three_talkers(0.0, maskers="male", title="nobody moves")

# %% [about]
# This is the same scene with two female maskers in place of the male ones.

# %% [demo m10] Three talkers, standing still, female maskers
fig, playhead, sounds, scene = three_talkers(0.0, maskers="female", title="nobody moves")

# %% [about]
# Among the male maskers, the target swings 10° to either side of straight ahead.

# %% [demo m3] The target swings 10 degrees
fig, playhead, sounds, scene = three_talkers(10.0, maskers="male", title="swings 10°")

# %% [about]
# The target swings 30° to either side, three quarters of the way to the maskers, starting to the
# left this time.

# %% [demo m4] The target swings 30 degrees
fig, playhead, sounds, scene = three_talkers(30.0, phase=0.5, maskers="male", title="swings 30°")

# %% [markdown]
# ## Coming closer
#
# Now a talker walks toward the listener while it says the sentence, from 3 m to 30 cm, 30° to the
# right. This time it is the male talker. How distance sets the level of the direct sound (the
# inverse square law) and its ratio to the reverberation of a room is shown with still talkers on
# [Rooms](reverb.html#h-a-talker-four-times-farther-away). Here the distance changes while the
# sentence plays.

# %%
WALK = (300.0, 30.0)  # cm: from 3 m to 30 cm
WALK_AZIMUTH = 30.0  # deg, to the right
walker = talkers["Male talker"]  # the sentence without padding
room = so.synth_ir(0.6, fs, n_channels=2, rng=1)  # RT60 0.6 s, a different tail at each ear
walk_speed = (WALK[0] - WALK[1]) / 100 / walker.duration  # m/s
walk_gain = so.distance_gain_db(WALK[1] / WALK[0])  # dB, the direct sound from start to end
walk_sooner = 1e3 * (WALK[0] - WALK[1]) / 100 / so.SPEED_OF_SOUND  # ms, how much sooner it arrives at the end


def walk_in(room=None):
    """The talker walking in while it says the sentence, through all eight measured distances.
    The room, if any, is set so direct and reverberant sound are equal 1 m away."""
    path = so.hcc_trajectory(dist=([0, walker.duration], WALK), elev=0, azim=WALK_AZIMUTH)
    return so.move_sound(walker, path, hrirs, room=room, drr_db=0.0)


def levels_db(data, window=0.2):
    """Level [dB] of each channel of ``data`` (samples, channels) in time windows."""
    n = int(window * fs)
    count = len(data) // n
    power = np.mean(data[: count * n].reshape(count, n, -1) ** 2, axis=1)
    return (np.arange(count) + 0.5) * window, 10 * np.log10(power + 1e-20)


def show_walk(rendered, title):
    """Distance, and the level at each ear re the talker, in 0.2 s time windows."""
    t_walk = np.linspace(0, walker.duration, 200)
    distance = np.interp(t_walk, [0, walker.duration], WALK) / 100
    fig = plt.figure(figsize=(10, 4.5), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].plot(t_walk, distance, color=COLORS[0], lw=1.5)
    axes[0].set(ylim=(0, 3.2), ylabel="Distance [m]", title=title)
    t_level, talker_db = levels_db(walker.data)
    ear_db = levels_db(rendered.data)[1][: len(t_level)]
    gain = ear_db - talker_db  # (windows, ears)
    for ear, (label, color) in enumerate([("left ear", "#7f7f7f"), ("right ear", COLORS[0])]):
        axes[1].plot(t_level, gain[:, ear], "o-", color=color, ms=3, lw=1, label=label)
    # 1/r, placed at the right ear's median
    one_over_r = -20 * np.log10(np.interp(t_level, t_walk, distance))
    axes[1].plot(t_level, one_over_r + np.median(gain[:, 1] - one_over_r), "--", color="k", lw=1, label="1/r")
    axes[1].set(ylabel="Level [dB]", title="Level at each ear, re the talker, in 0.2 s windows")
    axes[1].legend(loc="upper left", fontsize=8, ncols=3)
    for ax in axes:
        ax.grid(ls=":")
        ax.set_xlim(0, rendered.duration)
    axes[-1].set_xlabel("Time [s]")
    return fig, list(axes)


def walk_scene():
    t_walk = np.linspace(0, walker.duration, 100)
    return [
        {
            "label": "male talker",
            "color": COLORS[0],
            "t": t_walk,
            "azimuth": np.full_like(t_walk, WALK_AZIMUTH),
            "distance": np.interp(t_walk, [0, walker.duration], WALK) / 100,
        }
    ]


# %% [markdown]
# The talker walks at {{ f"{walk_speed:.2f}" }} m/s. Between the start and the end of the walk,
# the direct sound grows by {{ f"{walk_gain:.1f}" }} dB and arrives {{ f"{walk_sooner:.1f}" }} ms
# sooner.
#
# Without a room, the listener hears only the direct sound, which grows as 1/r and arrives sooner
# as the talker comes in. Closer than 1.6 m the measured responses (Qu et al.,
# 2009) take over, and the ear on the talker's side gains more than the far ear, so the level
# difference between the ears grows as the talker comes near. In a room, the reverberation keeps
# about the same level wherever the talker stands, so the walk turns the sound from mostly room
# into mostly direct sound.

# %% [about]
# Here the male talker walks in from 3 m to 30 cm, with no room. The level at each ear follows 1/r
# (dashed). The right ear, on the talker's side, is louder throughout, and more so in the last
# meter.

# %% [demo m5] Walking in
rendered = walk_in()
fig, playhead = show_walk(rendered, "The male talker walks in, 30° to the right, with no room")
scene = walk_scene()
sound = finish(rendered)

# %% [about]
# This is the same walk in a room with an RT60 of 0.6 s, where direct and reverberant sound are
# equal at 1 m. Far away the level changes little, because the room sets it, and it rises with 1/r
# only once the direct sound takes over. For the inverse square law and the direct-to-reverberant
# ratio with a still talker, hear [the same sentence four times farther](reverb.html#d-r2) on
# Rooms.

# %% [demo m6] Walking in, in a room
rendered = walk_in(room)
fig, playhead = show_walk(rendered, "The same walk in a room (RT60 0.6 s)")
scene = walk_scene()
sound = finish(rendered)

# %% [markdown]
# ## Passing by
#
# A source that changes distance also changes pitch. As it approaches, each wave starts a little
# closer than the last and arrives sooner, so the waves are squeezed together, and as it recedes
# they are stretched apart. Here a 120 Hz buzz passes 3 m in front of the listener, left to right,
# at 15 m/s (54 km/h). Its pitch is highest while it approaches and falls as it passes, most of
# the way in the second around the moment of passing. The cell below works out the shift at the
# start and at the end. The renderer adds no shift of its own: the shift comes only from the delay
# changing from sample to sample.
#
# How much listeners use the Doppler shift depends on speed. In the studies reviewed by Carlile &
# Leung (2016), judgments of a source passing at 10 m/s went with its changes in level and ITD,
# and Doppler cues dominated only at 50 m/s. Listeners also report the pitch of an approaching
# source rising, though the Doppler shift holds it steady or lowers it; the rising loudness is
# what they hear as rising pitch (Neuhoff & McBeath, 1997).

# %%
SPEED, CLOSEST, BUZZ_F0 = 15.0, 3.0, 120.0  # m/s, m, Hz
PASS_DURATION = 2.5  # s
buzz = so.harmonic_complex(PASS_DURATION, fs, BUZZ_F0, f_max=5000).normalize()
emitted = (len(buzz) - 1) / fs


def passing(t):
    """Left to right in front of the listener, closest at the middle of the sound."""
    t = np.atleast_1d(t)
    return np.column_stack([SPEED * (t - emitted / 2), np.full_like(t, CLOSEST), np.zeros_like(t)])


t_pass = np.linspace(0, emitted, 250)
distance_pass = np.linalg.norm(passing(t_pass), axis=1)
azimuth_pass = np.mod(so.rect_to_hcc(*passing(t_pass).T)[2] + 180, 360) - 180
# received / emitted frequency = 1 / (1 + (rate of change of distance) / speed of sound)
shift_cents = -1200 * np.log2(1 + np.gradient(distance_pass, t_pass) / so.SPEED_OF_SOUND)
arrival = t_pass + distance_pass / so.SPEED_OF_SOUND


# %% [about]
# Here a 120 Hz buzz passes 3 m in front at 15 m/s. Its pitch falls from
# {{ f"{shift_cents[0]:.0f}" }} cents sharp as it approaches to {{ f"{-shift_cents[-1]:.0f}" }}
# cents flat as it recedes, {{ f"{shift_cents[0] - shift_cents[-1]:.0f}" }} cents in all, about a
# semitone and a half. The
# pitch measured at the left ear (dots, by so.f0_track) follows the Doppler shift computed from
# the path (line).

# %% [demo m7] Passing by
rendered = so.move_sound(buzz, passing, hrirs)
fig = plt.figure(figsize=(10, 4.5), layout="constrained")
axes = fig.subplots(2, 1, sharex=True)
axes[0].plot(arrival, distance_pass, color=COLORS[0], lw=1.5)
axes[0].set(ylabel="Distance [m]", title="A buzz passing 3 m in front at 15 m/s, as heard")
track = so.f0_track(rendered.left, f_lo=80, f_hi=200)
f0_left = track.f0[0]  # one channel
voiced = f0_left > 0
axes[1].plot(
    track.t[voiced],
    1200 * np.log2(f0_left[voiced] / BUZZ_F0),
    ".",
    color="k",
    ms=3,
    label="measured, left ear",
)
axes[1].plot(arrival, shift_cents, color=COLORS[0], lw=1.5, label="Doppler shift from the path")
axes[1].set(ylim=(-120, 120), ylabel="Pitch re 120 Hz [cents]", title="Pitch at the ear")
axes[1].legend(loc="upper right", fontsize=8)
for ax in axes:
    ax.grid(ls=":")
    ax.set_xlim(0, rendered.duration)
axes[-1].set_xlabel("Time [s]")
playhead = list(axes)
scene = [
    {"label": "buzz", "color": COLORS[0], "t": arrival, "azimuth": azimuth_pass, "distance": distance_pass}
]
sound = finish(rendered)

# %% [markdown]
# ## Straight paths across the plane
#
# Here the same buzz, at the same 15 m/s, moves along six straight lines through different parts
# of the horizontal plane. The Doppler shift depends only on how fast the distance changes, so
# every path that passes the listener starts about as sharp as it ends flat. What differs is how
# quickly the change comes and what the ears hear meanwhile. The cell after the code for the paths
# measures both.
#
# The buzz stops at 5 kHz (`f_max`), so that a shift of several semitones up still keeps every
# harmonic below 8 kHz, half the sampling rate (see [A path no source could
# take](#h-a-path-no-source-could-take)).
#
# The [Draw path](https://choyun1.github.io/sonore-sketch/#tab=draw-path) tab of sonore-sketch, a
# separate browser app built on sonore, draws a path with a mouse, seen from above, and plays a
# sound moving along it through `so.move_sound`, with the head measurements of MIT's KEMAR
# mannequin rather than this page's.

# %%
TOWARD_30 = np.array([np.sin(np.radians(30)), np.cos(np.radians(30))])  # 30° to the right


def straight(point, heading, at=None):
    """A source at ``point`` (x right, y ahead) [m] at time ``at`` (by default the middle of the
    sound), moving along ``heading`` at SPEED: a path as a function of the time it emits."""
    point = np.array([*point, 0.0])
    velocity = SPEED * np.array([*heading, 0.0]) / np.hypot(*heading)
    at = emitted / 2 if at is None else at
    return lambda t: point + np.outer(np.atleast_1d(t) - at, velocity)


PATHS = {
    "Far in front": straight((0, 10), (1, 0)),
    "Close in front": straight((0, 0.5), (1, 0)),
    "Down the right side": straight((1, 0), (0, -1)),
    "Behind": straight((0, -2), (-1, 0)),
    "Crossing at an angle": straight((np.sqrt(0.5), np.sqrt(0.5)), (1, -1)),
    "Straight at the listener": straight(tuple(0.4 * TOWARD_30), tuple(-TOWARD_30), at=emitted),
}
PATH_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def as_heard(path, n_points=1000):
    """When each point of the path is heard at the head's center [s], and the source's
    distance [m], azimuth [deg, unwrapped] and Doppler shift [cents] then."""
    t = np.linspace(0, emitted, n_points)
    position = path(t)
    distance = np.linalg.norm(position, axis=1)
    azimuth = np.degrees(np.unwrap(np.arctan2(position[:, 0], position[:, 1])))
    cents = -1200 * np.log2(1 + np.gradient(distance, t) / so.SPEED_OF_SOUND)
    return t + distance / so.SPEED_OF_SOUND, distance, azimuth, cents


def show_path(rendered, path, title, color, f0_range=(80, 200), cents_limit=120):
    """Azimuth, the level at each ear with 1/r, and the pitch at the ears against the Doppler
    shift computed from the path, all on the time the sound is heard."""
    arrival, distance, azimuth, cents = as_heard(path)
    fig = plt.figure(figsize=(10, 6.0), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    wrapped = np.mod(azimuth + 180, 360) - 180
    wrapped[1:][np.abs(np.diff(wrapped)) > 180] = np.nan  # no line across ±180°
    axes[0].plot(arrival, wrapped, color=color, lw=1.5)
    axes[0].set(ylim=(-180, 180), yticks=[-180, -90, 0, 90, 180], ylabel="Azimuth [deg]", title=title)
    t_level, ear_db = levels_db(rendered.data, window=0.05)
    for ear, (label, ear_color) in enumerate([("left ear", "#7f7f7f"), ("right ear", "k")]):
        axes[1].plot(t_level, ear_db[:, ear], ".-", color=ear_color, ms=3, lw=0.8, label=label)
    one_over_r = -20 * np.log10(np.interp(t_level, arrival, distance))
    sounding = (t_level > arrival[0] + 0.05) & (t_level < arrival[-1] - 0.05)
    offset = np.median(np.max(ear_db, axis=1)[sounding] - one_over_r[sounding])
    axes[1].plot(
        t_level, np.where(sounding, one_over_r + offset, np.nan), "--", color=color, lw=1.2, label="1/r"
    )
    peak = np.max(ear_db)
    axes[1].set(ylim=(peak - 45, peak + 5), ylabel="Level [dB]", title="Level at each ear, in 50 ms windows")
    axes[1].legend(loc="upper left", fontsize=8, ncols=3)
    for ear, (channel, marker_color) in enumerate([(rendered.left, "#7f7f7f"), (rendered.right, "k")]):
        track = so.f0_track(channel, f_lo=f0_range[0], f_hi=f0_range[1])
        f0_ear = track.f0[0]
        voiced = f0_ear > 0
        axes[2].plot(
            track.t[voiced],
            1200 * np.log2(f0_ear[voiced] / BUZZ_F0),
            ".",
            color=marker_color,
            ms=2.5,
            label=["measured, left ear", "measured, right ear"][ear],
        )
    axes[2].plot(arrival, cents, color=color, lw=1.2, label="Doppler shift from the path")
    axes[2].set(ylim=(-cents_limit, cents_limit), ylabel="Pitch re 120 Hz [cents]", title="Pitch at the ears")
    axes[2].legend(loc="lower left", fontsize=8, ncols=3, markerscale=3)
    for ax in axes:
        ax.grid(ls=":")
        ax.set_xlim(0, rendered.duration)
    axes[-1].set_xlabel("Time [s]")
    return fig, list(axes)


def path_scene(path, label, color):
    arrival, distance, azimuth, _ = as_heard(path, 250)
    return [{"label": label, "color": color, "t": arrival, "azimuth": azimuth, "distance": distance}]


def render_path(number):
    title = list(PATHS)[number]
    path = PATHS[title]
    rendered = so.move_sound(buzz, path, hrirs)
    fig, playhead = show_path(rendered, path, f"{title}, at 15 m/s", PATH_COLORS[number])
    return fig, playhead, path_scene(path, "buzz", PATH_COLORS[number]), finish(rendered)


# %%
STATS = {}  # per path, as heard
for title, path in PATHS.items():
    arrival, distance, azimuth, cents = as_heard(path, 20001)
    span = cents[0] - cents[-1]
    # from 95 % to 5 % of the way down (the cents fall, so the arrays are reversed for np.interp)
    t95, t5 = (np.interp(cents[-1] + share * span, cents[::-1], arrival[::-1]) for share in (0.95, 0.05))
    STATS[title] = {
        "closest": distance.min(),
        "start": distance[0],
        "level": 20 * np.log10(distance.max() / distance.min()),
        "sharp": cents[0],
        "flat": cents[-1],
        "glide": t5 - t95 if span > 1 else np.nan,
        "swing": np.ptp(np.interp([-45, 45], azimuth, arrival)) if np.all(np.diff(azimuth) >= 0) else np.nan,
    }
passing_paths = [title for title in PATHS if STATS[title]["glide"] > 0]
crossing_position = PATHS["Crossing at an angle"](np.linspace(0, emitted, 200001))
crossing_delay = (
    np.argmin(np.abs(crossing_position[:, 1])) - np.argmin(np.linalg.norm(crossing_position, axis=1))
) * (emitted / 200000)

# %% [markdown]
# The table gives, for each path as heard, how close it comes, how far its level ranges, its
# Doppler shift at the start and at the end, and how long its pitch takes to glide from 95% to 5%
# of the way down. A path that does not pass the listener has no glide.
#
# {{ markdown_table(
#     ["Path", "Closest [m]", "Level range [dB]", "Doppler at start [cents]", "Doppler at end [cents]",
#      "Glide [s]"],
#     [[title, s["closest"], s["level"], s["sharp"], s["flat"], s["glide"]] for title, s in STATS.items()],
#     digits=[0, 2, 1, 0, 0, 2],
# ) }}
#
# Every path that passes the listener starts
# {{ f"{min(STATS[p]['sharp'] for p in passing_paths):.0f}" }} to
# {{ f"{max(STATS[p]['sharp'] for p in passing_paths):.0f}" }} cents sharp and ends about as flat.
# The glide takes longer the farther away the path passes, in proportion at this speed. From 95%
# to 5% of its range, it takes {{ f"{STATS['Close in front']['glide']:.2f}" }} s at 50 cm,
# {{ f"{STATS['Down the right side']['glide']:.2f}" }} s at 1 m and
# {{ f"{STATS['Behind']['glide']:.2f}" }} s at 2 m. The level rises and falls as 1/r, by
# {{ f"{STATS['Far in front']['level']:.1f}" }} dB on the path 10 m away and
# {{ f"{STATS['Close in front']['level']:.0f}" }} dB on the one 50 cm away.

# %% [about]
# The figure shows the six paths from above, with the listener at the center facing up. Each path
# covers 37.5 m in 2.5 s, and the dot marks where it starts.

# %% [figure ml0] Six straight paths
fig = plt.figure(figsize=(10, 5.0), layout="constrained")
axes = fig.subplots(1, 2)
for ax, half_width in zip(axes, (20, 3), strict=True):
    for (title, path), color in zip(PATHS.items(), PATH_COLORS, strict=True):
        position = path(np.linspace(0, emitted, 500))
        ax.plot(position[:, 0], position[:, 1], color=color, lw=2, label=title)
        ax.plot(*position[0, :2], "o", color=color, ms=5)
        middle = len(position) // 2 if title != "Straight at the listener" else -60
        ax.annotate(
            "",
            xy=position[middle + 10, :2],
            xytext=position[middle, :2],
            arrowprops={"arrowstyle": "->", "color": color, "lw": 2},
        )
    ax.add_patch(plt.Circle((0, 0), 0.0875, fill=False, color="k"))
    for radius in (1, 1.6, 10):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="0.7", ls=":"))
    ax.set(
        xlim=(-half_width, half_width), ylim=(-half_width, half_width), aspect="equal", xlabel="x, right [m]"
    )
    ax.grid(ls=":", alpha=0.5)
axes[0].set(ylabel="y, ahead [m]", title="From above, 40 m across (circles at 1, 1.6 and 10 m)")
axes[1].set(title="The middle 6 m (the head drawn to scale)")
axes[0].legend(loc="lower left", fontsize=8)

# %% [about]
# This path runs 10 m in front, left to right. Far away, the direction changes slowly and the
# level changes only by {{ f"{STATS['Far in front']['level']:.1f}" }} dB, and the pitch glides
# gently over most of two seconds.

# %% [demo ml1] Far in front
fig, playhead, scene, sound = render_path(0)

# %% [about]
# This path runs 50 cm in front, left to right, inside the measured distances. The level jumps by
# {{ f"{STATS['Close in front']['level']:.0f}" }} dB, the azimuth swings from 45° on one side to
# 45° on the other in {{ f"{STATS['Close in front']['swing']:.2f}" }} s, and the pitch drops
# almost at once.

# %% [demo ml2] Close in front
fig, playhead, scene, sound = render_path(1)

# %% [about]
# This path runs 1 m to the right, from front to back. The interaural differences grow as the buzz
# comes alongside and shrink as it goes behind, just as they would if it turned back the way it
# came. Front and back differ only in the spectral cues of the outer ear, here a KEMAR's rather
# than the listener's. Once behind, both ears fall a few dB below 1/r, in the shadow of the outer
# ear.

# %% [demo ml3] Down the right side
fig, playhead, scene, sound = render_path(2)

# %% [about]
# This path runs 2 m behind, right to left, a mirror image of the pass in front. Interaural time
# and level differences are almost the same for a source in front and behind, so with someone
# else's ears it may well sound in front.

# %% [demo ml4] Behind
fig, playhead, scene, sound = render_path(3)

# %% [about]
# This path runs from ahead on the left to behind on the right, passing 1 m away at 45° to the
# front right. It crosses the line through the ears {{ f"{crossing_delay:.2f}" }} s after it
# passes closest.

# %% [demo ml5] Crossing at an angle
fig, playhead, scene, sound = render_path(4)

# %% [about]
# This path comes straight at the listener along 30° to the right, from
# {{ f"{STATS['Straight at the listener']['start']:.0f}" }} m to
# {{ f"{100 * STATS['Straight at the listener']['closest']:.0f}" }} cm, where it stops when the
# sound ends. The distance shrinks at a steady 15 m/s, so the pitch stays
# {{ f"{STATS['Straight at the listener']['sharp']:.0f}" }} cents sharp throughout, while the
# level climbs by {{ f"{STATS['Straight at the listener']['level']:.0f}" }} dB. If the pitch seems
# to rise, that comes from the loudness, as described under [Passing by](#h-passing-by).

# %% [demo ml6] Straight at the listener
fig, playhead, scene, sound = render_path(5)

# %% [markdown]
# ## A path no source could take
#
# Last, a path that is continuous but that nothing in the world could follow. The buzz stays put
# for 0.1 s, then jumps 60° to 150° around the head and to a new distance between 40 cm and 4 m,
# in 50 ms, sixteen times over. Each jump follows a quintic "smoothstep" in azimuth and log
# distance, so position, velocity, and acceleration all change without a break. The path is smooth,
# but far faster than any real source.

# %%
HOLD, MOVE = 0.10, 0.05  # s: still, then a jump
rng = np.random.default_rng(7)
n_jumps = int(np.ceil(PASS_DURATION / (HOLD + MOVE))) + 1
stops_azimuth, stops_distance = [0.0], [1.0]  # deg, m
for _ in range(n_jumps):
    stops_azimuth.append(stops_azimuth[-1] + rng.choice([-1, 1]) * rng.uniform(60, 150))
    stops_distance.append(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
stops_azimuth, stops_distance = np.array(stops_azimuth), np.array(stops_distance)


def jumping(t):
    """Distance [m] and azimuth [deg, unwrapped] at times ``t`` [s]."""
    t = np.atleast_1d(np.asarray(t, float))
    jump = np.clip(np.floor(t / (HOLD + MOVE)).astype(int), 0, n_jumps - 1)
    progress = np.clip((t - jump * (HOLD + MOVE) - HOLD) / MOVE, 0, 1)
    weight = progress**3 * (10 - 15 * progress + 6 * progress**2)  # quintic smoothstep
    distance = np.exp(np.log(stops_distance[jump]) * (1 - weight) + np.log(stops_distance[jump + 1]) * weight)
    return distance, stops_azimuth[jump] * (1 - weight) + stops_azimuth[jump + 1] * weight


jumping_path = so.hcc_trajectory(lambda t: 100 * jumping(t)[0], 0.0, lambda t: jumping(t)[1])
t_fine = np.linspace(0, PASS_DURATION, 250001)
velocity = np.gradient(jumping_path(t_fine), t_fine, axis=0)
top_speed = np.linalg.norm(velocity, axis=1).max()
top_acceleration = np.linalg.norm(np.gradient(velocity, t_fine, axis=0), axis=1).max()
jump_starts = np.arange(HOLD, PASS_DURATION, HOLD + MOVE)
longest_jump = np.linalg.norm(jumping_path(jump_starts + MOVE) - jumping_path(jump_starts), axis=1).max()
fastest_turn = np.abs(np.gradient(jumping(t_fine)[1], t_fine)).max() * 5e-3
doppler_range = np.percentile(as_heard(jumping_path, 250001)[3], [0, 100])


# %% [markdown]
# Measurements of the path give these numbers:
#
# - its top speed is {{ f"{top_speed:.0f}" }} m/s, {{ f"{top_speed / so.SPEED_OF_SOUND:.2f}" }}
#   of the speed of sound, reached from rest within 25 ms (the buzz passing by above moves at a
#   steady 15 m/s);
# - its acceleration peaks at {{ f"{top_acceleration / 9.81:.0f}" }} g;
# - the longest jump covers {{ f"{longest_jump:.1f}" }} m in 50 ms, and the fastest turns sweep
#   {{ f"{fastest_turn:.0f}" }}° of azimuth in 5 ms.
#
# The Doppler shift follows the path as it did before. It reaches {{ f"{doppler_range[1]:+.0f}" }}
# cents (more than four semitones) as the buzz dives in and {{ f"{doppler_range[0]:+.0f}" }} cents
# as it leaps out, so here the pitch jumps around as much as the place.

# %% [about]
# Here the buzz jumps around the head. HRIR shapes are switched every 0.5 ms instead of the usual
# 5 ms, since a turn of 28° in 5 ms is too coarse a step. The pitch tracker finds the pitch only
# while the buzz holds still. During the jumps the pitch changes too fast for the tracker's time
# windows, and the dots stop.

# %% [demo mw1] A path no source could take
rendered = so.move_sound(buzz, jumping_path, hrirs, hop=0.5e-3)
fig, playhead = show_path(
    rendered,
    jumping_path,
    "Still for 0.1 s, then a jump in 50 ms",
    "#d62728",
    f0_range=(60, 250),
    cents_limit=700,
)
scene = path_scene(jumping_path, "buzz", "#d62728")
sound = finish(rendered)

# %% [markdown]
# What the renderer does with this, measured by `tools/check_moving_trajectories.py` (nobody has
# listened for these artifacts yet):
#
# - While the buzz holds still, the pitch the tracker finds is the buzz's own, to within 3 cents
#   (95th percentile). During the jumps, where the tracker finds none, the shift was checked on a
#   1 kHz tone instead: its frequency at each ear follows the shift computed from the distance to
#   that ear to within 7 cents (median) and 43 cents (95th percentile), while the shift itself
#   spans more than ±500 cents. The rest of the difference is not yet explained, and the HRIRs'
#   phase, changing with direction, is one candidate.
# - Compared with switching every 0.0625 ms, switching HRIR shapes at the usual 5 ms leaves an
#   error 13 dB below the signal in the worst 20 ms window, and switching every 0.5 ms, as here,
#   leaves one 30 dB below.
# - Nothing aliases, by design: the largest upward shift, a factor of 1.35, takes the top harmonic
#   to 6.6 kHz, below the 8 kHz limit. A buzz with every harmonic up to 8 kHz, which is what
#   `so.harmonic_complex` makes without `f_max`, does alias: coming straight at the listener at
#   15 m/s, its top three harmonics are pushed over the limit and fold back near 7.7–8 kHz, 25 dB
#   below the harmonics.
# - The source comes toward the head at up to 130 m/s here. `so.move_sound` refuses a source
#   coming at the head faster than sound, whose sound would arrive in reverse order. It renders
#   one at 300 m/s, 0.87 of the speed of sound, and refuses one at 400 m/s.
# - The renderer does not model the noise that a body moving through air this fast would itself
#   make.

# %% [markdown]
# ## How the motion is rendered
#
# A sample the source emits reaches each ear after a delay, which is the onset of the head-related
# impulse response at the source's position. PKU-IOA's responses keep the travel time from the
# source, so at 1.6 m the onset comes 1.7 ms later than at 1 m. `so.move_sound` follows the path
# sample by sample. For every output sample and each ear, it finds when the sound now arriving was
# emitted and reads the source's waveform at that moment, between samples. The delay therefore
# changes smoothly, and the Doppler shift above comes out of it. What is left of each response
# once its onset is removed, its shape, is interpolated every 5 ms and cross-faded with
# raised-cosine windows. Responses between measured directions and distances are interpolated with
# their onsets aligned and the onsets interpolated separately, which avoids the comb filtering of
# averaging two responses that arrive at different times. The 3D Tune-In toolkit removes each
# HRIR's interaural delay before interpolating for the same reason (Cuevas-Rodríguez et al.,
# 2019).
#
# Before, `so.move_sound` switched whole responses every 5 ms, a smoothed form of a long-standing
# way to filter with a filter that changes. Crossfading the outputs of the old and new filter and
# swapping parts of a partitioned convolution are the others (Brandtsegg et al., 2018, review all
# three). Switching responses is accurate while the source keeps its distance, as in the swings
# above. When the distance changes, neighboring responses hold different travel times, and
# cross-fading two copies of a sound a fraction of a millisecond apart comb-filters it. For a
# source passing at 15 m/s, copies 5 ms apart along the path differ by 0.2 ms, which puts the
# first notch near 2.3 kHz.

# %% [markdown]
# ## References
#
# - Brandtsegg, Saue & Lazzarini (2018). Live convolution with time-varying filters. *Applied
#   Sciences* 8(1), 103. [MDPI](https://www.mdpi.com/2076-3417/8/1/103).
#   [`spatialization.move_sound`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/spatialization.py#L665)
# - Brungart (2001). Informational and energetic masking effects in the perception of two
#   simultaneous talkers. *J. Acoust. Soc. Am.* 109(3), 1101–1109.
#   [doi:10.1121/1.1345696](https://doi.org/10.1121/1.1345696).
# - Carlile & Leung (2016). The perception of auditory motion. *Trends in Hearing* 20.
#   [doi:10.1177/2331216516644254](https://doi.org/10.1177/2331216516644254).
# - Cho & Kidd (2022). Auditory motion as a cue for source segregation and selection in a "cocktail
#   party" listening environment. *J. Acoust. Soc. Am.* 152(3), 1684–1694.
#   [doi:10.1121/10.0013990](https://doi.org/10.1121/10.0013990).
#   [`spatialization.move_sound`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/spatialization.py#L665)
#   [`binaural.interaural_cues`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/binaural.py#L115)
# - Cuevas-Rodríguez, Picinali, González-Toledo et al. (2019). 3D Tune-In Toolkit: an open-source
#   library for real-time binaural spatialisation. *PLOS ONE* 14(3), e0211899.
#   [doi:10.1371/journal.pone.0211899](https://doi.org/10.1371/journal.pone.0211899).
#   [`spatialization.HRIRSet`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/spatialization.py#L201)
# - Kominek & Black (2004). The CMU Arctic speech databases. *Proc. 5th ISCA Speech Synthesis
#   Workshop*, 223–224. [ISCA Archive](https://www.isca-archive.org/ssw_2004/kominek04b_ssw.html).
#   The sentences, by speakers bdl, rms, and slt.
# - Neuhoff & McBeath (1997). Overcoming naïve mental models in explaining the Doppler shift: an
#   illusion creates confusion. *Am. J. Phys.* 65(7), 618–621.
#   [PDF](https://www.public.asu.edu/~mmcbeath/mcbeath.research/pdf/AJP000618.pdf).
# - Panayotov, Chen, Povey & Khudanpur (2015). LibriSpeech: an ASR corpus based on public domain
#   audio books. *Proc. ICASSP 2015*, 5206–5210.
#   [doi:10.1109/ICASSP.2015.7178964](https://doi.org/10.1109/ICASSP.2015.7178964). The
#   female maskers, cut from two audiobook passages (CC BY 4.0; sources in docs/speech/SOURCES.md).
# - Qu, Xiao, Gong, Huang, Li & Wu (2009). Distance-dependent head-related transfer functions
#   measured with high spatial resolution using a spark gap. *IEEE Trans. Audio, Speech, Lang.
#   Process.* 17(6), 1124–1132. [PKU
#   Scholar](http://scholar.pku.edu.cn/qutianshu/publications/distance-dependent-head-related-transfer-functions-measured-high-spatial).
#   The HRIRs.
#   [`hrir_data.load_hrirs`](https://github.com/choyun1/sonore/blob/main/src/sonore/spatial/hrir_data.py#L124)
