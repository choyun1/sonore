"""Timbre: what tells two sounds apart at the same pitch and loudness, heard along three descriptors.

This script is the gallery page https://choyun1.github.io/sonore/gallery/timbre.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/music/timbre.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Timbre
#
# Timbre is usually defined by what it is not: whatever still tells two sounds apart when they
# have the same pitch, the same loudness and the same duration. A clarinet and a violin playing
# the same note differ in timbre, and so do two vowels sung on the same note. Grey (1977) made the
# first timbre space: listeners rated how different pairs of 16 resynthesized instrument tones
# sounded, and multidimensional scaling placed the tones in a space of three dimensions. Later
# spaces of the same kind (McAdams et al., 1995) had dimensions that correlated with three
# measurable properties of the sound: how fast it starts, how bright it is, and how much its
# spectrum changes.
#
# This page plays synthetic tones that move along one of those properties at a time, and measures
# each with sonore's timbre descriptors, written from Peeters et al. (2011). It then places every
# tone by its three numbers in one figure, plays three onsets of one tone, and plays three vowels
# sung on one note. The tones are set to equal RMS, which is not equal loudness, and what
# listeners rated is reported from the cited studies.

# %% [markdown]
# Every tone is at E♭4 (311 Hz), the pitch of Grey (1977) and McAdams et al. (1995), and is a
# harmonic complex of 20 partials with amplitudes $n^{-s}$ for harmonic $n$. The larger the slope
# $s$, the faster the partials fall and the duller the tone. Each partial rises linearly over its
# attack time and fades out over the last 100 ms. Tones are 1 s long, half a second apart, and set
# to the same RMS level. Equal RMS is not equal loudness. sonore has no loudness model, and
# loudness depends on frequency as well as on RMS, so the tones here are matched in RMS only.
#
# The three descriptors are those of Peeters et al. (2011), written from the paper's equations
# (`docs/design/music/timbre-page.md` says where sonore's defaults differ from the paper's, and
# why):
#
# - **Log attack time** (`so.log_attack_time`): $\log_{10}$ of the attack's duration in seconds.
#   The attack is found on the energy envelope (the amplitude of the signal, smoothed by a
#   20 Hz low-pass filter) by the paper's "weakest effort" method, which looks for where the
#   envelope climbs fastest from one tenth of its maximum to the next. `so.attack_segment` gives
#   its start and end.
# - **Spectral centroid** (`so.spectral_centroid`): the center of gravity of the power
#   spectrum, $\sum_k f_k p_k / \sum_k p_k$, in each 23.2 ms time window, every 5.8 ms. Its median
#   over the tone is the usual measure of brightness.
# - **Spectral flux** (`so.spectral_flux`): one minus the correlation of two magnitude spectra
#   100 ms apart, 0 when the spectrum keeps its shape.
#
# Each sound is drawn as a spectrogram with its centroid track over it and, under it, the
# waveform with each tone's measured attack shaded. Every sound starts with half a second of silence.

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
F0 = so.note_to_freq("Eb4")
DUR = 1.0  # every tone [s]
GAP = 0.5  # silence before and between tones [s]
RELEASE = 0.1  # fade at the end of every tone [s]
HARMONICS = np.arange(1, 21)


def envelope(t, attack, duration=DUR):
    """A linear rise over ``attack`` seconds and a raised-cosine fade over the last RELEASE."""
    fade = 0.5 - 0.5 * np.cos(np.pi * np.clip((duration - t) / RELEASE, 0, 1))
    return np.minimum(1, t / attack) * fade


def tone(slope=1.0, attack=20e-3, duration=DUR):
    """E-flat 4 with 20 harmonics of amplitude n^-slope. ``slope`` may be a function of time
    and ``attack`` (the linear rise of each partial, in seconds) a function of the harmonic
    number."""

    def gain(t, f, n):
        s = slope(t) if callable(slope) else slope
        rise = attack(n) if callable(attack) else attack
        power = (HARMONICS[:, None] ** (-2.0 * np.asarray(s))).sum(0)  # keeps the level steady
        return float(n) ** -s / np.sqrt(power) * envelope(t, rise, duration)

    return so.harmonic_complex(duration, FS, F0, harmonics=HARMONICS, amplitudes=gain)


def describe(snd):
    """Log attack time, median centroid [Hz] and median flux of one tone."""
    return (
        so.log_attack_time(snd),
        so.spectral_centroid(snd).median[0],
        so.spectral_flux(snd).median[0],
    )


def sequence(tones):
    """The tones one after another, each at the same RMS, with GAP seconds before each one.
    Returns the sound and each tone's start time."""
    parts, starts, t = [], [], 0.0
    for snd in tones:
        parts += [so.silence(GAP, FS), snd.normalize(rms=0.1)]
        starts.append(t + GAP)
        t += GAP + snd.duration
    return finish(so.concat(parts + [so.silence(0.2, FS)])), starts


def show(snd, tones, starts, labels, fmin=150, fmax=8000, lower="envelope"):
    """Spectrogram with the centroid track, and under it the waveform with each tone's
    measured attack shaded (or, with ``lower="flux"``, the flux track). Returns the figure and the panels
    the playhead follows."""
    fig, (ax_s, ax_l) = plt.subplots(
        2, 1, figsize=(10, 5.4), sharex=True, height_ratios=[1.7, 1], layout="constrained"
    )
    stft = so.STFT(snd, win_dur=30e-3, hop_dur=5e-3)
    keep = (stft.f >= fmin) & (stft.f <= fmax)
    level = stft.db[0][keep]
    ax_s.pcolormesh(stft.t, stft.f[keep], level, vmin=level.max() - 70, vmax=level.max(), cmap="magma")
    centroid = so.spectral_centroid(snd)
    ax_s.plot(centroid.t, centroid.values[0], color="c", lw=1.2, label="spectral centroid")
    ax_s.legend(loc="upper right", fontsize=8)
    so.plotting.log_frequency_axis(ax_s)
    ax_s.set(
        ylim=(fmin, fmax),
        ylabel="Frequency [Hz]",
        title="Spectrogram (Hann 30 ms) and spectral centroid (power)",
    )
    for start, label in zip(starts, labels, strict=True):
        ax_s.text(start + 0.02, 0.8 * fmax, label, color="w", fontsize=8, va="top")
    if lower == "flux":
        flux = so.spectral_flux(snd)
        ax_l.plot(flux.t, flux.values[0], color="C0")
        ax_l.set(yscale="log", ylim=(1e-5, 1), ylabel="Flux", title="Spectral flux, spectra 100 ms apart")
    else:
        t = np.arange(snd.n_samples) / FS
        ax_l.plot(t, np.abs(snd.data[:, 0]), color="0.75", lw=0.3)
        for start, snd_tone in zip(starts, tones, strict=True):
            begin, end = so.attack_segment(snd_tone)
            ax_l.axvspan(start + begin, start + end, color="C1", alpha=0.35, lw=0)
        ax_l.set(ylabel="Amplitude", title="Waveform magnitude, each measured attack shaded")
    ax_l.set(xlim=(0, snd.duration), xlabel="Time [s]")
    ax_l.grid(ls=":")
    return fig, [ax_s, ax_l]

# %% [markdown]
# ## Attack time
#
# This section plays the same tone ($s = 1$) with its partials rising together over 5, 20, 80, and
# 300 ms. In McAdams et al. (1995) the first dimension of the timbre space correlated with the
# logarithm of the attack time, which is why it is measured on a log scale: 5 to 20 ms is as large
# a step as 80 to 320 ms. The cell measures each tone's attack.

# %%
ATTACKS = [5e-3, 20e-3, 80e-3, 300e-3]
attack_tones = [tone(attack=attack) for attack in ATTACKS]
attack_rows = []  # attack as made [ms], attack as measured [ms], log attack time
for attack, snd in zip(ATTACKS, attack_tones, strict=True):
    start, end = so.attack_segment(snd)
    attack_rows.append([1000 * attack, 1000 * (end - start), so.log_attack_time(snd)])

# %% [markdown]
# The table compares the attack each tone was made with to the attack `so.attack_segment` finds
# in it, and gives the log attack time, the base-10 logarithm of the measured attack in seconds.
#
# {{ markdown_table(
#     ["Attack as made [ms]", "Attack measured [ms]", "Log attack time [log10 s]"],
#     attack_rows,
#     digits=[0, 1, 2],
# ) }}
#
# The measure is not exact. The envelope has to be smoothed before the attack can be found, and
# the smoothing stretches short attacks and shortens long linear ones, whose last tenth the
# weakest-effort method leaves out. For a timbre space, the order of the tones and the size of the
# steps between them matter more than the exact values, and those come out right. The paper's own
# setting for its descriptors smooths with a 5 Hz filter, which measures the 5 ms attack as about
# 80 ms (`so.log_attack_time(snd, cutoff=5, zero_phase=False)`). sonore uses the 20 Hz filter the
# paper uses to find onsets.

# %% [about]
# This plays four tones with attacks of 5, 20, 80, and 300 ms. The first starts with a click, the
# second is still crisp, the third is soft, and the last swells in like a bowed or blown note. The
# spectrum is the same throughout, and so is the centroid once each tone has started.

# %% [demo tb1] Attacks of 5, 20, 80 and 300 ms
sound, starts = sequence(attack_tones)
fig, playhead = show(sound, attack_tones, starts, [f"{1000 * a:.0f} ms" for a in ATTACKS])

# %% [markdown]
# ## Brightness
#
# The second dimension of most timbre spaces follows the spectral centroid, which says where the
# energy sits on the frequency axis. This section plays five tones with the same attack (20 ms),
# with the slope of their partials going from $s = 3$, where the fundamental dominates, to $s =
# 0.5$, where the high partials are almost as strong. The cell measures each one's median centroid
# over the power spectrum (the default) and over the magnitude spectrum.
#
# The [Draw harmonics](https://choyun1.github.io/sonore-sketch/#tab=draw-harmonics) tab of
# sonore-sketch, a separate browser app built on sonore, sets the level of each harmonic of a
# steady tone with a mouse, so a slope like these, or any other, can be drawn and heard.

# %%
SLOPES = [3.0, 2.0, 1.5, 1.0, 0.5]
bright_tones = [tone(slope=slope) for slope in SLOPES]
centroid_rows = []  # slope, power centroid [Hz], the same in multiples of F0, magnitude centroid [Hz]
for slope, snd in zip(SLOPES, bright_tones, strict=True):
    power = so.spectral_centroid(snd).median[0]
    magnitude = so.spectral_centroid(snd, scale="magnitude").median[0]
    centroid_rows.append([slope, power, power / F0, magnitude])

# %% [markdown]
# In the table, the power centroid climbs from the fundamental, {{ f"{F0:.0f}" }} Hz, to more than
# five times it as the slope falls, and the magnitude centroid is higher than the power centroid
# for every tone.
#
# {{ markdown_table(
#     ["Slope s", "Power centroid [Hz]", "Power centroid / F0", "Magnitude centroid [Hz]"],
#     centroid_rows,
#     digits=[1, 0, 1, 0],
# ) }}
#
# Which spectrum the centroid is taken over matters. Peeters et al. (2011) offer both, and for the
# same tone they can differ by a factor of more than two, so a centroid means little without
# saying which. The power centroid of a steady tone is exactly the one computed from its partials.
# The magnitude centroid weights weak components more, which spreads the dull tones further apart,
# but it also counts the window's sidelobes, small magnitudes spread over every frequency bin up
# to half the sample rate. For the $s = 3$ tone those outweigh the weak upper partials, and its
# magnitude centroid is almost twice the 414 Hz its partials give. It would be lower at a lower
# sample rate (`tools/check_timbre_claims.py`).

# %% [about]
# This plays five tones from dull to bright, with slopes 3, 2, 1.5, 1, and 0.5. The pitch stays E♭4
# while the centroid, the cyan line, climbs from the fundamental to about 1.7 kHz. The brightest
# tone is buzzy, brighter than a sawtooth wave, whose partials fall as $1/n$.

# %% [demo tb2] Five tones from dull to bright
sound, starts = sequence(bright_tones)
fig, playhead = show(sound, bright_tones, starts, [f"s = {s:g}" for s in SLOPES])

# %% [markdown]
# ## Spectral flux
#
# The third dimension in McAdams et al. (1995) correlated, more weakly, with spectral flux, which
# measures how much the spectrum changes over the course of a tone. A steady tone ($s = 1$
# throughout) is played next to one whose slope glides from 2 to 0.5 over its second, so that it
# starts dull and ends bright at a steady pitch and level. The cell measures the median flux of
# each, for spectra 100 ms apart and, as in the paper, for successive time windows 5.8 ms apart.

# %%
steady = tone()
gliding = tone(slope=lambda t: 2.0 - 1.5 * t / DUR)
flux_tones = [steady, gliding]
flux_rows = []  # tone, flux 100 ms apart, flux one time window apart, both times a million
for name, snd in zip(["steady", "gliding"], flux_tones, strict=True):
    apart = so.spectral_flux(snd).median[0]
    hop = so.spectral_flux(snd, spacing=None).median[0]
    flux_rows.append([name, 1e6 * apart, 1e6 * hop])

# %% [markdown]
# The table gives the two medians for each tone, multiplied by a million to make them readable.
#
# {{ markdown_table(
#     ["Tone", "Flux, spectra 100 ms apart [×10⁻⁶]", "Flux, spectra one time window apart [×10⁻⁶]"],
#     flux_rows,
#     digits=0,
# ) }}
#
# At 100 ms the gliding tone's flux is many times the steady one's. One time window apart the two
# are close, because a spectrum that changes slowly hardly changes in 5.8 ms. That is why sonore
# measures flux 100 ms apart by default (`spacing=None` gives the paper's version). Flux is the
# least settled of the three descriptors. Published timbre spaces define it in several ways, and
# its correlation with the third dimension (0.54 in McAdams et al., 1995) is weaker than those of
# the other two (0.94 each).

# %% [about]
# This plays a steady tone, then one that brightens over its second. The centroid of the second
# climbs steadily, and its flux, in the lower panel (on a logarithmic scale), stays about twenty
# times the steady tone's while it does. The spikes at the start and end of each tone are where
# one of the two spectra compared falls in the silence around it.

# %% [demo tb3] A steady tone and a brightening one
sound, starts = sequence(flux_tones)
fig, playhead = show(sound, flux_tones, starts, ["steady", "gliding slope"], lower="flux")

# %% [markdown]
# ## Every tone placed by its three descriptors
#
# The figure places every tone of the three sections above by its three numbers, with log attack
# time across, centroid up, and flux as the color. The axes are descriptors computed from the
# sound, not a timbre space built from listeners' ratings. A timbre space would also say how much
# each axis counts, and might bend or merge them. Three of the points are one tone (the 20 ms
# attack, $s = 1$, and the steady tone), and the centroid axis is logarithmic.

# %% [figure tb4] Every tone of the page by its descriptors
# the 20 ms attack, s = 1 and the steady tone are one tone, labeled once
groups = [
    ("attack", attack_tones, ["5 ms", "", "80 ms", "300 ms"], "o"),
    ("brightness", bright_tones, ["s = 3", "s = 2", "s = 1.5", "20 ms, s = 1, steady", "s = 0.5"], "s"),
    ("flux", flux_tones, ["", "gliding"], "^"),
]
points = [
    (name, label, marker, *describe(snd))
    for name, tones, labels, marker in groups
    for snd, label in zip(tones, labels, strict=True)
]
fluxes = np.array([p[5] for p in points])
fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
norm = plt.matplotlib.colors.LogNorm(fluxes.min(), fluxes.max())
for _, label, marker, lat, centroid, flux in points:
    ax.scatter(lat, centroid, c=[flux], cmap="viridis", norm=norm, marker=marker, s=60, edgecolor="k", lw=0.5)
    if label:
        ax.annotate(label, (lat, centroid), textcoords="offset points", xytext=(6, 3), fontsize=8)
for name, _, _, marker in groups:
    ax.scatter([], [], marker=marker, color="0.6", edgecolor="k", lw=0.5, label=name)
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, label="Spectral flux")
ax.legend(title="Section", loc="lower right", fontsize=8)
ax.set(
    xlabel="Log attack time [log10 s]",
    ylabel="Spectral centroid [Hz]",
    title="Descriptors of every tone on the page",
)
so.plotting.log_frequency_axis(ax)
ax.grid(ls=":")

# %% [markdown]
# ## Onsets
#
# Much of what identifies an instrument is in the first moments of a note. Siedenburg (2019)
# played listeners 64 ms excerpts of ten instruments and asked them to name the instrument (chance
# was 10%). Excerpts from the onset were named 77% of the time, the same excerpts with the fast
# transient at the very start removed 71%, and excerpts from the middle of the tone 52%. The onset
# therefore mattered, mostly through the way the partials build up, and the transient itself (a
# hammer's knock, a pipe's chiff) counted for less.
#
# The study used recordings. This page makes three synthetic versions of the idea on one tone ($s
# = 1$): all partials starting together over 20 ms; the partials building up at different rates,
# from 20 ms for the fundamental to 200 ms for the 20th harmonic, as brass instruments do (an
# illustration, not a measured brass onset); and the first tone with a 15 ms burst of noise at its
# start, a stand-in for a transient. The cell measures the three descriptors of each, and the
# centroid over the first 100 ms alone.

# %%
together = tone()
staggered = tone(attack=lambda n: 20e-3 + 180e-3 * (n - 1) / 19)
rng = np.random.default_rng(1)
burst_t = np.arange(int(15e-3 * FS)) / FS
burst = rng.standard_normal(len(burst_t)) * np.exp(-burst_t / 4e-3)
burst *= 2 * together.rms / np.sqrt(np.mean(burst**2))  # an estimate of a noticeable level
with_burst = so.Sound(together.data[:, 0] + np.pad(burst, (0, together.n_samples - len(burst))), FS)
onset_tones = [together, staggered, with_burst]
onset_labels = ["together", "staggered", "with a burst"]
onset_rows = []  # onset, log attack time, median centroid [Hz], centroid of the first 100 ms [Hz], flux x 1e6
for name, snd in zip(onset_labels, onset_tones, strict=True):
    lat, centroid, flux = describe(snd)
    early = so.spectral_centroid(so.Sound(snd.data[: int(0.1 * FS)], FS)).median[0]
    onset_rows.append([name, lat, centroid, early, 1e6 * flux])

# %% [about]
# This plays the same tone three times, with the partials starting together, with the high
# partials arriving late, and with a burst of noise added at the start. The second swells into
# brightness, which shows in the centroid line over its first fifth of a second. The third has a
# sharp tick at the start and is otherwise the first tone.

# %% [demo tb5] Three onsets of one tone
sound, starts = sequence(onset_tones)
fig, playhead = show(sound, onset_tones, starts, onset_labels)

# %% [markdown]
# Summaries over a whole tone hide most of what happens in its first tenth of a second. In the
# table, the median centroids of the three are the same, while the centroid of the first 100 ms is
# lower for the staggered onset.
#
# {{ markdown_table(
#     ["Onset", "Log attack time [log10 s]", "Median centroid [Hz]", "Centroid, first 100 ms [Hz]",
#      "Median flux [×10⁻⁶]"],
#     onset_rows,
#     digits=[0, 2, 0, 0, 0],
# ) }}
#
# The burst affects the log attack time instead. Its peak is higher than the
# tone's, so the weakest-effort method finds the burst itself and measures an attack of a few
# milliseconds. A descriptor can weigh a transient far more than listeners did in Siedenburg's
# study, where removing the transient cost 6 percentage points.

# %% [markdown]
# ## Vowels as timbres of one voice
#
# Two vowels sung on the same pitch and at the same level differ in their spectral envelopes,
# because their formants, the resonances of the vocal tract, sit at different frequencies. In that
# sense different vowels are different timbres of one voice, and much of what the speech pages
# show applies here. This section plays three vowels from `so.klatt_synthesize`, with Peterson and
# Barney's (1952) female formants for "heed", "hod", and "who'd", sung on E♭4 like the tones above,
# with the same envelope and RMS. [The source-filter model](sourcefilter.html) builds
# [vowels](sourcefilter.html#d-fw1) from a source and a few resonances, and
# [separates](sourcefilter.html#h-measuring-the-filter-the-envelope) a voice's pitch from its
# spectral envelope, the part that carries the vowel.

# %%
VOWELS = {"heed": (310, 2790, 3310), "hod": (850, 1220, 2810), "who'd": (370, 950, 2670)}
sung = envelope(np.arange(int(DUR * FS)) / FS, 60e-3)
vowel_tones = []
for f1, f2, f3 in VOWELS.values():
    voice = so.klatt_synthesize(DUR, FS, F0=F0, F1=f1, F2=f2, F3=f3, F4=4100, F5=4900)
    vowel_tones.append(voice * sung[:, None])
vowel_centroids = [so.spectral_centroid(snd).median[0] for snd in vowel_tones]

# %% [markdown]
# Their median power centroids are {{ f"{vowel_centroids[0]:.0f}" }} Hz for "heed",
# {{ f"{vowel_centroids[1]:.0f}" }} Hz for "hod", and {{ f"{vowel_centroids[2]:.0f}" }} Hz for
# "who'd".

# %% [about]
# This plays "heed", "hod", and "who'd" on one note. The harmonics are the same in all three, 311
# Hz apart, and only their strengths change. The centroid of "hod", whose first formant is high,
# is about three times that of the other two.

# %% [demo tb6] Three vowels on one note
sound, starts = sequence(vowel_tones)
fig, playhead = show(sound, vowel_tones, starts, list(VOWELS))

# %% [markdown]
# A centroid alone cannot tell these vowels apart. "Heed" and "who'd" sound nothing alike, yet
# their centroids are within a few percent of each other. Both have their first formant near the
# fundamental, which then dominates the power spectrum, and they differ in their second formant
# (2790 against 950 Hz), where the harmonics are much weaker. The formants, or a spectral
# envelope, describe vowels better than any one number, and the same is true of instruments.

# %% [markdown]
# ## References
#
# - Grey (1977). Multidimensional perceptual scaling of musical timbres. *J. Acoust. Soc. Am.*
#   61(5), 1270–1277. [doi:10.1121/1.381428](https://doi.org/10.1121/1.381428).
# - McAdams, Winsberg, Donnadieu, De Soete & Krimphoff (1995). Perceptual scaling of synthesized
#   musical timbres: common dimensions, specificities, and latent subject classes. *Psychol.
#   Res.* 58, 177–192. [doi:10.1007/BF00419633](https://doi.org/10.1007/BF00419633).
# - Peeters, Giordano, Susini, Misdariis & McAdams (2011). The Timbre Toolbox: extracting audio
#   descriptors from musical signals. *J. Acoust. Soc. Am.* 130(5), 2902–2916.
#   [doi:10.1121/1.3642604](https://doi.org/10.1121/1.3642604).
# - Peterson & Barney (1952). Control methods used in a study of the vowels. *J. Acoust. Soc. Am.*
#   24(2), 175–184.
#   [ASA](https://pubs.aip.org/asa/jasa/article/24/2/175/722376/Control-Methods-Used-in-a-Study-of-the-Vowels).
# - Siedenburg (2019). Specifying the perceptual relevance of onset transients for musical
#   instrument identification. *J. Acoust. Soc. Am.* 145(2), 1078–1087.
#   [doi:10.1121/1.5091778](https://doi.org/10.1121/1.5091778).
