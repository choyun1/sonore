"""Sound textures: recordings and their syntheses from statistics.

This script is the gallery page https://choyun1.github.io/sonore/gallery/textures.html:
docs/gallery/build.py runs it cell by cell from the repository root and shows each
cell's code beside what it made. Run it yourself from the repository root,

    python docs/gallery/textures/textures.py

or a cell at a time ("# %%" starts a cell in VS Code, Spyder and Jupytext).
"""

# %% [markdown]
# # Sound textures
#
# Rain, a creek, crickets, applause, and fire are sounds made of many similar events, and their
# character lies in their statistics rather than in any one waveform. Following McDermott &
# Simoncelli (2011), sonore summarizes a texture by time-averaged statistics of a model of the
# cochlea, and synthesizes a new sample by imposing those statistics on noise. The [Events and
# pops](events.html) page builds a texture from one event copied many times, measures the sizes of
# a fire's pops, and shows what a synthesis from these statistics keeps of them.
#
# Each synthesis here starts from Gaussian noise, which is adjusted until 1515 time-averaged
# statistics of the cochlear model match those of a recording, and it shares no waveform with the
# recording. Beside each synthesis is its average *statistic SNR*. For each class of statistics,
# this is $10\log_{10}$ of the summed squared target values over the summed squared differences
# from them, in dB, and the page averages it over the classes, so a higher value means a closer
# match. The statistics of every recording here come out matched, but the fire's pops do not.
# Starting from plain noise, the iterations never grow sharp pops aligned across bands. Starting
# instead from noise with pops in it (`pop_start`, sonore's own variation, not the paper's) keeps
# them. Syntheses from fewer statistics show what each class adds.

# %% [markdown]
# Every example below is the code shown with it, run after this cell. The cell loads a recording
# and its synthesis, sets the level the gallery plays sounds at, and draws the plots.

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
import json

from sonore.texture import TextureStats

FS = 44100


def original(name):
    """A recording; docs/textures/SOURCES.md says where each comes from and which excerpt."""
    return so.load(fetch(f"docs/textures/{name}.flac"))


def synthesized(name, imposed=""):
    """A synthesis precomputed by tools/make_texture_synths.py (below)."""
    suffix = f"__{imposed}" if imposed else ""
    return so.load(fetch(f"docs/textures/synth/{name}{suffix}.flac")).resample(FS)


def report(name):
    """How closely the synthesis matches: the statistic SNR averaged over classes."""
    info = json.loads(open(fetch(f"docs/textures/synth/{name}.json")).read())
    snr = np.mean(list(info["snr_all_classes"].values()))
    return f"Average statistic SNR {snr:.0f} dB after {info['best_iteration']} iterations."


def texture_fig(snd, original, synthetic=False):
    """General-purpose plots (spectrogram, long-term spectrum) plus the texture
    model's own statistics drawn with plain matplotlib: modulation power by
    band and rate (the model's modulation spectrum), envelope sparsity, and
    band-averaged modulation power. Dashed black: the original."""
    fig = plt.figure(figsize=(10, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 3)
    ax_s = fig.add_subplot(gs[0, :2])
    ax_l, ax_m, ax_v, ax_p = (fig.add_subplot(gs[r, c]) for r, c in ((0, 2), (1, 0), (1, 1), (1, 2)))
    so.STFT(snd, win_dur=20e-3).plot(ax_s, fmax=10000, db_range=70, colorbar=False)
    ax_s.set_title("Spectrogram")
    so.long_term_spectrum(snd).plot(ax_l, lw=1.2, label="this sound")
    if synthetic:
        so.long_term_spectrum(original).plot(ax_l, color="k", ls="--", lw=1, label="original")
        ax_l.legend(fontsize=7)
    ax_l.set(xlim=(20, 10000), ylim=(-70, 3), title="Long-term spectrum")
    target = TextureStats.measure(original)
    this = TextureStats.measure(snd, window="uniform" if synthetic else "ramped")  # syntheses are circular
    cfs = target.model.filterbank.cfs[1:-1]
    ok = target.channel_mask()
    # The model's modulation spectrum: power at each modulation rate, in each cochlear band.
    mcf = target.model.mod_bank.cfs
    lev = 10 * np.log10(np.maximum(this.mod_power[1:-1], 1e-6))
    ax_m.pcolormesh(mcf, cfs, lev, cmap="magma", vmin=lev.max() - 25, vmax=lev.max(), shading="nearest")
    so.plotting.log_frequency_axis(ax_m, "both")
    ax_m.set(
        xlabel="Modulation rate [Hz]",
        ylabel="Band center [Hz]",
        title="Modulation spectrum by band",
    )
    ax_v.plot(cfs, this.env_var[1:-1], lw=1.2)
    ax_p.plot(target.model.mod_bank.cfs, this.mod_power[ok].mean(0), lw=1.2)
    if synthetic:
        ax_v.plot(cfs, target.env_var[1:-1], "k--", lw=1)
        ax_p.plot(target.model.mod_bank.cfs, target.mod_power[ok].mean(0), "k--", lw=1)
    so.plotting.log_frequency_axis(ax_v, "x")
    ax_p.set_yscale("log")
    so.plotting.log_frequency_axis(ax_p, "x")
    ax_v.set(xlabel="Band center [Hz]", ylabel="var / mean²", title="Envelope sparsity by band")
    ax_p.set(
        xlabel="Modulation rate [Hz]", ylabel="Power / variance", title="Modulation power (band average)"
    )
    for ax in (ax_v, ax_p):
        ax.grid(ls=":", which="both", lw=0.5)
    return fig, [ax_s]  # the playhead follows the spectrogram

# %% [markdown]
# ## The model and its statistics
#
# The sound is split into 30 cochlear bands (cosine filters on the ERB scale, 20 Hz to 10 kHz,
# plus two edge filters). Each band's envelope is compressed and downsampled to 400 Hz,
#
# $$s_k(t) = \bigl|\,x_k(t) + i\,\mathcal{H}\{x_k\}(t)\,\bigr|^{0.3},$$
#
# with $\mathcal{H}$ the Hilbert transform, and each envelope is in turn split into 20 modulation
# bands $b_{k,n}(t)$, 0.5 to 200 Hz, constant-Q. All averages $\langle\cdot\rangle$ are over time,
# weighted by a window that tapers the recording's ends. The statistics are those of the paper:
#
# - **Envelope marginals**: the mean $\mu_k = \langle s_k \rangle$, the sparsity
#   $\sigma_k^2 / \mu_k^2$, skewness, and kurtosis of each band's envelope.
# - **Envelope correlations** $C_{jk}$ between bands $j$ and $k$, which make onsets coincide across
#   frequency.
# - **Modulation power** $\langle b_{k,n}^2 \rangle / \sigma_k^2$: the rhythm of each band.
# - **Modulation correlations** $C_1$, between bands in the same octave modulation band, and $C_2$,
#   between octave modulation bands within a band, which shape individual events.
#
# That makes 1515 numbers per texture. Synthesis starts from Gaussian noise and adjusts each
# band's subband signal by conjugate gradient until its statistics match, band by band, over
# several passes. The cell below is the call `tools/make_texture_synths.py` makes. It takes about
# 2 s per iteration for 5 s of sound, so the gallery's syntheses are computed once and stored.
#
# The [Match a texture](https://choyun1.github.io/sonore-sketch/#tab=match-a-texture) tab of
# sonore-sketch, a separate browser app built on sonore, measures these statistics on a sound, a
# recording of your own included, and lets you choose which classes the noise is pushed to match.

# %%
from sonore.texture import PAPER_CLASSES  # noqa: E402
from sonore.texture.synth import synthesize  # noqa: E402


def synthesize_like(name, classes=PAPER_CLASSES, seconds=5.0, iterations=30):
    """What tools/make_texture_synths.py does for each recording (not run here)."""
    target = TextureStats.measure(original(name))
    new, rep = synthesize(target, duration=seconds, classes=classes, rng=1, max_iter=iterations)
    return new * (0.05 / new.rms)


# %% [markdown]
# ## Originals and syntheses
#
# Each texture below has one panel, with a menu of its versions: the original recording, its
# synthesis, and for the applause, the stream, and the fire, two syntheses from fewer statistics.
# Choosing a version while one plays keeps the place in the sound. Each figure shows the
# spectrogram, the long-term spectrum, and three of the model's own statistics, which are the
# modulation power at each rate in each band (the model's modulation spectrum), the envelope
# sparsity $\sigma_k^2/\mu_k^2$, and the modulation power averaged over bands. For syntheses, the
# original's values are overlaid in dashed black. The model's modulation spectrum is band by band,
# over rate only. The two-dimensional one of [Spectrotemporal
# ripples](ripples.html#h-how-a-ripple-is-made), with density across bands as well, is measured
# for the crickets, applause, and rain on [Modulation spectrogram](modspectrogram.html#d-x1).
#
# The syntheses from fewer statistics pass fewer classes to `synthesize_like`:
#
# - `("env_mean", "env_var", "env_skew", "env_kurt")`, the envelope marginals only;
# - the marginals plus `"mod_power"`, but no correlations across bands or modulation bands.
#
# Compare these with the full syntheses. The marginals alone give the right sparsity but not the
# right rhythm or the coordination across bands. [Hearing a modulation
# spectrum](modtargets.html#d-mt15) makes the converse point with the fire, where each band's
# modulation spectrum is kept with random phases and the crackles are gone.

# %%
def version(name, imposed=None):
    """One entry of a texture's menu: the recording when imposed is None, otherwise the synthesis
    stored under that suffix ("" for the full one), with its plots against the recording."""
    recording = original(name)
    if imposed is None:
        sound = finish(recording)
        fig, playhead = texture_fig(sound, recording)
    else:
        sound = finish(synthesized(name, imposed))
        fig, playhead = texture_fig(sound, recording, synthetic=True)
    return {"sound": sound, "fig": fig, "playhead": playhead}


# %% [about]
# **Original.** This is steady rain, recorded by nick121087 (Freesound, CC0).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("rain") }}

# %% [demo t00] Rain
choices = {"original": version("rain"), "synthesized": version("rain", "")}

# %% [about]
# **Original.** This is water burbling over rocks in a small creek, recorded by cognito perceptu
# (Freesound, CC0).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("stream") }}
#
# **Synthesized from the marginals only.** Here only the envelope marginals are imposed, which are
# the mean, variance, skew, and kurtosis of each band's envelope.
#
# **Synthesized from the marginals and modulation power.** Here the envelope marginals and the
# modulation power are imposed, with no correlations across bands or modulation bands.

# %% [demo t01] Stream
choices = {
    "original": version("stream"),
    "synthesized": version("stream", ""),
    "synthesized from the marginals only": version("stream", "marginals"),
    "synthesized from the marginals and modulation power": version("stream", "marginals_modpower"),
}

# %% [about]
# **Original.** These are crickets around midnight, recorded by sengjinn (Freesound, CC0).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("crickets") }}

# %% [demo t02] Crickets
choices = {"original": version("crickets"), "synthesized": version("crickets", "")}

# %% [about]
# **Original.** This is about thirty people clapping, recorded by Breviceps (Freesound, CC0). The
# original is only 3.5 s long.
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("applause") }}
#
# **Synthesized from the marginals only.** Here only the envelope marginals are imposed, which are
# the mean, variance, skew, and kurtosis of each band's envelope.
#
# **Synthesized from the marginals and modulation power.** Here the envelope marginals and the
# modulation power are imposed, with no correlations across bands or modulation bands.

# %% [demo t03] Applause
choices = {
    "original": version("applause"),
    "synthesized": version("applause", ""),
    "synthesized from the marginals only": version("applause", "marginals"),
    "synthesized from the marginals and modulation power": version("applause", "marginals_modpower"),
}

# %% [about]
# The fire is the hardest case. Its statistics come out matched, but its pops do not. From a noise
# start the pops are wider than the recording's and there are more of them, and a pop often
# appears in only half of the cochlear channels, where in the recording it is in most of them. The
# iterations never grow sharp, aligned events out of noise. If they start instead from noise that
# already has such events, Gaussian noise times a sparse train of 4 ms bumps at power-law sizes
# (`pop_start`, at the pop rate and exponent measured on the recording), the same iterations keep
# the bumps and shape them, and the statistics match better too. This start is sonore's own, and
# the paper starts from noise. Its test is the measurements in
# [`tools/check_pop_start_claims.py`](https://github.com/choyun1/sonore/blob/main/tools/check_pop_start_claims.py)
# and one listener comparing the two by ear on this fire and two of the paper's. The start's rate
# carries through to the result, because the statistics do not fix it, and on recordings without
# heavy pops it leaves a few pops behind, so it is meant for recordings whose pops measure heavy.
#
# **Original.** This is a small backyard fire, with sparse pops over a low rumble, recorded by
# Sauron974 (Freesound, CC0).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("fire") }}
#
# **Synthesized from a pop start.** This synthesis runs the same iterations, started from noise
# with pops (`pop_start`). {{ report("fire__popstart") }}
#
# **Synthesized from the marginals only.** Here only the envelope marginals are imposed, which are
# the mean, variance, skew, and kurtosis of each band's envelope.
#
# **Synthesized from the marginals and modulation power.** Here the envelope marginals and the
# modulation power are imposed, with no correlations across bands or modulation bands.

# %% [demo t04] Fire
choices = {
    "original": version("fire"),
    "synthesized": version("fire", ""),
    "synthesized from a pop start": version("fire", "popstart"),
    "synthesized from the marginals only": version("fire", "marginals"),
    "synthesized from the marginals and modulation power": version("fire", "marginals_modpower"),
}

# %% [about]
# **Original.** This is gas venting through a Yellowstone mud pot, recorded by the NPS / Jennifer
# Jerrett (public domain).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("mud") }}

# %% [demo t05] Bubbling mud
choices = {"original": version("mud"), "synthesized": version("mud", "")}

# %% [about]
# **Original.** This is a winter storm, wind with heavy rain, recorded by sonicwars (Freesound,
# CC0).
#
# **Synthesized.** This synthesis started as Gaussian noise and was adjusted until its statistics
# matched the original's. {{ report("wind_rain") }}

# %% [demo t06] Wind and rain
choices = {"original": version("wind_rain"), "synthesized": version("wind_rain", "")}

# %% [markdown]
# ## References
#
# - McDermott & Simoncelli (2011). Sound texture perception via statistics of the auditory
#   periphery. *Neuron* 71(5), 926–940.
#   [doi:10.1016/j.neuron.2011.06.032](https://doi.org/10.1016/j.neuron.2011.06.032).
#   [`texture`](https://github.com/choyun1/sonore/blob/main/src/sonore/texture/stats.py)
#   [`filterbank.Cosine`](https://github.com/choyun1/sonore/blob/main/src/sonore/frames/filterbank.py#L170)
#   [`modulation`](https://github.com/choyun1/sonore/blob/main/src/sonore/views/modulation.py)
