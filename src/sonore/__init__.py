"""sonore: making, changing, and analyzing the sounds used in hearing research.

Typical use in a notebook::

    import sonore as so
    from sonore import dB

    x = so.pure_tone(1.0, 44100, 440).ramp(0.01)
    y = x + (so.gaussian_noise(1.0, 44100, rng=0) - 10*dB)     # tone at +10 dB SNR
    y                      # displays an audio player
    so.overview(y)         # waveform, spectrum, spectrogram, modulation spectrum
"""

from sonore import texture
from sonore.core.fft import fft_workers, set_fft_workers
from sonore.core.live import DroppedSamplesError, live_blocks
from sonore.core.processing import (
    amplitude_modulate,
    antiresonator,
    bandpass,
    butter_filter,
    concat,
    match_channels,
    match_fs,
    match_lengths,
    mix,
    normalize,
    relative_db,
    resonator,
    splice,
)
from sonore.core.sound import Sound, load
from sonore.core.stream import SlidingWindowStream, Streamable, WindowState, blocks, stream
from sonore.core.tuning import JUST_RATIOS, adaptive_tuning
from sonore.core.units import Decibels, dB
from sonore.core.utils import (
    FrequencyScale,
    amp_to_db,
    cents_scale,
    cents_to_ratio,
    db_to_amp,
    db_to_power,
    erb_to_freq,
    freq_to_erb,
    freq_to_mel,
    mel_to_freq,
    note_to_freq,
    power_to_db,
    ratio_to_cents,
    rms,
)
from sonore.frames.filterbank import (
    DecimatedFilterbank,
    DecimatedSubbands,
    Filterbank,
    FilterbankState,
    Subbands,
    cosine_filterbank,
    gammatone_filterbank,
    morlet_filterbank,
)
from sonore.frames.frame import Frame
from sonore.frames.gabor import STFT, TVSTFT, GaborFrame, TVGaborFrame
from sonore.plotting import overview
from sonore.sources.events import event_train
from sonore.sources.gaussian_spectrogram import gaussian_spectrogram
from sonore.sources.klatt import KLATT_DEFAULTS, klatt_continuum, klatt_synthesize
from sonore.sources.ripples import DynamicRipple, Ripple, RippleSum, ripple_sound
from sonore.sources.source_filter import source_filter_synthesize
from sonore.sources.waveforms import (
    correlated_noise,
    exponential_chirp,
    gaussian_noise,
    glottal_source,
    harmonic_complex,
    iterated_ripple_noise,
    lf_harmonics,
    lf_pulse,
    linear_chirp,
    pulse_train,
    pure_tone,
    sawtooth_wave,
    schroeder_complex,
    silence,
    square_wave,
)
from sonore.spatial.binaural import (
    InterauralCues,
    apply_itd_ild,
    interaural_cues,
    oscor,
    phasewarp,
    simple_bir,
)
from sonore.spatial.hrir_data import load_hrirs
from sonore.spatial.reverb import band_rt60s, measure_rt60, synth_ir
from sonore.spatial.spatialization import (
    SPEED_OF_SOUND,
    HRIRSet,
    circular_trajectory,
    distance_gain_db,
    hcc_to_rect,
    hcc_trajectory,
    linear_trajectory,
    move_sound,
    rect_to_hcc,
    spatialize,
)
from sonore.views.aperiodicity import Aperiodicity, band_aperiodicity, harmonic_aperiodicity
from sonore.views.cepstrum import Cepstrum
from sonore.views.chroma import Chroma, chroma
from sonore.views.envelope_peaks import EnvelopePeaks, envelope_peaks
from sonore.views.f0 import F0State, F0Track, F0TrackStream, f0_track, scale_f0
from sonore.views.harmonics import HarmonicTracks, harmonic_line, harmonic_tracks
from sonore.views.lpc import LPC, FormantTrack, formant_track, levinson
from sonore.views.mask import Mask, ideal_binary_mask, ideal_ratio_mask
from sonore.views.mfcc import MFCC
from sonore.views.modspectrogram import ModulationSpectrogram, ModulationSpectrogramStream, ModulationState
from sonore.views.modulation import (
    ConstantQModulationFilterbank,
    HannModulationFilterbank,
    ModulationBlob,
    ModulationFilterbank,
    ModulationSpectrum,
    OctaveModulationFilterbank,
)
from sonore.views.partials import PartialTracks, partial_tracks
from sonore.views.periods import PeriodMarks, period_marks
from sonore.views.phasevocoder import PVAnalysis, pitch_shift, pv_analyze, time_stretch
from sonore.views.quilting import quilt
from sonore.views.spectra import (
    ReassignedSpectrogram,
    Spectrum,
    SynchrosqueezedSTFT,
    TFPower,
    long_term_spectrum,
    reassigned_spectrogram,
    synchrosqueeze,
    tandem_power,
)
from sonore.views.spectral_envelope import (
    SpectralEnvelope,
    pitch_adaptive_envelope,
    warp_frequency,
)
from sonore.views.temporal_envelope import EnvelopePooling, TemporalEnvelope, channel_vocode
from sonore.views.timbre import (
    DescriptorTrack,
    attack_segment,
    log_attack_time,
    spectral_centroid,
    spectral_flux,
)
from sonore.views.view import NotInvertibleError, TimeFrequencyGrid, View

__version__ = "0.11.0"

__all__ = [
    "Chroma",
    "chroma",
    "DescriptorTrack",
    "attack_segment",
    "log_attack_time",
    "spectral_centroid",
    "spectral_flux",
    "SPEED_OF_SOUND",
    "texture",
    "ConstantQModulationFilterbank",
    "HannModulationFilterbank",
    "ModulationFilterbank",
    "ModulationSpectrogram",
    "ModulationSpectrogramStream",
    "ModulationState",
    "OctaveModulationFilterbank",
    "measure_rt60",
    "band_rt60s",
    "cosine_filterbank",
    "cents_scale",
    "ratio_to_cents",
    "cents_to_ratio",
    "note_to_freq",
    "adaptive_tuning",
    "JUST_RATIOS",
    "Filterbank",
    "FilterbankState",
    "DecimatedFilterbank",
    "DecimatedSubbands",
    "FrequencyScale",
    "Frame",
    "View",
    "NotInvertibleError",
    "GaborFrame",
    "gammatone_filterbank",
    "morlet_filterbank",
    "TVGaborFrame",
    "TVSTFT",
    "Cepstrum",
    "MFCC",
    "LPC",
    "levinson",
    "FormantTrack",
    "formant_track",
    "F0Track",
    "F0TrackStream",
    "F0State",
    "f0_track",
    "Aperiodicity",
    "SpectralEnvelope",
    "pitch_adaptive_envelope",
    "band_aperiodicity",
    "harmonic_aperiodicity",
    "HarmonicTracks",
    "harmonic_line",
    "harmonic_tracks",
    "source_filter_synthesize",
    "scale_f0",
    "warp_frequency",
    "TimeFrequencyGrid",
    "TFPower",
    "tandem_power",
    "ReassignedSpectrogram",
    "reassigned_spectrogram",
    "SynchrosqueezedSTFT",
    "synchrosqueeze",
    "TemporalEnvelope",
    "EnvelopePooling",
    "ripple_sound",
    "gaussian_spectrogram",
    "event_train",
    "RippleSum",
    "Ripple",
    "DynamicRipple",
    "time_stretch",
    "pv_analyze",
    "pitch_shift",
    "KLATT_DEFAULTS",
    "klatt_continuum",
    "klatt_synthesize",
    "PVAnalysis",
    "PartialTracks",
    "partial_tracks",
    "PeriodMarks",
    "period_marks",
    "amp_to_db",
    "power_to_db",
    "db_to_power",
    "amplitude_modulate",
    "antiresonator",
    "resonator",
    "apply_itd_ild",
    "bandpass",
    "butter_filter",
    "circular_trajectory",
    "concat",
    "splice",
    "correlated_noise",
    "dB",
    "db_to_amp",
    "Decibels",
    "distance_gain_db",
    "erb_to_freq",
    "exponential_chirp",
    "fft_workers",
    "freq_to_erb",
    "freq_to_mel",
    "gaussian_noise",
    "glottal_source",
    "harmonic_complex",
    "hcc_to_rect",
    "HRIRSet",
    "ideal_binary_mask",
    "ideal_ratio_mask",
    "interaural_cues",
    "InterauralCues",
    "iterated_ripple_noise",
    "lf_harmonics",
    "lf_pulse",
    "linear_chirp",
    "hcc_trajectory",
    "linear_trajectory",
    "load",
    "load_hrirs",
    "long_term_spectrum",
    "Mask",
    "match_channels",
    "match_lengths",
    "match_fs",
    "mel_to_freq",
    "mix",
    "ModulationBlob",
    "ModulationSpectrum",
    "move_sound",
    "channel_vocode",
    "quilt",
    "envelope_peaks",
    "EnvelopePeaks",
    "normalize",
    "oscor",
    "overview",
    "phasewarp",
    "pulse_train",
    "pure_tone",
    "rect_to_hcc",
    "relative_db",
    "rms",
    "sawtooth_wave",
    "schroeder_complex",
    "silence",
    "set_fft_workers",
    "SlidingWindowStream",
    "Streamable",
    "WindowState",
    "blocks",
    "stream",
    "live_blocks",
    "DroppedSamplesError",
    "simple_bir",
    "Sound",
    "spatialize",
    "Spectrum",
    "square_wave",
    "STFT",
    "Subbands",
    "synth_ir",
]
