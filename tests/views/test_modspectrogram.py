import gc
import shutil

import numpy as np
import pytest

import sonore as so

FS = 16000.0
FE = 1000.0


def am_tone(rate=4.0, depth=0.5, dur=3.0, on=(1.0, 2.0), fc=1000.0):
    t = np.arange(int(dur * FS)) / FS
    gate = (t >= on[0]) & (t < on[1])
    return so.Sound(0.1 * (1 + depth * gate * np.sin(2 * np.pi * rate * t)) * np.sin(2 * np.pi * fc * t), FS)


@pytest.fixture(scope="module")
def tone_env():
    fb = so.cosine_filterbank(n_bands=24, f_lo=100, f_hi=7000)
    return fb.analyze(am_tone()).envelopes(fs=FE)


@pytest.fixture(scope="module")
def tone_msg(tone_env):
    return so.ModulationSpectrogram(tone_env, f_lo=2.0, f_hi=32.0)


def test_bank_ignores_the_mean():
    for bank in (so.HannModulationFilterbank(), so.HannModulationFilterbank(window=1.0, f_hi=32)):
        dc = [abs(h.sum()) for h, _ in bank.kernels(FE)]
        assert 20 * np.log10(max(dc)) < -60
        assert np.all(bank.response([0.0]) < 1e-12)


def test_bank_layout():
    cq = so.HannModulationFilterbank()
    assert cq.n_bands == 15 and cq.cfs[0] == 0.5 and np.isclose(cq.cfs[-1], 64)
    assert np.allclose(cq.durations(), 3 / cq.cfs)
    fixed = so.HannModulationFilterbank(window=0.5, f_lo=1.0, f_hi=10.0)
    assert np.allclose(fixed.cfs, [4, 6, 8, 10])  # from 2 / T, steps of 1 / T
    with pytest.raises(ValueError, match="whole number"):
        so.HannModulationFilterbank(cycles=2.5)
    with pytest.raises(ValueError, match="whole number"):
        so.HannModulationFilterbank(cycles=1)


def test_filter_matches_response():
    bank = so.HannModulationFilterbank(f_lo=2.0, f_hi=32.0)
    t = np.arange(int(8 * FE)) / FE
    for f in (3.0, 4.0, 9.0):
        y = bank.filter(np.cos(2 * np.pi * f * t), FE, analytic=True)
        assert np.allclose(np.abs(y[len(t) // 2]), bank.response([f])[0], atol=5e-3)


def test_causal_is_centered_delayed():
    bank = so.HannModulationFilterbank(f_lo=2.0, f_hi=32.0)
    x = np.random.default_rng(0).random(3000)
    c = bank.filter(x, FE, analytic=True, align="causal")
    z = bank.filter(x, FE, analytic=True, align="center")
    for k, n in enumerate(bank.lengths(FE)):
        d = (n - 1) // 2
        assert np.allclose(c[d:, k], z[: len(x) - d, k], atol=1e-12)


def test_am_tone_in_the_right_cell(tone_msg):
    msg = tone_msg
    c, b, k, f = msg.power.shape
    assert (c, b, k) == (1, 24, 9) and f == len(msg.t) == 300
    band = int(np.argmin(np.abs(msg.f - 1000)))
    rate = int(np.flatnonzero(np.isclose(msg.fm, 4.0))[0])
    assert np.unravel_index(np.nanargmax(msg.average()[0]), (b, k)) == (band, rate)
    steady = (msg.t > 1.4) & (msg.t < 1.6)
    depth_db = 20 * np.log10(msg.depth[0, band, rate, steady])
    assert np.allclose(depth_db, 20 * np.log10(0.5), atol=0.1)
    quiet = msg.valid[band, rate] & ((msg.t < 0.6) | (msg.t > 2.4))  # window clear of 1-2 s
    assert quiet.any() and np.all(msg.depth[0, band, rate, quiet] < 0.01)
    snap = msg.at(1.0)
    assert snap.shape == (1, 24, 9) and np.isclose(snap[0, band, rate], msg.depth[0, band, rate, 100])
    assert msg.average().shape == (1, 24, 9)


def test_average_counts_only_valid_windows(tone_msg):
    msg = tone_msg
    for kind in ("power", "depth"):
        values, average = msg._kind(kind)[0], msg.average(kind=kind)[0]
        has_valid = msg.valid.any(axis=-1)
        np.testing.assert_array_equal(np.isnan(average), ~has_valid)
        for band, rate in zip(*np.nonzero(has_valid), strict=True):
            ok = msg.valid[band, rate]
            assert average[band, rate] == pytest.approx(values[band, rate, ok].mean(), rel=1e-12)
    # A 0.5 Hz window of 3 cycles lasts 6 s: no window fits in 2 s, so that rate has no average.
    bank = so.cosine_filterbank(f_lo=500, f_hi=4000, spacing=1 / 2, scale="octave")
    envelopes = bank.analyze(so.gaussian_noise(2, 16000, rng=0)).envelopes(fs=1000)
    short = so.ModulationSpectrogram(envelopes, f_lo=0.5, f_hi=16)
    assert not short.valid[:, 0].any() and short.valid[:, -1].any()
    assert np.all(np.isnan(short.average()[0, :, 0])) and not np.any(np.isnan(short.average()[0, :, -1]))


@pytest.mark.parametrize("make_bank", [so.cosine_filterbank, so.gammatone_filterbank])
def test_rates_stop_where_a_modulation_keeps_a_tenth_of_its_depth(make_bank):
    # A cell is grayed from the rate at which a band passes a modulation of a
    # tone at its center with a tenth of its depth (modulation-spectrogram.md,
    # D10). Checked here by filtering such a tone and reading its envelope.
    from scipy.signal import hilbert

    from sonore.views.modspectrogram import _modulation_limits

    fb = make_bank(n_bands=24, f_lo=100, f_hi=7000)
    band = 12
    center, limit = fb.cfs[band], _modulation_limits(fb)[band]
    t = np.arange(int(4 * FS)) / FS
    kept = []
    for rate in (0.8 * limit, limit, 1.25 * limit):
        tone = (1 + 0.1 * np.cos(2 * np.pi * rate * t)) * np.cos(2 * np.pi * center * t)
        response = np.asarray(fb.response(np.fft.rfftfreq(len(t), 1 / FS)))[:, band]
        envelope = np.abs(hilbert(np.fft.irfft(np.fft.rfft(tone) * response, len(t))))[int(FS) : int(3 * FS)]
        spectrum = np.abs(np.fft.rfft(envelope))
        kept.append(2 * spectrum[int(round(rate * len(envelope) / FS))] / spectrum[0] / 0.1)
    assert kept[0] > 0.1 > kept[2]
    assert kept[1] == pytest.approx(0.1, abs=0.03)


def test_valid_marks_ends_and_fast_rates(tone_env, tone_msg):
    msg = tone_msg
    n = msg.valid.shape[-1]
    half = msg.bank.lengths(FE) // 2 / FE
    for k, h in enumerate(half):
        ok = msg.valid[-1, k]  # the widest band: only the ends are marked
        assert not ok[msg.t < h - 0.01].any() and not ok[msg.t > msg.t[-1] - h + 0.01].any()
        assert ok[(msg.t > h + 0.01) & (msg.t < msg.t[-1] - h - 0.01)].all()
    assert n == len(msg.t)
    # the lowest band (143 Hz) is about 46 Hz wide: it can carry 32 Hz, not 64
    fast = so.ModulationSpectrogram(tone_env, f_lo=16.0, f_hi=64.0)
    assert fast.valid[0, list(fast.fm).index(32.0)].any()
    assert not fast.valid[0, -1].any() and fast.valid[-1, -1].any()


def test_glide_is_tracked():
    dur, r0, r1 = 3.0, 4.0, 16.0  # two octaves in 3 s
    t = np.arange(int(dur * FS)) / FS
    phase = 2 * np.pi * r0 * dur / np.log(r1 / r0) * ((r1 / r0) ** (t / dur) - 1)
    snd = so.Sound(0.1 * (1 + 0.5 * np.sin(phase)) * np.sin(2 * np.pi * 1000 * t), FS)
    env = so.cosine_filterbank(n_bands=12, f_lo=500, f_hi=2000).analyze(snd).envelopes(fs=FE)
    msg = so.ModulationSpectrogram(env, f_lo=2.0, f_hi=32.0, per_octave=4)
    band = int(np.argmin(np.abs(msg.f - 1000)))
    D = np.log(msg.depth[0, band] + 1e-12)  # (K, F)
    sel = (msg.t > 0.8) & (msg.t < 2.2)
    k = np.clip(np.argmax(D[:, sel], axis=0), 1, len(msg.fm) - 2)
    i = np.flatnonzero(sel)
    y0, y1, y2 = D[k - 1, i], D[k, i], D[k + 1, i]
    est = msg.fm[k] * 2.0 ** (0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) / 4)
    true = r0 * (r1 / r0) ** (msg.t[sel] / dur)
    assert np.max(np.abs(np.log2(est / true))) < 0.1


def test_checks():
    fb = so.cosine_filterbank(n_bands=8, f_lo=200, f_hi=4000)
    env = fb.analyze(am_tone(dur=0.5, on=(0, 0.5))).envelopes(fs=150)
    with pytest.raises(ValueError, match="too low"):
        so.ModulationSpectrogram(env)
    with pytest.raises(TypeError):
        so.ModulationSpectrogram(np.zeros((10, 3)))
    # a single envelope (no filterbank) has no bands to make a spectrogram of
    with pytest.raises(TypeError, match="no filterbank"):
        so.ModulationSpectrogram(am_tone(dur=0.5, on=(0, 0.5)).envelope())
    with pytest.raises(ValueError, match="align"):
        so.ModulationSpectrogram(env, f_hi=32, align="left")


def test_stereo_and_silence():
    rng = np.random.default_rng(2)
    x = np.zeros((8000, 2))
    x[2000:6000, 0] = rng.standard_normal(4000)
    fb = so.cosine_filterbank(n_bands=8, f_lo=200, f_hi=4000)
    msg = so.ModulationSpectrogram(fb.analyze(so.Sound(x, FS)).envelopes(fs=FE), f_lo=4.0, f_hi=32.0)
    assert msg.power.shape[0] == 2
    assert np.isnan(msg.depth[1]).all()  # a silent channel has no depth
    assert np.isfinite(msg.depth[0][:, :, (msg.t > 0.2) & (msg.t < 0.3)]).all()


def test_pooled_depth(tone_msg):
    msg = tone_msg
    pooled = msg.pooled_depth()
    assert pooled.shape == (1, len(msg.fm), len(msg.t))
    assert np.isnan(pooled[0, :, 0]).all()  # every window runs off the start
    rate = int(np.flatnonzero(np.isclose(msg.fm, 4.0))[0])
    steady = (msg.t > 1.4) & (msg.t < 1.6)
    # one tone: pooling over the bands that pass it gives its depth back
    assert np.allclose(pooled[0, rate, steady], 0.5, atol=0.01)


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_plots(tone_msg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    msg = tone_msg
    for kwargs in ({}, {"band": 1000}, {"rate": 4}):
        ax = msg.plot(**kwargs)
        assert ax.get_yscale() == "log"
        plt.close(ax.figure)
    with pytest.raises(ValueError, match="not both"):
        msg.plot(band=1000, rate=4)
    fig = msg.slices(1.5)
    assert len(fig.axes) == 4  # three cuts and the color bar
    anim = msg.animate(fps=10)
    assert isinstance(anim, FuncAnimation)
    del anim  # unrendered: let it go while the warning filter applies
    gc.collect()
    plt.close("all")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_animation_with_audio(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snd = am_tone(dur=0.3, on=(0, 0.3))
    env = so.cosine_filterbank(n_bands=4, f_lo=500, f_hi=2000).analyze(snd).envelopes(fs=FE)
    msg = so.ModulationSpectrogram(env, f_lo=16.0, f_hi=32.0)
    path = tmp_path / "msg.mp4"
    msg.animate(path=path, sound=snd, fps=10, figsize=(2, 2), dpi=50)
    assert path.stat().st_size > 0
    plt.close("all")


def test_hop_is_whole_envelope_samples(tone_env):
    with pytest.raises(ValueError, match="shorter than one envelope sample"):
        so.ModulationSpectrogram(tone_env, f_lo=2.0, f_hi=32.0, hop=0.0004)
    msg = so.ModulationSpectrogram(tone_env, f_lo=2.0, f_hi=32.0, hop=0.0123)
    assert msg.hop == 0.012  # 12.3 envelope samples, rounded to 12
    np.testing.assert_allclose(np.diff(msg.t), msg.hop)


def test_a_bank_without_edges_keeps_every_band():
    fb = so.cosine_filterbank(n_bands=6, f_lo=500, f_hi=4000, edges=False)
    msg = so.ModulationSpectrogram(fb.analyze(am_tone()).envelopes(fs=FE), f_lo=2.0, f_hi=32.0)
    np.testing.assert_array_equal(msg.f, fb.cfs)


def test_causal_windows_are_valid_once_they_are_full(tone_env):
    msg = so.ModulationSpectrogram(tone_env, f_lo=2.0, f_hi=32.0, align="causal")
    for k, length in enumerate(msg.bank.lengths(FE)):
        ok = msg.valid[-1, k]
        np.testing.assert_array_equal(ok, msg.t * FE >= length - 1)


def test_mean_is_never_negative_and_silence_has_no_depth():
    # Envelopes that fall to rounding-level values after 1 s: those windows hold no sound, and
    # their tiny modulation must not read as depth.
    fb = so.cosine_filterbank(n_bands=6, f_lo=500, f_hi=4000)
    t = np.arange(3000) / FE
    level = np.where(
        t < 1, 1 + 0.5 * np.sin(2 * np.pi * 8 * t), 1e-18 * (1 + 0.5 * np.sin(2 * np.pi * 8 * t))
    )
    envelopes = so.TemporalEnvelope(np.repeat(level[:, None], fb.n_filters, axis=1), FE, fb)
    msg = so.ModulationSpectrogram(envelopes, f_lo=4.0, f_hi=16.0)
    assert np.all(msg.mean >= 0)
    late = msg.t > 2
    assert np.isnan(msg.depth[..., late]).all() and np.isnan(msg.pooled_depth()[..., late]).all()
    early = (msg.t > 0.3) & (msg.t < 0.7)
    assert np.isfinite(msg.depth[..., early]).all()


def test_kind_is_depth_or_power(tone_msg):
    with pytest.raises(ValueError, match="kind"):
        tone_msg.average(kind="level")


def test_band_widths_are_minus_3_db_widths():
    from scipy.optimize import brentq

    from sonore.views.modspectrogram import _band_widths

    fb = so.cosine_filterbank(n_bands=6, f_lo=200, f_hi=4000)
    widths = _band_widths(fb)
    for k in range(1, fb.n_filters - 1):  # the edge bands are low- and high-pass
        cf = fb.cfs[k]

        def above_half_power(f, k=k, cf=cf):
            return abs(fb.response(np.array([f]))[0, k]) - abs(fb.response(np.array([cf]))[0, k]) / np.sqrt(2)

        low, high = brentq(above_half_power, cf / 4, cf), brentq(above_half_power, cf, 2 * cf)
        assert widths[k] == pytest.approx(high - low, rel=2e-3)


# ------------------------------------------------------------ streaming
STREAM_BANK = so.gammatone_filterbank(n_bands=4, f_lo=200.0, f_hi=4000.0, edges=False)
STREAM_ENV = so.TemporalEnvelope(
    np.abs(np.random.default_rng(3).standard_normal((2500, 4, 2))), 1000.0, STREAM_BANK
)


def envelope_cuts(env, lengths):
    """``env`` cut into consecutive parts of the given lengths (0 for an empty one)."""
    parts, start = [], 0
    for length in lengths:
        parts.append(so.TemporalEnvelope(env.data[start : start + length], env.fs, env.filterbank))
        start += length
    return parts


@pytest.mark.parametrize("hop", [0.010, 0.0035])
def test_the_causal_spectrogram_streams_like_batch(hop):
    stream = so.ModulationSpectrogramStream(STREAM_BANK, f_lo=2.0, hop=hop)
    batch = so.ModulationSpectrogram(STREAM_ENV, f_lo=2.0, hop=hop, align="causal")
    rng = np.random.default_rng(0)
    random_lengths = []
    while sum(random_lengths) < len(STREAM_ENV):
        random_lengths += [0] if rng.random() < 0.1 else []
        random_lengths.append(int(rng.integers(1, 300)))
    cuttings = {
        "one block": [len(STREAM_ENV)],
        "one sample each": [1] * len(STREAM_ENV),
        "random with empty blocks": random_lengths,
    }
    for name, lengths in cuttings.items():
        joined = so.ModulationSpectrogram.concatenate(
            list(so.stream(stream, envelope_cuts(STREAM_ENV, lengths)))
        )
        assert joined.power.shape == batch.power.shape, name
        assert np.allclose(joined.power, batch.power, rtol=0, atol=1e-12 * batch.power.max()), name
        assert np.allclose(joined.mean, batch.mean, rtol=0, atol=1e-12 * batch.mean.max()), name
        assert np.array_equal(joined.valid, batch.valid) and np.array_equal(joined.t, batch.t), name
        assert np.array_equal(joined.f, batch.f) and np.array_equal(joined.fm, batch.fm), name


def test_parts_are_spectrograms_of_their_own_time_windows():
    stream = so.ModulationSpectrogramStream(STREAM_BANK, f_lo=2.0)
    parts = list(so.stream(stream, envelope_cuts(STREAM_ENV, [1000, 1000, 500])))
    assert [part.first_window for part in parts] == [0, 100, 200, 250]
    assert parts[1].t[0] == 1.0 and parts[1].power.shape[-1] == 100
    assert parts[-1].power.shape[-1] == 0  # every time window ends at a sample already seen
    assert np.all(np.isfinite(parts[1].at(1.5)))


def test_the_stream_checks_its_blocks_and_parts():
    stream = so.ModulationSpectrogramStream(STREAM_BANK, f_lo=2.0)
    state = stream.start(1000.0)
    with pytest.raises(ValueError, match="different filterbank"):
        stream.step(state, so.TemporalEnvelope(np.ones((10, 2)), 1000.0))
    with pytest.raises(TypeError, match="TemporalEnvelope"):
        stream.step(state, so.Sound(np.ones(10), 1000.0))
    with pytest.raises(ValueError, match="too low"):
        stream.start(100.0)
    parts = list(so.stream(stream, envelope_cuts(STREAM_ENV, [1000, 1000, 500])))
    with pytest.raises(ValueError, match="not consecutive"):
        so.ModulationSpectrogram.concatenate([parts[0], parts[2]])
    other = so.ModulationSpectrogram(STREAM_ENV, f_lo=2.0)  # centered: another analysis
    with pytest.raises(ValueError, match="different analyses"):
        so.ModulationSpectrogram.concatenate([other, parts[1]])
