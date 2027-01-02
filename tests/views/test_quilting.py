"""Sound quilts."""

from itertools import pairwise

import numpy as np
import pytest

import sonore as so

FS = 16000


def speechlike(seconds, rng):
    """Noise with a slow, random envelope, so segments differ in level."""
    noise = so.gaussian_noise(seconds, FS, rng=rng)
    envelope = np.repeat(np.random.default_rng(rng).random(int(seconds * 20)) + 0.1, FS // 20)
    return so.Sound(noise.data[:, 0] * envelope[: len(noise)], FS)


class TestQuilt:
    source = speechlike(3.0, 0)

    def test_length_and_determinism(self):
        a = so.quilt(self.source, 0.06, 1.0, rng=1)
        b = so.quilt(self.source, 0.06, 1.0, rng=1)
        assert len(a) == FS and a.fs == FS
        np.testing.assert_array_equal(a.data, b.data)
        assert not np.array_equal(a.data, so.quilt(self.source, 0.06, 1.0, rng=2).data)

    def test_order_follows_the_rule(self):
        # without cross-fades or shifts each quilt segment is a copy of a source segment
        n = int(0.06 * FS)
        n_border = int(0.03 * FS)
        q = so.quilt(self.source, 0.06, 1.2, rng=3, crossfade=0, max_shift=0)
        segments = self.source.data[: len(self.source) // n * n, 0].reshape(-1, n)
        pieces = q.data[:, 0].reshape(-1, n)
        order = [int(np.flatnonzero((segments == piece).all(axis=1))[0]) for piece in pieces]
        last = len(segments) - 1
        assert len(set(order)) == len(order)
        assert all(b != a + 1 for a, b in pairwise(order))
        assert last not in order[:-1]
        # each next segment matches the source's own change best, by a direct
        # (not matrix-product) border distance
        bank = so.cosine_filterbank(30, 20, 8000)
        env = bank.analyze(self.source).envelopes().data[:, :, 0] ** 0.3

        def change(k, m):
            return np.mean((env[(k + 1) * n - n_border : (k + 1) * n] - env[m * n : m * n + n_border]) ** 2)

        for position, (k, chosen) in enumerate(pairwise(order), start=1):
            final = position == len(order) - 1
            used = order[:position]
            free = [m for m in range(last + 1) if m not in used and m != k + 1 and (m != last or final)]
            mismatch = {m: abs(change(k, m) - change(k, k + 1)) for m in free}
            assert mismatch[chosen] <= min(mismatch.values()) + 1e-12

    def test_keeps_the_level(self):
        q = so.quilt(self.source, 0.12, 2.0, rng=0)
        assert 0.7 < q.rms / self.source.rms < 1.4

    def test_too_short_a_sound_is_refused(self):
        with pytest.raises(ValueError, match="needs 34 segments, so the sound must have at least 35"):
            so.quilt(self.source, 0.12, 4.0, rng=0)

    @pytest.mark.parametrize("fade, expected_db", [("equal_gain", -1.0), ("adaptive", 0.1)])
    def test_the_fade_reaches_splice(self, fade, expected_db):
        # 30 ms segments of noise, every sample in a cross-fade: equal gain loses about
        # 1 dB, the adaptive fade keeps the level (measured: -1.0 and +0.1 dB over 5 seeds)
        noise = so.gaussian_noise(20.0, FS, rng=0)
        q = so.quilt(noise, 0.03, 6.0, rng=0, fade=fade)
        assert abs(20 * np.log10(q.rms / noise.rms) - expected_db) < 0.1

    def test_the_first_segment_is_drawn_from_all_but_the_last(self):
        # a short sound of 5 segments; the last one may only end a quilt, and every
        # other one starts a quilt on some seed
        source = speechlike(0.3, 1)
        n = int(0.06 * FS)
        segments = source.data[:, 0].reshape(-1, n)
        firsts = set()
        for seed in range(200):
            first = so.quilt(source, 0.06, 0.12, rng=seed, crossfade=0, max_shift=0).data[:n, 0]
            firsts.add(int(np.flatnonzero((segments == first).all(axis=1))[0]))
        assert firsts == {0, 1, 2, 3}

    def test_one_spare_segment_is_enough(self):
        # a sound of 5 segments: a quilt of all 5 could be left with only the sound's own
        # next segment for its last place, on some seeds, so it is refused; 4 always work
        source = speechlike(0.3, 1)
        with pytest.raises(ValueError, match="at least 6, but it"):
            so.quilt(source, 0.06, 0.3, rng=0)
        for seed in range(40):
            assert len(so.quilt(source, 0.06, 0.24, rng=seed, crossfade=0, max_shift=0)) == int(0.24 * FS)

    @pytest.mark.parametrize("n_segments", [5, 10, 20])
    def test_the_order_is_always_legal_with_one_spare_segment(self, n_segments):
        # on random border changes, a quilt of all but one segment never repeats one, never
        # takes the sound's own next segment, and ends on the last at most; holding the last
        # segment back at the final step too would leave no choice on about a tenth of runs
        from sonore.views.quilting import _choose_order

        last = n_segments - 1
        for seed in range(200):
            change = np.random.default_rng(seed).random((n_segments, n_segments))
            order = _choose_order(change, n_segments - 1, np.random.default_rng(seed))
            assert len(set(order)) == len(order) == n_segments - 1
            assert all(b != a + 1 for a, b in pairwise(order))
            assert last not in order[:-1]

    def test_reuse_makes_a_quilt_longer_than_the_sound(self):
        # 3 s of 60 ms segments (50) quilted to 9 s (150 segments)
        a = so.quilt(self.source, 0.06, 9.0, rng=1, reuse=True)
        b = so.quilt(self.source, 0.06, 9.0, rng=1, reuse=True)
        assert len(a) == 9 * FS
        np.testing.assert_array_equal(a.data, b.data)
        assert 0.7 < a.rms / self.source.rms < 1.4

    @pytest.mark.parametrize("n_segments", [5, 8, 40])
    def test_the_reuse_order_is_legal_and_does_not_loop(self, n_segments):
        # on random border changes, 10 times the sound: a segment returns only after half
        # the sound's segments, never the sound's own next one, the last only at the end,
        # and each next one is among the three closest matches
        from sonore.views.quilting import _choose_order_with_reuse

        last = n_segments - 1
        n_needed = 10 * n_segments
        for seed in range(50):
            change = np.random.default_rng(seed).random((n_segments, n_segments))
            order = _choose_order_with_reuse(change, n_needed, np.random.default_rng(seed))
            assert len(order) == n_needed
            assert all(b != a + 1 for a, b in pairwise(order))
            assert last not in order[:-1]
            for position, segment in enumerate(order):
                previous = order[max(0, position - n_segments // 2) : position]
                assert segment not in previous
            for position, (k, chosen) in enumerate(pairwise(order), start=1):
                recent = order[max(0, position - n_segments // 2) : position]
                final = position == n_needed - 1
                free = [
                    m for m in range(n_segments) if m not in recent and m != k + 1 and (m != last or final)
                ]
                mismatch = sorted(abs(change[k, m] - change[k, k + 1]) for m in free)
                assert abs(change[k, chosen] - change[k, k + 1]) <= mismatch[min(2, len(mismatch) - 1)]

    def test_reuse_does_not_repeat_long_runs(self):
        # the paper's best-match rule with reuse repeats runs of hundreds of segments;
        # this rule's longest run heard twice, over 300 segments of a 50-segment sound
        from sonore.views.quilting import _border_changes, _choose_order_with_reuse

        n = int(0.06 * FS)
        env = so.cosine_filterbank(30, 20, 8000).analyze(self.source).envelopes().data[:, :, 0]
        change = _border_changes(env, n, int(0.03 * FS))
        order = _choose_order_with_reuse(change, 300, np.random.default_rng(0))
        runs = {tuple(order[i : i + 12]) for i in range(len(order) - 11)}
        assert len(runs) == len(order) - 11

    def test_reuse_needs_five_segments(self):
        with pytest.raises(ValueError, match="at least 5 segments"):
            so.quilt(so.Sound(speechlike(0.3, 1).data[: int(0.24 * FS)], FS), 0.06, 1.0, reuse=True)
        assert len(so.quilt(speechlike(0.3, 1), 0.06, 1.0, rng=0, reuse=True)) == FS

    def test_the_refusal_points_to_reuse(self):
        with pytest.raises(ValueError, match="reuse=True"):
            so.quilt(self.source, 0.12, 4.0, rng=0)

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"segment_dur": 1e-5}, "segment_dur"),
            ({"border_dur": 0.2}, "border_dur"),
            ({"duration": 1e-5}, "duration"),
        ],
    )
    def test_refuses(self, options, message):
        args = {"segment_dur": 0.12, "duration": 1.0} | options
        with pytest.raises(ValueError, match=message):
            so.quilt(self.source, args.pop("segment_dur"), args.pop("duration"), **args)

    def test_mono_only(self):
        with pytest.raises(ValueError, match="quilt needs a mono sound"):
            so.quilt(self.source.to_channels(2), 0.12, 1.0)
