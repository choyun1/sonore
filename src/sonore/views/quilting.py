"""Sound quilts (Overath, McDermott, Zarate & Poeppel, 2015): a sound cut
into segments of one length and strung together in a new order, so that it
keeps its structure within a segment and across each join, and loses it
beyond the segment length.

Written from the paper's Online Methods; McDermott's Sound Quilting Toolbox
(MATLAB) was consulted for behavior only. Where the two differ, this follows
the paper (docs/design/views/quilting.md lists the differences).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from sonore.core.processing import splice
from sonore.core.sound import Sound
from sonore.core.utils import RNG, as_rng
from sonore.frames.filterbank import Filterbank, cosine_filterbank

__all__ = ["quilt"]

# With reuse, the next segment is drawn from this many closest matches; with
# only the closest, the order loops (docs/design/views/quilting.md, D9).
_REUSE_CANDIDATES = 3
# With the half-the-sound gap, the sound's own next segment and its last one
# blocked, five segments leave at least one choice at every step.
_MIN_SEGMENTS_FOR_REUSE = 5


def quilt(
    sound: Sound,
    segment_dur: float,
    duration: float,
    *,
    rng: RNG = None,
    filterbank: Filterbank | None = None,
    border_dur: float = 0.03,
    crossfade: float = 0.03,
    max_shift: float = 0.015,
    fade: Literal["adaptive", "equal_gain"] = "adaptive",
    reuse: bool = False,
) -> Sound:
    """A sound quilt of ``sound``, ``duration`` [s] long, made of segments
    ``segment_dur`` [s] long (Overath et al., 2015).

    The sound is cut into whole segments, and the quilt uses each one at
    most once. The first segment is drawn at random from ``rng``, from all
    but the sound's last segment unless the quilt is that one segment long. After
    segment ``k``, the next is the one whose join with ``k`` changes the
    cochleagram by as much as the sound itself changed after ``k``: the
    ``n`` that minimizes ``|d(k, n) - d(k, k + 1)|``, where ``d`` is the
    mean squared difference between the last ``border_dur`` of one segment
    and the first ``border_dur`` of another. The sound's own next segment
    ``k + 1`` is never chosen, so every join is a new one, and its last
    segment, which has no change of its own to match, may only end the
    quilt.

    The cochleagram is the Hilbert envelope of each band of ``filterbank``,
    raised to the power 0.3 (default: the paper's 30 ERB-spaced cosine
    filters from 20 Hz to 10 kHz, capped at Nyquist, with their edge
    filters). The segments are joined by :func:`splice`, with raised-cosine
    cross-fades ``crossfade`` long, each new segment moved by up to
    ``max_shift`` to align its waveform with what precedes it. The paper's
    raised-cosine ramps (``fade="equal_gain"``) lose about 1 dB of a
    noise-like sound when the cross-fade is as long as the segment; the
    default ``"adaptive"`` fade keeps the level (see :func:`splice`).

    The quilt keeps the sound's level and is trimmed to ``duration``; the
    paper's band-limiting, pause removal and final fade are left to the
    caller. The same ``rng`` seed and sound give the same quilt. The sound
    must have at least one segment more than the quilt needs: with none to
    spare, the rule can be left with only the sound's own next segment for
    the last place, on some seeds and not others. Mono only.

    ``reuse=True`` lets a quilt use a segment more than once, so it can be
    longer than the sound; this is sonore's own rule, not the paper's. The
    paper's rule always takes the closest match, so with reuse it would
    fall into a loop that repeats long runs of segments. Instead, the next
    segment is drawn at random from the three closest matches, and a
    segment may return only after half the sound's segments have followed
    it (docs/design/views/quilting.md, "Quilts longer than the source",
    measures runs of about 5 segments heard twice). The sound's own next
    segment and its last segment are kept out as above. The whole quilt
    follows this rule, so ``reuse=True`` changes a quilt that would also
    fit without it. The sound needs at least five segments.
    """
    if sound.n_channels != 1:
        raise ValueError(f"quilt needs a mono sound, not {sound.n_channels} channels")
    fs = sound.fs
    n_segment = int(round(segment_dur * fs))
    n_border = int(round(border_dur * fs))
    if n_segment < 1:
        raise ValueError("segment_dur is shorter than one sample")
    if not 1 <= n_border <= n_segment:
        raise ValueError("border_dur must be at least one sample and at most segment_dur")
    n_segments = len(sound) // n_segment
    n_out = int(round(duration * fs))
    n_needed = math.ceil(n_out / n_segment)
    if n_out < 1:
        raise ValueError("duration is shorter than one sample")
    if reuse and n_segments < _MIN_SEGMENTS_FOR_REUSE:
        raise ValueError(
            f"a quilt with reuse needs a sound of at least {_MIN_SEGMENTS_FOR_REUSE} segments, "
            f"but it ({len(sound) / fs:g} s) has {n_segments} of {segment_dur:g} s"
        )
    if not reuse and n_needed >= n_segments:
        raise ValueError(
            f"a {duration:g} s quilt of {segment_dur:g} s segments needs {n_needed} segments, "
            f"so the sound must have at least {n_needed + 1}, but it ({len(sound) / fs:g} s) has "
            f"{n_segments} (reuse=True allows a quilt longer than the sound)"
        )

    bank = filterbank if filterbank is not None else cosine_filterbank(30, 20, min(10000, fs / 2))
    change = _border_changes(bank.analyze(sound).envelopes().data[:, :, 0], n_segment, n_border)
    choose = _choose_order_with_reuse if reuse else _choose_order
    order = choose(change, n_needed, as_rng(rng))
    starts = np.array(order) * n_segment / fs
    joined = splice(sound, starts, n_segment / fs, crossfade=crossfade, max_shift=max_shift, fade=fade)
    return Sound(joined.data[:n_out], fs)


def _border_changes(envelopes: np.ndarray, n_segment: int, n_border: int) -> np.ndarray:
    """``change[k, n]``: the mean squared difference, in the compressed
    cochleagram, between the last ``n_border`` samples of segment ``k`` and
    the first ``n_border`` of segment ``n``. ``envelopes`` is
    ``(n_samples, n_bands)``; every pair comes from one matrix product."""
    n_segments = len(envelopes) // n_segment
    cochleagram = envelopes[: n_segments * n_segment] ** 0.3
    by_segment = cochleagram.reshape(n_segments, n_segment, -1)
    heads = by_segment[:, :n_border].reshape(n_segments, -1)
    tails = by_segment[:, -n_border:].reshape(n_segments, -1)
    return (
        np.sum(tails**2, axis=1)[:, None] + np.sum(heads**2, axis=1)[None, :] - 2 * tails @ heads.T
    ) / heads.shape[1]


def _choose_order(change: np.ndarray, n_needed: int, rng: np.random.Generator) -> list[int]:
    """The paper's rule on a matrix of border changes: a random first
    segment, then each time the unused segment whose change from the current
    one is closest to the change the sound made after it, never the sound's
    own next segment; the last segment only ends the order.

    With at least one segment more than the order needs, a choice is always
    left: before the last step at most two unused segments are blocked (the
    next one and the last one) and at least three are unused, and at the last
    step only the next one is blocked and at least two are unused."""
    n_segments = len(change)
    last = n_segments - 1
    current = int(rng.integers(n_segments if n_needed == 1 else last))
    order = [current]
    used = np.zeros(n_segments, dtype=bool)
    used[current] = True
    for position in range(1, n_needed):
        mismatch = np.abs(change[current] - change[current, current + 1])
        blocked = used.copy()
        blocked[current + 1] = True
        if position < n_needed - 1:
            blocked[last] = True
        mismatch[blocked] = np.inf
        current = int(np.argmin(mismatch))
        order.append(current)
        used[current] = True
    return order


def _choose_order_with_reuse(change: np.ndarray, n_needed: int, rng: np.random.Generator) -> list[int]:
    """sonore's rule for quilts that reuse segments: a random first segment
    (not the last), then each time one of the ``_REUSE_CANDIDATES`` segments
    whose change from the current one is closest to the change the sound
    made after it, at random. A segment may return only once half the
    sound's segments have followed it; the sound's own next segment is never
    chosen, and the last segment only ends the order.

    At most ``n_segments // 2`` recent segments (the current one among
    them), the next one and the last one are blocked, so with at least five
    segments a choice is always left."""
    n_segments = len(change)
    last = n_segments - 1
    min_gap = n_segments // 2
    current = int(rng.integers(last))
    order = [current]
    last_position = np.full(n_segments, -n_segments)
    last_position[current] = 0
    for position in range(1, n_needed):
        mismatch = np.abs(change[current] - change[current, current + 1])
        blocked = position - last_position <= min_gap
        blocked[current + 1] = True
        if position < n_needed - 1:
            blocked[last] = True
        mismatch[blocked] = np.inf
        n_free = int(np.count_nonzero(~blocked))
        closest = np.argsort(mismatch, kind="stable")[: min(_REUSE_CANDIDATES, n_free)]
        current = int(rng.choice(closest))
        order.append(current)
        last_position[current] = position
    return order
