"""Numbers for "Quilts longer than the source" in docs/design/views/quilting.md.

Prints, for each candidate reuse rule, how much a quilt three or more times
the length of its source repeats itself, on the gallery's fire and stream
recordings and a LibriSpeech passage (pauses left in).

  L1  the paper's rule with reuse allowed (always the best match): the
      longest run of segments that appears twice in one quilt, and the
      share of joins that already occurred earlier in it
  L2  the same, with a random pick among the few best matches, and a gap
      before a segment may return
  L3  each rule's mean mismatch |d(k, n) - d(k, k + 1)| at its joins,
      beside the paper's rule on a quilt one segment shorter than the source

Run from the repository root with sonore installed. Border changes come
from sonore's private _border_changes, so this measures the order rule
alone, not the cochleagram.
"""

import math
from itertools import pairwise

import numpy as np

import sonore as so
from sonore.frames.filterbank import cosine_filterbank
from sonore.views.quilting import _border_changes

SOURCES = [  # name, path, segment length [s], quilt length [s]
    ("fire", "docs/textures/fire.flac", 0.10, 60.0),
    ("stream", "docs/textures/stream.flac", 0.10, 60.0),
    ("male reader", "docs/speech/librispeech_3000_15664.flac", 0.12, 90.0),
]
BORDER_DUR = 0.03
SEEDS = range(5)
N_BEST = [1, 2, 3, 5]  # 1 is the paper's rule


def choose_order(change, n_needed, rng, *, min_gap, n_best):
    """The paper's rule with reuse: a segment may return once ``min_gap``
    other segments have followed it, and the next segment is drawn at random
    from the ``n_best`` closest matches. ``min_gap=None`` is one pass of the
    paper's rule, each segment at most once."""
    n_segments = len(change)
    last = n_segments - 1
    current = int(rng.integers(last))
    order = [current]
    last_place = np.full(n_segments, -(10**9))
    last_place[current] = 0
    for position in range(1, n_needed):
        # The last segment has no change of its own to match, so it is kept
        # out of the middle of a quilt, as in sonore's quilt.
        mismatch = np.abs(change[current] - change[current, current + 1])
        if min_gap is None:
            blocked = last_place >= 0
        else:
            blocked = position - last_place <= min_gap
        blocked[current + 1] = True
        blocked[last] = True
        mismatch[blocked] = np.inf
        candidates = np.argsort(mismatch)[:n_best]
        candidates = candidates[np.isfinite(mismatch[candidates])]
        current = int(rng.choice(candidates))
        order.append(current)
        last_place[current] = position
    return order


def longest_repeated_run(order):
    """The longest run of consecutive segments that occurs twice in ``order``
    (the two occurrences may overlap)."""
    longest = 0
    previous_row = [0] * (len(order) + 1)
    for i in range(1, len(order) + 1):
        row = [0] * (len(order) + 1)
        for j in range(i + 1, len(order) + 1):
            if order[i - 1] == order[j - 1]:
                row[j] = previous_row[j - 1] + 1
                longest = max(longest, row[j])
        previous_row = row
    return longest


def repeated_join_share(order):
    seen = set()
    repeats = 0
    for join in pairwise(order):
        repeats += join in seen
        seen.add(join)
    return repeats / (len(order) - 1)


def mean_mismatch(change, order):
    return float(np.mean([abs(change[a, b] - change[a, a + 1]) for a, b in pairwise(order)]))


def main():
    for name, path, segment_dur, quilt_dur in SOURCES:
        sound = so.load(path)
        if sound.n_channels > 1:
            sound = so.Sound(sound.data[:, :1], sound.fs)
        fs = sound.fs
        bank = cosine_filterbank(30, 20, min(10000, fs / 2))
        envelopes = bank.analyze(sound).envelopes().data[:, :, 0]
        change = _border_changes(envelopes, round(segment_dur * fs), round(BORDER_DUR * fs))
        n_segments = len(change)
        n_needed = math.ceil(quilt_dur / segment_dur)
        print(
            f"{name}: {n_segments} segments of {segment_dur * 1000:.0f} ms, "
            f"a {quilt_dur:g} s quilt needs {n_needed} ({n_needed / n_segments:.1f} times the source)"
        )
        one_pass = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = choose_order(change, n_segments - 1, rng, min_gap=None, n_best=1)
            one_pass.append(mean_mismatch(change, order))
        print(f"  L3 paper's rule, {n_segments - 1} segments, no reuse: mismatch {np.mean(one_pass):.5f}")
        for min_gap in (n_segments // 4, n_segments // 2):
            for n_best in N_BEST:
                runs, shares, mismatches = [], [], []
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    order = choose_order(change, n_needed, rng, min_gap=min_gap, n_best=n_best)
                    runs.append(longest_repeated_run(order))
                    shares.append(repeated_join_share(order))
                    mismatches.append(mean_mismatch(change, order))
                tag = "L1" if n_best == 1 else "L2"
                print(
                    f"  {tag} gap {min_gap:3d}, best {n_best}: longest repeated run "
                    f"{np.mean(runs):5.1f} segments (most {max(runs)}), repeated joins "
                    f"{100 * np.mean(shares):4.1f}%, mismatch {np.mean(mismatches):.5f}"
                )


if __name__ == "__main__":
    main()
