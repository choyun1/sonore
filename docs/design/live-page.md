# A live page: sonore's streams on the microphone, in the browser

Status: accepted by Cho 2026-10-29; the page is built in docs/live/ and
checked with tools/live_page/check.js.

This is the note rewritten on 2026-12-12 to the writing rule (see
"Writing" in `philosophy.md`); no decision, measurement or number changed. The text as accepted is
kept at
[commit ffa9708](https://github.com/choyun1/sonore/blob/ffa9708/docs/design/live-page.md).

## In short

**The problem.** sonore's streaming views take sound one block at a time.
Cho wanted to see them run on a live microphone, in the browser, with
nothing installed, and needed to know whether Python in the browser is fast
enough.

**What was decided.** A hand-written page, `docs/live/`, runs sonore in
Pyodide on the visitor's microphone at 16 kHz, in 50 ms blocks, and draws a
scrolling cochleagram with the F0 track over it (L1 to L7). Timing on the
cloud machine said this pair keeps up in Pyodide with 50 ms blocks (8.0 ms
of computing per 10 ms of sound, where under 10 keeps up) but not with 10 ms
blocks (14.0).

**What came of it (2026-12-12).** The page went live with sonore 0.10.0. On the
fake-microphone check its 1,969 F0s equal the batch `f0_track(...,
delay=0.05)` exactly over 10 s, at 8.1 ms per 10 ms. After Cho used it on a
laptop and a phone, the picture was redrawn in sonore's own colors, a 32 or
64 band switch and a 5 to 60 s view were added, and the page now explains
why a whistle reads an octave low ("As built" below).

## Terms

- **Stream:** a view that takes a sound one block at a time and gives what
  the batch analysis of the whole sound gives (`docs/design/streaming.md`).
- **Block:** the samples handed to a stream in one step; 50 ms is 800
  samples at 16 kHz.
- **Keeps up:** computing one block takes less time than the block lasts,
  that is, under 10 ms of computing per 10 ms of sound.
- **Cochleagram:** the envelopes of a gammatone filterbank's bands, pooled
  to one value per 10 ms, drawn against time.
- **Pyodide:** CPython compiled to WebAssembly, so Python runs inside a web
  page (see `landing-page.md`).
- **AudioWorklet:** the browser's audio-thread hook; here it only copies
  the microphone's samples out.
- **Backlog:** samples the microphone has delivered that the streams have
  not yet analyzed.

The streaming views (docs/design/streaming.md) take sound one block at a
time and give exactly what the batch analysis gives. This note proposes a
page that runs them on the visitor's microphone, in Pyodide, the way the
landing page's code cell already runs sonore. It answers the timing check
that streaming.md's D9 asked for first.

## What the page is for

You sing or speak into the laptop and see sonore's own analyses of it as it
happens: a cochleagram scrolling past, with the F0 track drawn over it. It
shows that the streams are real streams, and it is the "live analyzer" item
of the directions list. It is a demonstration, not a measuring instrument:
the browser resamples the microphone and may apply its own processing
(L4).

## Timing

`tools/time_streams.py` runs each stream over `bdl_arctic_a0131` (2.5 s at
16 kHz) and prints the best of three runs, in ms of computing per 10 ms of
sound. Under 10 keeps up with the microphone. The same script runs in
headless Chromium under Pyodide 314 through `tools/pyodide_timing/`. Both
columns come from this project's cloud machine, which is shared and gives
numbers that vary by about 20% from run to run; a laptop will differ, so
the page's last step (L7) is to time it on one.

| Stream | CPython, 10 ms blocks | CPython, 50 ms | Pyodide, 10 ms | Pyodide, 50 ms |
|---|---|---|---|---|
| STFT, 25 ms windows every 10 ms | 0.2 | 0.1 | 0.4 | 0.2 |
| cochleagram, 32 gammatones pooled to 10 ms | 1.3 | 0.6 | 3.3 | 1.0 |
| cochleagram, 64 gammatones | 1.8 | 1.1 | 4.2 | 1.6 |
| modulation spectrogram, 32 bands | 2.1 | 1.4 | 4.0 | 2.0 |
| F0 track, decided 50 ms late | 6.2 | 3.8 | 11.8 | 6.2 |
| cochleagram (32) and F0 together | 9.2 | 4.5 | 14.0 | 8.0 |

What it says:

- Pyodide is about two to three times slower than CPython here.
- Larger blocks are much cheaper per second of sound. Most of a 10 ms step
  is fixed cost (Python and NumPy calls per step), not arithmetic.
- In Pyodide every view except the F0 track keeps up with 10 ms blocks; the
  F0 track does not (11.8 ms per 10 ms). With 50 ms blocks the cochleagram
  and F0 together take 8.0 ms per 10 ms, which keeps up, with little to
  spare on this machine (an earlier run of the same pair gave 6.8).

## Decisions

**L1. Where the page lives.** `docs/live/index.html`, next to `docs/try/`
(the landing page's worker), linked from the gallery menu under "Seeing and
changing sound" and from the landing page. Gallery pages are built by
`docs/gallery/build.py` with rendered sounds and figures; this one is
hand-written HTML and JavaScript, like the landing page, because nothing
on it can be rendered ahead of time.

*What came of it (2026-12-12):* as decided; the gallery menu and the landing page both
link to `live/`.

**L2. Audio path.** An `AudioContext` at 16 kHz (the browser resamples the
microphone), an `AudioWorklet` that copies each 128-sample buffer to a
Pyodide worker, and the worker gathers 50 ms blocks (800 samples), steps
the streams and posts each part back to the page, which draws it on a
canvas. Python never runs on the audio thread, so a slow step cannot glitch
the audio; it only delays the picture. Latency is the 50 ms block plus the
F0 track's 50 ms decision delay, about 0.1 s.
*Alternatives.* 10 ms blocks: lower latency, but the F0 track falls
behind (table). 48 kHz: the browser's usual rate, but every stream costs
about three times more.

*What came of it (2026-12-12):* as decided, except that the worklet sends its buffers
straight to the worker ("As built").

**L3. What it shows.** A scrolling cochleagram (32 gammatone bands over
`gammatone_filterbank`'s default range, pooled to 10 ms) over the last 5 s, with the F0 track drawn on
it where it is voiced, and the current F0 as a number. One "Start
microphone" button; nothing is recorded or sent anywhere, and the page
says so. The modulation spectrogram is left for later: with the other two
it would not keep up in Pyodide on this machine.

*What came of it (2026-12-12):* built, then changed after Cho's use: sonore's magma
colors over 40 dB, a 32 or 64 band switch, a 5, 10, 30 or 60 s view
("As built"). The modulation spectrogram is still not on the page.

**L4. What the browser does to the sound.** The page asks for the
microphone with `echoCancellation`, `noiseSuppression` and
`autoGainControl` off, so the analysis sees the signal rather than the
browser's speech cleanup; browsers may still apply some. The page says
that this is a demonstration of the streams and not a calibrated
measurement.

*What came of it (2026-12-12):* as decided.

**L5. Falling behind.** The worker counts the samples the worklet sent
against those it has analyzed. If the backlog passes 1 s (the page cannot
keep up on that machine), it drops the backlog, starts the streams again
from their start state, and shows a line saying it fell behind and
restarted. That is the browser counterpart of `DroppedSamplesError` in
`so.live_blocks`: a gap is never analyzed as if it were continuous sound,
but a page restarts instead of stopping.

*What came of it (2026-12-12):* as decided; a gap in the browser's audio restarts the
streams too ("As built").

**L6. Which sonore it runs.** The landing page's worker installs sonore from
PyPI, and 0.9.0 has no streams. The page goes live with the next release
(0.10.0), and is developed against a wheel of the working tree, as the
timing harness does.
*Alternative.* Ship the wheel with the Pages site. That would make the page
work before a release but adds a second way of installing sonore to keep
working.

*What came of it (2026-12-12):* the page installs `sonore>=0.10` from PyPI, and
`?wheel=<url>` installs a given wheel for development.

**L7. Testing.** A Playwright test (local, like the timing harness, not in
CI, which has no Pyodide download) opens the page in Chromium with a fake
microphone playing a WAV file (`--use-fake-device-for-media-stream
--use-file-for-fake-audio-capture`). It checks that the page draws and
that the F0s it shows equal `f0_track(..., delay=0.05)` on the samples the
worker received, which the worker keeps for the test. Then Cho opens it on
a laptop with a real microphone and reads off the timing line the page
shows (computing time per 10 ms of sound).

*What came of it (2026-12-12):* the check is `tools/live_page/check.js`. Cho used the
page on a real microphone on 2026-10-30 and 2026-12-07; the changes that
led to are in "As built".

## Out of scope

- The modulation spectrogram on the page (L3), and any choice of view by
  the visitor.
- A phone layout beyond what fits by itself: phones are slower, and the
  timing check here is for a laptop.
- Recording or saving the microphone's sound.

## As built

What the page needed beyond L1 to L7, found with the fake-microphone check:

- The worklet sends its buffers straight to the worker through a
  `MessageChannel`, not through the page's thread, and only once the
  worker says the analysis is ready. Before that change, the buffers that
  queued while Pyodide started arrived at once and the page restarted
  eight times in its first 35 ms.
- Each buffer carries the worklet's `currentFrame`, so the worker can tell
  a gap in the sound (the browser skipped audio) from continuous sound; a
  gap restarts the streams, as falling behind does (L5).
- `live.py` runs one second of quiet noise through the streams before the
  microphone starts, so the first slow steps (building cached kernels) do
  not count against the backlog.

The check plays `bdl_arctic_a0131` as the microphone in headless Chromium
in this cloud machine: over 10 s, the page's 1,969 F0s equal
`f0_track(..., delay=0.05)` on the samples the worker received, exactly,
with no restart, and the page reported 8.1 ms of computing per 10 ms of
sound.

After Cho tried it on a real microphone (2026-10-30), the picture changed
to match sonore's own plots: the cochleagram is drawn in magma over the
40 dB below the running peak, as `plot_envelopes` draws one, instead of a
60 dB range in the page's theme colors, which had little contrast. The
page keeps the last 60 s and the visitor picks how much to show (5, 10, 30
or 60 s, 10 by default), with a time axis under the picture. The F0 line
is light blue with a dark edge so it shows on every color of magma. Each
pixel row takes the level interpolated between the two nearest band
centers, so the 32 bands blend instead of showing as flat stripes. After a
restart the streams number their columns from 0 again, so the page adds an
offset and the picture carries on where it was.

Cho first tried the page on a phone, which the design left out of scope.
For phones and for more detail on laptops:

- A narrow screen (under 600 px) shows 5 s by default.
- A switch picks 32 or 64 bands (32 by default), taking effect at the next
  Start. With the check above, 64 bands took 8.2 ms of computing per 10 ms
  of sound against 7.1 for 32, both without a restart.
- Once the computing time passes 8.5 ms per 10 ms, the readout turns red
  and says the computer may fall behind.

Cho then whistled into it (2026-12-07), and the F0 read an octave low. The
page runs the F0 tracker with its defaults, a search from 60 to 500 Hz for
speaking voices, and a whistle is nearly a sine at 0.5 to 3 kHz; a sine
repeats every two and three periods as well, so the tracker reports the
largest whole fraction of the pitch that fits its range. A wider range on
the page was considered and measured (searching 200 to 4000 Hz tracks
synthetic whistles from 250 Hz to 2 kHz right; searching up to 4 kHz with
the usual 60 Hz floor raises the FDA voicing error from 4.0% to 5.4% for
the male talker and from 1.6% to 2.0% for the female), but Cho chose not to
add a choice for it. Instead the page explains what the tracker expects
and how it fails: above the range, below it, in noise, and with two
pitches at once. `tools/check_live_f0_limits.py` measures every example the
page quotes.

*What came of it (2027-01-01):* the page carries the gallery's menus, the
sidebar and the top menus, with itself marked as the page being read; it
had only a line of links back to the front page and the gallery (Cho found
no menu there). `docs/landing/build.py --menu` writes them between markers,
as it does for the front page, so a change to the gallery's menus reaches
this page too, and `tests/test_landing_page.py` fails when they drift.
`node tools/live_page/check.js` still reports the page's F0s equal to
`f0_track` on the samples it received.
