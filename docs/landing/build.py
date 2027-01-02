"""Render the featured examples on the site's front page (docs/index.html).

    python docs/landing/build.py

Each example is a few lines of code, a sound and one small figure. The code is
run as the page's live cell runs it, after the Colab tutorial's setup cell, so
what a reader hears is what the code beside it makes, and the same code runs
when the reader sends it to the cell (landing-page.md, R2 and R4). The script
writes each example's FLAC and PNG to docs/landing/, and the examples' HTML
into docs/index.html between its "featured examples" markers, so the page and
this list cannot disagree.

The page also carries the gallery's menus: the sidebar on a wide screen and the
dropdowns along the top on a narrow one. They come from the gallery's own
build.py, so a page added to the gallery appears here when this script runs
again. `python docs/landing/build.py --menu` rewrites only the menus, without
rendering the examples. It writes the same menus into the live microphone page,
docs/live/index.html, which is written by hand and sits outside the gallery
folder, with that page marked as the current one.

tests/test_landing_page.py runs every snippet again and checks that its sound
matches the saved FLAC. Figures are not compared: matplotlib draws them a
little differently from machine to machine, so they are redrawn only when an
example changes (the same rule as the gallery's).
"""

from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
DOCS = HERE.parent
PAGE = DOCS / "index.html"
NOTEBOOK = DOCS / "notebooks" / "start.ipynb"
GALLERY = "gallery/"  # the path from this page to the gallery, which the menus' links are relative to
LIVE_PAGE = DOCS / "live" / "index.html"
LIVE = "../live/"  # the live page's entry in the gallery's menus (gallery build.py, TITLES)


@dataclass(frozen=True)
class Example:
    key: str
    title: str
    what: str  # what the sound is, in a sentence or two
    listen_for: str
    code: str  # ends with the expression of the sound, so the live cell plays it too
    figure: str  # "spectrogram" or "interaural"
    fmax: float | None = None


EXAMPLES = [
    Example(
        key="tone-in-noise",
        title="A tone in noise",
        what="A 1 kHz tone and a noise are made at the same level, then the tone is lowered by "
        "5 dB and the two are mixed. In sonore, a change of level is written in decibels, as in "
        "tone - 5*dB.",
        listen_for="whether you can still hear the tone through the noise.",
        code="""\
# sonore's generators make every sound at an RMS of 1, so the tone and the
# noise start at the same level, here 30 dB below that.
tone = so.pure_tone(1.0, fs, 1000).ramp(10e-3) - 30*dB
noise = so.gaussian_noise(1.0, fs, rng=0).ramp(10e-3) - 30*dB
noise + (tone - 5*dB)  # the tone at -5 dB signal-to-noise ratio""",
        figure="spectrogram",
        fmax=4000,
    ),
    Example(
        key="missing-fundamental",
        title="The missing fundamental",
        what="The first sound contains harmonics 1 to 10 of a 200 Hz fundamental. The second "
        "contains only harmonics 3 to 10, so it has no energy at 200 Hz.",
        listen_for="whether the two sounds have the same pitch.",
        code="""\
# Each tone fades in and out over 10 ms, so it starts and stops without a click.
full = so.harmonic_complex(0.8, fs, 200, harmonics=range(1, 11)).ramp(10e-3)
no_fundamental = so.harmonic_complex(0.8, fs, 200, harmonics=range(3, 11)).ramp(10e-3)
gap = so.silence(0.3, fs)
so.concat([full, gap, no_fundamental]) - 25*dB""",
        figure="spectrogram",
        fmax=2500,
    ),
    Example(
        key="vowel",
        title="A synthesized vowel",
        what="This vowel, /ɑ/ as in \"father\", comes from sonore's formant synthesizer. Its "
        "pitch falls from 125 to 105 Hz, and its first three formants are at 730, 1090, and 2440 Hz.",
        listen_for="the vowel and its falling pitch.",
        code="""\
duration = 1.0
vowel = so.klatt_synthesize(
    duration, fs,
    F0=([0, duration], [125, 105]),  # a falling pitch contour [Hz]
    AV=([0, 0.02, duration - 0.05, duration], [0, 60, 60, 0]),  # voicing [dB]
    F1=730, F2=1090, F3=2440,  # formant frequencies [Hz]
)
vowel.normalize(rms=0.05)""",
        figure="spectrogram",
        fmax=5000,
    ),
    Example(
        key="itd",
        title="An interaural time difference",
        what="The same noise burst is played three times, with interaural time differences of "
        "−500, 0, and +500 µs. A negative value means that the left ear receives the sound first. "
        "The level is the same in both ears.",
        listen_for="where the burst seems to be each time.",
        code="""\
burst = so.gaussian_noise(0.4, fs, rng=1).ramp(20e-3) - 25*dB
gap = so.silence(0.2, fs, n_channels=2)
placed = [so.apply_itd_ild(burst, itd=itd) for itd in (-500e-6, 0, 500e-6)]
so.concat([placed[0], gap, placed[1], gap, placed[2]])""",
        figure="interaural",
    ),
]


def setup_namespace() -> dict:
    """The live cell's namespace: the tutorial's setup cell, run as the page's runner runs it."""
    spec = importlib.util.spec_from_file_location("landing_runner", DOCS / "try" / "runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.prepare(NOTEBOOK.read_text())
    return runner.namespace


def render(example: Example, namespace: dict):
    """The example's sound: its code run in a copy of the live cell's namespace, the last line evaluated."""
    *body, last = example.code.rstrip().split("\n")
    scope = dict(namespace)
    exec("\n".join(body), scope)
    return eval(last.split("  #")[0], scope)


def figure(example: Example, sound):
    import matplotlib.pyplot as plt

    import sonore as so

    fig, ax = plt.subplots(figsize=(6.4, 2.2), layout="constrained")
    if example.figure == "interaural":
        # The ITD alone: the level is the same in both ears, so an ILD line would only show the
        # small differences at each burst's edges.
        cues = so.interaural_cues(sound)
        ax.plot(cues.t, 1e6 * cues.itd, color="#235B7C", linewidth=2)
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.set(xlim=(0, sound.duration), ylim=(-700, 700), xlabel="Time [s]", ylabel="ITD [µs]")
        ax.set_title("Interaural time difference (+ = right ear leads)")
    else:
        so.STFT(sound).plot(ax=ax, fmax=example.fmax)
    return fig, ax


def card(example: Example) -> str:
    # The same mark as the gallery's binaural demos, words included.
    headphones = gallery_build().headphones(example.figure == "interaural")
    return f"""<article class="example" id="{example.key}">
<h3>{html.escape(example.title)}{headphones}</h3>
<p>{html.escape(example.what)}</p>
<pre class="snippet"><code>{html.escape(example.code)}</code></pre>
<audio controls preload="none" src="landing/{example.key}.flac"></audio>
<p class="listen"><b>Listen for</b> {html.escape(example.listen_for)}</p>
<img src="landing/{example.key}.png" alt="{html.escape(alt_text(example))}" loading="lazy">
<button type="button" class="quiet to-cell" data-example="{example.key}">Copy to the code cell</button>
</article>"""


def alt_text(example: Example) -> str:
    if example.figure == "interaural":
        return "Interaural time difference over time: three steps, from left-leading to right-leading"
    return f"Spectrogram of the sound: {example.title.lower()}"


def write_page(examples: list[Example]) -> None:
    page = PAGE.read_text()
    block = "\n".join(card(example) for example in examples)
    # "</" is escaped so no snippet can close the script element early.
    snippets = json.dumps({example.key: example.code for example in examples}, ensure_ascii=False)
    snippets = snippets.replace("</", "<\\/")
    block += f'\n<script type="application/json" id="snippets">{snippets}</script>'
    PAGE.write_text(replace_between(page, "featured examples", block))


def gallery_build():
    """The gallery's build.py, whose encoders and menus this page shares."""
    sys.path.insert(0, str(DOCS / "gallery"))
    import build

    return build


def menus(current: str | None = None, base: str = GALLERY) -> dict[str, str]:
    """The gallery's menus as a page outside the gallery carries them, by the name of their markers.
    On the front page no gallery page is current and every link starts from docs/; the live page
    passes itself as current and the path from docs/live/ to the gallery."""
    gallery = gallery_build()
    return {
        "menu style": f"<script>{gallery.SIDE_HEAD_JS}</script>\n<script>{gallery.ONE_SOUND_JS}</script>\n"
        f"<style>{gallery.MENU_CSS}</style>",
        # The GitHub link opens in a new tab, as it does in the gallery (gallery build.py, outside_links).
        "sidebar": gallery.outside_links(gallery.sidebar(current, "", base=base)),
        "top menu": gallery.nav(current, base=base),
    }


def live_menus() -> dict[str, str]:
    """The menus as the live microphone page carries them."""
    return menus(LIVE, "../gallery/")


def replace_between(page: str, name: str, block: str) -> str:
    begin, end = f"<!-- {name}: begin (docs/landing/build.py) -->", f"<!-- {name}: end -->"
    pattern = re.compile(re.escape(begin) + ".*?" + re.escape(end), re.DOTALL)
    assert pattern.search(page), f"the page has its {name} markers"
    return pattern.sub(lambda _: f"{begin}\n{block}\n{end}", page)


def write_menus() -> None:
    for path, blocks in ((PAGE, menus()), (LIVE_PAGE, live_menus())):
        page = path.read_text()
        for name, block in blocks.items():
            page = replace_between(page, name, block)
        path.write_text(page)


def main() -> None:
    write_menus()
    if "--menu" in sys.argv[1:]:
        return
    gallery = gallery_build()  # the gallery's own encoders, one copy of each
    encode_figure, flac_bytes = gallery.encode_figure, gallery.flac_bytes

    namespace = setup_namespace()
    for example in EXAMPLES:
        sound = render(example, namespace)
        (HERE / f"{example.key}.flac").write_bytes(flac_bytes(sound))
        fig, ax = figure(example, sound)
        png, _, _ = encode_figure(fig, [ax])
        (HERE / f"{example.key}.png").write_bytes(png)
        print(f"{example.key}: {sound}")
    write_page(EXAMPLES)


if __name__ == "__main__":
    main()
