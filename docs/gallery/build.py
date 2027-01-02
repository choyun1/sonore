"""Build the listening gallery: the topic pages, each a runnable script, and an index of them.

    python docs/gallery/build.py                 # -> docs/gallery/ (for GitHub Pages)
    python docs/gallery/build.py --single out.html   # also a self-contained page

Everything is generated from sonore itself with fixed seeds, so the gallery is
reproducible. Audio is FLAC (lossless: lossy codecs would alter the interaural
phase and correlation that the binaural examples are about).

Commit only the pages whose code or sound changed. Every FLAC and PNG that is
committed stays in the repository's history, and git cannot shrink a new
version of one against the old, so re-rendering unchanged pages only adds weight.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import html
import io
import json
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import sonore as so  # noqa: E402

HERE = Path(__file__).parent
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 100})
PIXEL_RATIO = 2  # image pixels per CSS pixel: figures are drawn at 200 dpi and shown at 100


# ------------------------------------------------------------------- figures
def encode_figure(fig, time_axes) -> tuple[bytes, list[dict] | dict[str, list[dict]], tuple[int, int]]:
    """The figure as a 256-color PNG, and where each time axis sits (for the playhead). For a demo
    with several sounds, ``time_axes`` maps each sound's label to its axes, and so do the regions."""
    # Constrained layout moves the axes a little on its second pass, so lay the figure out once without
    # drawing anything, then draw it for real: the pixels and the playhead regions below then come from
    # the same, settled layout, and the figure is rendered only once.
    # The pixels are drawn at twice the figure dpi and shown at half their size, so the plots stay sharp
    # on high-density screens and when the browser zooms in.
    fig.set_dpi(PIXEL_RATIO * fig.dpi)
    fig.draw_without_rendering()
    fig.canvas.draw()

    def where(axes):
        regions = []
        for ax in axes:
            # ax.bbox is in display units; converting through the *figure* transform gives true figure
            # fractions even for axes inside subfigures (whose get_position() is relative to the subfigure).
            box, (t0, t1) = ax.bbox.transformed(fig.transFigure.inverted()), ax.get_xlim()
            regions.append(
                {"x0": box.x0, "x1": box.x1, "top": 1 - box.y1, "bottom": 1 - box.y0, "t0": t0, "t1": t1}
            )
        return regions

    regions = {k: where(v) for k, v in time_axes.items()} if isinstance(time_axes, dict) else where(time_axes)
    # The pixels of that draw are what savefig would write (there is no bbox_inches cropping, which
    # keeps figure fractions valid for the playhead).
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    quantized = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    quantized.save(out, "PNG", optimize=True)
    width, height = image.size
    return out.getvalue(), regions, (width // PIXEL_RATIO, height // PIXEL_RATIO)


def flac_bytes(snd: so.Sound) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, snd.data, int(snd.fs), format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def file_name(key: str, title: str) -> str:
    # Commas and apostrophes are dropped so the name needs no escaping in a URL.
    return f"{key}_{title.lower().replace(' ', '_').replace(',', '').replace(chr(39), '')}"


# ------------------------------------------------------------- example pages
# The example pages (speech, textures, moving, vocoder, cepstrum, ...) are runnable scripts in percent format,
# where "# %%" starts a cell:
#
#   # %% [markdown]            prose: "# Title" names the page, "## Heading" starts a section
#   # %% [about]               the description of the example that follows
#   # %% [math]                prose folded away under "Show mathematical detail" (or under a label given
#                              after the brackets) until the reader opens it: the longer definitions and
#                              derivations, so that a page reads in plain words first
#   # %% [aside] Title         a box set apart from the text, as a textbook does, for a side remark the
#                              page's argument does not need (a note on terms, say); no headings inside
#   # %% [demo KEY] Title      code that leaves `sound`, `fig` and `playhead` (the axes the playhead follows),
#                              or, to hear several sounds against one figure (the two talkers, say),
#                              `sounds` and `playhead` as dicts from each sound's label to the sound and to its axes,
#                              and optionally `scene`, sources to draw from above as the sound plays,
#                              and `live`, an image that changes frame by frame as the sound plays,
#                              and `lissajous`, two notes drawn against each other as the sound plays,
#                              and `reveal`, a label: the example is folded away under it (an answer, say)
#   # %% [figure KEY] Title    code that leaves `fig`: a figure without sound, and optionally `reveal`, as for a demo
#   # %% [setup]               the setup every page opens with: docs/gallery/common.py, copied in full
#                              (tools/sync_gallery_setup.py copies it, tests/test_docs.py checks the copies)
#   # %%                       any other code; what it prints is shown under it
#
# Every code cell is shown on the page exactly as it ran, so a reader can paste the cells into a notebook
# and get the same sounds and figures; each page is also written out as a notebook, in NOTEBOOKS. Prose may use $TeX$, $$display TeX$$,
# `code`, **bold**, *italic*, [links](url), "- " lists, "| a | b |" tables, and {{ expression }}, which is
# evaluated where the cell stands. Numbers a reader needs go into the prose this way, and a comparison goes
# into a table made by {{ markdown_table(header, rows) }}, so both come from the code and cannot go out of
# date; {{ scientific(value) }} writes a very small number as 3.7 × 10⁻¹⁶. What a code cell prints is still shown under it. The scripts run from the repository root.
EXAMPLE_PAGES = [
    "whatisavoice",
    "speech",
    "sourcefilter",
    "richer",
    "voice",
    "modspectrogram",
    "modtargets",
    "algebra",
    "resynthesis",
    "pv",
    "ripples",
    "irn",
    "streams",
    "fusion",
    "continuity",
    "complexpitch",
    "masking",
    "twoears",
    "scales",
    "binaural",
    "classic",
    "textures",
    "events",
    "quilts",
    "moving",
    "cocktail",
    "reverb",
    "vocoder",
    "timbre",
    "singing",
    "temperament",
    "chroma",
    "organ",
]
ROOT = HERE.parent.parent
NOTEBOOKS = "notebooks"  # beside the pages
SITE = "https://choyun1.github.io/sonore/gallery/"
COLAB = "https://colab.research.google.com/github/choyun1/sonore/blob/main/docs/gallery/notebooks/"
CELL = re.compile(r"# %%(?: \[(\w+)(?: (\w+))?\])?(?: (.*))?")


@dataclass
class Cell:
    kind: str  # markdown, about, math, demo, figure, setup or code
    source: str
    key: str = ""
    title: str = ""


def read_cells(path: Path) -> list[Cell]:
    cells = []
    for chunk in re.split(r"(?m)^(?=# %%)", path.read_text())[
        1:
    ]:  # what precedes the first cell is not shown
        head, _, body = chunk.partition("\n")
        m = CELL.fullmatch(head.rstrip())
        if not m:
            raise ValueError(f"{path.name}: bad cell header {head!r}")
        kind = m.group(1) or "code"
        body = body.strip("\n")
        if kind in ("markdown", "about", "math", "aside"):
            body = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
        cells.append(Cell(kind, body, m.group(2) or "", (m.group(3) or "").strip()))
    return cells


# A link target may hold one level of parentheses, as DOIs such as 10.1016/S0167-6393(98)00032-6 do.
URL = r"((?:[^()\s]|\([^()\s]*\))+)"
INLINE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\[`([^`]+)`\]\(" + URL + r"\)|`([^`]+)`", re.S)


def _marks(s: str) -> str:
    s = re.sub(r"\[([^\]]+)\]\(" + URL + r"\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s, flags=re.S)
    return re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s, flags=re.S)


def inline(text: str) -> str:
    out, pos = [], 0
    for m in INLINE.finditer(text):
        out.append(_marks(html.escape(text[pos : m.start()], quote=False)))
        display, tex, link_code, href, code = m.groups()
        if link_code is not None:  # a source tag, [`module.Name`](url)
            out.append(f'<a href="{html.escape(href)}"><code>{html.escape(link_code)}</code></a>')
        elif code is not None:
            out.append(f"<code>{html.escape(code)}</code>")
        else:
            cls = "tex display" if display is not None else "tex"
            out.append(f'<span class="{cls}">{html.escape((display or tex).strip())}</span>')
        pos = m.end()
    out.append(_marks(html.escape(text[pos:], quote=False)))
    return "".join(out)


def markdown(text: str) -> list[tuple[str, str]]:
    """Blocks of prose as (kind, html), kind one of h1, h2, h3 or p (anything else)."""
    blocks = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if m := re.match(r"(#{1,3}) (.*)", block):
            blocks.append((f"h{len(m.group(1))}", inline(m.group(2).strip())))
        elif block.startswith("$$") and block.endswith("$$"):
            blocks.append(("p", f'<div class="tex display">{html.escape(block[2:-2].strip())}</div>'))
        elif all(line.startswith("|") for line in lines) and len(lines) > 2:
            blocks.append(("p", table_html(lines)))
        elif lines[0].startswith("- "):
            items = re.split(r"(?m)^- ", block)[1:]
            lis = "".join(f"<li>{inline(' '.join(i.split()))}</li>" for i in items)
            blocks.append(("p", f"<ul>{lis}</ul>"))
        else:
            blocks.append(("p", f"<p>{inline(block)}</p>"))
    return blocks


def table_html(lines: list[str]) -> str:
    """A table written as Markdown pipe rows: a header, a rule such as |:--|--:| whose colons
    set each column's alignment, then the body."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    header, rule, body = rows[0], rows[1], rows[2:]
    align = ["right" if cell.endswith(":") else "left" for cell in rule]

    def row(cells, tag):
        return (
            "<tr>"
            + "".join(f'<{tag} class="{a}">{inline(c)}</{tag}>' for c, a in zip(cells, align, strict=True))
            + "</tr>"
        )

    head = f"<thead>{row(header, 'th')}</thead>"
    return (
        f'<div class="table"><table>{head}<tbody>{"".join(row(r, "td") for r in body)}</tbody></table></div>'
    )


def markdown_table(header: list[str], rows: list[list], digits: int | list[int | None] = 1) -> str:
    """Rows of values as a Markdown pipe table, for prose to fill in with {{ markdown_table(...) }}
    so the numbers on the page are the ones the code above computed. Numbers are rounded to
    ``digits`` places, one count for every column or a list with one per column, where None
    writes a number as short as it goes (0.5, 2), a NaN is written as a dash, and a column whose
    body is all numbers, or text that starts with a number, is right-aligned."""
    places = digits if isinstance(digits, list) else [digits] * len(header)

    def text(value, column):
        if isinstance(value, str):
            return value
        if value != value:  # NaN: no value for this row
            return "–"
        written = f"{value:g}" if places[column] is None else f"{value:.{places[column]}f}"
        return written.removeprefix("-") if float(written) == 0 else written  # no "-0.0"

    def is_number(value):  # a number, or text that starts with one, such as "95 to 144"
        return not isinstance(value, str) or bool(re.match(r"[-−]?\d", value))

    numeric = [all(is_number(r[i]) for r in rows) for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("--:" if n else ":--" for n in numeric) + "|"]
    lines += ["| " + " | ".join(text(value, i) for i, value in enumerate(r)) + " |" for r in rows]
    return "\n".join(lines)


def scientific(value: float, digits: int = 1) -> str:
    """A number in TeX as 3.7 × 10⁻¹⁶, for prose to write a very small or large value readably
    with {{ scientific(value) }}."""
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def substitute(text: str, ns: dict) -> str:
    return re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1).strip(), ns)), text, flags=re.S)  # noqa: S307


def code_block(source: str) -> str:
    return f'<pre><code class="language-python">{html.escape(source)}</code></pre>'


def example_page(path: Path) -> dict:
    """Run a page script cell by cell. Returns its title, intro and sections, where each
    part is either HTML or an example (a dict with the media to write)."""
    # markdown_table and scientific are for the prose only: a code cell that used them would not run in
    # the notebook.
    ns: dict = {
        "__name__": "__gallery__",
        "__file__": str(path),
        "markdown_table": markdown_table,
        "scientific": scientific,
    }
    title, intro, sections, about, about_cell = "", [], [], "", 0
    cells = []  # the page as a notebook: (kind, source) with kind "markdown" or "code"
    cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        for cell in read_cells(path):
            if cell.kind in ("markdown", "about", "math", "aside"):
                prose = substitute(cell.source, ns)
                if cell.kind == "about":
                    about_cell = len(cells)
                cells.append(("markdown", prose))
                blocks = markdown(prose)
                if cell.kind == "math":  # one fold, closed until the reader opens it; no headings inside
                    if any(kind in ("h1", "h2", "h3") for kind, _ in blocks):
                        raise ValueError(f"{path.name}: a [math] cell cannot hold a heading")
                    label = html.escape(cell.title or "Show mathematical detail")
                    fold = f'<details class="reveal math"><summary>{label}</summary>{"".join(h for _, h in blocks)}</details>'
                    (sections[-1]["parts"] if sections else intro).append(fold)
                    continue
                if cell.kind == "aside":  # a boxed side remark, always open; no headings inside
                    if any(kind in ("h1", "h2", "h3") for kind, _ in blocks):
                        raise ValueError(f"{path.name}: an [aside] cell cannot hold a heading")
                    label = f'<p class="aside-title">{html.escape(cell.title)}</p>' if cell.title else ""
                    box = f'<aside class="note">{label}{"".join(h for _, h in blocks)}</aside>'
                    (sections[-1]["parts"] if sections else intro).append(box)
                    continue
                if cell.kind == "about":
                    about = "".join(h for _, h in blocks)
                    continue
                for kind, h in blocks:
                    if kind == "h1":
                        title = html.unescape(re.sub("<[^>]+>", "", h))
                    elif kind == "h2":
                        sections.append({"title": h, "parts": []})
                    elif kind == "h3":  # a subsection, inside the section above
                        sub = f'<h3 class="sub" id="{heading_slug(h)}">{h}</h3>'
                        (sections[-1]["parts"] if sections else intro).append(sub)
                    else:
                        (sections[-1]["parts"] if sections else intro).append(h)
                continue
            if cell.kind in ("demo", "figure"):  # the title heads its description
                if about:
                    cells[about_cell] = ("markdown", f"**{cell.title}**\n\n" + cells[about_cell][1])
                else:
                    cells.append(("markdown", f"**{cell.title}**"))
            # A demo's last line plays its sound in a notebook; the figure shows by itself.
            pair = re.search(r"(?m)^[\w, ]*\bsounds\b[\w, ]*=[^=]", cell.source)
            play = "\ndisplay(*sounds.values())" if pair else "\nsound"
            if re.search(r"(?m)^choices\b", cell.source):  # one sound and figure per choice
                play = '\nfor choice in choices.values():\n    display(choice["sound"], choice["fig"])'

            cells.append(("code", cell.source + (play if cell.kind == "demo" else "")))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(cell.source, f"{path.name}, cell {cell.key or cell.title}", "exec"), ns)  # noqa: S102
            part = {"key": cell.key, "title": cell.title, "about": about, "code": code_block(cell.source)}
            if cell.kind == "demo" and "choices" in ns:
                part.update(choice_part(ns, about))
            elif cell.kind == "demo":
                snd = ns.pop("sounds") if "sounds" in ns else ns.pop("sound")
                ns.pop("sound", None)
                png, regions, size = encode_figure(ns.pop("fig"), ns.pop("playhead"))
                audio = (
                    {k: flac_bytes(v) for k, v in snd.items()} if isinstance(snd, dict) else flac_bytes(snd)
                )
                part.update(sound=snd, audio=audio, png=png, regions=regions, size=size)
                if "scene" in ns:  # one scene, or one per sound of a pair
                    scene = ns.pop("scene")
                    part["scene"] = (
                        {label: scene_json(s) for label, s in scene.items()}
                        if isinstance(scene, dict)
                        else scene_json(scene)
                    )
                if "live" in ns:
                    part["live"] = live_json(ns.pop("live"))
                if "lissajous" in ns:
                    part["lissajous"] = lissajous_json(ns.pop("lissajous"))
                if "reveal" in ns:
                    part["reveal"] = ns.pop("reveal")
            elif cell.kind == "figure":
                png, _, size = encode_figure(ns.pop("fig"), [])
                part.update(png=png, size=size)
                if "reveal" in ns:
                    part["reveal"] = ns.pop("reveal")
            else:
                printed = out.getvalue().rstrip()
                label = "Setup, the same on every page" if cell.kind == "setup" else "Code"
                code = f'<details class="code"><summary>{label}</summary>{part["code"]}</details>'
                part = code + (f'<pre class="out">{html.escape(printed)}</pre>' if printed else "")
                part = f'<div class="cell">{part}</div>'
            (sections[-1]["parts"] if sections else intro).append(part)
            about = ""
    finally:
        os.chdir(cwd)
    return {"title": title, "intro": intro, "sections": sections, "cells": cells}


def choice_part(ns: dict, about: str) -> dict:
    """A demo that offers several versions of one example, to be picked from a menu: the script
    leaves ``choices``, a dict by label of dicts with ``sound`` (or ``sounds``, several by label,
    with ``playhead`` then a dict by the same labels), ``fig``, ``playhead`` and
    optionally ``lissajous``, ``marked`` and ``resonance`` (by the same labels as ``sounds``, see
    resonance_json), or ``figs`` in place of ``fig``, a figure for each of ``sounds``, the page
    showing the one whose sound plays; and optionally ``score``, a dict with ``svg``, the
    path of a score engraved by tools/engrave_chorale.py, and ``timeline``, rows (time [s],
    beat) that tie the sound to the score's beats. A paragraph of the description that starts
    with a choice's label in bold ("**Just intonation.** ...") is shown only with that choice;
    the rest is shown with all of them. ``marked`` lists rows (beat, voices): the score colors
    those voices' notes sounding on that beat while that choice is shown, and ``menu``, if the script sets it, names the menu.
    ``chooser``, if the script sets it, replaces the menu with buttons and a vowel chart for
    choices labeled "row, vowel": ``rows`` maps each row to {vowel: (F1, F2)} [Hz], ``symbols``
    gives each vowel's IPA symbol, and ``words`` a word with that vowel."""
    choices = {}
    for label, choice in ns.pop("choices").items():
        pngs, sizes = None, None
        if "figs" in choice:  # a figure for each sound, the page showing the one that plays
            encoded = {k: encode_figure(f, choice["playhead"][k]) for k, f in choice["figs"].items()}
            pngs = {k: e[0] for k, e in encoded.items()}
            sizes = {k: e[2] for k, e in encoded.items()}
            regions = {k: e[1] for k, e in encoded.items()}
            png, size = next(iter(pngs.values())), next(iter(sizes.values()))
        else:
            png, regions, size = encode_figure(choice["fig"], choice["playhead"])
        # A choice has one sound, or several (``sounds``, by label) against one figure, as a pair has.
        snd = choice["sounds"] if "sounds" in choice else choice["sound"]
        choices[label] = {
            "sound": snd,
            "audio": {k: flac_bytes(v) for k, v in snd.items()} if isinstance(snd, dict) else flac_bytes(snd),
            "png": png,
            "pngs": pngs,
            "sizes": sizes,
            "regions": regions,
            "size": size,
            "lissajous": lissajous_json(choice["lissajous"]) if "lissajous" in choice else None,
            "marked": [[float(beat), list(voices)] for beat, voices in choice.get("marked", [])],
            "resonance": {k: resonance_json(v) for k, v in choice["resonance"].items()} if "resonance" in choice else None,
        }
    for name in ("sound", "sounds", "fig", "figs", "playhead", "lissajous", "resonance"):
        ns.pop(name, None)
    shared, own = [], {label: [] for label in choices}
    for block in re.findall(r"<p>.*?</p>|<ul>.*?</ul>|<div.*?</div>", about, flags=re.S):
        m = re.match(r"<p><strong>(.+?)\.</strong>", block)
        label = next((k for k in choices if m and m.group(1).lower() == k.lower()), None)
        (own[label] if label else shared).append(block)
    part = {
        "about": "".join(shared),
        "choices": choices,
        "menu": ns.pop("menu", "Version"),
        "choice_about": {k: "".join(v) for k, v in own.items()},
        "chooser": ns.pop("chooser", None),
    }
    if "score" in ns:
        score = ns.pop("score")
        svg = (ROOT / score["svg"]).read_text()
        timeline = [[round(float(t), 4), float(beat)] for t, beat in score["timeline"]]
        part["score"] = {"svg": svg, "timeline": timeline}
    return part


def notebook(name: str, title: str, cells: list[tuple[str, str]]) -> str:
    """A page as a Jupyter notebook: its prose and code in order, after a cell that installs sonore
    from the repository. Links between pages point to the published gallery."""

    def absolute(prose: str) -> str:
        prose = re.sub(r"\]\((?!https?:|#)([^)]+)\)", lambda m: f"]({SITE}{m.group(1)})", prose)
        return re.sub(r"\]\(#", f"]({SITE}{name}.html#", prose)

    intro = (
        f"This notebook is the gallery page [{title}]({SITE}{name}.html), cell for cell. Run it from top to "
        "bottom: the first cell installs sonore, and the recordings come from the sonore repository."
    )
    install = "%pip install --quiet git+https://github.com/choyun1/sonore"
    cells = [("markdown", intro), ("code", install)] + [
        (k, absolute(t) if k == "markdown" else t) for k, t in cells
    ]

    def lines(text: str) -> list[str]:
        return text.splitlines(keepends=True)

    nb = {
        "cells": [
            {"cell_type": k, "metadata": {}, "source": lines(t)}
            | ({"execution_count": None, "outputs": []} if k == "code" else {})
            for k, t in cells
        ],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------- page
CSS_PAGE = """
:root { --paper: #ECEFF1; --plate: #FFFFFF; --ink: #16202A; --muted: #566573; --accent: #235B7C;
  --rule: #CDD4DA; --head: #235B7C; --code: #F7F9FA; --string: #2F6B3A; --number: #8A4B12;
  --serif: "Spectral", Georgia, "Times New Roman", serif;
  --sans: "Atkinson Hyperlegible", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  box-sizing: border-box; padding-top: env(safe-area-inset-top, 0px); padding-bottom: env(safe-area-inset-bottom, 0px); }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --paper: #121A21; --ink: #E4E9ED;
  --muted: #9AA8B4; --accent: #7FB6D6; --rule: #2C3A46; --code: #0C1318; --string: #9CCB8E; --number: #E0A76B; } }
:root[data-theme="dark"] { --paper: #121A21; --ink: #E4E9ED; --muted: #9AA8B4; --accent: #7FB6D6; --rule: #2C3A46;
  --code: #0C1318; --string: #9CCB8E; --number: #E0A76B; }
*, *::before, *::after { box-sizing: inherit; }
html { scroll-padding-top: env(safe-area-inset-top, 0px); }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--serif); font-size: 1.0625rem; line-height: 1.6; }
header { max-width: 44rem; margin-bottom: 3.5rem; }
h1 { font-weight: 500; font-size: clamp(2.4rem, 5vw, 3.6rem); line-height: 1.05; letter-spacing: -0.015em; margin: 0 0 1.25rem; }
header p { margin: 0 0 0.9rem; }
header ul { margin: 0 0 0.9rem; padding-left: 1.25rem; }
header li { margin: 0 0 0.35rem; }
header .how { font-family: var(--sans); font-size: 0.95rem; color: var(--muted); line-height: 1.55; }
a { color: var(--accent); }
section { border-top: 1px solid var(--rule); padding-top: 2.25rem; margin-top: 3rem; }
h2 { font-weight: 500; font-size: 1.75rem; line-height: 1.2; margin: 0 0 0.5rem; }
.section-intro { max-width: 44rem; color: var(--muted); margin: 0 0 1rem; }
section > p, section > ul, section > .tex.display { max-width: 44rem; }
section > p, header > p { margin: 0 0 1rem; }
.sound, .still { display: grid; grid-template-columns: minmax(15rem, 19rem) minmax(0, 1fr); gap: 1.25rem 2rem; align-items: start; padding: 1.75rem 0; }
.sound > *, .still > * { min-width: 0; }
article + article, .cell + article, article + .cell { border-top: 1px dotted var(--rule); }
article.sound, article.still { scroll-margin-top: 1.5rem; }
article:target h3 { text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 4px; }
h3 { font-weight: 600; font-size: 1.25rem; line-height: 1.25; margin: 0 0 0.5rem; }
h3.sub { font-weight: 500; font-size: 1.45rem; margin: 2.5rem 0 0.5rem; }
.desc { margin: 0 0 1rem; }
.desc p { margin: 0 0 0.75rem; }
.headphones { font-family: var(--sans); font-size: 0.8rem; font-weight: 400; color: var(--muted); margin-left: 0.5rem;
  white-space: nowrap; cursor: help; }
audio { width: 100%; max-width: 19rem; display: block; }
.track { font-family: var(--sans); font-size: 0.9rem; font-weight: 700; margin: 0.9rem 0 0.3rem; }
.sound.pair { grid-template-columns: minmax(0, 1fr); }
.choice .choice-head, .choice .notation, .choice .controls { grid-column: 1 / -1; }
.choice .choice-head .desc { max-width: 42rem; margin: 0; }
.choice .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1.25rem; }
.choice .controls .choose { margin: 0; }
.choice .controls audio { flex: 1 1 18rem; max-width: 30rem; }
.notation { overflow-x: auto; }
.notation-plate { position: relative; min-width: 36rem; color: var(--ink); fill: currentColor; }
.notation-plate svg { display: block; width: 100%; height: auto; cursor: pointer; }
.notation-plate .note.marked { color: var(--mark, #B4412D); fill: var(--mark, #B4412D); }
.notation-head { position: absolute; width: 3px; margin-left: -1px; background: var(--accent); opacity: 0.45; border-radius: 2px;
  pointer-events: none; display: none; }
.choose { font-family: var(--sans); margin: 0 0 0.75rem; }
.choose label { font-weight: 700; margin-right: 0.4rem; }
.choose select { font: inherit; padding: 0.2rem 0.4rem; }
.pair .desc { max-width: 42rem; }
.players { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: 0 2rem; }
.scene { display: block; width: 100%; max-width: 19rem; aspect-ratio: 1; margin-top: 1rem; }
.live { display: block; width: 100%; max-width: 19rem; aspect-ratio: 0.95; margin-top: 1rem; }
.chooser { flex: 1 1 100%; display: flex; flex-wrap: wrap; gap: 0.5rem 1.5rem; align-items: center; margin: 0.5rem 0; }
.chooser > div:last-child { flex: 1 1 18rem; max-width: 25rem; }
.chooser .rows { display: flex; flex-direction: column; gap: 0.3rem; }
.chooser button { font: inherit; font-family: var(--sans); font-size: 0.9rem; padding: 0.25rem 0.8rem;
  border: 1px solid var(--muted); border-radius: 4px; background: none; color: var(--ink); cursor: pointer; }
.chooser button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: var(--bg, #fff); }
.vowel-chart { width: 100%; max-width: 25rem; height: auto; font-family: var(--sans); }
.vowel-chart .frame { fill: none; stroke: var(--muted); stroke-width: 0.5; }
.vowel-chart .tick, .vowel-chart .axis { fill: var(--muted); font-size: 9px; text-anchor: middle; }
.vowel-chart .vowel { cursor: pointer; transition: transform 0.3s; }
.vowel-chart .vowel circle { fill: var(--plate, #eef); stroke: var(--muted); }
.vowel-chart .vowel.on circle { fill: var(--accent); stroke: var(--accent); }
.vowel-chart .ipa { font-size: 15px; text-anchor: middle; fill: var(--ink); }
.vowel-chart .vowel.on .ipa { fill: var(--bg, #fff); }
.chooser .chosen { font-family: var(--sans); font-size: 0.9rem; color: var(--muted); margin: 0.2rem 0 0; }
.resonance { display: block; width: 100%; aspect-ratio: 3; margin: 0.5rem 0 1rem; }
.lissajous { display: block; width: 100%; max-width: 16rem; aspect-ratio: 1; margin-top: 1rem; }
audio:focus-visible, .plate:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
figure { margin: 0; }
.plate { position: relative; width: fit-content; max-width: 100%; background: var(--plate); border-radius: 2px; cursor: crosshair; }
.still .plate { cursor: auto; }
.plate img { display: block; max-width: 100%; height: auto; }
.heads { position: absolute; inset: 0; pointer-events: none; }
.head { position: absolute; width: 2px; margin-left: -1px; background: var(--head); box-shadow: 0 0 0 1px rgba(255,255,255,0.7); display: none; }
code { font-family: var(--mono); font-size: 0.86em; }
pre { font-family: var(--mono); font-size: 0.8rem; line-height: 1.5; background: var(--code); border: 1px solid var(--rule);
  border-radius: 3px; padding: 0.85rem 1rem; margin: 0; overflow-x: auto; }
pre code { font-size: inherit; }
pre.out { background: transparent; border-style: dashed; margin-top: 0.5rem; }
.table { overflow-x: auto; margin: 0 0 1.25rem; }
.table table { border-collapse: collapse; font-family: var(--sans); font-size: 0.9rem; font-variant-numeric: tabular-nums; }
.table th, .table td { padding: 0.3rem 0.75rem; border-bottom: 1px solid var(--rule); white-space: nowrap; }
.table th { font-weight: 600; border-bottom-color: var(--muted); }
.table .left { text-align: left; }
.table .right { text-align: right; }
.cell { padding: 1.25rem 0; }
details.code { grid-column: 1 / -1; }
details.reveal > summary { font-family: var(--sans); color: var(--accent); font-weight: 600; cursor: pointer; margin: 1rem 0; }
details.math { max-width: 44rem; border-left: 2px solid var(--rule); padding-left: 1rem; margin: 0 0 1rem; }
details.math > summary { margin: 0.5rem 0; }
aside.note { max-width: 42rem; border: 1px solid var(--rule); border-radius: 6px; padding: 0.25rem 1rem; margin: 1rem 0; background: rgba(127, 127, 127, 0.06); font-size: 0.95rem; }
aside.note .aside-title { font-family: var(--sans); font-weight: 600; color: var(--muted); margin: 0.6rem 0 0.2rem; }
details.code summary { font-family: var(--sans); font-size: 0.9rem; color: var(--muted); cursor: pointer; margin: 0 0 0.5rem; }
.hljs-keyword, .hljs-built_in, .hljs-literal { color: var(--accent); }
.hljs-string { color: var(--string); }
.hljs-number { color: var(--number); }
.hljs-comment { color: var(--muted); font-style: italic; }
.tex.display { display: block; margin: 1rem 0 1.25rem; overflow-x: auto; overflow-y: hidden; }
footer { margin-top: 4rem; font-family: var(--sans); font-size: 0.85rem; color: var(--muted); max-width: 40rem; }
@media (max-width: 54rem) { .sound, .still { grid-template-columns: minmax(0, 1fr); gap: 1rem; } audio { max-width: none; } }
"""

# The menus: the dropdowns at the top of the page and the sidebar of a wide screen, with the page's
# main column, whose width decides where the top menu sits. The front page (docs/index.html) uses
# them too, written there by docs/landing/build.py, so the menus stay in the same place from page to page.
MENU_CSS = """
main { width: 100%; max-width: 76rem; margin: 0 auto; padding: 3.5rem clamp(1rem, 4vw, 2.5rem) 5rem; }
nav.pages { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem 1.5rem; font-family: var(--sans); font-size: 0.95rem; margin: 0 0 2rem; }
nav.pages a { color: var(--accent); }
nav.pages a[aria-current] { color: var(--ink); font-weight: 700; text-decoration: none; }
nav.pages a.site-home { display: inline-flex; margin-right: -1.2rem; }
nav.pages .site-home .logo { width: 2.1rem; height: 2.1rem; margin: -0.5rem 0 -0.5rem -0.4rem; }
nav.pages details { position: relative; }
nav.pages summary { color: var(--accent); cursor: pointer; list-style: none; }
nav.pages summary::-webkit-details-marker { display: none; }
nav.pages summary::after { content: "\\25BE"; margin-left: 0.3rem; font-size: 0.8em; }
nav.pages details.here > summary { color: var(--ink); font-weight: 700; }
nav.pages details ul { position: absolute; z-index: 10; top: calc(100% + 0.4rem); left: 0; min-width: 15rem; margin: 0;
  padding: 0.4rem 0; list-style: none; background: var(--paper); border: 1px solid var(--rule); border-radius: 3px;
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12); }
nav.pages details li a { display: block; padding: 0.35rem 0.9rem; white-space: nowrap; }
/* With a mouse, the top menu's title, groups and pages light up under the pointer (Cho 2027-01-01).
   The padding is taken back by the margin, so the highlight does not move the menu. */
nav.pages > a.home, nav.pages summary { padding: 0.15rem 0.45rem; margin: -0.15rem -0.45rem; border-radius: 4px; }
@media (hover: hover) {
  nav.pages > a.home:hover, nav.pages summary:hover, nav.pages details li a:hover {
    background: var(--rule); color: var(--ink); text-decoration: none; }
}
.links { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1.25rem; font-family: var(--sans); }
.links a { display: inline-flex; align-items: center; gap: 0.45rem; }
.links svg { width: 1.15rem; height: 1.15rem; }
footer .counted { margin: 1rem 0 0; }
footer .links { margin-top: 1rem; font-size: 0.95rem; }
.side { display: none; }
@media (min-width: 75rem) {
  .layout { display: grid; grid-template-columns: 17rem minmax(0, 1fr); }
  .side { display: flex; flex-direction: column; position: sticky; top: 0; height: 100vh; overflow-y: auto;
    padding: 2.5rem 1.25rem 2rem 1.75rem; border-right: 1px solid var(--rule); font-family: var(--sans); font-size: 0.9rem; line-height: 1.4; }
  nav.pages > a.site-home, html:not(.side-closed) nav.pages > a.home, html:not(.side-closed) nav.pages details { display: none; }
  footer .links { display: none; }
  .side-repo { display: none; }
  .side-closed .side-repo { display: flex; justify-content: center; margin-top: auto; color: var(--muted); }
  .side-closed .side-repo:hover { color: var(--ink); }
  .side-body { flex: 1 0 auto; display: flex; flex-direction: column; }
  .side-foot { margin-top: auto; padding-top: 2rem; }
  .side-foot .links { flex-direction: column; align-items: flex-start; gap: 0.6rem; padding-top: 1rem;
    border-top: 1px solid var(--rule); }
  .side-closed .layout { grid-template-columns: 4.25rem minmax(0, 1fr); }
  .side { scrollbar-gutter: stable; }  /* room for a scrollbar always, so opening a list never rewraps the menu */
  /* A thin scroll bar in the page's own colors, whose moving part has rounded ends. Chrome and
     Safari draw it from the -webkit- rules; Chrome ignores those once the standard properties
     are set, so those go only to browsers without them (Firefox), which cannot round the ends. */
  .side::-webkit-scrollbar { width: 10px; }
  .side::-webkit-scrollbar-track { background: transparent; }
  .side::-webkit-scrollbar-thumb { background: var(--rule); border-radius: 5px; border: 2px solid transparent;
    background-clip: padding-box; }
  .side::-webkit-scrollbar-thumb:hover { background-color: var(--muted); }
  @supports not selector(::-webkit-scrollbar) { .side { scrollbar-width: thin; scrollbar-color: var(--rule) transparent; } }
  .side-closed .side { padding: 2.5rem 0 1.5rem; overflow: hidden; scrollbar-gutter: auto; }
  .side-closed .side .home, .side-closed .side-body { display: none; }
  .side-closed .side-top { flex-direction: column; align-items: center; gap: 1rem; }
  .side-closed .side .site-home .logo { width: 2.8rem; height: 2.8rem; margin: 0; }
  /* The fold button sits on the menu's right edge, halfway down the screen, and stays there as
     the page and the menu scroll (Cho 2027-01-01), open or folded. */
  .side-toggle { position: fixed; top: 50%; left: calc(17rem - 1rem); z-index: 30; transform: translateY(-50%);
    transition: left 0.25s ease; }
  .side-closed .side-toggle { left: calc(4.25rem - 1rem); }
  /* With the sidebar folded, the top menu stays in view while the page scrolls. */
  .side-closed nav.pages { position: sticky; top: 0; z-index: 20; background: var(--paper);
    padding: 0.9rem 0; margin-top: -0.9rem; border-bottom: 1px solid var(--rule); }
  html.side-closed { scroll-padding-top: 4rem; }
  .layout { transition: grid-template-columns 0.25s ease; }
  .side-opening .side .home-title, .side-opening .side-body { animation: side-in 0.25s ease both; }
  .side-closing .side .home-title, .side-closing .side-body { animation: side-in 0.15s ease reverse both; }
  .side-opening .side { overflow: hidden; }
  .side-opening .side-top, .side-opening .side-body { min-width: 13rem; }
}
@keyframes side-in { from { opacity: 0; transform: translateX(-0.75rem); } to { opacity: 1; transform: none; } }
.side .has-sections { display: flex; flex-wrap: wrap; align-items: baseline; }
.side .has-sections > a { flex: 1; }
.sections-toggle { flex: none; font: inherit; font-size: 0.8rem; line-height: 1; color: var(--muted); background: none;
  border: 0; padding: 0.2rem 0.3rem; cursor: pointer; }
.sections-toggle:hover { color: var(--ink); }
.sections-toggle::before { content: "\\25B8"; display: inline-block; transition: transform 0.15s; }
.sections-toggle[aria-expanded="true"]::before { transform: rotate(90deg); }
.side .sections { flex-basis: 100%; display: grid; grid-template-rows: 0fr; visibility: hidden;
  transition: grid-template-rows 0.2s ease, visibility 0.2s; }
.side .sections.open { grid-template-rows: 1fr; visibility: visible; }
.side .sections > div { overflow: hidden; min-height: 0; }
@media (prefers-reduced-motion: reduce) {
  .layout, .side .sections, .sections-toggle::before, .side-toggle { transition: none; }
  .side-opening .side .home-title, .side-opening .side-body, .side-closing .side .home-title, .side-closing .side-body { animation: none; }
}
.side a { text-decoration: none; }
.side a:hover { text-decoration: underline; }
.side a[aria-current="page"] { color: var(--ink); font-weight: 700; }
.side-top { display: flex; align-items: flex-start; justify-content: space-between; gap: 0.5rem; margin: 0 0 1.25rem; }
.side .home { font-family: var(--serif); font-size: 1.6rem; font-weight: 600; line-height: 1.1; color: var(--ink);
  letter-spacing: -0.01em; padding-bottom: 0.9rem; border-bottom: 2px solid var(--accent); }
.side .home:hover { color: var(--accent); text-decoration: none; }
.side .home-title { display: block; }
.side .site-home { display: block; width: fit-content; }
.side .site-home .logo { display: block; width: 2.6rem; height: 2.6rem; margin: -0.4rem 0 0.1rem -0.35rem; }
.side .home { display: block; }
.logo .logo-ink { stroke: var(--ink); } .logo .logo-accent { stroke: var(--accent); }
.side .home[aria-current] { font-weight: 600; }
/* An opaque button drawn in the page's ink, with a shadow, so it stands out over the menu's
   border and scroll bar in light and dark mode alike (Cho 2027-01-01). */
.side-toggle { flex: none; font: inherit; font-size: 1.15rem; line-height: 1; color: var(--ink); background: var(--paper);
  border: 1px solid var(--muted); border-radius: 4px; width: 2rem; height: 2rem; cursor: pointer;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3); }
.side-toggle:hover { color: var(--accent); border-color: var(--accent); }
.side .group { margin: 1.1rem 0 0; }
.side .group > summary { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted);
  cursor: pointer; list-style: none; padding: 0.2rem 0; margin: 0 0 0.3rem; }
.side .group > summary::-webkit-details-marker { display: none; }
.side .group > summary::before { content: "\\25B8"; display: inline-block; width: 1em; transition: transform 0.15s; }
.side .group[open] > summary::before { transform: rotate(90deg); }
.side .group > summary:hover { color: var(--ink); }
.side .group > ul { padding-left: 1em; }
.side ul { list-style: none; margin: 0; padding: 0; }
.side li a { display: block; padding: 0.2rem 0; }
.side ul ul { margin: 0.25rem 0 0.5rem 0.2rem; padding-left: 0.75rem; border-left: 2px solid var(--rule); }
.side ul ul a { color: var(--muted); font-size: 0.85rem; }
.side ul ul a:hover { color: var(--ink); }
/* The section being read (SIDE_JS): ink instead of gray, and the list's rule turns accent beside it.
   Not bold, which would widen the words and could rewrap the menu. */
.side ul ul a.reading { color: var(--ink); position: relative; }
.side ul ul a.reading::before { content: ""; position: absolute; left: calc(-0.75rem - 2px); top: 0.15rem; bottom: 0.15rem;
  width: 2px; background: var(--accent); }
"""

CSS = CSS_PAGE + MENU_CSS

JS = """
(() => {
  // One item per player. A demo with several sounds has a player for each, against one figure,
  // and each player's regions name the axes it plays along.
  // The playhead lines over a figure's time axes.
  function makeLines(el, regions) {
    const heads = el.querySelector(".heads");
    return regions.map((r) => {
      const d = document.createElement("div");
      d.className = "head";
      d.style.top = (r.top * 100) + "%";
      d.style.height = ((r.bottom - r.top) * 100) + "%";
      heads.appendChild(d);
      return d;
    });
  }
  const items = [...document.querySelectorAll(".sound")].flatMap((el) => [...el.querySelectorAll("audio")].map((audio, k) => {
    const regions = JSON.parse(audio.dataset.regions || el.dataset.regions);
    const lines = makeLines(el, regions);
    const extras = k === 0;  // a live image or Lissajous figure belongs to a demo with one sound
    // A pair shares one view from above, with a scene for each of its sounds.
    const sceneCanvas = el.querySelector(".scene");
    const scenes = sceneCanvas && sceneCanvas.dataset.scenes ? JSON.parse(sceneCanvas.dataset.scenes) : null;
    const scene = scenes ? JSON.parse(scenes[k]) : (extras && sceneCanvas ? JSON.parse(sceneCanvas.dataset.scene) : null);
    const canvas = scene ? sceneCanvas : null;
    const liveCanvas = extras && el.querySelector(".live");
    let live = null;
    if (liveCanvas) {
      live = JSON.parse(liveCanvas.dataset.live);
      live.bytes = Uint8Array.from(atob(live.data), (c) => c.charCodeAt(0));
      live.played = false;
    }
    const figureCanvas = extras && el.querySelector(".lissajous");
    const figure = figureCanvas ? JSON.parse(figureCanvas.dataset.lissajous) : null;
    const resonanceCanvas = el.querySelector(".resonance");
    return { el, audio, plate: el.querySelector(".plate"), regions, lines, canvas, scene,
      liveCanvas, live, figureCanvas, figure, resonanceCanvas, resonance: null };
  }));
  // A top-down view: the listener's head in the middle, nose up (the front), and each source on a
  // circle at its azimuth (clockwise from straight ahead) at the current time.
  function drawScene(item) {
    const c = item.canvas;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1, size = c.clientWidth;
    if (c.width !== Math.round(size * dpr)) { c.width = c.height = Math.round(size * dpr); }
    const g = c.getContext("2d"), css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--ink").trim(), muted = css.getPropertyValue("--muted").trim();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size, size);
    // Sources at 1 m unless the scene gives distances; the farthest one sets the scale.
    const farthest = Math.max(1, ...item.scene.flatMap((src) => src.r || [1]));
    const cx = size / 2, cy = size / 2, R = size * 0.38, unit = R / farthest, t = item.audio.currentTime;
    const head = Math.min(size * 0.07, unit * 0.12);
    g.strokeStyle = muted; g.lineWidth = 1; g.setLineDash([3, 4]);
    g.fillStyle = muted; g.font = "11px system-ui, sans-serif"; g.textAlign = "center";
    (farthest > 1.5 ? [1, Math.round(farthest)] : [1]).forEach((m) => {
      g.beginPath(); g.arc(cx, cy, unit * m, 0, 2 * Math.PI); g.stroke();
      g.fillText(`${m} m`, cx + unit * m * 0.72, cy + unit * m * 0.72 + 14);
    });
    g.setLineDash([]);
    g.strokeStyle = ink; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(cx - head * 0.45, cy - head * 0.9); g.lineTo(cx, cy - head * 1.45); g.lineTo(cx + head * 0.45, cy - head * 0.9); g.stroke();
    g.beginPath(); g.arc(cx, cy, head, 0, 2 * Math.PI); g.stroke();
    g.beginPath(); g.ellipse(cx - head, cy, head * 0.18, head * 0.4, 0, 0, 2 * Math.PI); g.stroke();
    g.beginPath(); g.ellipse(cx + head, cy, head * 0.18, head * 0.4, 0, 0, 2 * Math.PI); g.stroke();
    const at = (src, values, time) => {
      if (!src.t) return values[0];
      const k = Math.min(values.length - 1, Math.max(0, time / src.t)), i = Math.floor(k), f = k - i;
      return i + 1 < values.length ? values[i] * (1 - f) + values[i + 1] * f : values[i];
    };
    const xy = (az, r) => [cx + unit * r * Math.sin(az * Math.PI / 180), cy - unit * r * Math.cos(az * Math.PI / 180)];
    item.scene.forEach((src) => {
      const distances = src.r || src.az.map(() => 1);
      if (src.t) {  // the path it travels, faintly
        g.strokeStyle = src.color; g.globalAlpha = 0.25; g.lineWidth = 6; g.lineCap = "round"; g.lineJoin = "round";
        g.beginPath();
        src.az.forEach((az, i) => { const [x, y] = xy(az, distances[i]); i ? g.lineTo(x, y) : g.moveTo(x, y); });
        g.stroke();
        g.globalAlpha = 1;
      }
      const [x, y] = xy(at(src, src.az, t), at(src, distances, t));
      g.fillStyle = src.color; g.beginPath(); g.arc(x, y, size * 0.035, 0, 2 * Math.PI); g.fill();
      g.fillStyle = ink; g.fillText(src.label, x, y + size * 0.035 + 13);
    });
  }
  // One frame of a live image: cells on an even grid (the axes are log-spaced), round values
  // marked on each axis, and a color bar. Before the sound has played, the frame at live.start.
  function drawLive(item) {
    const c = item.liveCanvas;
    if (!c) return;
    const L = item.live, dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
    const g = c.getContext("2d"), css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--ink").trim(), muted = css.getPropertyValue("--muted").trim();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const t = L.played || item.audio.currentTime > 0 ? item.audio.currentTime : L.start;
    const n = L.bytes.length / (L.rows * L.cols), f = Math.min(n - 1, Math.max(0, Math.round(t / L.dt)));
    const left = 52, right = 40, top = 22, bottom = 34, w = W - left - right, h = H - top - bottom;
    const cw = w / L.cols, ch = h / L.rows, off = f * L.rows * L.cols;
    for (let r = 0; r < L.rows; r++) {
      for (let k = 0; k < L.cols; k++) {
        const v = L.bytes[off + r * L.cols + k];
        g.fillStyle = v === 255 ? "#bfbfbf" : L.colors[v];
        g.fillRect(left + k * cw, top + h - (r + 1) * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    g.fillStyle = ink; g.strokeStyle = muted; g.lineWidth = 1;
    g.font = "11px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "top";
    L.xticks.forEach(([p, s]) => { const x = left + (p + 0.5) * cw; g.fillText(s, x, top + h + 4); });
    g.fillText(L.xlabel, left + w / 2, top + h + 18);
    g.textAlign = "right"; g.textBaseline = "middle";
    L.yticks.forEach(([p, s]) => { const y = top + h - (p + 0.5) * ch; g.fillText(s, left - 4, y); });
    g.save(); g.translate(9, top + h / 2); g.rotate(-Math.PI / 2); g.textAlign = "center";
    g.fillText(L.ylabel, 0, 0); g.restore();
    g.textAlign = "left"; g.textBaseline = "top";
    g.fillText(L.title + " at " + (f * L.dt).toFixed(2) + " s", left, 4);
    const bx = left + w + 8, bw = 8;  // the color bar
    for (let i = 0; i < 255; i++) { g.fillStyle = L.colors[i]; g.fillRect(bx, top + h - (i + 1) * h / 255, bw, Math.ceil(h / 255)); }
    g.fillStyle = ink; g.textBaseline = "middle";
    g.fillText(L.range[1] + "", bx + bw + 2, top + 4); g.fillText(L.range[0] + "", bx + bw + 2, top + h - 4);
    g.fillText("dB", bx + bw + 2, top + h / 2);
  }
  // A Lissajous figure of the two notes sounding at the playhead, as two sine waves at their
  // fundamentals with phases counted from the notes' start: x the first, y the second, over a
  // short stretch. Before the sound has played, the notes at figure.start. For the first
  // tenth of a second of a note that follows another without a gap, the curve morphs from the
  // last note's figure to the new one, point by point, rather than jumping.
  function drawLissajous(item) {
    const c = item.figureCanvas;
    if (!c) return;
    const F = item.figure, dpr = window.devicePixelRatio || 1, size = c.clientWidth;
    if (c.width !== Math.round(size * dpr)) { c.width = c.height = Math.round(size * dpr); }
    const g = c.getContext("2d"), css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--ink").trim(), muted = css.getPropertyValue("--muted").trim();
    const accent = css.getPropertyValue("--accent").trim() || ink;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, size, size);
    const t = F.played || item.audio.currentTime > 0 ? item.audio.currentTime : F.start;
    const index = F.notes.findIndex((n) => t >= n[0] && t < n[1]), note = F.notes[index];
    const cx = size / 2, cy = size / 2 + 8, R = size * 0.4;
    g.strokeStyle = muted; g.lineWidth = 1; g.strokeRect(cx - R, cy - R, 2 * R, 2 * R);
    g.fillStyle = ink; g.font = "11px system-ui, sans-serif"; g.textAlign = "left"; g.textBaseline = "top";
    if (!note) { g.fillText(F.title, 2, 2); return; }
    const before = index > 0 && Math.abs(F.notes[index - 1][1] - note[0]) < 0.02 ? F.notes[index - 1] : null;
    const morph = 0.1, w = before ? Math.min(1, (t - note[0]) / morph) : 1, mix = w * w * (3 - 2 * w);
    const label = note[4], steps = 600;
    g.fillText(label || F.title, 2, 2);
    g.strokeStyle = accent; g.lineWidth = 1.5; g.beginPath();
    const at = (n, s) => { const tau = t - n[0] + s;
      return [Math.sin(2 * Math.PI * n[2] * tau), Math.sin(2 * Math.PI * n[3] * tau)]; };
    for (let i = 0; i <= steps; i++) {
      const s = (i / steps) * F.window, [xn, yn] = at(note, s);
      const [xb, yb] = mix < 1 ? at(before, s) : [xn, yn];
      const x = cx + R * (xb + mix * (xn - xb)), y = cy - R * (yb + mix * (yn - yb));
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
    g.fillStyle = muted; g.textAlign = "center"; g.textBaseline = "top";
    g.fillText(F.xlabel, cx, cy + R + 4);
    g.save(); g.translate(cx - R - 6, cy); g.rotate(-Math.PI / 2); g.textBaseline = "bottom";
    g.fillText(F.ylabel, 0, 0); g.restore();
  }
  // A score over a demo (see choice_article): the beat at the playhead comes from the timeline,
  // rows of (time, beat); the marker stands at the notes that start on the last beat passed and
  // moves on at an even pace toward the next, or toward the end of the line of music.
  function setupScore(item, figure) {
    const svg = figure.querySelector("svg[data-onsets]");
    const rows = JSON.parse(svg.dataset.onsets);
    const onsets = rows.map(([beat, ids], i) => {
      const before = new Set(i ? rows[i - 1][1] : []);
      const starting = ids.filter((id) => !before.has(id));
      return { beat, ids, starting: starting.length ? starting : ids };
    });
    item.score = { figure, svg, onsets, timeline: JSON.parse(figure.dataset.timeline),
      plate: figure.querySelector(".notation-plate"), head: figure.querySelector(".notation-head") };
    svg.addEventListener("click", (e) => {
      const at = nearestOnset(item.score, e.clientX, e.clientY);
      if (at === null) return;
      const row = item.score.timeline.find(([, beat]) => Math.abs(beat - at.beat) < 1e-6);
      if (row) { item.audio.currentTime = row[0]; item.audio.play(); }
    });
  }
  function noteBox(score, id) {
    const note = score.svg.getElementById ? score.svg.getElementById(id) : document.getElementById(id);
    const head = note && (note.querySelector(".notehead") || note);
    return head ? head.getBoundingClientRect() : null;
  }
  function systemOf(score, id) {
    const note = document.getElementById(id);
    return note ? note.closest(".system") : null;
  }
  function nearestOnset(score, x, y) {
    let best = null, distance = Infinity;
    score.onsets.forEach((o) => {
      const system = systemOf(score, o.starting[0]);
      const box = system && system.getBoundingClientRect(), head = noteBox(score, o.starting[0]);
      if (!box || !head || y < box.top - 10 || y > box.bottom + 10) return;
      const d = Math.abs(head.left + head.width / 2 - x);
      if (d < distance) { distance = d; best = o; }
    });
    return best;
  }
  // Color, on each marked beat, the notes that the marked voices are singing then.
  function markScore(score, marked) {
    const layers = JSON.parse(score.svg.dataset.voices || "{}");
    const where = (note) => {
      const layer = note.closest(".layer"), staff = note.closest(".staff");
      const staves = [...staff.parentNode.children].filter((e) => e.classList.contains("staff"));
      const own = [...staff.querySelectorAll(":scope > .layer")];
      return [staves.indexOf(staff), own.indexOf(layer)];
    };
    score.svg.querySelectorAll(".note.marked").forEach((n) => n.classList.remove("marked"));
    marked.forEach(([beat, voices]) => {
      const o = score.onsets.find((o) => Math.abs(o.beat - beat) < 1e-6);
      if (!o) return;
      const wanted = voices.map((v) => (layers[v] || []).join());
      o.ids.forEach((id) => {
        const n = document.getElementById(id);
        if (n && wanted.includes(where(n).join())) n.classList.add("marked");
      });
    });
  }
  function drawScore(item) {
    const S = item.score;
    if (!S) return;
    const t = item.audio.currentTime, T = S.timeline;
    if (!(t >= T[0][0] && t < T[T.length - 1][0]) || (item.audio.paused && t === 0)) { S.head.style.display = "none"; return; }
    let i = 0;
    while (i + 2 < T.length && T[i + 1][0] <= t) i++;
    const beat = T[i][1] + (t - T[i][0]) / (T[i + 1][0] - T[i][0]) * (T[i + 1][1] - T[i][1]);
    let k = 0;
    while (k + 1 < S.onsets.length && S.onsets[k + 1].beat <= beat + 1e-9) k++;
    const o = S.onsets[k], next = S.onsets[k + 1], plate = S.plate.getBoundingClientRect();
    const system = systemOf(S, o.starting[0]), here = noteBox(S, o.starting[0]);
    if (!system || !here) return;
    // The marker spans the system's staves, from the top line of the first to the bottom of the last.
    const staves = [...system.querySelectorAll(".staff")].map((st) => st.getBoundingClientRect());
    const top = Math.min(...staves.map((r) => r.top)), bottom = Math.max(...staves.map((r) => r.bottom));
    const line = { top, height: bottom - top, right: system.getBoundingClientRect().right };
    const sameLine = next && systemOf(S, next.starting[0]) === system;
    const x0 = here.left + here.width / 2, x1 = sameLine ? (() => { const b = noteBox(S, next.starting[0]); return b.left + b.width / 2; })() : line.right;
    const end = next ? next.beat : T[T.length - 1][1];
    const x = x0 + Math.min(1, Math.max(0, (beat - o.beat) / (end - o.beat))) * (x1 - x0);
    S.head.style.left = (x - plate.left) + "px";
    S.head.style.top = (line.top - plate.top) + "px";
    S.head.style.height = line.height + "px";
    S.head.style.display = "block";
  }
  // The harmonics as stems under the vocal tract's resonance curve at the current time: each
  // resonance a pole pair, each stem at the curve's level less 6 dB per octave (source and
  // radiation together), the first harmonic in red and the first resonance's peak dashed.
  function drawResonance(item) {
    const c = item.resonanceCanvas, R = item.resonance;
    if (!c || !R) return;
    if (active && active.el === item.el && active !== item) return;  // the sound playing draws
    const dpr = window.devicePixelRatio || 1, width = c.clientWidth, height = c.clientHeight;
    if (c.width !== Math.round(width * dpr)) { c.width = Math.round(width * dpr); c.height = Math.round(height * dpr); }
    const g = c.getContext("2d"), css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--ink").trim(), muted = css.getPropertyValue("--muted").trim();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, height);
    const t = item.audio.currentTime, k = t / R.step;
    const at = (v) => {
      if (!Array.isArray(v)) return v;
      const i = Math.min(v.length - 1, Math.max(0, Math.floor(k))), f = Math.min(1, Math.max(0, k - i));
      return i + 1 < v.length ? v[i] * (1 - f) + v[i + 1] * f : v[i];
    };
    const f0 = at(R.f0), poles = R.formants.map(([f, b]) => [at(f), at(b)]);
    const level = (freq) => poles.reduce((sum, [F, B]) => {
      // |H(f)| of one pole pair with unit gain at 0 Hz: (F^2 + (B/2)^2) / |(f - F + jB/2)(f + F + jB/2)|
      const num = F * F + B * B / 4, d1 = Math.hypot(freq - F, B / 2), d2 = Math.hypot(freq + F, B / 2);
      return sum + 20 * Math.log10(num / (d1 * d2));
    }, 0);
    const left = 44, right = 10, top = 22, bottom = 26, w = width - left - right, h = height - top - bottom;
    const x = (f) => left + (f / R.fmax) * w;
    // The source's harmonics fall about 6 dB per octave above the fundamental (after radiation
    // from the lips), so the spectrum that reaches a listener is the tract's curve tilted by that
    // fall. The stems end on this outline.
    const outline = (freq) => level(freq) - 6 * Math.log2(Math.max(freq, f0) / f0);
    const floor = 60, peak = Math.max(...Array.from({ length: 200 }, (_, i) => outline((i + 0.5) * R.fmax / 200)));
    const y = (db) => top + h * Math.min(1, Math.max(0, (peak + 3 - db) / floor));
    g.strokeStyle = muted; g.lineWidth = 1; g.strokeRect(left, top, w, h);
    g.fillStyle = muted; g.font = "11px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "top";
    const tick = R.fmax > 3000 ? 1000 : 500;
    for (let f = 0; f <= R.fmax; f += tick) g.fillText(f < 1000 ? String(f) : `${f / 1000} k`, x(f), top + h + 4);
    g.fillText("Frequency [Hz]", left + w / 2, top + h + 14);
    g.textAlign = "right"; g.textBaseline = "middle";
    for (let db = 0; db <= floor; db += 20) g.fillText(`−${db}`, left - 4, y(peak + 3 - db));
    g.save(); g.translate(10, top + h / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("dB", 0, 0); g.restore();
    g.strokeStyle = ink; g.lineWidth = 1.5; g.beginPath();
    for (let i = 0; i <= 300; i++) { const f = (i / 300) * R.fmax, py = y(outline(f)); i ? g.lineTo(x(f), py) : g.moveTo(x(f), py); }
    g.stroke();
    g.setLineDash([4, 4]); g.strokeStyle = muted;
    g.beginPath(); g.moveTo(x(poles[0][0]), top); g.lineTo(x(poles[0][0]), top + h); g.stroke(); g.setLineDash([]);
    // Every harmonic is labeled; when they crowd, all but H1 and H2 drop the "H" so the numbers fit.
    const spacing = x(f0) - x(0), short = spacing < 24;
    g.font = `${spacing < 16 ? 9 : 11}px system-ui, sans-serif`;
    for (let n = 1; n * f0 <= R.fmax; n++) {
      const f = n * f0, db = outline(f);
      g.strokeStyle = n === 1 ? "#d62728" : "#4477aa"; g.fillStyle = g.strokeStyle; g.lineWidth = n === 1 ? 2.5 : 1.5;
      g.beginPath(); g.moveTo(x(f), top + h); g.lineTo(x(f), y(db)); g.stroke();
      g.beginPath(); g.arc(x(f), y(db), 3, 0, 2 * Math.PI); g.fill();
      g.textAlign = "center"; g.textBaseline = "bottom";
      g.fillText(n <= 2 || !short ? `H${n}` : String(n), x(f), y(db) - 4);
    }
    g.font = "11px system-ui, sans-serif";
    g.fillStyle = muted; g.textAlign = "left"; g.textBaseline = "bottom";
    g.fillText(`F1 ${Math.round(poles[0][0])} Hz`, x(poles[0][0]) + 4, top + 14);
    g.fillStyle = ink; g.textAlign = "left"; g.textBaseline = "top";
    g.fillText(`${R.title}   pitch ${Math.round(f0)} Hz`, left, 4);
  }
  // A version with a figure for each sound shows the figure of the sound that plays.
  function showFigure(item) {
    const img = item.el.querySelector(".plate img");
    if (!img || !item.img || img.getAttribute("src") === item.img) return;
    img.src = item.img; img.width = item.size[0]; img.height = item.size[1];
  }
  function draw(item) {
    drawResonance(item);
    drawScene(item);
    drawLive(item);
    drawLissajous(item);
    drawScore(item);
    const t = item.audio.currentTime;
    item.regions.forEach((r, i) => {
      const line = item.lines[i];
      if (t < r.t0 || t > r.t1) { line.style.display = "none"; return; }
      line.style.left = ((r.x0 + (t - r.t0) / (r.t1 - r.t0) * (r.x1 - r.x0)) * 100) + "%";
      line.style.display = "block";
    });
  }
  let active = null;
  function loop() { if (!active) return; draw(active); if (!active.audio.paused) requestAnimationFrame(loop); }
  items.forEach((item) => {
    drawScene(item);
    if (item.liveCanvas) {
      drawLive(item);
      new ResizeObserver(() => drawLive(item)).observe(item.liveCanvas);
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawLive(item));
    }
    if (item.figureCanvas) {
      drawLissajous(item);
      new ResizeObserver(() => drawLissajous(item)).observe(item.figureCanvas);
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawLissajous(item));
    }
    if (item.canvas) {
      new ResizeObserver(() => drawScene(item)).observe(item.canvas);
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawScene(item));
    }
    item.audio.addEventListener("play", () => {
      items.forEach((o) => { if (o !== item && !o.audio.paused) o.audio.pause(); });
      items.forEach((o) => { if (o !== item && o.el === item.el) o.lines.forEach((l) => (l.style.display = "none")); });
      if (item.live) item.live.played = true;
      if (item.figure) item.figure.played = true;
      active = item; showFigure(item); requestAnimationFrame(loop);
    });
    item.audio.addEventListener("seeked", () => draw(item));
    item.audio.addEventListener("ended", () => item.lines.forEach((l) => (l.style.display = "none")));
  });
  // A demo with a menu of versions: choosing one swaps the sound, figure, playhead regions,
  // Lissajous notes, description and colored chords, and keeps the place in the music.
  document.querySelectorAll(".sound.choice").forEach((el) => {
    // A version may have several sounds, a player each (as a pair has); each player swaps to the
    // chosen version's sound of the same place in the list.
    const own = items.filter((o) => o.el === el), item = own[0], choices = JSON.parse(el.dataset.choices);
    const select = el.querySelector("select"), img = el.querySelector(".plate img");
    const notation = el.querySelector(".notation");
    if (notation) setupScore(item, notation);
    const show = (label) => {
      const c = choices[label];
      img.src = c.img; img.width = c.size[0]; img.height = c.size[1];
      own.forEach((o, k) => {
        const track = c.tracks[k], playing = !o.audio.paused, t = o.audio.currentTime;
        o.audio.pause();
        if (!o.audio.src.endsWith(track.audio)) {
          o.audio.src = track.audio;
          o.audio.addEventListener("loadedmetadata", () => {
            if (o.audio.currentTime === 0) o.audio.currentTime = t;  // unless the reader moved it meanwhile
            if (playing) o.audio.play();
          }, { once: true });
        }
        o.lines.forEach((l) => l.remove());
        o.regions = track.regions; o.lines = makeLines(el, track.regions); o.resonance = track.resonance || null;
        o.img = track.img || null; o.size = track.size || null;
        // Versions may name their players differently, so each player's label follows the version.
        const name = o.audio.parentElement.querySelector(".track");
        if (name && track.label) name.textContent = track.label;
      });
      if (item.figure && c.lissajous) { const played = item.figure.played; item.figure = JSON.parse(c.lissajous); item.figure.played = played; }
      el.querySelectorAll(".choice-desc").forEach((d) => { d.hidden = d.dataset.choice !== label; });
      if (item.score) markScore(item.score, c.marked);
      own.forEach(draw);
      const shown = active && active.el === el ? active : item;
      if (shown.img) showFigure(shown);
      drawResonance(shown);
    };
    select.addEventListener("change", () => show(select.value));
    show(select.value);
    // A chooser (voice buttons and a vowel chart) picks the version in place of the menu.
    const chooser = el.querySelector(".chooser");
    if (chooser) {
      let [row, col] = select.value.split(", ");
      const pick = () => {
        select.value = `${row}, ${col}`; show(select.value);
        chooser.querySelectorAll("[data-row]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.row === row)));
        chooser.querySelectorAll(".vowel").forEach((v) => {
          const [x, y] = JSON.parse(v.dataset.pos)[row];
          v.setAttribute("transform", `translate(${x} ${y})`);
          v.classList.toggle("on", v.dataset.col === col); v.setAttribute("aria-pressed", String(v.dataset.col === col));
        });
        const chosen = chooser.querySelector(".chosen");
        if (chosen) chosen.textContent = `${chooser.querySelector(`[data-row="${row}"]`).textContent}, ${JSON.parse(chosen.dataset.words)[col]}`;
      };
      chooser.querySelectorAll("[data-row]").forEach((b) => b.addEventListener("click", () => { row = b.dataset.row; pick(); }));
      chooser.querySelectorAll(".vowel").forEach((v) => {
        const go = () => { col = v.dataset.col; pick(); };
        v.addEventListener("click", go);
        v.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      });
      pick();
    }
    if (notation) new ResizeObserver(() => drawScore(item)).observe(notation);
  });
  // Clicking a time axis plays from there the sound that axis belongs to; Enter or space plays or
  // pauses the sound last played (the first one at the start).
  [...new Set(items.map((item) => item.el))].forEach((el) => {
    const own = items.filter((o) => o.el === el), item = own[0];
    const last = () => own.find((o) => o === active) || own[0];
    item.plate.tabIndex = 0;
    item.plate.setAttribute("role", "button");
    item.plate.setAttribute("aria-label", "Play or pause; click a time axis to play from that point");
    item.plate.addEventListener("click", (e) => {
      const box = item.plate.getBoundingClientRect();
      const fx = (e.clientX - box.left) / box.width, fy = (e.clientY - box.top) / box.height;
      // Where each sound has its own figure, the axes belong to the figure on show: the last played.
      const order = last().img ? [last(), ...own.filter((o) => o !== last())] : own;
      for (const o of order) {
        const r = o.regions.find((r) => fx >= r.x0 && fx <= r.x1 && fy >= r.top && fy <= r.bottom);
        if (r) { o.audio.currentTime = Math.max(0, r.t0 + (fx - r.x0) / (r.t1 - r.t0) * (r.t1 - r.t0)); o.audio.play(); break; }
      }
    });
    item.plate.addEventListener("keydown", (e) => {
      const o = last();
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); o.audio.paused ? o.audio.play() : o.audio.pause(); }
    });
  });
})();
"""

# TeX and code highlighting are drawn in the browser; without scripts the TeX source and plain code show.
# The files come from public CDNs, pinned to exact versions. Each tag carries the file's hash
# (subresource integrity), so a browser refuses a file that the CDN changes. The hashes were
# computed from the files the CDNs served on 2026-12-30; highlight.js's matches the one cdnjs
# publishes. A version change needs new hashes:
#   curl -sL URL | openssl dgst -sha384 -binary | openssl base64 -A
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/"
KATEX_CSS_SRI = "sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+"
KATEX_JS_SRI = "sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg"
HLJS = "https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/"
HLJS_SRI = "sha384-F/bZzf7p3Joyp5psL90p/p89AZJsndkSoGwRpXcZhleCWhd8SnRuoYo4d0yirjJp"
EXAMPLE_HEAD = f"""<link rel="stylesheet" href="{KATEX}katex.min.css" integrity="{KATEX_CSS_SRI}" crossorigin="anonymous">
<script>function renderTex() {{ document.querySelectorAll(".tex").forEach((el) => katex.render(el.textContent, el,
  {{ displayMode: el.classList.contains("display"), throwOnError: false }})); }}</script>
<script defer src="{KATEX}katex.min.js" integrity="{KATEX_JS_SRI}" crossorigin="anonymous" onload="renderTex()"></script>
<script defer src="{HLJS}highlight.min.js" integrity="{HLJS_SRI}" crossorigin="anonymous" onload="hljs.highlightAll()"></script>"""

TITLES = {
    "index.html": "Listening gallery",
    "classic.html": "Tones and noises",
    "irn.html": "Iterated rippled noise",
    "ripples.html": "Spectrotemporal ripples",
    "streams.html": "Streams: reproducing Bregman & Ahad",
    "fusion.html": "Fusion: reproducing Bregman & Ahad",
    "continuity.html": "Continuity and capture: reproducing Bregman & Ahad",
    "complexpitch.html": "Pitch of complex tones: reproducing Houtsma, Rossing & Wagenaars",
    "masking.html": "Levels and masking: reproducing Houtsma, Rossing & Wagenaars",
    "twoears.html": "Two ears: reproducing Houtsma, Rossing & Wagenaars and Bregman & Ahad",
    "scales.html": "Scales and tuning: reproducing Houtsma, Rossing & Wagenaars",
    "binaural.html": "Binaural cues",
    "textures.html": "Sound textures",
    "events.html": "Events and pops",
    "quilts.html": "Sound quilts",
    "speech.html": "Seeing speech",
    "resynthesis.html": "Analysis and resynthesis",
    "modspectrogram.html": "Modulation spectrogram",
    "modtargets.html": "Hearing a modulation spectrum",
    "../live/": "Live, on your microphone",  # docs/live/, written by hand (docs/design/live-page.md)
    "pv.html": "Phase vocoder",
    "algebra.html": "The algebra of sounds",
    "whatisavoice.html": "What is a voice",
    "sourcefilter.html": "The source-filter model",
    "richer.html": "A richer source-filter model",
    "voice.html": "Rebuilding and changing a voice",
    "vocoder.html": "Hearing through a vocoder",
    "reverb.html": "Rooms",
    "moving.html": "Moving talkers",
    "cocktail.html": 'A "cocktail party"',
    "timbre.html": "Timbre",
    "singing.html": "The singing voice",
    "temperament.html": "Tuning and temperament",
    "chroma.html": "Pitch class and height",
    "organ.html": "The pipe organ",
}

# The topic pages in groups, for the index and the menus at the top of every page. A page's
# script is docs/gallery/<folder>/<name>.py, in whichever folder it sits (script_path).
# Groups and the pages within them run from simple to elaborate: sounds made from parameters
# alone; seeing a sound in time and frequency, changing it there, then its envelopes and their
# modulation; textures, summarized by statistics of those envelopes; voices, from the two
# talkers every speech page uses to a voice rebuilt and changed; then spatial hearing and music.
# Each idea is taught on one page and linked from the others.
TOPICS = [
    (
        "Synthetic sounds",
        [
            (
                "classic.html",
                "speech-shaped noise, beats and roughness, tone sequences, band-limited waveforms.",
            ),
            ("irn.html", "a pitch made from noise and a delay."),
            ("ripples.html", "sounds defined by a moving pattern of modulation."),
        ],
    ),
    (
        "Classic demonstrations",
        [
            (
                "streams.html",
                "sonore's reproductions of Bregman & Ahad's demonstrations of streaming: speed,"
                " frequency, timbre, competition and place.",
            ),
            (
                "fusion.html",
                "sonore's reproductions of the demonstrations of fusion: harmonics heard as one tone or"
                " apart, by mistuning, common motion, onsets, and masking undone by grouping.",
            ),
            (
                "continuity.html",
                "sonore's reproductions of the old-plus-new demonstrations: tones captured out of a"
                " mixture, sounds heard continuing through noise, and the residuals left over.",
            ),
            (
                "complexpitch.html",
                "sonore's reproductions of the ASA pitch demonstrations: the missing fundamental, shifted"
                " partials, melodies of virtual pitch, repetition pitch, beats and combination tones.",
            ),
            (
                "masking.html",
                "sonore's reproductions of the ASA demonstrations of level and masking: decibel steps,"
                " critical bands, masking in time and frequency, and distortion.",
            ),
            (
                "twoears.html",
                "sonore's reproductions of demonstrations of hearing with two ears: lateralization by"
                " time and level, masking level differences, the octave illusion, and fusion by"
                " correlation.",
            ),
            (
                "scales.html",
                "sonore's reproductions of the ASA demonstrations of musical scales: a melody a semitone"
                " away from its bass, and scales with equal ratios and with equal differences.",
            ),
        ],
    ),
    (
        "Seeing and changing sound",
        [
            (
                "speech.html",
                "a short course in time-frequency analysis on one sentence, read by both talkers.",
            ),
            (
                "resynthesis.html",
                "a filterbank that reconstructs exactly, why nothing is lost, a constant-Q transform with"
                " about two numbers per sample, and spectrogram masking.",
            ),
            ("pv.html", "how it works, and duration, pitch and partials changed independently."),
            ("vocoder.html", "a simulation of cochlear-implant hearing."),
            ("modspectrogram.html", "how fast and how deeply each band's envelope moves, moment by moment."),
            (
                "modtargets.html",
                "sounds made from a modulation spectrum: measured, edited, drawn, random spectrograms, or"
                " traded between sounds.",
            ),
            (
                "../live/",
                "sonore's streams on your microphone, in the browser: a cochleagram and an F0 track as you"
                " sing or speak.",
            ),
            (
                "algebra.html",
                "which rules of arithmetic mixing, level changes, products, convolution, and shifts in time"
                " and frequency follow.",
            ),
        ],
    ),
    (
        "Sound textures",
        [
            ("textures.html", "recordings and their syntheses from statistics."),
            ("events.html", "one event copied into a texture, and the power law of a fire's pops."),
            (
                "quilts.html",
                "recordings cut into segments and put back in a new order: speech, and a texture.",
            ),
        ],
    ),
    (
        "Voices",
        [
            (
                "whatisavoice.html",
                "what a voice is made of, how voices differ, and the male and the female talker every speech"
                " page uses, measured once.",
            ),
            (
                "sourcefilter.html",
                "a voice built from a source and a filter by rule, each measured back from a recording"
                " (pitch, formants, envelope), and the voice put back together.",
            ),
            (
                "richer.html",
                "an envelope measured to the pitch period, a source that is partly noise, the phases,"
                " and the voice put back together from all three.",
            ),
            (
                "voice.html",
                "a voice rebuilt from its pitch track, envelope and aperiodicity, then changed: pitch,"
                " formants, range, another talker.",
            ),
        ],
    ),
    (
        "Spatial hearing",
        [
            (
                "binaural.html",
                "differences between the ears (timing, binaural beats, correlation that changes), and up"
                " and down, where they hardly change.",
            ),
            (
                "reverb.html",
                "distance, rooms built from the statistics of real ones, and rooms that break them.",
            ),
            (
                "moving.html",
                "talkers rendered through measured HRIRs: moving, among maskers of either sex, walking in.",
            ),
            ("cocktail.html", "two to six talkers walking around the listener for 20 to 30 s."),
        ],
    ),
    (
        "Music",
        [
            ("timbre.html", "attack time, brightness and spectral flux, heard and measured."),
            (
                "singing.html",
                "vowels on high notes, turning over, the singer's formant, vibrato, and breathy to pressed voice.",
            ),
            (
                "temperament.html",
                "just intonation, equal temperament and others, heard and drawn as Lissajous figures.",
            ),
            ("chroma.html", "a constant-Q filter bank, chroma, Shepard tones and the Risset glide."),
            ("organ.html", "organ stops as additive synthesis (a template, sounds to come)."),
        ],
    ),
]

# sonore's own mark (docs/logo/make_logo.py draws it), inline in the sidebar so it takes the
# page's ink and accent colors rather than the browser's light or dark setting.
LOGO_MARK = re.sub(
    r"<title>.*?</title>|<style>.*?</style>",
    "",
    (HERE.parent / "logo" / "sonore-mark.svg").read_text().strip(),
)
LOGO_MARK = LOGO_MARK.replace('role="img" aria-label="sonore"', 'class="logo" aria-hidden="true"')

# GitHub's mark (Octicons, MIT license), so the repository link reads as a link out, not a page.
GITHUB_MARK = (
    '<svg viewBox="0 0 16 16" width="22" height="22" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 '
    "0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23"
    "-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78"
    "-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 "
    "1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29"
    '.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>'
)

# One menu open at a time; a click elsewhere or Escape closes it. With a mouse, a menu also
# opens on hover and closes shortly after the pointer leaves; a click on its name then keeps it
# open rather than closing it. Touch screens open menus with a tap.
NAV_JS = """(() => { const menus = [...document.querySelectorAll("nav.pages details")];
  menus.forEach((m) => m.addEventListener("toggle", () => { if (m.open) menus.forEach((o) => { if (o !== m) o.open = false; }); }));
  document.addEventListener("click", (e) => menus.forEach((m) => { if (!m.contains(e.target)) m.open = false; }));
  if (matchMedia("(hover: hover)").matches) menus.forEach((m) => { let t;
    m.addEventListener("mouseenter", () => { clearTimeout(t); m.open = true; });
    m.addEventListener("mouseleave", () => { t = setTimeout(() => { m.open = false; }, 200); });
    m.querySelector("summary").addEventListener("click", (e) => { if (e.detail && m.open) e.preventDefault(); }); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") menus.forEach((m) => { if (m.open) { m.open = false; m.querySelector("summary").focus(); } }); });
})();"""


# One sound at a time, on every page of the site: starting any <audio> or <video> pauses the
# others, where they are, so two sounds never play over each other by accident. "play" events do
# not bubble, so the listener catches them on the way down; it also covers players added later,
# such as the front page's live cell output. The gallery's own player script also pauses the
# other sounds of its figures; this rule covers every other player. It runs in <head>, before
# any sound can start. The front page (docs/index.html) carries it too, written there by
# docs/landing/build.py.
ONE_SOUND_JS = (
    'document.addEventListener("play", (event) => { document.querySelectorAll("audio, video").forEach((other) => '
    "{ if (other !== event.target && !other.paused) other.pause(); }); }, true);"
)

# The sidebar folds to a narrow strip, with a short slide and fade either way, and each of
# its groups slides shut on its own, as does the list of the current page's sections, which starts
# open so the page's contents show at a glance (Cho 2027-01-01, reversing the folded start of 2026-10-11).
# Only the sidebar's folding is remembered in the browser between pages. The group holding the page being read always
# starts open. While the sidebar is folded, the menus at the top of the page come back.
# SIDE_HEAD_JS runs in <head>, so a folded sidebar does not flash open as the page loads.
SIDE_HEAD_JS = (
    'try { if (localStorage.getItem("sonore-side") === "closed") '
    'document.documentElement.classList.add("side-closed"); } catch (e) {}'
)
SIDE_JS = """(() => { const root = document.documentElement, side = document.currentScript.parentElement;
  const toggle = side.querySelector(".side-toggle"), groups = [...side.querySelectorAll("details.group")];
  const save = (key, value) => { try { localStorage.setItem(key, value); } catch (e) {} };
  const show = (closed) => { root.classList.toggle("side-closed", closed); toggle.setAttribute("aria-expanded", String(!closed));
    const label = closed ? "Show the menu" : "Hide the menu"; toggle.setAttribute("aria-label", label); toggle.title = label;
    toggle.innerHTML = closed ? "&raquo;" : "&laquo;"; };
  show(root.classList.contains("side-closed"));
  // The menu scrolls itself, not the page, so the current page's title sits at its top and the
  // page's sections below it are in view; a long menu would otherwise leave them below the
  // screen (Cho 2027-01-01). This runs as the sidebar is parsed, before the first paint, and
  // again when the folded sidebar opens. The order of the pages is unchanged.
  const toCurrent = () => { const here = side.querySelector(".side-body a[aria-current='page']");
    if (!here || root.classList.contains("side-closed")) return;
    side.scrollTop += here.getBoundingClientRect().top - side.getBoundingClientRect().top - 16; };
  toCurrent();
  // Opening widens the strip as the menu slides in; closing fades the menu out, then narrows the strip.
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const after = (ms, then) => (still ? then() : setTimeout(then, ms));
  toggle.addEventListener("click", () => { const closed = !root.classList.contains("side-closed");
    save("sonore-side", closed ? "closed" : "open");
    if (closed) { root.classList.add("side-closing");
      after(150, () => { root.classList.remove("side-closing"); show(true); }); }
    else { show(false); toCurrent(); root.classList.add("side-opening"); after(250, () => root.classList.remove("side-opening")); } });
  // The page's own sections fold under its title, open on every page load.
  const sectionsToggle = side.querySelector(".sections-toggle"), sections = side.querySelector(".sections");
  if (sectionsToggle) { const showSections = (open) => { sections.classList.toggle("open", open);
      sectionsToggle.setAttribute("aria-expanded", String(open));
      const label = open ? "Hide this page's sections" : "Show this page's sections";
      sectionsToggle.setAttribute("aria-label", label); sectionsToggle.title = label; };
    showSections(true);
    // Going back to a page can restore it as it was left; open its sections then too.
    addEventListener("pageshow", (event) => { if (event.persisted) showSections(true); });
    sectionsToggle.addEventListener("click", () => showSections(!sections.classList.contains("open"))); }
  // The section being read is marked in the menu (Cho 2027-01-01): the last one whose heading has
  // reached the top quarter of the screen, or the last section once the page is scrolled to its end.
  // If the marked link is out of view in a long menu, the menu scrolls to it, but not within two
  // seconds of the reader scrolling the menu themselves, so it never pulls the menu from under them.
  // The menu comes before the page's text, so the headings are looked up once the page is parsed.
  const sectionLinks = [...side.querySelectorAll(".sections a[href^='#']")];
  const spy = () => { const headings = sectionLinks.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  if (!sectionLinks.length || !headings.every(Boolean)) return;
    let marked = null, pending = false, readerScrolled = 0, ours = false;
    ["wheel", "touchmove", "keydown", "pointerdown"].forEach((type) =>
      side.addEventListener(type, () => { readerScrolled = Date.now(); }, { passive: true }));
    side.addEventListener("scroll", () => { if (ours) ours = false; else readerScrolled = Date.now(); }, { passive: true });
    const follow = (link) => {
      if (root.classList.contains("side-closed") || Date.now() - readerScrolled < 2000) return;
      const box = side.getBoundingClientRect(), at = link.getBoundingClientRect();
      const shift = at.top < box.top + 16 ? at.top - box.top - 16 : at.bottom > box.bottom - 16 ? at.bottom - box.bottom + 16 : 0;
      if (shift) { ours = true; side.scrollTop += shift; } };
    const mark = () => { pending = false;
      const line = innerHeight / 4, end = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
      let k = -1;
      headings.forEach((h, i) => { if (h.getBoundingClientRect().top <= line) k = i; });
      if (end) k = headings.length - 1;
      const link = k >= 0 ? sectionLinks[k] : null;
      if (link === marked) return;
      if (marked) { marked.classList.remove("reading"); marked.removeAttribute("aria-current"); }
      marked = link;
      if (link) { link.classList.add("reading"); link.setAttribute("aria-current", "location"); follow(link); } };
    const soon = () => { if (!pending) { pending = true; requestAnimationFrame(mark); } };
    addEventListener("scroll", soon, { passive: true }); addEventListener("resize", soon); mark(); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", spy); else spy();
  // Only the group of the page being read starts open; groups opened on another page do not stay open.
  addEventListener("pageshow", (event) => { if (event.persisted)
    groups.forEach((group) => { group.open = group.classList.contains("here"); }); });
  groups.forEach((group) => {
    // A group's pages slide open and shut rather than appearing at once.
    const list = group.querySelector("ul"); let running = null;
    group.querySelector("summary").addEventListener("click", (event) => { if (still) return;
      event.preventDefault(); const opening = running ? !running.opening : !group.open;
      if (running) running.cancel(); if (opening) group.open = true;
      const full = list.scrollHeight + "px";
      running = list.animate(opening ? [{ height: "0px", opacity: 0 }, { height: full, opacity: 1 }]
        : [{ height: full, opacity: 1 }, { height: "0px", opacity: 0 }], { duration: 200, easing: "ease" });
      running.opening = opening; list.style.overflow = "hidden";
      running.onfinish = () => { running = null; list.style.overflow = ""; if (!opening) group.open = false; };
      running.oncancel = () => { list.style.overflow = ""; }; }); });
})();"""


def at(base: str, href: str) -> str:
    """A gallery link as written on a page in another folder: base is the path from that page to the
    gallery, such as "gallery/" on the front page, or "" on the gallery's own pages."""
    if not base:
        return href
    return posixpath.normpath(base + href) + ("/" if href.endswith("/") else "")


def nav(current: str | None, base: str = "") -> str:
    """The menus along the top: sonore's logo, which leads to the site's front page, the gallery's title,
    then one dropdown per group. A wide screen shows none of them while the sidebar is open, and the
    title and menus while it is folded (the folded strip keeps the logo); a narrow one has no sidebar."""

    def link(href: str) -> str:
        here = ' aria-current="page"' if href == current else ""
        return f'<a href="{at(base, href)}"{here}>{TITLES[href]}</a>'

    here = ' aria-current="page"' if current == "index.html" else ""
    parts = [
        site_home(base),
        f'<a class="home" href="{at(base, "index.html")}"{here}>{TITLES["index.html"]}</a>',
    ]
    for group, pages in TOPICS:
        hrefs = [href for href, _ in pages]
        here = ' class="here"' if current in hrefs else ""
        items = "".join(f"<li>{link(href)}</li>" for href in hrefs)
        parts.append(f"<details{here}><summary>{html.escape(group)}</summary><ul>{items}</ul></details>")
    return f'<nav class="pages" aria-label="Gallery pages">{"".join(parts)}<script>{NAV_JS}</script></nav>'


SITE_HOME = "../"  # the site's front page, docs/index.html, from the gallery folder


def site_home(base: str = "") -> str:
    """sonore's logo as a link to the site's front page, as on most sites. Its label names where it goes,
    since the gallery's title beside it leads somewhere else, to the gallery's index."""
    return (
        f'<a class="site-home" href="{at(base, SITE_HOME)}" title="sonore home page" '
        f'aria-label="sonore home page">{LOGO_MARK}</a>'
    )


def links(base: str = "", home: bool = True) -> str:
    """The links out of the gallery: the site's front page (left out on the front page itself), GitHub,
    and the API reference. They sit at the foot of the sidebar, and in the page footer on narrow
    screens, which have no sidebar. The front page link is written out as well as being the logo, so a
    reader who does not think to click the logo still finds it."""
    front = f'<a class="front" href="{at(base, SITE_HOME)}">sonore home page</a>' if home else ""
    return (
        f'<div class="links">{front}<a class="repo" href="https://github.com/choyun1/sonore">{GITHUB_MARK}GitHub</a>'
        f'<a class="ref" href="{at(base, "../api/")}">API reference</a></div>'
    )


def sidebar(current: str | None, sections_html: str, base: str = "") -> str:
    """The menu down the left of a wide screen: every page by group, and under the page
    being read, its sections. The menu and each group fold away (SIDE_JS). Narrow screens keep only the menus at the top.
    The front page passes no current page, since it is not a gallery page, and the path to the gallery as base;
    its sidebar then leaves out the link to itself."""

    def link(href: str) -> str:
        here = ' aria-current="page"' if href == current else ""
        item = f'<a href="{at(base, href)}"{here}>{TITLES[href]}</a>'
        if href == current:
            sections = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', sections_html)
            if sections:
                item += (
                    '<button class="sections-toggle" type="button" aria-expanded="true" '
                    'aria-label="Hide this page\'s sections" title="Hide this page\'s sections"></button>'
                    '<div class="sections open"><div><ul>'
                    + "".join(f'<li><a href="#{slug}">{title}</a></li>' for slug, title in sections)
                    + "</ul></div></div>"
                )
                return f'<li class="has-sections">{item}</li>'
        return f"<li>{item}</li>"

    here = ' aria-current="page"' if current == "index.html" else ""
    top = (
        f'<div class="side-top"><div class="side-brand">{site_home(base)}'
        f'<a class="home" href="{at(base, "index.html")}"{here}><span class="home-title">{TITLES["index.html"]}</span></a></div>'
        '<button class="side-toggle" type="button" aria-expanded="true" aria-label="Hide the menu" '
        'title="Hide the menu">&laquo;</button></div>'
    )
    groups = []
    for group, pages in TOPICS:
        is_current_group = current in [href for href, _ in pages]
        css_class = "group here" if is_current_group else "group"
        is_open = " open" if is_current_group else ""
        groups.append(
            f'<details class="{css_class}"{is_open}><summary>{html.escape(group)}</summary>'
            f"<ul>{''.join(link(href) for href, _ in pages)}</ul></details>"
        )
    body = f'<div class="side-body">{"".join(groups)}<div class="side-foot">{links(base, home=current is not None)}</div></div>'
    repo = (  # the folded strip keeps only the GitHub mark, at its foot
        f'<a class="side-repo" href="https://github.com/choyun1/sonore" title="sonore on GitHub" '
        f'aria-label="sonore on GitHub">{GITHUB_MARK}</a>'
    )
    return f'<aside class="side" aria-label="All gallery pages">{top}{body}{repo}<script>{SIDE_JS}</script></aside>'


def how(binaural: bool) -> str:
    """The note on playing a page's sounds; the lossless remark only where it matters."""
    lossless = (
        " The audio is lossless, since compression would alter the binaural sounds." if binaural else ""
    )
    return f"""<p class="how">Press play and a line follows the sound across every time axis in its plots. Click any time
  axis to play from that point.{lossless} Start with your volume low.</p>"""


# Links to other sites open in a new tab; links within sonore and to sonore-sketch, both on
# choyun1.github.io, stay in this one. docs/index.html and the API reference (docs/api/source/conf.py)
# follow the same rule.
OUTSIDE_LINK = re.compile(
    r'<a ((?:(?!target=)[^>])*?)href="(https?://(?!choyun1\.github\.io/)[^"]*)"((?:(?!target=)[^>])*)>'
)


def outside_links(page_html: str) -> str:
    return OUTSIDE_LINK.sub(r'<a \1href="\2" target="_blank" rel="noopener"\3>', page_html)


# Every page loads the site's visitor counter, docs/count.js, and says in its footer what the counter
# keeps, so a reader can see what is counted without looking for a policy page. The counter sends
# nothing from a page opened locally.
COUNT_SCRIPT = '<script src="../count.js" defer></script>'
COUNT_NOTE = (
    '<p class="counted">This site counts visits with '
    '<a href="https://www.goatcounter.com/help/privacy">GoatCounter</a>: it keeps totals of pages viewed, '
    "sounds played and code run, sets no cookies and stores no IP addresses.</p>"
)


def page(title: str, current: str, header: str, sections_html: str, head: str = "", footer: str = "") -> str:
    fonts = (
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" '
        'href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?'
        'family=Atkinson+Hyperlegible:wght@400;700&family=Spectral:wght@400;500;600&display=swap" '
        'rel="stylesheet">'
    )
    footer = footer or (
        "Each page is a script in <code>docs/gallery</code> of the "
        '<a href="https://github.com/choyun1/sonore">sonore repository</a>, run by <code>docs/gallery/build.py</code>.'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{html.escape(title)}</title>
<link rel="icon" href="../logo/sonore-mark.svg" type="image/svg+xml">
{fonts}
{head}
{COUNT_SCRIPT}
<script>{SIDE_HEAD_JS}</script>
<script>{ONE_SOUND_JS}</script>
<style>{CSS}</style>
</head>
<body>
<div class="layout">
{sidebar(current, sections_html)}
<main>
{nav(current)}
<header>
  <h1>{html.escape(title)}</h1>
{header}
</header>
{sections_html}
<footer>{footer}{COUNT_NOTE}{links()}</footer>
</main>
</div>
<script>{JS}</script>
</body>
</html>
"""


def scene_json(scene: list[dict], rate: float = 50.0) -> str:
    """A top-down scene for the page to animate: each source's azimuth [deg, clockwise
    from straight ahead] and, optionally, ``distance`` [m, 1 if not given] over time,
    resampled to ``rate`` Hz to keep the page small."""
    out = []
    for src in scene:
        t = np.asarray(src["t"], float)
        grid = np.arange(0, t[-1] + 0.5 / rate, 1 / rate) if len(t) > 1 else t
        az = np.interp(grid, t, np.asarray(src["azimuth"], float))
        entry = {
            "label": src["label"],
            "color": src["color"],
            "t": round(1 / rate, 6) if len(t) > 1 else 0,
            "az": [round(float(a), 2) for a in az],
        }
        if "distance" in src:
            distance = np.interp(grid, t, np.broadcast_to(np.asarray(src["distance"], float), t.shape))
            entry["r"] = [round(float(d), 3) for d in distance]
        out.append(entry)
    return json.dumps(out, separators=(",", ":"))


LIVE_TICKS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def live_json(live: dict, rate: float = 20.0) -> str:
    """An image for the page to show frame by frame as the sound plays.

    ``live`` holds ``t`` (frame times [s]), ``image`` (rows x columns x frames, NaN drawn
    gray), ``x`` and ``y`` (the column and row centers, log-spaced), ``range`` (the values
    at the two ends of the color map ``cmap``), ``xlabel``, ``ylabel`` and ``title``, and
    optionally ``start``, the time shown before the sound plays. The frames are resampled
    to ``rate`` Hz and quantized to 255 levels to keep the page small."""
    t = np.asarray(live["t"], float)
    image = np.asarray(live["image"], float)
    grid = np.arange(0.0, t[-1] + 0.5 / rate, 1 / rate)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    frames = np.moveaxis(image[:, :, idx], -1, 0)  # (n, rows, columns)
    lo, hi = live["range"]
    q = np.clip(np.round((frames - lo) / (hi - lo) * 254), 0, 254)
    q = np.where(np.isfinite(frames), q, 255).astype(np.uint8)
    cmap = matplotlib.colormaps[live.get("cmap", "magma")]
    colors = [matplotlib.colors.to_hex(cmap(i / 254)) for i in range(255)]

    def ticks(centers):  # (fractional cell position, label) for round values inside the axis
        lc = np.log(np.asarray(centers, float))
        return [
            [round(float(np.interp(np.log(v), lc, np.arange(len(lc)))), 3), f"{v:g}"]
            for v in LIVE_TICKS
            if centers[0] <= v <= centers[-1]
        ]

    return json.dumps(
        {
            "dt": 1 / rate,
            "rows": frames.shape[1],
            "cols": frames.shape[2],
            "data": base64.b64encode(q.tobytes()).decode(),
            "colors": colors,
            "range": [round(float(lo)), round(float(hi))],
            "xticks": ticks(live["x"]),
            "yticks": ticks(live["y"]),
            "xlabel": live["xlabel"],
            "ylabel": live["ylabel"],
            "title": live["title"],
            "start": float(live.get("start", 0.0)),
        },
        separators=(",", ":"),
    )


def chooser_html(chooser: dict) -> str:
    """Buttons for the rows (voices) and a vowel chart, F2 falling to the right and F1 rising
    downward as in a phonetician's chart, whose points move to each row's formants."""
    width, height, pad, left = 300, 210, 28, 48
    f2_range, f1_range = (3000, 750), (280, 1100)

    def at(f1, f2):
        x = left + (np.log(f2 / f2_range[0]) / np.log(f2_range[1] / f2_range[0])) * (width - left - pad)
        y = pad + (np.log(f1 / f1_range[0]) / np.log(f1_range[1] / f1_range[0])) * (height - 2 * pad)
        return [round(float(x), 1), round(float(y), 1)]

    rows = chooser["rows"]
    labels = chooser.get("labels", {})  # a button's text, when it should say more than the row's name
    first = next(iter(rows))
    buttons = "".join(
        f'<button type="button" data-row="{html.escape(r)}">{html.escape(labels.get(r, r.capitalize()))}</button>'
        for r in rows
    )
    ticks = "".join(
        f'<text class="tick" x="{at(f1_range[0], f)[0]}" y="{pad - 10}">{f}</text>' for f in (2500, 1500, 1000)
    ) + "".join(
        f'<text class="tick" x="{left - 5}" y="{at(f, f2_range[0])[1] + 3}" style="text-anchor: end">{f}</text>'
        for f in (300, 500, 800)
    )
    points = ""
    for vowel, symbol in chooser["symbols"].items():
        positions = {r: at(*formants[vowel]) for r, formants in rows.items()}
        x, y = positions[first]
        word = chooser["words"][vowel]
        points += (
            f'<g class="vowel" data-col="{html.escape(vowel)}" data-pos="{html.escape(json.dumps(positions))}" '
            f'transform="translate({x} {y})" tabindex="0" role="button" '
            f'aria-label="/{html.escape(symbol)}/ as in {html.escape(word)}">'
            f'<title>/{html.escape(symbol)}/ as in "{html.escape(word)}"</title>'
            f'<circle r="12"></circle><text class="ipa" y="5">{html.escape(symbol)}</text></g>'
        )
    svg = (
        f'<svg class="vowel-chart" viewBox="0 0 {width} {height}" role="group" aria-label="Vowel">'
        f'<rect class="frame" x="{left}" y="{pad}" width="{width - left - pad}" height="{height - 2 * pad}"></rect>'
        f'{ticks}<text class="axis" x="{(left + width - pad) / 2}" y="9">F2 [Hz]</text>'
        f'<text class="axis" x="9" y="{height / 2}" transform="rotate(-90 9 {height / 2})">F1 [Hz]</text>'
        f"{points}</svg>"
    )
    words = html.escape(json.dumps({v: f'/{chooser["symbols"][v]}/ as in "{w}"' for v, w in chooser["words"].items()}))
    caption = f'<p class="chosen" data-words="{words}"></p>'
    return (
        f'<div class="chooser"><div class="rows" role="group" aria-label="Voice">{buttons}</div>'
        f'<div>{svg}{caption}</div></div>'
    )


def resonance_json(resonance: dict) -> dict:
    """The harmonics and resonances of a voice for the page to draw as the sound plays.

    ``resonance`` holds ``step``, the spacing of the rows [s]; ``f0``, the pitch at each step [Hz];
    ``formants``, a list of (frequency, bandwidth) pairs [Hz], each value a number or a row by
    step; ``fmax``, the top of the frequency axis [Hz]; and optionally ``title``. The page draws
    each resonance as a pole pair and each harmonic as a stem at the curve's level there, less
    6 dB per octave for the source and radiation together, so the stems show the balance the
    resonances give the harmonics, not a measured spectrum."""

    def values(v):
        return [round(float(x), 1) for x in np.atleast_1d(v)] if np.ndim(v) else round(float(v), 1)

    return {
        "step": float(resonance["step"]),
        "f0": values(resonance["f0"]),
        "formants": [[values(f), values(b)] for f, b in resonance["formants"]],
        "fmax": float(resonance["fmax"]),
        "title": str(resonance.get("title", "")),
    }


def lissajous_json(lissajous: dict) -> str:
    """Two notes for the page to draw against each other as the sound plays.

    ``lissajous`` holds ``notes``, rows of (start [s], end [s], x frequency [Hz], y frequency
    [Hz], label), each pair drawn as sine waves whose phases count from the start; ``window``,
    the stretch drawn [s]; ``xlabel``, ``ylabel`` and ``title``; and optionally ``start``, the
    time shown before the sound plays."""
    notes = [
        [round(float(t0), 4), round(float(t1), 4), round(float(fx), 4), round(float(fy), 4), str(label)]
        for t0, t1, fx, fy, label in lissajous["notes"]
    ]
    return json.dumps(
        {
            "notes": notes,
            "window": float(lissajous.get("window", 0.03)),
            "xlabel": lissajous["xlabel"],
            "ylabel": lissajous["ylabel"],
            "title": lissajous["title"],
            "start": float(lissajous.get("start", 0.0)),
        },
        separators=(",", ":"),
    )


HEADPHONES = "Headphones required for binaural sounds"


def headphones(binaural: bool) -> str:
    """The headphones mark after a demo's title. Every two-channel demo is binaural: its effect
    is lost over speakers. The mark carries the words "Use headphones" as well as a tooltip,
    because a tooltip never shows on a touch screen."""
    return (
        f' <span class="headphones" title="{HEADPHONES}"><span aria-hidden="true">🎧</span> Use headphones</span>'
        if binaural
        else ""
    )


def sound_article(
    key,
    title,
    desc_html,
    snd,
    audio_src,
    img_src,
    regions,
    size,
    extra="",
    code="",
    scene=None,
    live=None,
    lissajous=None,
) -> str:
    w, h = size
    if isinstance(scene, dict):  # a pair: one view from above, showing the scene of whichever sound plays
        scene = (
            f'\n    <canvas class="scene" data-scenes="{html.escape(json.dumps([scene[label] for label in snd]))}" '
            f'role="img" aria-label="The sources seen from above, moving as the sound plays"></canvas>'
        )
    else:
        scene = (
            f'\n    <canvas class="scene" data-scene="{html.escape(scene)}" role="img" '
            f'aria-label="The sources seen from above, moving as the sound plays"></canvas>'
            if scene
            else ""
        )
    if live:
        scene += (
            f'\n    <canvas class="live" data-live="{html.escape(live)}" role="img" '
            f'aria-label="An image that changes with the sound as it plays"></canvas>'
        )
    if lissajous:
        scene += (
            f'\n    <canvas class="lissajous" data-lissajous="{html.escape(lissajous)}" role="img" '
            f'aria-label="A Lissajous figure of two notes, changing as the sound plays"></canvas>'
        )
    if isinstance(snd, dict):  # several sounds against one figure, a player each
        # The figure spans the page, a column per sound, and each sound's player sits above its column.
        players = "".join(
            f'''
    <div><p class="track">{html.escape(label)}</p>
    <audio controls preload="metadata" src="{audio_src[label]}" data-regions="{html.escape(json.dumps(regions[label]))}"></audio></div>'''
            for label, s in snd.items()
        )
        code = f'\n  <details class="code"><summary>Code</summary>{code}</details>' if code else ""
        return f"""
<article class="sound pair" id="d-{key}">
  <div class="about">
    <h3>{html.escape(title)}{headphones(any(s.n_channels == 2 for s in snd.values()))}</h3>{extra}
    {desc_html}
    <div class="players">{players}
    </div>{scene}
  </div>
  <figure class="plot"><div class="plate">
    <img src="{img_src}" width="{w}" height="{h}" alt="Plots of the {html.escape(title.lower())} sounds" loading="lazy">
    <div class="heads" aria-hidden="true"></div>
  </div></figure>{code}
</article>"""
    phones = headphones(snd.n_channels == 2)
    code = f'\n  <details class="code"><summary>Code</summary>{code}</details>' if code else ""
    return f"""
<article class="sound" id="d-{key}" data-regions="{html.escape(json.dumps(regions))}">
  <div class="about">
    <h3>{html.escape(title)}{phones}</h3>{extra}
    {desc_html}
    <audio controls preload="metadata" src="{audio_src}"></audio>{scene}
  </div>
  <figure class="plot"><div class="plate">
    <img src="{img_src}" width="{w}" height="{h}" alt="Plots of the {html.escape(title.lower())} sound" loading="lazy">
    <div class="heads" aria-hidden="true"></div>
  </div></figure>{code}
</article>"""


def choice_article(key: str, title: str, part: dict, srcs: dict) -> str:
    """One demo with a menu of versions (see choice_part): the score on top, if there is one,
    with a marker that follows the sound; the menu, description, player and Lissajous figure
    beside the figure, all swapped for the chosen version's."""
    choices = part["choices"]
    first = next(iter(choices))

    def track(audio, regions, label=None, resonance=None, img=None, size=None):
        """One player's sound: its source, playhead regions and, for several players, its label,
        the harmonics and resonances drawn as it plays, and its own figure, if it has one."""
        return {"audio": audio, "regions": regions, "label": label, "resonance": resonance, "img": img, "size": size}

    data = {}
    for label, c in choices.items():
        if isinstance(c["sound"], dict):  # several players, each swapped for the chosen version's
            own_images = srcs[label][2] if len(srcs[label]) > 2 else {}
            tracks = [
                track(srcs[label][0][t], c["regions"][t], t, (c.get("resonance") or {}).get(t),
                      own_images.get(t), (c.get("sizes") or {}).get(t))
                for t in c["sound"]
            ]
        else:
            tracks = [track(srcs[label][0], c["regions"])]
        data[label] = {
            "img": srcs[label][1],
            "size": c["size"],
            "lissajous": c["lissajous"],
            "marked": c["marked"],
            "tracks": tracks,
        }
    pair = isinstance(choices[first]["sound"], dict)
    options = "".join(
        f'<option value="{html.escape(label)}">{html.escape(label[0].upper() + label[1:])}</option>'
        for label in choices
    )
    descs = "".join(
        f'<div class="choice-desc" data-choice="{html.escape(label)}"{"" if label == first else " hidden"}>{part["choice_about"][label]}</div>'
        for label in choices
    )
    score = ""
    if "score" in part:
        score = (
            f'\n  <figure class="notation" data-timeline="{html.escape(json.dumps(part["score"]["timeline"]))}">'
            f'<div class="notation-plate">{part["score"]["svg"]}<div class="notation-head" aria-hidden="true"></div></div></figure>'
        )
    lissajous = data[first]["lissajous"]
    figure = (
        f'\n    <canvas class="lissajous" data-lissajous="{html.escape(lissajous)}" role="img" '
        f'aria-label="A Lissajous figure of two notes, changing as the sound plays"></canvas>'
        if lissajous
        else ""
    )
    w, h = data[first]["size"]
    menu_id = f"menu-{key}"
    hidden = " hidden" if part.get("chooser") else ""  # the chooser sets the menu, which stays out of sight
    menu = f'<p class="choose"{hidden}><label for="{menu_id}">{html.escape(part["menu"])}</label> <select id="{menu_id}">{options}</select></p>'
    if part.get("chooser"):
        menu = chooser_html(part["chooser"]) + menu
    first_tracks = data[first]["tracks"]
    if pair:  # the menu alone on its row, and a player for each sound beside the description
        labels = list(choices[first]["sound"])
        players = "".join(
            f'''
    <div><p class="track">{html.escape(t)}</p>
    <audio controls preload="metadata" src="{tr["audio"]}" data-regions="{html.escape(json.dumps(tr["regions"]))}"></audio></div>'''
            for t, tr in zip(labels, first_tracks, strict=True)
        )
        resonance = (
            '\n  <canvas class="resonance" role="img" aria-label="The harmonics under the resonances of the '
            'vocal tract, changing as the sound plays"></canvas>'
            if first_tracks[0].get("resonance")
            else ""
        )
        controls = f"""
  <div class="controls">
    {menu}
  </div>
  <div class="about">
    <div class="desc">{descs}</div>
    <div class="players">{players}
    </div>
  </div>{resonance}"""
    else:
        controls = f'''
  <div class="controls">
    {menu}
    <audio controls preload="metadata" src="{first_tracks[0]["audio"]}"></audio>
  </div>
  <div class="about">
    <div class="desc">{descs}</div>{figure}
  </div>'''
    return f"""
<article class="sound choice{" pair" if pair else ""}" id="d-{key}" data-regions="{html.escape(json.dumps(first_tracks[0]["regions"]))}" data-choices="{html.escape(json.dumps(data))}">
  <div class="choice-head">
    <h3>{html.escape(title)}</h3>
    <div class="desc">{part["about"]}</div>
  </div>{score}{controls}
  <figure class="plot"><div class="plate">
    <img src="{data[first]["img"]}" width="{w}" height="{h}" alt="Plots of the {html.escape(title.lower())} sound" loading="lazy">
    <div class="heads" aria-hidden="true"></div>
  </div></figure>
  <details class="code"><summary>Code</summary>{part["code"]}</details>
</article>"""


def still_article(key, title, desc_html, img_src, size, code) -> str:
    w, h = size
    return f"""
<article class="still" id="d-{key}">
  <div class="about">
    <h3>{html.escape(title)}</h3>
    <div class="desc">{desc_html}</div>
  </div>
  <figure class="plot"><div class="plate">
    <img src="{img_src}" width="{w}" height="{h}" alt="{html.escape(title)}" loading="lazy">
  </div></figure>
  <details class="code"><summary>Code</summary>{code}</details>
</article>"""


class Site:
    """Writes media next to the pages (relative links) and/or inlines it (one self-contained file per page)."""

    def __init__(self, out_dir: Path | None, single: Path | None):
        self.out_dir, self.single = out_dir, single
        if out_dir:
            (out_dir / "audio").mkdir(parents=True, exist_ok=True)
            (out_dir / "img").mkdir(parents=True, exist_ok=True)

    def media(self, name: str, audio: bytes | dict | None, png: bytes | None) -> tuple[list, list]:
        """(audio, image) sources for the site and for the single file. Several sounds (a dict
        by label) give a dict of sources, each file named for its label."""
        rel, inl = [], []
        tracks = (
            {f"{name}_{file_name('', label)[1:]}": label for label in audio}
            if isinstance(audio, dict)
            else {}
        )
        if self.out_dir:
            if tracks:
                for file, label in tracks.items():
                    (self.out_dir / "audio" / f"{file}.flac").write_bytes(audio[label])
                rel.append({label: f"audio/{file}.flac" for file, label in tracks.items()})
            elif audio is not None:
                (self.out_dir / "audio" / f"{name}.flac").write_bytes(audio)
                rel.append(f"audio/{name}.flac")
            if png is not None:
                (self.out_dir / "img" / f"{name}.png").write_bytes(png)
                rel.append(f"img/{name}.png")
        if self.single:

            def data(b):
                return "data:audio/flac;base64," + base64.b64encode(b).decode()

            if tracks:
                inl.append({label: data(audio[label]) for label in tracks.values()})
            elif audio is not None:
                inl.append(data(audio))
            if png is not None:
                inl.append("data:image/png;base64," + base64.b64encode(png).decode())
        return rel, inl

    def image(self, name: str, png: bytes) -> tuple[str, str]:
        """(site source, single-file source) of one figure."""
        rel = inl = ""
        if self.out_dir:
            (self.out_dir / "img" / f"{name}.png").write_bytes(png)
            rel = f"img/{name}.png"
        if self.single:
            inl = "data:image/png;base64," + base64.b64encode(png).decode()
        return rel, inl

    def write(self, file: str, make) -> None:
        """``make(variant)`` renders a page; variant 0 links media, 1 inlines it."""
        if self.out_dir:
            (self.out_dir / file).write_text(outside_links(make(0)))
        if self.single:
            stem = self.single.stem if file == "index.html" else f"{self.single.stem}-{Path(file).stem}"
            self.single.with_name(stem + self.single.suffix).write_text(outside_links(make(1)))


def heading_slug(title_html: str) -> str:
    # Runs of spaces and punctuation become one hyphen, so "Speech, babble" is
    # h-speech-babble, the slug a reader writes by hand in a topic link.
    text = html.unescape(re.sub("<[^>]+>", "", title_html)).lower()
    return "h-" + re.sub(r"[^0-9a-z]+", "-", text).strip("-")


def section_html(title_html: str, parts: list[str], intro: str = "") -> str:
    slug = heading_slug(title_html)
    out = [f'<section aria-labelledby="{slug}">', f'<h2 id="{slug}">{title_html}</h2>']
    if intro:
        out.append(f'<p class="section-intro">{html.escape(intro)}</p>')
    return "\n".join(out + parts + ["</section>"])


def script_path(name: str) -> str:
    """Where a page's script lives, relative to the repository root."""
    (script,) = HERE.glob(f"*/{name}.py")
    return str(script.relative_to(ROOT))


def build_example_page(site: Site, name: str) -> list[str]:
    """Build one example page; returns the keys of its examples."""
    script = script_path(name)
    content = example_page(ROOT / script)
    keys, rendered = [], {}  # part id -> (linked, inline) HTML
    for part in [p for s in content["sections"] for p in s["parts"]] + content["intro"]:
        if not isinstance(part, dict):
            continue
        key, title = part["key"], part["title"]
        keys.append(key)
        if "choices" in part:  # a file pair for each choice, one article with a menu
            media = {}
            for label, c in part["choices"].items():
                name_ = f"{file_name(key, title)}_{file_name('', label)[1:]}"
                media[label] = site.media(name_, c["audio"], None if c["pngs"] else c["png"])
                if c["pngs"]:  # a figure for each sound, named like its sound file
                    images = {t: site.image(f"{name_}_{file_name('', t)[1:]}", b) for t, b in c["pngs"].items()}
                    for v in (0, 1):
                        if not media[label][v]:  # no site (or no single file) being written
                            continue
                        media[label][v].append(images[next(iter(images))][v] if images else "")
                        media[label][v].append({t: pair[v] for t, pair in images.items()})
            rendered[id(part)] = [
                choice_article(key, title, part, {label: m[v] for label, m in media.items()})
                if any(m[v] for m in media.values())
                else ""
                for v in (0, 1)
            ]
            print(f"  {name}: {file_name(key, title)}")
            continue
        srcs = site.media(file_name(key, title), part.get("audio"), part["png"])
        variants = []
        for src in srcs:
            if not src:
                variants.append("")
            elif "sound" in part:
                desc = f'<div class="desc">{part["about"]}</div>'
                article = sound_article(
                    key,
                    title,
                    desc,
                    part["sound"],
                    src[0],
                    src[1],
                    part["regions"],
                    part["size"],
                    code=part["code"],
                    scene=part.get("scene"),
                    live=part.get("live"),
                    lissajous=part.get("lissajous"),
                )
                if part.get("reveal"):  # folded away until the reader asks
                    article = f'<details class="reveal"><summary>{html.escape(part["reveal"])}</summary>{article}</details>'
                variants.append(article)
            else:
                article = still_article(key, title, part["about"], src[0], part["size"], part["code"])
                if part.get("reveal"):  # folded away until the reader asks
                    article = f'<details class="reveal"><summary>{html.escape(part["reveal"])}</summary>{article}</details>'
                variants.append(article)
        rendered[id(part)] = variants
        print(f"  {name}: {file_name(key, title)}")

    # Every two-channel demo is binaural, as in sound_article.
    binaural = any(
        isinstance(p, dict)
        and "sound" in p
        and any(
            s.n_channels == 2 for s in (p["sound"].values() if isinstance(p["sound"], dict) else [p["sound"]])
        )
        for p in [p for s in content["sections"] for p in s["parts"]] + content["intro"]
    )

    def make(variant):
        def show(p):
            return rendered[id(p)][variant] if isinstance(p, dict) else p

        run = (
            f'<p class="how">To run this page yourself, open it as a notebook <a href="{COLAB}{name}.ipynb">in '
            f'Colab</a> or <a href="notebooks/{name}.ipynb" download>download it</a>. It is the same code, '
            "and it fetches the recordings it needs from the sonore repository.</p>"
        )
        header = "\n".join(show(p) for p in content["intro"]) + "\n" + how(binaural) + "\n" + run
        sections = "\n".join(
            section_html(s["title"], [show(p) for p in s["parts"]]) for s in content["sections"]
        )
        footer = (
            f"This page is the script <code>{script}</code> in the "
            '<a href="https://github.com/choyun1/sonore">sonore repository</a>, run cell by cell by '
            "<code>docs/gallery/build.py</code>: each block of code is shown exactly as it ran. Run it yourself "
            f"from the repository root with <code>python {script}</code>, or a cell at a time."
        )
        return page(
            content["title"], f"{name}.html", header, sections, EXAMPLE_HEAD + moved_head(name), footer
        )

    site.write(f"{name}.html", make)
    if site.out_dir:
        (site.out_dir / NOTEBOOKS).mkdir(exist_ok=True)
        (site.out_dir / NOTEBOOKS / f"{name}.ipynb").write_text(
            notebook(name, content["title"], content["cells"])
        )
    return keys


# Examples that were on the index before it became a list of pages. 15 (a noise-vocoded
# syllabic tone) was dropped: the vocoder page covers noise vocoding, on speech.
RETIRED = {"15": "vocoder.html"}

# Demos and sections that moved when the gallery was regrouped, by the page they were on. An
# old link (page.html#d-KEY or #h-section) lands where that material is now. A page that no
# longer exists is written as a stub that forwards; "" is where it forwards a link
# with no anchor it knows.
SF = "sourcefilter.html"  # where the four pages merged into The source-filter model went
RICHER = "richer.html"  # where Source and aperiodicity and the voice page's phases went
WHAT = "whatisavoice.html"  # where Two talkers went


def _merged(anchors: str, others: dict[str, str], default: str) -> dict[str, str]:
    """The map for a page merged into The source-filter model: anchors kept under the same id,
    others moved to a new one, and where a link with no anchor it knows lands."""
    return {
        "": f"{SF}#{default}",
        **{a: f"{SF}#{a}" for a in anchors.split()},
        **{a: f"{SF}#{b}" if b else SF for a, b in others.items()},  # no anchor: the page's top
    }


MOVED = {
    "harmonics": {
        "": "voice.html",
        "d-hm3": "voice.html#d-vc9",
        "d-hm4": "voice.html#d-hm4",
        "d-he2": "vocoder.html#d-ci0",
        "d-he3": "vocoder.html#d-he3",
        **{f"d-hf{i}": f"{RICHER}#d-hf{i}" for i in range(4)},
        "d-he1": f"{SF}#d-he1",
        "d-hu1": f"{SF}#d-he1",
        "d-hu2": f"{SF}#d-hu2",
        **{f"d-hp{i}": f"{SF}#d-hp{2 if i % 2 else i}" for i in range(4)},
        "d-hm1": "voice.html#d-vc9",
        "d-hm2": "voice.html#d-vc3",
        "d-hv1": "voice.html#d-vc1",
        "d-hv2": f"{SF}#d-hu2",
        "h-three-pitch-tracks-heard": f"{SF}#h-a-pitch-track-heard",
        "h-pitch-and-timbre-apart": "voice.html#h-pitch-range",
        "h-putting-the-envelope-back": f"{SF}#h-putting-it-back-simply",
        "h-unvoiced-gaps": f"{SF}#d-hu2",
        "h-phases-on-a-moving-pitch": f"{RICHER}#h-phases-on-a-moving-pitch",
        **{f"h-{slug}": f"voice.html#h-{slug}" for slug in ("what-this-page-leaves-out", "references")},
    },
    "speech": {
        "d-f1": f"{SF}#d-f1",
        "h-nothing-is-lost": "resynthesis.html#h-resynthesis-from-every-frame",
        "h-a-higher-voice": WHAT,
    },
    "talkers": {
        "": WHAT,
        **{a: f"{WHAT}#{a}" for a in ("d-tk1", "d-tk2", "d-tk3", "h-pitch", "h-references")},
        "h-the-sentence-read-twice": f"{WHAT}#h-the-two-talkers",
        "h-spectral-envelopes": f"{WHAT}#h-size-the-spectral-envelopes",
        "d-tk4": f"{SF}#d-tk4",
        "d-tk5": f"{SF}#d-tk5",
        "h-long-term-spectra": f"{SF}#d-tk4",
        "h-harmonics-sample-the-envelope": f"{SF}#h-harmonics-sample-the-envelope",
    },
    "sourcefilter": {"d-fq3": f"{WHAT}#d-fq3"},
    # Demonstration 31 (stretched partials) moved to the Scales and tuning page (2027-01-01).
    "temperament": {
        "d-tt14": "scales.html#d-sc4",
        "d-tt15": "scales.html#d-sc5",
        "h-stretched-partials-and-a-stretched-scale": "scales.html#h-stretched-partials-and-a-stretched-scale",
        # The chorale's section was renamed when it gained a sixth tuning (2027-01-01).
        "h-a-bach-chorale-in-four-tunings": "#h-tuning-a-bach-chorale",
    },
    "voice": {
        "d-vc13": "voice.html#d-vc1",
        # Each comparison became one panel with a menu (2027-01-01).
        **{f"d-{key}": "voice.html#d-vc3" for key in ("vc4", "vc5")},
        **{f"d-{key}": "voice.html#d-vc9" for key in ("vc10", "hm3")},
        **{f"d-{key}": "voice.html#d-vc14" for key in ("vc15", "vc19")},
        "d-vc18": "voice.html#d-vc17",
        "d-vc16": f"{WHAT}#h-size-the-spectral-envelopes",
        "d-he2": "vocoder.html#d-ci0",
        "d-he3": "vocoder.html#d-he3",
        "h-envelopes-on-harmonics-and-on-noise": "vocoder.html#h-a-harmonic-carrier-that-follows-the-pitch",
        "d-he1": f"{SF}#d-he1",
        "d-hu1": f"{SF}#d-he1",
        "d-hu2": f"{SF}#d-hu2",
        "h-putting-the-envelope-back": f"{SF}#h-putting-it-back-simply",
        "h-unvoiced-gaps": f"{SF}#d-hu2",
        **{f"d-hf{i}": f"{RICHER}#d-hf{i}" for i in range(4)},
        "h-phases-on-a-moving-pitch": f"{RICHER}#h-phases-on-a-moving-pitch",
    },
    "formants": _merged(
        "h-a-vowel-piece-by-piece h-source-times-filter h-six-vowels h-consonants-from-transitions h-noise"
        " h-voice-quality h-sonore-says-its-name d-fv1 d-fv2 d-fv3 d-fv4 d-fv5 d-fs1 d-fw1 d-fw2 d-fc1 d-fc2"
        " d-fc3 d-fn1 d-fn2 d-fn3 d-fq1 d-fq2 d-fl1 d-ft1 d-ft4 d-ft5 d-ft6 h-a-recording"
        " h-copy-synthesis",
        {
            "d-fw3": "d-fw1",
            "d-fw4": "d-fw1",
            "d-fw5": "d-fw2",
            "h-female-vowels": "d-fw1",
            "d-fp1": "h-synthesis-by-rule",
            "h-cascade-and-parallel": "h-synthesis-by-rule",
            "d-ft2": "d-ft1",
            "d-ft3": "d-ft1",
            "h-finding-the-formants-again": "h-linear-prediction",
            "h-code-the-examples-share": "",  # the shared code ends the page's opening now
        },
        "h-synthesis-by-rule",
    )
    | {f"d-fq{i}": f"{WHAT}#d-fq3" for i in (3, 4, 5)},
    "pitch": _merged(
        "h-pitch-from-the-cepstrum h-a-tracker-beside-the-cepstrum h-octave-and-voicing-errors d-c2 d-f1 d-pt1"
        " d-hp0 d-hp2",
        {"d-hp1": "d-hp2", "d-hp3": "d-hp2", "h-three-pitch-tracks-heard": "h-a-pitch-track-heard"},
        "h-measuring-the-source-pitch",
    ),
    "lpc": _merged(
        "h-linear-prediction h-a-recording h-copy-synthesis d-ft1 d-ft4 d-ft5 d-ft6",
        {
            "d-ft2": "d-ft1",
            "d-ft3": "d-ft1",
            "h-code-the-examples-share": "",  # the shared code ends the page's opening now
        },
        "h-measuring-the-filter-formants",
    ),
    "cepstrum": _merged(
        "h-one-time-window h-splitting-the-voice-in-two h-mfccs-a-cepstrum-on-the-mel-scale"
        " h-reference-implementations h-pitch-from-the-cepstrum h-a-tracker-beside-the-cepstrum d-c1 d-c2 d-c3"
        " d-c4 d-c5 d-f1 d-m1 d-m2",
        {"d-m3": "d-m2", "h-a-higher-voice": "h-harmonics-sample-the-envelope"},
        "h-measuring-the-filter-the-envelope",
    ),
    "aperiodicity": {
        "": RICHER,
        **{
            anchor: f"{RICHER}#{anchor}"
            for anchor in (
                [f"d-ap{i}" for i in range(1, 14)]
                + [
                    "h-buzz-hiss-and-both",
                    "h-fit-the-harmonics-keep-the-rest",
                    "h-a-sentence",
                    "h-what-this-page-leaves-out",
                    "h-references",
                ]
            )
        },
        "h-what-world-reports": f"{RICHER}#h-what-d4c-reports",
        "h-listening": f"{RICHER}#h-putting-it-back",
        "h-the-vowel-and-code-the-examples-share": RICHER,  # the shared code ends the page's opening now
        "h-a-higher-voice": WHAT,
    },
    "pv": {"d-p4": "pv.html#d-p1", "d-p5": "pv.html#d-p3", "h-a-higher-voice": "pv.html#d-p3"},
    "vocoder": {
        "d-cf0": "vocoder.html#d-ci0",
        "d-cf8": "vocoder.html#d-ci0",
        "d-cf8p": "vocoder.html#d-cp8",
        "h-a-higher-voice": "vocoder.html#h-pitch-from-the-envelope",
        # The band counts and the melody's versions became panels with a menu (2027-01-01).
        **{f"d-ci{n}": "vocoder.html#d-ci0" for n in (1, 4, 8, 16)},
        **{f"d-{key}": "vocoder.html#d-cm0" for key in ("cm8", "cm8p")},
    },
    "classic": {
        "d-k2": f"{SF}#d-tk4",
        "d-b4": "binaural.html#d-b4",
        "h-binaural-beats": "binaural.html#d-b4",
    },
    "reverb": {
        "d-r3": "reverb.html#d-r2",
        # The rooms became panels with a menu (2027-01-01): the pistol dry and in the natural room
        # (d-16), the sentence nearby and farther (d-r2), and the unnatural rooms, one panel for
        # the starter pistol (d-18) and one for the sentence (d-r4).
        "d-17": "reverb.html#d-16",
        "d-r1": "reverb.html#d-r2",
        **{f"d-{n}": "reverb.html#d-18" for n in range(19, 24)},
        **{f"d-r{n}": "reverb.html#d-r4" for n in range(5, 10)},
    },
    "moving": {
        "d-m8": "moving.html#d-m2",
        "d-m9": "moving.html#d-m3",
        "h-a-different-voice": "moving.html#h-three-talkers",
        **{f"d-cp{i}": f"cocktail.html#d-cp{i}" for i in range(1, 6)},
        "h-a-cocktail-party": "cocktail.html",
    },
    "modspectrogram": {
        "d-sv1": "modspectrogram.html#d-s1",
        "h-a-higher-voice": "modspectrogram.html#h-speech-babble-and-noise",
    },
    "irn": {"h-rippled-noise-and-moving-ripples": "ripples.html#h-ripples-and-rippled-noise"},
    "textures": {
        **{
            f"d-{key}": f"events.html#d-{key}"
            for key in ("e00", "e02", "e04", "e06", "e08", "e10", "e11", "e12", "e13", "e14")
        },
        **{f"d-tp{i}": f"events.html#d-tp{i}" for i in range(7)},
        **{
            f"h-{slug}": f"events.html#h-{slug}"
            for slug in (
                "from-single-events-to-a-texture",
                "level-pitch-and-timing",
                "how-big-the-pops-are",
                "background-plus-pops",
            )
        },
        # Each texture's versions became one panel with a menu (2027-01-01): the original and
        # its syntheses (t00a, t00b, ...) and the syntheses from fewer statistics (u00, ...).
        **{f"d-t0{i}{v}": f"textures.html#d-t0{i}" for i in range(7) for v in "abc"},
        **{f"d-u{i}{j}": f"textures.html#d-t0{(3, 1, 4)[i]}" for i in range(3) for j in range(2)},
        "h-what-the-statistics-do": "textures.html#h-originals-and-syntheses",
    },
}


def moved_head(name: str) -> str:
    """A script that sends an anchor which moved off this page to its new place."""
    if name not in MOVED:
        return ""
    moved = {anchor: target for anchor, target in MOVED[name].items() if anchor}
    return (
        f"<script>(() => {{ const moved = {json.dumps(moved)}; const target = moved[location.hash.slice(1)];"
        " if (target) location.replace(target); })();</script>"
    )


def write_moved_stubs(site: Site) -> None:
    """Pages that no longer exist forward to where their material went."""
    for name, moved in MOVED.items():
        if name in EXAMPLE_PAGES:
            continue
        anchors = {anchor: target for anchor, target in moved.items() if anchor}
        stub = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved</title>
<script>(() => {{ const moved = {json.dumps(anchors)};
location.replace(moved[location.hash.slice(1)] || {json.dumps(moved[""])}); }})();</script>
</head>
<body><p>This page moved to <a href="{moved[""]}">{html.escape(TITLES[moved[""].split("#")[0]])}</a>.</p></body>
</html>
"""
        if site.out_dir:
            (site.out_dir / f"{name}.html").write_text(stub)


def build(out_dir: Path | None, single: Path | None) -> None:
    site = Site(out_dir, single)
    moved = dict(RETIRED)
    for name in EXAMPLE_PAGES:
        moved.update({key: f"{name}.html" for key in build_example_page(site, name)})
    write_moved_stubs(site)

    # Links to examples that moved to their own pages still land on them.
    redirect = (
        f"<script>(() => {{ const moved = {json.dumps(moved)}; const k = location.hash.slice(3);"
        ' if (location.hash.startsWith("#d-") && moved[k]) location.replace(moved[k] + location.hash); })();</script>'
    )
    header = """  <p>Sounds made with <a href="https://github.com/choyun1/sonore">sonore</a>, each beside plots of the
  same audio you hear and the code that made it. Every topic has a page of its own.</p>"""
    sections = "\n".join(
        section_html(
            html.escape(group),
            [
                "<ul>"
                + "".join(
                    f'<li><a href="{href}">{TITLES[href]}</a>: {html.escape(text)}</li>'
                    for href, text in pages
                )
                + "</ul>"
            ],
        )
        for group, pages in TOPICS
    )
    site.write("index.html", lambda v: page("Listening to sonore", "index.html", header, sections, redirect))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE, help="directory for the Pages site")
    ap.add_argument("--single", type=Path, default=None, help="also write self-contained HTML files")
    ap.add_argument("--no-site", action="store_true")
    args = ap.parse_args()
    build(None if args.no_site else args.out, args.single)
