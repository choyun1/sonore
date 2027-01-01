"""README examples must be a subset of the listening gallery."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

# The source distribution on PyPI carries the code and tests but not the docs.
pytestmark = pytest.mark.skipif(
    not (ROOT / "docs" / "gallery" / "index.html").exists(), reason="docs are not in the sdist"
)


GALLERY = ROOT / "docs" / "gallery"
PAGES = sorted(p.name for p in GALLERY.glob("*.html"))


def test_readme_links_point_to_gallery_entries():
    readme = (ROOT / "README.md").read_text()
    links = re.findall(r"gallery/([\w]+\.html)?#d-([\w]+)\)", readme)
    assert links
    for page, key in links:
        html = (GALLERY / (page or "index.html")).read_text()
        assert f'id="d-{key}"' in html, f"README links to d-{key}, which is not on {page or 'index.html'}"
    for img in re.findall(r"docs/images/(\w+)\.png", readme):
        assert (ROOT / "docs" / "images" / f"{img}.png").exists()


def test_gallery_pages_link_existing_media():
    for page in PAGES:
        html = (GALLERY / page).read_text()
        for src in re.findall(r'src="((?:audio|img)/[^"]+)"', html):
            assert (GALLERY / src).exists(), f"{page} links to missing {src}"


def test_gallery_link_targets_are_whole():
    """A URL with parentheses in it (many DOIs) must not be cut at its first ")"."""
    for page in PAGES:
        html = (GALLERY / page).read_text()
        for href in re.findall(r'href="([^"]+)"', html):
            assert href.count("(") == href.count(")"), f"{page} links to a cut-off URL {href}"


def test_only_links_to_other_sites_open_a_new_tab():
    """Links to other sites open in a new tab; links within sonore and to sonore-sketch
    (both on choyun1.github.io) stay in the same one, as on sonore-sketch's page."""
    for path in [GALLERY / page for page in PAGES] + [ROOT / "docs" / "index.html"]:
        for tag in re.findall(r"<a [^>]*>", path.read_text()):
            href = re.search(r'href="([^"]*)"', tag)
            outside = bool(href) and re.match(r"https?://(?!choyun1\.github\.io/)", href.group(1))
            assert ('target="_blank"' in tag) == bool(outside), f"{path.name}: {tag}"


def test_gallery_pages_link_to_the_front_page():
    """Each gallery page leads back to the site's front page twice: from the logo at the top, and from
    a link named "sonore home page" in the sidebar's foot and in the page footer for narrow screens."""
    for page in PAGES:
        text = (GALLERY / page).read_text()
        if '<aside class="side"' not in text:
            continue  # a stub that forwards an old address to the page that now holds it
        assert text.count('<a class="site-home" href="../"') == 2, page  # sidebar and top menu
        assert text.count('<a class="front" href="../">sonore home page</a>') == 2, page  # sidebar and footer


def test_gallery_anchor_links_have_targets():
    """Every #anchor link on a gallery page, to the same page or another one,
    lands on an element with that id."""
    ids = {page: set(re.findall(r'id="([^"]+)"', (GALLERY / page).read_text())) for page in PAGES}
    for page in PAGES:
        html = (GALLERY / page).read_text()
        for target, anchor in re.findall(r'href="([\w-]+\.html)?#([^"]+)"', html):
            target = target or page
            if target in ids:
                assert anchor in ids[target], f"{page} links to #{anchor}, which is not on {target}"


def test_gallery_playhead_regions_do_not_overlap():
    """Each time axis gets its own playhead; overlapping regions mean the
    positions were computed in the wrong coordinates (e.g. subfigure-relative)."""
    import html
    import json

    for page in PAGES:
        text = (GALLERY / page).read_text()
        for key, raw in re.findall(r'<article class="sound" id="d-(\w+)" data-regions="([^"]*)"', text):
            regions = json.loads(html.unescape(raw))
            assert regions, key
            for r in regions:
                assert 0 <= r["x0"] < r["x1"] <= 1 and 0 <= r["top"] < r["bottom"] <= 1, key
            for i, a in enumerate(regions):
                for b in regions[i + 1 :]:
                    overlap_x = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                    overlap_y = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
                    assert overlap_x <= 1e-6 or overlap_y <= 1e-6, f"overlapping playhead regions in d-{key}"


def test_readme_source_links_point_at_definitions():
    """Reference tags in the README, the references and the gallery link to src/ files and, for
    named functions or classes, to the line that defines them. Fix drifted lines with
    ``python tools/update_readme_source_links.py``."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("links", ROOT / "tools" / "update_readme_source_links.py")
    links = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(links)
    names = ("README.md", "docs/library.md", "docs/references.md")
    text = "".join((ROOT / name).read_text() for name in names)
    found = links.LINK.findall(text)
    assert len(found) >= 30
    assert text.count(links.BLOB + "src/") == len(found), (
        "a source link does not match the `module.name` form"
    )
    drifted = "source links have drifted; run python tools/update_readme_source_links.py"
    for path in links.linked_files():
        text = path.read_text()
        assert links.fixed(text) == text, f"{path.name}: {drifted}"


def test_gallery_reference_lists_are_in_the_references():
    """Every work in a gallery page's References is also in docs/references.md."""
    references = (ROOT / "docs" / "references.md").read_text()
    listed = references[: references.index("## Reference implementations")]
    for page in sorted(GALLERY.rglob("*.py")):
        text = page.read_text()
        if "# ## References" not in text:
            continue
        refs = text[text.index("# ## References") :]
        for entry in re.findall(r"(?m)^# - (.+)", refs):
            first, year = entry.split()[0].strip(","), re.search(r"\((\d{4})\)", entry)
            key = rf"(?m)^- {re.escape(first)}\b[^(\n]*" + (rf"\({year[1]}\)" if year else "")
            missing = f"{page.name} cites {entry[:40]}..., missing from docs/references.md"
            assert re.search(key, listed), missing


def test_gallery_pages_open_with_the_shared_setup():
    """Every page script opens with docs/gallery/common.py in full (tools/sync_gallery_setup.py
    copies it), so a page's code runs on its own when pasted into a notebook."""
    setup = (GALLERY / "common.py").read_text().strip()
    scripts = sorted(GALLERY.glob("*/*.py"))
    assert len(scripts) >= 20
    for script in scripts:
        cells = re.split(r"(?m)^(?=# %%)", script.read_text())
        found = [c.partition("\n")[2].strip() for c in cells if c.startswith("# %% [setup]")]
        assert found == [setup], f"{script.name}: run tools/sync_gallery_setup.py"
        first_code = next(c for c in cells if re.match(r"# %%(\n| \[(setup|demo|figure)\])", c))
        assert first_code.startswith("# %% [setup]"), f"{script.name}: the setup must come before other code"


def test_chorale_cell_is_the_same_on_both_pages():
    """The chorale's notes and phrasing are one code cell, copied in full on the Tuning and
    temperament page and on the Scales and tuning page so that each page shows all its code. The
    two copies must match, so that the chorale cannot sound one way on one page and another way
    on the other."""
    marker = "# The chorale's notes and phrasing."
    copies = []
    for script in ("music/temperament.py", "demos/scales.py"):
        cells = re.split(r"(?m)^(?=# %%)", (GALLERY / script).read_text())
        copies.append([c.strip() for c in cells if c.partition("\n")[2].startswith(marker)])
    assert len(copies[0]) == 1, "the Tuning and temperament page has no chorale cell"
    assert copies[0] == copies[1], "the chorale cells of temperament.py and scales.py differ"


def test_gallery_pages_have_notebooks():
    """Every page is also a notebook, linked from the page."""
    for page in PAGES:
        if page == "index.html":
            continue
        html = (GALLERY / page).read_text()
        if "<title>Moved</title>" in html:  # a page that forwards to where its material went
            continue
        notebook = f"notebooks/{page.removesuffix('.html')}.ipynb"
        assert (GALLERY / notebook).exists(), f"{page} has no {notebook}"
        assert f'href="{notebook}"' in html, f"{page} does not link {notebook}"


def test_the_api_reference_lists_every_module_and_only_real_ones():
    import importlib

    source = ROOT / "docs" / "api" / "source"
    listed = set(
        re.findall(r"^\.\. automodule:: (\S+)$", "".join(p.read_text() for p in source.glob("*.rst")), re.M)
    )
    package = ROOT / "src" / "sonore"
    modules = {
        "sonore." + ".".join(path.relative_to(package).with_suffix("").parts)
        for path in package.glob("*/*.py")
        if path.name != "__init__.py"
    }
    assert sorted(modules - listed) == []  # modules missing from the API reference
    for name in listed:
        importlib.import_module(name)  # a listed module that no longer exists fails here


# What a design document says came of its decisions is dated, and a later change
# adds a new dated line rather than editing the old one (philosophy.md, "Writing").
# Names can still go stale on their own when code is renamed or removed, so every
# sonore name, file path and tool cited in those lines must still exist.
CAME_OF_IT = re.compile(
    r"What\s+came\s+of\s+(?:it|the\s+decisions)\s+\([^)]*\d{4}-\d{2}-\d{2}\)[.:]?\**:?\**(.*?)(?=\n\s*\n|\n\s*-\s+\*\*D|\Z)",
    re.S,
)
CITED = re.compile(r"`([^`\n]+)`")
PATH = re.compile(r"^(?:src|tests|tools|docs)/[\w./-]+$")
# Names a line cites to say they do not exist.
CITED_AS_ABSENT = {
    ("layout/plotting.md", "so.plot"),
    ("layout/sound-first.md", "Ripple.to_sound"),
    ("music/music-pages.md", "so.plot_lissajous"),
}


def _came_of_it_passages():
    for doc in sorted((ROOT / "docs" / "design").rglob("*.md")):
        if doc.name == "philosophy.md":
            continue
        for match in CAME_OF_IT.finditer(doc.read_text()):
            yield doc, match.group(1)


def _resolves(name: str) -> bool:
    """Whether a backticked name in a design doc points at something that exists.

    Paths are checked on disk; ``so.x`` and ``sonore.x.y`` through attribute
    lookup; ``Class.attr`` when ``Class`` is a public sonore name. Anything else
    (code fragments, call examples, other projects' names) is not checked.
    """
    import importlib

    import sonore

    name = name.strip().rstrip("()")
    if PATH.match(name):
        return (ROOT / name).exists() or any(ROOT.glob(name.rstrip("/") + "*"))
    if not re.fullmatch(r"[A-Za-z_][\w.]*", name):
        return True
    parts = name.split(".")
    if parts[0] == "so":
        target, rest = sonore, parts[1:]
    elif parts[0] == "sonore":
        target, rest = sonore, parts[1:]
        while rest:
            try:
                target = importlib.import_module(f"{target.__name__}.{rest[0]}")
                rest = rest[1:]
            except (ImportError, AttributeError):
                break
    elif len(parts) > 1 and parts[0][:1].isupper() and hasattr(sonore, parts[0]):
        target, rest = getattr(sonore, parts[0]), parts[1:]
    else:
        return True
    for part in rest:
        if not hasattr(target, part):
            fields = getattr(target, "__dataclass_fields__", {}) or getattr(target, "__annotations__", {})
            if part in fields:
                return True
            return False
        target = getattr(target, part)
    return True


def test_what_came_of_it_names_still_exist():
    passages = list(_came_of_it_passages())
    assert len(passages) > 100, "the pattern for dated 'What came of it' lines found too few"
    stale = [
        f"{doc.relative_to(ROOT)}: `{name}`"
        for doc, text in passages
        for name in CITED.findall(text)
        if (doc.relative_to(ROOT / "docs" / "design").as_posix(), name) not in CITED_AS_ABSENT
        and not _resolves(name)
    ]
    assert not stale, (
        "These names, cited in a dated 'What came of it' line, no longer exist. Add a new dated "
        "line saying what replaced them (philosophy.md, 'Writing'):\n" + "\n".join(stale)
    )


def test_gallery_prose_tables_come_from_values():
    """A comparison on a gallery page is a table filled from the code's values, so the prose can
    write {{ markdown_table(header, rows) }}: the numbers are rounded as asked, a column of
    numbers is right-aligned and a column of words is left-aligned."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("gallery_build", GALLERY / "build.py")
    build = importlib.util.module_from_spec(spec)
    sys.modules["gallery_build"] = build
    spec.loader.exec_module(build)
    prose = "Before.\n\n{{ markdown_table(['Tuning', 'C–G'],\n  [['equal', 700.0], ['just', 701.955]]) }}"
    blocks = build.markdown(build.substitute(prose, {"markdown_table": build.markdown_table}))
    assert blocks[0] == ("p", "<p>Before.</p>")
    table = blocks[1][1]
    assert '<th class="left">Tuning</th><th class="right">C–G</th>' in table
    assert '<td class="left">just</td><td class="right">702.0</td>' in table
    # one rounding per column, where None writes the number as short as it goes
    rows = build.markdown_table(
        ["Stop", "Harmonic", "Hz"], [["16′", 0.5, 130.81], ["8′", 1.0, 261.63]], [0, None, 1]
    )
    assert rows.splitlines()[2:] == ["| 16′ | 0.5 | 130.8 |", "| 8′ | 1 | 261.6 |"]
    # a missing value (NaN) is a dash and leaves its column right-aligned
    assert build.markdown_table(["Glide [s]"], [[0.27], [float("nan")]], 2).splitlines()[1:] == [
        "|--:|",
        "| 0.27 |",
        "| – |",
    ]
    assert build.scientific(3.7e-16) == r"$3.7 \times 10^{-16}$"
