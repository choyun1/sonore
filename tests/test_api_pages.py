"""The examples in the API reference's introduction pages run.

Each page's ``.. code-block:: python`` blocks run in order in one namespace,
the way a reader would paste them into a notebook from the top of the page.
A block right after a ``.. not run:`` comment is skipped; that comment says
why, such as a block that needs a microphone.
"""

import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

PAGES = Path(__file__).resolve().parents[1] / "docs" / "api" / "source"
BLOCK = re.compile(
    r"(?:^\.\. (not run:[^\n]*)\n\n)?"  # an optional "not run" comment
    r"^\.\. code-block:: python\n\n"
    r"((?:^(?:   [^\n]*)?\n)+)",  # the indented code, blank lines included
    re.M,
)


def examples(page: Path) -> list[tuple[bool, str]]:
    """``(runs, code)`` for each Python block on ``page``, in order."""
    found = []
    for match in BLOCK.finditer(page.read_text()):
        code = "\n".join(line[3:] for line in match.group(2).splitlines())
        found.append((match.group(1) is None, code))
    return found


PAGES_WITH_EXAMPLES = [page for page in sorted(PAGES.glob("*.rst")) if examples(page)]


@pytest.mark.parametrize("page", PAGES_WITH_EXAMPLES, ids=lambda page: page.name)
def test_examples_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a block that saves a file writes it here
    namespace: dict = {}
    for runs, code in examples(page):
        if runs:
            exec(compile(code, f"{page.name} example", "exec"), namespace)


@pytest.mark.skipif(not PAGES.exists(), reason="docs are not in the sdist")
def test_the_core_page_has_examples():
    found = examples(PAGES / "core.rst")
    assert sum(runs for runs, _ in found) >= 5
    assert any(not runs for runs, _ in found)
