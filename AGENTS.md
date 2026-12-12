# Notes for coding agents

sonore is a Python library for making and analyzing sounds for hearing
research (`import sonore as so`). It has one maintainer, Adrian Cho, and is
developed with AI assistance. This file is for AI coding tools; people
should start with the README and CONTRIBUTING.md.

## Read first

- [CONTRIBUTING.md](CONTRIBUTING.md): scope, setup and the rules that
  matter most for a pull request.
- [docs/design/philosophy.md](docs/design/philosophy.md): the working
  rules in full. "Code" covers names, spelling and the meaning of "frame";
  "Writing" is the rule every doc follows; "Verification and records" says
  how claims are checked.
- [docs/design/layout.md](docs/design/layout.md): what lives where.
- [docs/releasing.md](docs/releasing.md), only when asked to prepare a
  release. Agents do not publish releases.

## Commands

```bash
pip install -e ".[dev]"
python -m pytest -q                     # use python -m: it finds the installed packages
ruff check .
ruff format --check src tests tools     # not the gallery or design docs, whose code is hand-aligned
mypy
python docs/gallery/build.py            # rebuild the listening gallery (minutes)
```

A change is done when these pass and every new claim has its test or
`tools/` checker.

## Rules not written down elsewhere

- **Reasons in words; a decision's label is only a pointer.** Code,
  docstrings and tests state the reason for a design choice in plain
  words. A design document's label (C5, D4) may follow the reason as a
  pointer, with its document named: "(filterbanks.md, C5)". A bare label in
  place of a reason is rewritten when its file is next edited. The rule is
  in philosophy.md under "Code"; the `tools/` checkers keep the labels of
  the document they check.
- **Never copy or port GPL code** (Praat, parselmouth, Loris, LTFAT). Write
  from the published papers, and say so where it matters. GPL tools may be
  run as outside references in cross-checks, never copied.
- **Say only what is checked.** Do not claim more than the tests and
  checkers test, and describe renders modestly (what was done, not how
  real it sounds). Never write that Cho read the code line by line: Cho
  read the audit guides and parts of the code.
- **Downstream pins.** sonore-sketch (always with the hyphen) depends on
  `sonore>=0.10,<0.11`, and sonore-infer pins an exact version on purpose.
  A change to existing output goes in `CHANGELOG.md` with its size.
- **Docs are tested.** `tests/test_docs.py` checks the README contents
  table, README links to source lines (fix them with
  `python tools/update_readme_source_links.py`), gallery anchors and
  references, and that names cited in dated "What came of it" lines still
  exist.
- **Gallery renders differ between machines** (matplotlib versions). Commit
  re-rendered audio and figures only for pages whose code or text changed.
- **Commits** are authored as Adrian Cho, with a `Co-Authored-By` trailer
  for the AI assistant.
