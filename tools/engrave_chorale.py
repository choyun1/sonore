"""Engrave the chorale that the Tuning and temperament page plays, as the score shown there.

    pip install music21 verovio
    python tools/engrave_chorale.py      # writes docs/gallery/scores/ich-bins.svg

The notes are read from ICH_BINS in docs/gallery/music/temperament.py, so the score shows
exactly the notes the page plays, in F. Soprano and alto share the upper staff, tenor and
bass the lower one. A fermata on the soprano is drawn over the upper staff and repeated under
the bass. music21 (BSD) builds a MusicXML file and Verovio (LGPL) engraves it; both are run
as outside tools and are not dependencies of sonore. The seed for Verovio's element ids is
fixed, so running the script again gives the same file.

The page reads two attributes on the SVG's root. ``data-onsets`` lists, for each beat on
which a note starts (in quarter notes from the first note), the ids of the notes sounding
then; ``data-voices`` says which staff and which layer within it hold each voice. With them
the page moves a marker over the score as the chorale plays and colors the chords it asks the
reader to listen to. The ink is ``currentColor``, so the page sets its color.
"""

import ast
import json
import re
import tempfile
from fractions import Fraction
from pathlib import Path

import music21 as m21
import verovio

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "gallery" / "music" / "temperament.py"
OUT = ROOT / "docs" / "gallery" / "scores" / "ich-bins.svg"
PICKUP = 1  # the chorale starts on the last beat of a 4/4 bar
BAR = 4
LINE_STARTS = (5, 9)  # bars that begin a new line of the score, so it shows 5, 4 and 4 bars


def read_voices():
    """The four voices of ICH_BINS, read from the page without running it."""
    text = re.search(r"^ICH_BINS = (\{.*?^\})", PAGE.read_text(), re.S | re.M).group(1)
    return ast.literal_eval(text)


def notes(text):
    """music21 notes from the page's notation, "NOTE[:beats][!]" with "|" between bars."""
    out = []
    for token in text.replace("|", " ").split():
        name, _, length = token.rstrip("!").partition(":")
        name = name[0] + name[1:].replace("b", "-")  # music21 writes a flat as "-"
        note = m21.note.Note(name, quarterLength=Fraction(length or 1))
        if token.endswith("!"):
            note.expressions.append(m21.expressions.Fermata())
        out.append(note)
    return out


def fermata(note, above):
    mark = m21.expressions.Fermata()
    mark.type, mark.placement = ("upright", "above") if above else ("inverted", "below")
    note.expressions = [mark]


def staff(voices, upper, lower, clef, line_ends):
    """One staff with two voices, stems up for the upper voice and down for the lower."""
    streams = []
    for name, stem in ((upper, "up"), (lower, "down")):
        voice = m21.stream.Stream()
        for note in notes(voices[name]):
            note.stemDirection = stem
            voice.append(note)
        for note in voice:
            if note.expressions:
                fermata(note, above=True)
            if name == "bass" and note.offset in line_ends:
                fermata(note, above=False)
        streams.append(voice)
    total = sum(note.quarterLength for note in streams[0])
    bounds = [(0, PICKUP)]
    while bounds[-1][1] < total:
        bounds.append((bounds[-1][1], bounds[-1][1] + BAR))
    part = m21.stream.Part()
    for number, (start, stop) in enumerate(bounds):
        bar = m21.stream.Measure(number=number)
        if number == 0:
            bar.append([clef, m21.key.KeySignature(-1), m21.meter.TimeSignature("4/4")])
            bar.paddingLeft = BAR - PICKUP  # an incomplete first bar, so beats count from its note
        if number in LINE_STARTS:
            bar.insert(0, m21.layout.SystemLayout(isNew=True))
        for index, voice in enumerate(streams):
            part_voice = m21.stream.Voice(id=str(index + 1))
            for note in voice:
                if start <= note.offset < stop:
                    part_voice.insert(note.offset - start, note)
            bar.insert(0, part_voice)
        if number == len(bounds) - 1:
            bar.rightBarline = m21.bar.Barline("final")  # the final double bar that ends the piece
        part.append(bar)
    return part


def main():
    voices = read_voices()
    line_ends, onset = set(), 0
    for note in notes(voices["soprano"]):
        if note.expressions:
            line_ends.add(onset)
        onset += note.quarterLength
    score = m21.stream.Score()
    score.insert(0, staff(voices, "soprano", "alto", m21.clef.TrebleClef(), line_ends))
    score.insert(0, staff(voices, "tenor", "bass", m21.clef.BassClef(), line_ends))
    score.insert(0, m21.layout.StaffGroup(list(score.parts), symbol="brace", barTogether=True))
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / "chorale.musicxml"
        score.write("musicxml", fp=xml)
        toolkit = verovio.toolkit()
        toolkit.setOptions(
            {
                "xmlIdSeed": 1,
                "breaks": "encoded",
                "pageWidth": 2100,
                "pageHeight": 3000,
                "adjustPageHeight": True,
                "scale": 45,
                "header": "none",
                "footer": "none",
                "svgViewBox": True,
                "minLastJustification": 0,
                "pageMarginLeft": 40,
                "pageMarginRight": 40,
                "pageMarginTop": 20,
                "pageMarginBottom": 20,
            }
        )
        toolkit.loadFile(str(xml))
        assert toolkit.getPageCount() == 1, "the score should fit on one page"
        svg = toolkit.renderToSVG(1)
        sounding, onsets = set(), []
        for event in toolkit.renderToTimemap():
            sounding -= set(event.get("off", []))
            sounding |= set(event.get("on", []))
            if event.get("on"):
                onsets.append([event["qstamp"], sorted(sounding)])
        data = json.dumps(onsets, separators=(",", ":"))
        # Which staff and which layer within it (counted from 0) hold each voice.
        layers = json.dumps({"soprano": [0, 0], "alto": [0, 1], "tenor": [1, 0], "bass": [1, 1]})
        svg = svg.replace("<svg ", f"<svg data-onsets='{data}' data-voices='{layers}' ", 1)
        # The page draws the score in its own ink color, which changes in dark mode.
        svg = svg.replace('color="black"', 'color="currentColor"')
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(svg)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
