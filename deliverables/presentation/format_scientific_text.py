"""Give scientific subscripts and exponents the same editable font as adjacent text."""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import groupby
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

DRAWING = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
PRES = "http://schemas.openxmlformats.org/presentationml/2006/main"
SLIDE = re.compile(r"ppt/slides/slide\d+\.xml\Z")
BASELINES = {
    "₀": ("0", -23000), "₁": ("1", -23000), "ₘ": ("m", -23000),
    "⁻": ("−", 28500), "¹": ("1", 28500),
}


def typeset_baselines(content):
    slide = ET.fromstring(content)
    changed = False
    for paragraph in slide.iter(DRAWING + "p"):
        for run in list(paragraph.findall(DRAWING + "r")):
            text = run.find(DRAWING + "t")
            properties = run.find(DRAWING + "rPr")
            if text is None or properties is None or not text.text:
                continue
            if not any(c in BASELINES for c in text.text):
                continue
            groups = groupby((BASELINES.get(c, (c, 0)) for c in text.text), key=lambda part: part[1])
            index = list(paragraph).index(run)
            for offset, (baseline, group) in enumerate(groups):
                segment = deepcopy(run)
                segment.find(DRAWING + "t").text = "".join(c for c, _ in group)
                if baseline:
                    segment.find(DRAWING + "rPr").set("baseline", str(baseline))
                paragraph.insert(index + offset, segment)
            paragraph.remove(run)
            changed = True
    return ET.tostring(slide, encoding="utf-8", xml_declaration=True) if changed else content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    ET.register_namespace("a", DRAWING[1:-1])
    ET.register_namespace("p", PRES)
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
    with ZipFile(args.source) as source, ZipFile(args.target, "x") as target:
        for entry in source.infolist():
            content = source.read(entry)
            if SLIDE.fullmatch(entry.filename):
                content = typeset_baselines(content)
            target.writestr(entry, content)


if __name__ == "__main__":
    main()
