"""Check frozen evidence and exported course artifacts without running research."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    evidence = json.loads((REPORTS / "delivery_evidence.json").read_text())
    for source in evidence["source_files"]:
        path = ROOT / source["path"]
        assert path.stat().st_size == source["bytes"], source["path"]
        assert sha256(path) == source["sha256"], source["path"]

    content = json.loads((REPORTS / "course_talk_content.json").read_text())
    assert len(content["main_slides"]) == 11
    assert len(content["backup_slides"]) == 6
    seconds = sum(slide["seconds"] for slide in content["main_slides"])
    assert seconds == 560
    pptx = REPORTS / "spectral_siren_course_talk.pptx"
    with zipfile.ZipFile(pptx) as package:
        assert package.testzip() is None
        slides = [name for name in package.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        notes = [name for name in package.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)]
        assert len(slides) == len(notes) == 17
        for name in package.namelist():
            if name.endswith(".xml"):
                ET.fromstring(package.read(name))
        ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
        for name in slides:
            assert ET.fromstring(package.read(name)).findall(".//a:t", ns), name
        for name in notes:
            text = "".join(ET.fromstring(package.read(name)).itertext())
            assert len(text) > 50, name

    artifacts = {}
    texts = {}
    for filename in ("technical_report.pdf", "spectral_siren_course_talk.pdf", "speaker_notes.pdf", "qa_preparation.pdf"):
        path = REPORTS / filename
        info = subprocess.check_output(["pdfinfo", str(path)], text=True)
        pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
        assert "\ufffd" not in text, filename
        assert len(text.strip()) > 300, filename
        texts[filename] = text
        artifacts[filename] = {"pages": pages, "bytes": path.stat().st_size, "sha256": sha256(path)}
        # A folio may sit below the body; prose must not run into the bottom margin.
        bbox = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", str(path), "-"]))
        ns = {"x": "http://www.w3.org/1999/xhtml"}
        if filename != "spectral_siren_course_talk.pdf":
            for number, page in enumerate(bbox.findall(".//x:page", ns), 1):
                limit = float(page.attrib["height"]) - 56
                for word in page.findall(".//x:word", ns):
                    value = "".join(word.itertext()).strip()
                    assert float(word.attrib["yMax"]) < limit or value == str(number), (filename, number, value)

    report = texts["technical_report.pdf"]
    for value in ("0.930", "0.904", "Nominal probability", "49.6%", "50.1%", "49.5%", "67.2%", "67.8%", "67.4%", "90.1%", "88.2%", "All nine nominal values", "1,782", "References"):
        assert value in report, value
    for number in range(1, 7):
        assert f"Figure {number}:" in report, number
    assert artifacts["spectral_siren_course_talk.pdf"]["pages"] == 17
    script = re.sub(r"\s+", "", texts["speaker_notes.pdf"])
    assert "第17页" in script
    qa = re.sub(r"\s+", "", texts["qa_preparation.pdf"])
    assert "18." in qa
    for path in (ROOT / "results/logs/course_delivery").glob("*pdf.log"):
        assert "Missing character" not in path.read_text(), path.name

    processes = subprocess.check_output(["ps", "-axo", "pid,command"], text=True)
    active = [line for line in processes.splitlines() if re.search(r"(?:^|\s)(?:\S*/)?python\S*\s+(?:\S*/)?scripts/phase[1-5]_", line)]
    assert not active, active
    artifacts[pptx.name] = {"slides": len(slides), "notes": len(notes), "bytes": pptx.stat().st_size, "sha256": sha256(pptx)}
    result = {"checked_date": "2026-12-05", "source_hashes_verified": len(evidence["source_files"]),
              "planned_main_seconds": seconds, "research_processes_running": active,
              "checks": "Source hashes, PPTX structure, script coverage, PDF text and bottom margin, missing glyph logs; visual review is separate.",
              "artifacts": artifacts}
    (REPORTS / "delivery_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {len(evidence['source_files'])} frozen sources, 17 slides/notes, four PDFs and paused research jobs.")


if __name__ == "__main__":
    main()
