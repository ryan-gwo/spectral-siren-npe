"""Verify the packaged report, deck, timing and numerical sources without modifying them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "deliverables"
P = D / "presentation"
V = D / "validation"


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output(cmd):
    return subprocess.check_output(cmd, text=True)


def read(path):
    return json.loads(path.read_text())


def pages(pdf):
    return output(["pdftotext", "-layout", str(pdf), "-"]).rstrip("\f\n").split("\f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-receipt", action="store_true")
    args = parser.parse_args()
    k = P / "spectral_siren_cosmology.key"
    p = P / "spectral_siren_cosmology.pdf"
    report = D / "report/technical_report.pdf"
    with ZipFile(k) as package:
        names = package.namelist()
        assert package.testzip() is None
        assert "Index/Document.iwa" in names
        vectors = [name for name in names if name.startswith("Data/") and name.endswith(".pdf")]
        assert len(vectors) >= 8
    pdf_info = output(["pdfinfo", str(p)])
    assert re.search(r"Page size:\s+1600 x 900 pts", pdf_info)
    text = pages(p)
    assert len(text) == 27
    assert all(f"BACKUP  {i:02d}" in re.sub(r" {3,}", "  ", text[14+i]) or
               f"BACKUP {i:02d}" in text[14+i] for i in range(1,13))
    assert "Yuze Guo" in text[0] and "7 December 2026" in text[0]
    metrics = read(V / "final_metrics.json")
    assert all(s in text[10] for s in [
        f'{metrics["h0_precision"]["fractional_sd_over_median"]["0.5"]*100:.2f}%',
        f'{metrics["h0_precision"]["width68"]["0.5"]:.1f}',
        f'{metrics["h0_precision"]["KL_40bin_nats"]["0.5"]:.2f}',
    ])
    assert all(s in text[8] for s in [
        f'{metrics["benchmark_original"]["mean_w1_H0_sigma"]:.3f}',
        f'{metrics["benchmark_original"]["max_w1_H0_sigma"]:.3f}',
    ])
    assert "90.1%" in text[9] and "88.2%" in text[9]
    assert "1,886" in text[13] and "104" in text[13]
    assert "14 / 15" in text[12] and "12 / 15" in text[12]
    assert "0.08%" in text[17]
    assert all(s in text[20] for s in ["0.496","4.47","1.86","12.5%"])
    image_lines = output(["pdfimages", "-list", str(p)]).splitlines()
    assert len(image_lines)==2, "Raster images in the backup slide PDF"

    bounding = subprocess.check_output(["pdftotext", "-bbox", str(p), "-"])
    # Poppler exposes control codes for some Keynote-embedded glyphs without ToUnicode.
    # Replace those only for parsing the bounding boxes. Visual QA checks the glyphs.
    bounding = re.sub(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]", b"?", bounding)
    xml = ElementTree.fromstring(bounding)
    for page in xml.findall(".//{*}page"):
        assert len(page) > 6
        for word in page:
            left, top, right, bottom = (float(word.attrib[a]) for a in ("xMin","yMin","xMax","yMax"))
            assert 0 <= left <= right <= 1600 and 0 <= top <= bottom <= 900, word.text

    report_text = "\n".join(pages(report))
    assert len(pages(report)) >= 10
    assert all(x in report_text for x in ["10.95","16.78","26.97","8.35","0.883","1.902"])
    assert all(f"Figure {i}:" in report_text for i in range(1,10))
    assert "Data Release Documentation" in report_text

    notes = (P / "speaker_notes_zh.md").read_text()
    ids = re.findall(r"^## (\d{2}|B\d{2}) · ",notes,re.M)
    expected_ids = [f"{i:02d}" for i in range(1,16)]+[f"B{i:02d}" for i in range(1,13)]
    assert ids == expected_ids
    seconds = [list(map(int,pair)) for pair in re.findall(r"\*\*时间\*\* (\d+) 秒，扩展 \+(\d+) 秒",notes)]
    assert len(seconds)==15 and sum(a for a,_ in seconds)==565 and sum(a+b for a,b in seconds)==799
    ship = read(V / "native_readback.json")
    assert ship["deckWidth"]==1600 and ship["deckHeight"]==900
    assert [s["id"] for s in ship["slides"]]==expected_ids
    assert all(s["notesMatch"] and s["noteCharacters"]>100 and s["textItems"]>3 for s in ship["slides"])
    assert not ship["geometryFlags"]
    records=read(V / "source_manifest.json")["sources"]
    for file in records:
        assert hash_file(ROOT / file["path"])==file["sha256"], f"Source drift: {file['path']}"
    with (V / "stage_a_catalog_precision.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["catalog_id"]) for r in rows]==list(range(1000))
    assert all(40 <= float(r["H0_q05"]) < float(r["H0_q16"]) < float(r["posterior_median"])
               < float(r["H0_q84"]) < float(r["H0_q95"]) <= 120 for r in rows)

    products=sorted(path for path in D.rglob("*") if path.is_file() and
                    path.suffix in (".pdf",".key",".svg") and "report_source" not in path.parts)
    result = {
        "presentation_pages": 27, "report_pages": len(pages(report)), "native_key_vector_pdfs": len(vectors),
        "raster_image_objects_in_presentation_pdf": 0, "all_slide_notes_verified": True,
        "main_seconds": 565, "extended_seconds":799, "verified_source_hashes": len(records),
        "artifacts": {str(path.relative_to(D)): {"bytes": path.stat().st_size, "sha256": hash_file(path)}
                      for path in products},
    }
    if args.write_receipt:
        (V / "artifact_receipt.json").write_text(json.dumps(result, indent=2)+"\n")
    else:
        assert read(V / "artifact_receipt.json") == result, "Packaged artifacts differ from their verification receipt"
    print(f"Verified {result['presentation_pages']} slides, {result['report_pages']} report pages, "
          f"{len(records)} input hashes, and {len(products)} generated artifacts.")


if __name__ == "__main__":
    main()
