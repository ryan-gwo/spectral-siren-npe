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
    ship = read(V / "native_readback.json")
    width, height = ship["deckWidth"], ship["deckHeight"]
    assert width * 9 == height * 16
    expected_ids = [f"{i:02d}" for i in range(1, 15)]
    assert [s["id"] for s in ship["slides"]] == expected_ids
    assert all(s["notesMatch"] and not s["skipped"] and s["textItems"] > 3 for s in ship["slides"])
    assert sum(s["nativeShapes"] for s in ship["slides"]) > 40, "Editable vector diagrams are missing"
    vector_count = sum(s["vectorImages"] for s in ship["slides"])
    with ZipFile(k) as package:
        names = package.namelist()
        assert package.testzip() is None
        assert "Index/Document.iwa" in names
        vectors = [name for name in names if name.startswith("Data/") and name.endswith(".pdf")]
        equation_assets = [name for name in vectors if re.fullmatch(r"Data/equation-\d+\.pdf", name)]
        assert len(vectors) - len(equation_assets) == vector_count == 7
    pdf_info = output(["pdfinfo", str(p)])
    assert re.search(r"Creator:\s+Keynote", pdf_info)
    assert re.search(rf"Page size:\s+{width} x {height} pts", pdf_info)
    text = pages(p)
    assert len(text) == 14
    assert not re.search(r"\b(backup|appendix|supplementary)\b", "\n".join(text), re.I)
    assert text[-1].strip().startswith("References")
    assert all(s in text[-1] for s in ("Ezquiaga & Holz", "Leyde et al.", "Lemos et al.", "20348004"))
    assert "Yuze Guo" in text[0] and "7 December 2026" in text[0]
    theme = read(P / "editorial_theme.json")
    reference = ROOT / theme["reference_file"]
    assert hash_file(reference) == theme["reference_sha256"], "Visual reference differs from the audited copy"
    embedded_fonts = output(["pdffonts", str(p)])
    assert all(font in embedded_fonts for font in theme["fonts"].values())
    assert "AvenirNext" not in embedded_fonts
    metrics = read(V / "final_metrics.json")
    precision = metrics["h0_precision"]
    coverage = metrics["calibration_original"]
    timing = metrics["timing"]
    features = metrics["gwtc5"]["domain_shift_recomputed"]["features"]
    expected_values = {
        8: ["Numerical HBI", "Neural posterior", "Injected truth", "68% and 95% contours"],
        9: [f'{coverage["marginals"]["H0"]["90%"]["empirical"]:.1%}',
            f'{coverage["tarp"]["90%"]["empirical"]:.1%}'],
        10: [f'{precision["fractional_sd_over_median"]["0.5"]:.2%}', f'{precision["width68"]["0.5"]:.1f}',
             f'{precision["prior_std_reduction"]["0.5"]:.0%}', f'{precision["KL_40bin_nats"]["0.5"]:.2f}'],
        11: [f'{timing["deepsets_5k_ms"]:.1f} ms', f'{timing["hbi_single_sec"]:.1f} s',
             f'{timing["per_call_ratio"]:.0f}', f'{timing["training_sec"]/60:.1f}'],
        12: [str(metrics["gwtc5"]["pe_summary_event_count"]),
             f'{metrics["stage_b_confirmation_coverage"]["deepsets_nsf"]} of 15',
             *[f'{v["observed_wasserstein"]/v["simulated_wasserstein_95th_percentile"]:.2f}' for v in features.values()]],
    }
    for page_no, values in expected_values.items():
        assert all(value in text[page_no-1] for value in values), (page_no, values)
    assert len(output(["pdfimages", "-list", str(p)]).splitlines()) == 2, "Raster images in the slide PDF"

    bounding = subprocess.check_output(["pdftotext", "-bbox", str(p), "-"])
    # Poppler exposes control codes for some Keynote-embedded glyphs without ToUnicode.
    # Replace those only for parsing the bounding boxes. Visual QA checks the glyphs.
    bounding = re.sub(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]", b"?", bounding)
    xml = ElementTree.fromstring(bounding)
    for page in xml.findall(".//{*}page"):
        assert len(page) > 6
        for word in page:
            left, top, right, bottom = (float(word.attrib[a]) for a in ("xMin","yMin","xMax","yMax"))
            assert 0 <= left <= right <= width and 0 <= top <= bottom <= height, word.text

    report_text = "\n".join(pages(report))
    assert len(pages(report)) >= 10
    assert all(x in report_text for x in ["10.95","16.78","26.97","8.35","0.883","1.902"])
    assert all(f"Figure {i}:" in report_text for i in range(1,10))
    assert "Data Release Documentation" in report_text

    notes_file = P / "presenter_notes_zh.md"
    notes = notes_file.read_text()
    sections = re.findall(r"^## (\d{2}) · (.+)$", notes, re.M)
    assert sections == [(s["id"], s["title"]) for s in ship["slides"]]
    seconds = [60*int(m)+int(s) for m,s in re.findall(r"^【(?:必讲|收尾)｜(\d+):(\d+)】", notes, re.M)]
    assert len(seconds) == 14 and 720 <= sum(seconds) <= 900
    note_bodies = re.split(r"^## \d{2} · .+$", notes, flags=re.M)[1:]
    for slide, body in zip(ship["slides"], note_bodies):
        assert hashlib.sha256(body.strip().encode()).hexdigest() == slide["presenterNoteSha256"]
    original_benchmark = metrics["benchmark_original"]
    assert f'{original_benchmark["mean_w1_H0_sigma"]:.3f}' in notes
    archive = P / "archive/2026-12-05_previous"
    prior = read(archive / "artifact_receipt.json")["artifacts"]
    for deck in (k,p):
        assert hash_file(archive / deck.name) == prior[str(deck.relative_to(D))]["sha256"]
    assert len(pages(archive / p.name)) == 27
    assert hash_file(report) == prior[str(report.relative_to(D))]["sha256"]
    editorial_archive = P / "archive/2026-12-05_editorial"
    editorial_receipt = read(editorial_archive / "artifact_receipt.json")
    for deck in (k,p):
        expected = editorial_receipt["artifacts"][str(deck.relative_to(D))]["sha256"]
        assert hash_file(editorial_archive / deck.name) == expected
    assert hash_file(editorial_archive / "speaker_notes_zh.md") == editorial_receipt["speaker_notes_sha256"]
    user_archive = P / "archive/2026-12-05_user_edited"
    user_baseline = read(user_archive / "source.json")
    assert hash_file(user_archive / k.name) == user_baseline["key_sha256"]
    assert hash_file(user_archive / p.name) == user_baseline["pdf_sha256"]
    assert len(pages(user_archive / p.name)) == 13
    records=read(V / "source_manifest.json")["sources"]
    for file in records:
        assert hash_file(ROOT / file["path"])==file["sha256"], f"Source drift: {file['path']}"
    with (V / "stage_a_catalog_precision.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["catalog_id"]) for r in rows]==list(range(1000))
    assert all(40 <= float(r["H0_q05"]) < float(r["H0_q16"]) < float(r["posterior_median"])
               < float(r["H0_q84"]) < float(r["H0_q95"]) <= 120 for r in rows)

    products = sorted(path for path in D.rglob("*") if path.is_file()
                      and path.suffix in (".pdf",".key",".svg") and "archive" not in path.parts)
    result = {
        "presentation_pages": len(text), "reference_pages": 1, "report_pages": len(pages(report)),
        "native_key_vector_pdfs": len(vectors), "native_equation_pdfs": len(equation_assets),
        "raster_image_objects_in_presentation_pdf": 0, "all_slide_notes_verified": True,
        "hidden_slides": 0, "main_seconds": sum(seconds), "verified_source_hashes": len(records),
        "archived_presentation_pages": 27,
        "reference_theme_fonts": list(theme["fonts"].values()),
        "reference_theme_sha256": theme["reference_sha256"],
        "user_baseline_key_sha256": user_baseline["key_sha256"],
        "speaker_notes_sha256": hash_file(P / "speaker_notes_zh.md"),
        "presenter_notes_sha256": hash_file(notes_file),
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
