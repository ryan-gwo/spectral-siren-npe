# Presentation and report quality assurance

Checked on macOS with Keynote Creator Studio 16.0 on 5 December 2026 for the 7 December course. The QA applies to the file hashes in [artifact_receipt.json](artifact_receipt.json).

## Presentation

- Built directly from the Basic White Keynote theme via the native scripting interface and saved an actual Apple .key file. Reopened that saved document and exported the 27-slide PDF from Keynote. The exported page size is 1600 × 900 points. Body slides occupy 1–15 and backup slides 16–27 are labeled B01–B12. The source notes allocate 9:25 plus 35 seconds of class-slot reserve and give a separate 13:19 route on the same slides.
- Reopened all 27 slide notes and compared their full text to the source while ignoring whitespace and Unicode normalization. Checked editable text containers and lines on every slide. The eight scientific plot objects are embedded vector PDFs. The slide PDF contains zero raster image objects according to Poppler. The complete deck is editable in Keynote and the scientific curves are reproducible from the external plotting script.
- Rendered all 27 pages from the saved Keynote export at 65 pixels per inch. Reviewed each page in sequence, and inspected the equations, units, glyphs and charts at larger scale where needed. The checks cover title and caption positions, spacing, text overflow, line breaks, mathematical symbols, axes, contour visibility, legend color and backup labels. Note text and object extent checks produced zero flagged slides. Intended mathematical glyph fallbacks are embedded in the PDF.
- The revision corrected the precision slide's wrapped unit and text overlap, aligned the two historical points with their uncertainty bars, replaced the main redshift equations with editable subscripted text, checked the refined boundary contour, and shortened the flow-normalization text. Keynote's PDF retains correct visible shapes and glyphs. Some embedded font subsets yield imperfect ligature and mathematical character extraction in Poppler. Bounding-box validation excludes control codes from text parsing only.

## Scientific cross-checks

- Slides 4 and 9 distinguish a deterministic redshift map from the HBI/NPE posteriors. Figure contours are calculated from the Stage A density grids, with finer evaluation of the #3 NPE density. The original benchmark includes the worst normalized W₁ and the backups show #1, #29 and #24. #19 is identified as the largest fractional width discrepancy.
- Slides 10–12 matched the archived calibration and timing files and the 1,000-catalog precision replay. The exported PDF's numbers agree with the final metrics record. The \(H_0\) denominator, full interval meaning and historical timing basis appear in the deck or notes. Stage A posterior width is conditional on the fixed population and simulator.
- Independent four-dimensional reversals, higher-dimensional chain issues, failed sample-size gates and real-data limitations remain visible. The GWTC-5.0 counts and ratios match the MD5 and domain re-audit. Figures use measured results or the explicitly documented theoretical redshift calculation.
- The published sources are traceable through the [reference ledger](reference_ledger.md). The talk uses historical Planck (2020) and SH0ES (2022) results. The course materials use an English deck and the Chinese notes requested for delivery. The local course materials reviewed did not specify mandatory English delivery.

## Technical report

Compiled the separate revised source with Pandoc and XeLaTeX. Rendered the final 13-page A4 PDF at 120 pixels per inch. Inspected all pages, all nine figure captions and the references. A page break before the internal quadrature section fixed text that reached below the page's printable body. After rebuilding, compared the unchanged rendered pages pixel for pixel and reviewed the changed pages. The final PDF has no observed clipping, page-number collisions or unresolved glyphs.

## Re-run

Run from the repository root.

~~~sh
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~

The verifier checks the packaged slide files, note/readback receipt, dimensions and page counts, selected headline numbers, all input hashes, catalog row and interval integrity, and the time budgets. Manual visual review used the actual final PDF exports.
