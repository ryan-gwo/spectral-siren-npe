# Keynote redesign quality assurance

Checked on 5 December 2026 for the 7 December classroom presentation. The inspected file hashes are recorded in [artifact_receipt.json](artifact_receipt.json).

## Native Keynote

- The final document has 13 slides at 1200 × 675 points (16:9). Their visible content is English. Keynote 16.0 reopened the saved .key document, showed no skipped slides and returned matching Chinese presenter notes for all 13. The presentation plan is 13:53.
- The editable waveforms, evidence markers, flow diagrams, charts built from shapes, and text survive import and native save. The seven embedded PDFs contain scientific result plots and typeset equations. The exported deck has zero raster image objects.
- The previous 27-slide deck, its PDF and presenter notes are in the separate history directory. Their original deck and PDF checksums match the prior delivery. The scientific technical report PDF also matches its prior checksum.

## Visual review

- Exported directly from Keynote and rendered every slide at 1600 × 900. Reviewed the full contact sheet with both dark bookends, off-center opening chart, flow sequence, full-width posterior plots, single calibration plot and fractional-precision emphasis. Inspected each slide at presentation size for legibility of typography, scientific labels, axes, contrasting marks, vector curves and formula glyphs.
- Refined the measured-catalog axis annotations, the figure's fixed-mass mapping, the native architecture labels and the domain-shift confidence reference. The posterior panel now labels the upper prior limit instead of placing it at the chart edge. Updated lecture wording survived the last rebuild. Pixel comparisons localized the last changes to two text areas, which were reviewed at full size.
- The exported body and heading typefaces are Avenir Next Regular and Demi Bold. The date is italic. The equation fonts are STIX and the PDF embeds all chart and mathematical glyphs. Poppler may extract some typographic ligatures poorly, so visual review uses the rendered slide.

## Scientific check

- The opening strain is an illustrative, normalized leading-order inspiral for detector-frame chirp mass 30 solar masses. The code and native speaker notes record its scope, and Wolfram Language cross-checked the endpoint frequencies. The detector-frame feature map follows the project cosmology. The simulation flow includes the actual 150-event summary scatter of one test catalog.
- The two posterior exhibits use test IDs 0 and 3 from the frozen benchmark. The first uses the original numerical grids. The boundary case uses the original HBI grid and a 481-node re-evaluation of the original flow density, with the same enclosing-mass convention and without changing the benchmark statistics. Coverage uses the recorded 1,000-catalog original diagnostics.
- Slide 10 was cross-checked against the catalog CSV and final metrics. The fractional SD, 68% width, prior SD reduction and KL match the declared rounding. Slide 11 reuses the original recorded times and labels the single-query comparison and up-front costs. Slide 12 retains the 4D coverage departures, 10D convergence issue and the versioned real-data audit. Evidence remains conditional on the original simulation and prior.

Run the verifier from the project root.

~~~sh
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~
