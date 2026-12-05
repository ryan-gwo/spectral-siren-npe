# Keynote redesign quality assurance

Checked on 5 December 2026 for the 7 December classroom presentation. The inspected file hashes are recorded in [artifact_receipt.json](artifact_receipt.json).

## Native Keynote

- The final document has 13 slides at 1200 × 675 points (16:9). Their visible content is English. Keynote 16.0 reopened the saved .key document, showed no skipped slides and returned matching Chinese presenter notes for all 13. The presentation plan is 13:53.
- The editable waveforms, evidence markers, flow diagrams, charts built from shapes, and text survive import and native save. The seven embedded PDFs contain scientific result plots and typeset equations. The exported deck has zero raster image objects.
- The previous 27-slide draft and the former Avenir Next editorial deck are in separate history folders. Both Keynote files and both PDF checksums match their prior deliveries. The referenced Keynote and scientific report remain byte-for-byte intact.

## Visual review

- Exported directly from Keynote and rendered every slide at 1600 × 900. Reviewed the contact sheet with white bookends, the asymmetric opening chart, the narrative diagrams, full-width posterior plots, the calibration plot and the large fractional-precision value. Inspected each slide at presentation size for legibility of typography, scientific labels, axes, contrasting marks, vector curves and formula glyphs.
- Refined the measured-catalog axis annotations, the figure's fixed-mass mapping, the native architecture labels and the domain-shift confidence reference. The posterior panel now labels the upper prior limit instead of placing it at the chart edge. The style update covers all thirteen slides and the embedded charts. The Chinese notes refer to the recolored marks. The original titles, slide order, timing and scientific quantities were carried through.
- The reference PDF exported from Keynote confirms TeX Gyre Termes and the colors #8B1012, #2B3035, #64696F, #008D8F and #C46E2F. The shared palette is in the presentation source. The final PDF embeds Termes Regular, Bold and Italic plus STIX for the equations. Editable subscripts and unit exponents inherit their text face. Chart lettering is embedded in vector glyphs.

## Scientific check

- The opening strain is an illustrative, normalized leading-order inspiral for detector-frame chirp mass 30 solar masses. The code and native speaker notes record its scope, and Wolfram Language cross-checked the endpoint frequencies. The detector-frame feature map follows the project cosmology. The simulation flow includes the actual 150-event summary scatter of one test catalog.
- The two posterior exhibits use test IDs 0 and 3 from the frozen benchmark. The first uses the original numerical grids. The boundary case uses the original HBI grid and a 481-node re-evaluation of the original flow density, with the same enclosing-mass convention and without changing the benchmark statistics. Coverage uses the recorded 1,000-catalog original diagnostics.
- Slide 10 was cross-checked against the catalog CSV and final metrics. The fractional SD, 68% width, prior SD reduction and KL match the declared rounding. Slide 11 reuses the original recorded times and labels the single-query comparison and up-front costs. Slide 12 retains the 4D coverage departures, 10D convergence issue and the versioned real-data audit. Evidence remains conditional on the original simulation and prior.

Run the verifier from the project root.

~~~sh
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~
