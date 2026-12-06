# Keynote redesign quality assurance

Checked on 5 December 2026 for the 7 December classroom presentation. The inspected file hashes are recorded in [artifact_receipt.json](artifact_receipt.json).

## Native Keynote

- The edit starts from the user's saved 13-slide native document. The exact pre-edit Keynote and the PDF exported from that copy are in the user-edited archive. The current document has 14 slides at 1200 × 675 points (16:9). The first 13 carry the talk and the last is References. Keynote 16.0 reopened the saved output and read back the Chinese notes for each slide. The current cue notes allow 14:18.
- The user-edited deck retains its title treatments, diagrams, Chinese name, inline Keynote equations and edited wording except where resized or condensed for projection. The exported slide PDF contains no raster image objects. The technical report and input data are the same audited files.

## Projection review

- Checked the complete contact sheet and inspected each slide at 1600 × 900. Enlarged native text, chart annotations and the four vector plots, with adjustments to line spacing, right margins and repeated captions. This review uses the exported pages. Classroom projector calibration was outside its scope.
- Measures still use actual slide typography. In the edited native text objects, the typical increase is 4 pt. Most substantive text and labels are 23–36 pt on the 1200 × 675 canvas. The axes of the model/data plots and their visible labels were enlarged using the same data. TeX Gyre Termes and the palette from the reference remain in use.
- The 10.95% summary is 54 pt in charcoal. On the timing slide, 71.8 ms and 27.3 s are shown at equal size, and the 380× ratio is ordinary text. The conclusion uses a side note reading 150 detections with the simulation condition. The references page uses two columns with abbreviated on-slide citations and identifiers in the presenter notes.

## Scientific check

- The existing report and phase-2 records supply the plotted contours, coverage, precision, timing and caveats. The slide 8 benchmark distances remain in the notes in the user's streamlined layout. The document retains the prior limits and measured precision, along with the independent 4D failures and 10D chain issue.
- The literature references on the final slide use the records listed in the [reference ledger](reference_ledger.md). The slide groups historical cosmology papers and the GWTC-5.0 release separately from the inference and calibration sources. The original scientific figures were restyled or enlarged without a model or data change.

## Native presenter notes · 6 December 2026

The latest saved native deck supplied the baseline for this notes-only update. The standalone presenter_notes_zh.md matches the bodies of all 14 reopened slide notes. Each begins with a timed speaking cue; technical details follow the spoken sequence. Keynote also exported those notes in its slide-with-notes layout. The 14 plain slide renders before and after the write were pixel-identical at 1600 × 900. Slide order, visible text, embedded media and transitions matched. The transition and build-timing elements in before/after PowerPoint verification exports matched as well. The refreshed PDF reflects the latest user-edited native cover.

The slide 4 approximate Ωₘ ~ 0.3 caption and fixed 35-solar-mass illustrative peak are clarified in notes as Ωₘ = 0.315 and a free peak for inference. Stage A trains the untruncated linearly scaled flow, with prior-box rejection and density renormalization applied at inference.

Run the verifier from the project root.

~~~sh
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~
