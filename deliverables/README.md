# Spectral-Siren Inference of the Hubble Constant

Yuze Guo · Cosmology and Galaxy Formation · 7 December 2026

Start with the [editable Keynote](presentation/spectral_siren_cosmology.key) or the [PDF backup](presentation/spectral_siren_cosmology.pdf). Slides 1–15 form the 9:25 classroom route, with 35 seconds left in a 10-minute slot. The 12 backup slides are for questions. The same main slides have a 13:19 extended route in the Chinese speaking notes.

| Item | Files |
|:--|:--|
| Presentation | [Native Keynote](presentation/spectral_siren_cosmology.key), [27-page PDF](presentation/spectral_siren_cosmology.pdf), [storyboard](presentation/storyboard.md), [Chinese speaking notes](presentation/speaker_notes_zh.md) |
| Technical report | [Final report](report/technical_report.pdf), [Pandoc Markdown source](report/report_source/technical_report.md) |
| Preparation | [21-concept study guide](study/study_guide_zh.md), [23 defense questions and answers](study/defense_qa_zh.md) |
| Figures | [Publication vectors](figures/publication_quality), [projection vectors](figures/presentation_quality) |
| Science records | [Scientific audit](validation/scientific_audit.md), [final metrics](validation/final_metrics.json), [catalog precision CSV](validation/stage_a_catalog_precision.csv), [original-input manifest](validation/source_manifest.json), [references](validation/reference_ledger.md) |
| Review | [Presentation and report QA](validation/presentation_qa.md), [artifact receipt](validation/artifact_receipt.json), [completion plan](validation/completion_plan.md) |

## Reading the result

For a catalog of 150 detected BBH systems, the Stage A median H₀ posterior SD is 8.26 km s⁻¹ Mpc⁻¹, or 10.95% of the posterior median for the median catalog. The full 68% and 90% marginal interval widths have medians of 16.78 and 26.97 in Hubble units. The figure of 8.35 is the RMSE of posterior medians against the injection across 1,000 catalogs. The prior-to-posterior SD reduction is 64.25%, and the median 40-bin marginal KL is 0.883 nats. All precision measures apply to this simulator, parameterization and conditional sample size.

## Rebuild the numerical evidence and figures

Run from the repository root in the existing project environment. These commands have read access to the local HDF5 inputs and original checkpoint. They write new course outputs and intermediates. New catalog generation is limited to reproducing the small GWTC-5.0 domain-shift test. No model training, long MCMC, or network downloads are triggered. The HBI command refines three catalogs in parallel and typically takes several minutes.

~~~sh
scratch="$(mktemp -d /tmp/spectral-siren.XXXXXX)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python deliverables/analysis/stage_a_audit.py --scratch "$scratch"
.venv/bin/python deliverables/analysis/hbi_audit.py --scratch "$scratch"
.venv/bin/python deliverables/analysis/flow_box_refinement.py --scratch "$scratch"
.venv/bin/python deliverables/analysis/release_audit.py --scratch "$scratch"
.venv/bin/python deliverables/analysis/render_figures.py --scratch "$scratch"
.venv/bin/python deliverables/analysis/package_metrics.py
.venv/bin/python -m pytest -q
~~~

The stage audits retain posterior draw and comparable density arrays in the scratch directory. Use a fresh scratch directory if inputs, draw settings, or integration orders change. Source manifest hashes cover the working research inputs, including prior uncommitted and ignored files. The raw archives and checkpoint need the corresponding local research checkout. The small evidence and editable source here identify the baseline and pin the corresponding inputs. The inherited materials in the root and reports directory are useful provenance.

## Rebuild the documents

Use Keynote 16.0 on macOS with Apple Event access and locally installed Pandoc and XeLaTeX. The Keynote authoring script creates a Basic White 1600×900 document, saves it as native, closes and reopens that file, checks every presenter note, then exports PDF. Choose fresh output filenames. Figures are vector objects, and the text, layout, flow diagrams, small tables and rules are editable Keynote objects. To edit the underlying scientific curves, rerun the Python figure script.

~~~sh
out="$(mktemp -d /tmp/spectral-siren-docs.XXXXXX)"
osascript -l JavaScript deliverables/presentation/build_keynote.js "$PWD" \
  "$out/spectral_siren_cosmology.key" "$out/spectral_siren_cosmology.pdf" > "$out/keynote_receipt.json"
pandoc deliverables/report/report_source/technical_report.md \
  --resource-path=deliverables/report/report_source --pdf-engine=xelatex \
  -o "$out/technical_report.pdf"
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~

The verification command checks the packaged artifacts in this folder. The final QA record additionally documents visual review of the actual Keynote export and report. A local source/evidence commit holds the course revision. Large research data, checkpoint binaries and generated media are local.
