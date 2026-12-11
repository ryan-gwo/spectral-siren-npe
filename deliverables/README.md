# Spectral-Siren Inference of the Hubble Constant

Yuze Guo · Cosmology and Galaxy Formation · 7 December 2026

The current classroom deck has 13 English content slides and a dedicated reference page. The [Chinese presenter cues](presentation/presenter_notes_zh.md) give a 14:18 speaking plan and optional technical prompts for questions. The [user-edited baseline](presentation/archive/2026-12-05_user_edited/spectral_siren_cosmology.key) and [previous editorial version](presentation/archive/2026-12-05_editorial/spectral_siren_cosmology.key) are archived separately.

| Item | Files |
|:--|:--|
| Presentation | [Native Keynote](presentation/spectral_siren_cosmology.key), [14-page PDF](presentation/spectral_siren_cosmology.pdf), [storyboard](presentation/storyboard.md), [Presenter cues](presentation/presenter_notes_zh.md), [earlier rehearsal script](presentation/speaker_notes_zh.md) |
| Technical report | [Final report](report/technical_report.pdf), [Pandoc Markdown source](report/report_source/technical_report.md) |
| Preparation | [21-concept study guide](study/study_guide_zh.md), [23 defense questions and answers](study/defense_qa_zh.md) |
| Figures | [Publication vectors](figures/publication_quality), [Classroom projection charts](figures/presentation_quality/projector), [earlier editorial vectors](figures/presentation_quality/editorial) |
| Science records | [Scientific audit](validation/scientific_audit.md), [final metrics](validation/final_metrics.json), [catalog precision CSV](validation/stage_a_catalog_precision.csv), [original-input manifest](validation/source_manifest.json), [references](validation/reference_ledger.md) |
| Review | [Presentation QA](validation/presentation_qa.md), [artifact receipt](validation/artifact_receipt.json), [original completion plan](validation/completion_plan.md) |

The editable Keynote is the copy from the project folder at publication. Its package integrity was checked and its SHA-256 differs from the historical artifact receipt. The published slide PDF matches the receipt.

## Reading the result

For a catalog of 150 detected BBH systems, the Stage A median H₀ posterior SD is 8.26 km s⁻¹ Mpc⁻¹, or 10.95% of the posterior median for the median catalog. The full 68% and 90% marginal interval widths have medians of 16.78 and 26.97 in Hubble units. The figure of 8.35 is the RMSE of posterior medians against the injection across 1,000 catalogs. The prior-to-posterior SD reduction is 64.25%, and the median 40-bin marginal KL is 0.883 nats. All precision measures apply to this simulator, parameterization and conditional sample size.

## Rebuild the numerical evidence and figures

The public checkout includes the exported materials, audit summaries and public-release metadata. Full numerical replay and the original delivery verification require the local caches and the styling reference named in the [source manifest](validation/source_manifest.json).

The archive keeps the original Stage A catalog splits, model checkpoints, HBI grids and audit outputs. The raw public files are available from the pinned Zenodo releases on demand. From the repository root, list the archived inputs with `.venv/bin/python deliverables/analysis/restore_public_inputs.py --list`. Run the same command without `--list` before replaying the GWTC-5.0 release audit or rebuilding the older course package in `reports/`. It restores exactly the original 39 event PE files, two injection files, two summary tables and four published posterior files and verifies their MD5 checksums. Add `--o4a` if rerunning the Phase 1 detector calibration. The existing Phase 3 and Phase 4 research scripts regenerate simulation training and validation caches from their configured seeds.

Run the following commands from the repository root in the existing project environment after restoring the public inputs. They write new course outputs and intermediates. New catalog generation is limited to reproducing the small GWTC-5.0 domain-shift test. No model training, long MCMC, or network downloads are triggered by these commands. The HBI command refines three catalogs in parallel and typically takes several minutes.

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

The stage audits retain posterior draw and comparable density arrays in the scratch directory. Use a fresh scratch directory if inputs, draw settings, or integration orders change. Source manifest hashes cover the working research inputs, including prior uncommitted and ignored files. The frozen evidence pins the public archives and local checkpoint used for the course report.

## Rebuild the documents

The classroom version edits the preserved user-modified Keynote directly in Keynote 16.0. The rebuild uses TeX Gyre Termes and the existing Python environment to redraw four vector scientific charts with larger labels. Choose a fresh output directory.

~~~sh
out="$(mktemp -d /tmp/spectral-siren-docs.XXXXXX)"
base=deliverables/presentation/archive/2026-12-05_user_edited/spectral_siren_cosmology.key
charts=deliverables/figures/presentation_quality/projector
.venv/bin/python deliverables/presentation/render_editorial.py --projector --out "$charts"
osascript -l JavaScript deliverables/presentation/edit_for_projection.js \
  "$PWD/$base" "$PWD/$charts" "$PWD/deliverables/presentation/speaker_notes_zh.md" \
  "$out/spectral_siren_cosmology.key" "$out/spectral_siren_cosmology.pdf" > "$out/native_readback.json"
~~~

To apply the current cue notes to a native copy, use the saved Keynote as the starting point. The script verifies each slide title, updates presenter notes and reads them back.

~~~sh
osascript -l JavaScript deliverables/presentation/write_presenter_notes.js \
  "$out/spectral_siren_cosmology.key" "$PWD/deliverables/presentation/presenter_notes_zh.md"
~~~

The earlier editorial construction remains reproducible with the archived 13-slide notes and the source in local commit 5189cd5.

The separate report source uses Pandoc with XeLaTeX.

~~~sh
pandoc deliverables/report/report_source/technical_report.md \
  --resource-path=deliverables/report/report_source --pdf-engine=xelatex \
  -o "$out/technical_report.pdf"
~~~

Verify the artifacts already in the delivery directory from the repository root.

~~~sh
.venv/bin/python deliverables/analysis/verify_delivery.py
~~~

Keynote text, charts built from vector shapes and diagrams remain editable. The scientific result plots and typeset equations are embedded vector PDFs. The [presentation QA](validation/presentation_qa.md) records the final render checks. The exported files and archived deck versions accompany the authoring sources.
