# Spectral Siren Cosmology with Simulation-Based Inference

This project uses the mass spectrum of binary black holes as a spectral siren to infer the Hubble constant, $H_0$. It compares neural posterior estimation (NPE) with hierarchical Bayesian inference (HBI) under the same simulated observation model.

The validated result is the Stage A two-parameter DeepSets comparison with numerical HBI, including simulation-based calibration on 1,000 held-out catalogs. Higher-dimensional experiments remain partial. The GWTC-5.0 work audits public search candidates, parameter-estimation files and injection sensitivity. It has yet to produce an independent all-candidate $H_0$ posterior.

## Project materials

| Item | Files |
|---|---|
| Technical report | [English PDF](reports/technical_report.pdf) · [Chinese PDF](reports/technical_report_zh.pdf) |
| English presentation | [Slide PDF](deliverables/presentation/spectral_siren_cosmology.pdf) · [Editable Keynote](deliverables/presentation/spectral_siren_cosmology.key) · [Chinese presenter notes](deliverables/presentation/presenter_notes_zh.md) |
| Chinese course presentation | [Slide PDF](reports/spectral_siren_course_talk.pdf) · [Editable PowerPoint](reports/spectral_siren_course_talk.pptx) · [Speaking notes](reports/speaker_notes.pdf) |
| Methods and results | [Research proposal](proposal_spectral_siren_npe.md) · [Project status and results](PROJECT_STATUS.md) · [Scientific audit](deliverables/validation/scientific_audit.md) |

The English deck has 14 slides including references. The Chinese course deck has 11 main slides and six backup slides. The [English delivery guide](deliverables/README.md) and [Chinese course delivery guide](reports/README.md) describe each set of materials.

The public checkout contains source code, configuration, summary metrics, figures, presentation files and public-input metadata. The raw LVK files, archived model checkpoints, simulation datasets and run logs live outside this checkout. The [public-input restore instructions](deliverables/README.md#rebuild-the-numerical-evidence-and-figures) recover the LVK inputs from pinned Zenodo releases. Rebuilding the frozen course delivery also requires the local caches listed in the [evidence snapshot](reports/delivery_evidence.json).

## Environment

From the repository root, create a Python 3.12 environment with `uv` or use the existing `.venv`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
```

## Simulation and calibration

The commands below document the research workflow; they can launch expensive runs and are not needed to rebuild the course delivery.

```bash
.venv/bin/python scripts/phase1_setup_and_exp1.py
.venv/bin/python scripts/phase2_stage_a_2d.py
.venv/bin/python scripts/phase3_stage_a_settransformer.py
.venv/bin/python scripts/phase3_stage_b_4d.py
.venv/bin/python scripts/phase3_stage_c_10d.py --config configs/phase3_stage_c_v3.yaml
.venv/bin/python scripts/phase3_exp3_ablation.py
.venv/bin/python scripts/phase3_stage_c_calibration.py
.venv/bin/python scripts/phase3_stage_c_calibration.py --adaptive
.venv/bin/python scripts/phase3_exp3_calibration.py
.venv/bin/python scripts/phase3_hbi_refinement.py stage_c
```

Stage B uses equal mixtures of two independently fitted Summary+NSF and DeepSets checkpoints. Stage C's 80k, 160k and 320k runs and fresh calibration splits remain separately reproducible. A false Stage C gate restricts downstream outputs to simulation diagnostics.

## Sample size, population evolution and propagation

```bash
.venv/bin/python scripts/phase4_train_npe.py --direct-only
.venv/bin/python scripts/phase4_train_npe.py --recombine 300 600 1000
.venv/bin/python scripts/phase3_hbi_refinement.py exp4
.venv/bin/python scripts/phase4_population_extensions.py exp5
.venv/bin/python scripts/phase4_population_extensions.py exp7
.venv/bin/python scripts/phase4_exp7_zmax_drift.py
```

Direct fits use separate catalog sets for each `N`. The recombination step uses products of posterior densities on nonoverlapping 100-event subcatalogs, with one shared prior left in the product. Its metrics include importance ESS and full calibration. The older checkpoint-transfer and forward-only results are preserved under `results/phase4/`.

## GWTC-5.0 inputs and audits

```bash
.venv/bin/python scripts/phase5_download_gwtc5.py --injections --pe --workers 2
.venv/bin/python scripts/phase5_gwtc5_audits.py
.venv/bin/python scripts/phase5_event_pe_audit.py
.venv/bin/python scripts/phase5_literature_reference.py
```

The downloader anchors to GWOSC's version 9 Zenodo records, resumes partial files and verifies MD5. At the pause, 39 receipt-verified PE files occupy 8.964 GB and two verified injection files occupy 4.084 GB, excluding partial files. The [frozen evidence](reports/delivery_evidence.json) records the verified counts. The manifest retains all 1,886 search candidates from O4b and its preceding engineering period. The injection campaign extends from O1 through O4b. The PE summary subset covers 104 events. Any all-candidate result requires a selection likelihood that includes the terrestrial background and the missing event information.

## Rebuild the report and presentation

```bash
bash reports/rebuild_course_delivery.sh
```

The [delivery guide](reports/README.md) documents dependencies, source files and rebuild behavior. The slide builder uses PptxGenJS and the project Python environment for formula images. The deck uses Microsoft YaHei for Chinese. A PDF preview is packaged beside the editable PowerPoint.
