# Course delivery — 7 December 2026

This delivery presents a controlled two-parameter spectral-siren validation and the measured limits of its extensions. Evidence was frozen on 5 December 2026. The full Proposal Phase 1–5 research program remains incomplete. Long training, HBI refinement and catalog downloads are paused.

## Files to use

| Artifact | Editable source | Ready-to-view copy |
|:--|:--|:--|
| Chinese course talk | [PowerPoint](spectral_siren_course_talk.pptx) | [Slide PDF](spectral_siren_course_talk.pdf) |
| English technical report | [Markdown](technical_report.md) | [Report PDF](technical_report.pdf) |
| Chinese speaking script | [Markdown](speaker_notes.md) | [Script PDF](speaker_notes.pdf) |
| Chinese discussion preparation | [Markdown](qa_preparation.md) | [Q&A PDF](qa_preparation.pdf) |

Slides 1–11 are the main talk; slides 12–17 are backup. The planned main speaking time is **9 minutes 20 seconds** (tailored for a strict 10-minute course slot with a 40-second buffer), before questions. This is a speaking plan, not a measured rehearsal. All 17 slides contain embedded presenter notes. Text, tables and shapes are editable; scientific figures and rendered equations are images. The intended font is Microsoft YaHei; use the slide PDF when presenting on a machine without it.

The source of slide titles, timing and Chinese script is [course_talk_content.json](course_talk_content.json). [build_course_slides.cjs](build_course_slides.cjs) generates the PowerPoint and speaking-script Markdown; edit the JSON first to preserve script changes on rebuild. The technical report and Q&A Markdown are edited directly.

## Supported claims

Stage A holds nuisance parameters fixed and infers $H_0$ and $\mu_m$ for $N=150$, $z_{\max}=4$. DeepSets passes nine recorded coverage gates and the two parameters' rank diagnostics on 1,000 held-out catalogs. It is compared with numerical grid HBI on 25 preselected catalogs. Grid refinement on five catalogs changes recorded summaries by at most 0.284% between 120 and 240 nodes per axis.

Independent Stage B confirmation is 14/15 for Summary and 12/15 for DeepSets; the Set Transformer run is incomplete. The second Stage C calibration audit has two models at 33/33, but the full confirmation and converged HBI reference are missing. Large-$N$, evolution and propagation outputs are partial diagnostics. GWTC-5.0 work is a data and domain-shift audit; it supplies no independent all-candidate $H_0$ posterior. These boundaries are part of the course result.

The [evidence snapshot](delivery_evidence.json) contains SHA-256 hashes for 25 stored source files, including configurations, numerical summaries, the Stage A test catalog and the partial propagation-audit log. It also records 39 receipt-verified public PE files (8.964 GB) and two verified injection files (4.084 GB). The last completed PE-prior audit covers 34 events. The manifest's older cached count is not used as the delivery count. GB here means $10^9$ bytes; partial downloads are excluded.

## Rebuild without restarting research jobs

The public checkout includes the exported materials and frozen evidence snapshot. A full rebuild and verification of the frozen input hashes require the original local checkpoints, datasets and run logs listed in that snapshot.

The archived checkout keeps the original dataset checksums and release records. Restore the frozen public inputs first using the [reproduction guide](../deliverables/README.md#rebuild-the-numerical-evidence-and-figures) so the rebuild records the original 39 verified PE files. Then run from the repository root using the existing environment:

```bash
bash reports/rebuild_course_delivery.sh
```

The script reads the cached metrics, checkpoint, HBI grids and Stage A test catalog, rebuilds six figures, refreshes the evidence snapshot, writes the PPTX and script, and exports four PDFs. It performs no training, new catalog simulation, new HBI chain or download. Rebuilding after changing source metrics creates a new snapshot; preserve the existing delivery before making research changes.

Dependencies already available on this machine are the project `.venv`, Node with PptxGenJS, Pandoc, XeLaTeX, LibreOffice and Microsoft YaHei. The script uses the existing Codex Node dependencies when `NODE_PATH` is unset, and `/Library/TeX/texbin/xelatex`. Other installations can set `NODE_PATH`, `SPECTRAL_PYTHON` and `SPECTRAL_XELATEX`. It does not install dependencies. Build logs go to `results/logs/course_delivery/`.

Scientific asset generation alone is:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python reports/build_delivery_assets.py
```

After any change, render every final PDF with Poppler and inspect it. Check extracted text as well as page images: figures and long tables can alter pagination. The current visual review records are under `results/logs/course_final/`.

Check the source hashes, PowerPoint structure and exported PDF content without rerunning inference:

```bash
.venv/bin/python reports/verify_course_delivery.py
```

The [validation record](delivery_validation.json) records exported artifact hashes and page counts, 17 slides with 17 note pages, 560 planned main-talk seconds, frozen-source integrity and the paused research-process check. This structural check complements the rendered visual review. The focused model, posterior-calibration and population tests passed (12 tests); no scientific source code was changed during course finalization.

## Research handoff

See [PROJECT_STATUS.md](../PROJECT_STATUS.md) for the exact incomplete gates and their evidence. Resume research only after revisiting the deadline and computing budget. Preserve independent test-set identities, all unsuccessful diagnostics, the staged redshift limits and the all-candidate GWTC-5.0 policy. Original pre-revision course files are retained under [archive/2026-12-05_before_course_revision](archive/2026-12-05_before_course_revision/).
