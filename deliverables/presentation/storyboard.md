# Storyboard · 7 December 2026

**Audience** Cosmology and Galaxy Formation students and faculty. Assume familiarity with redshift and gravitational waves. Explain Bayesian probability and neural density estimation from the catalog outward.

**Question** Can simulation-based inference recover the H₀ information in the mass and distance distribution of detected binary black holes?

**Path** Use slides 1–15 for a 9:25 talk, leaving 35 seconds of the 10-minute slot. Optional script passages extend the same slides to 13:19 when the time allowance permits. Backup slides are for questions.

| Slide | Title | What the audience sees and hears | Short | Add |
|:--|:--|:--|--:|--:|
| 1 | Spectral-Siren Inference of the Hubble Constant | Introduce the test and identify the speaker, course, and date. | 0:15 | 0:03 |
| 2 | Gravitational waves offer a separate route to H₀ | Historical Planck and SH0ES intervals on the same scale. Bridge from an independent distance probe to missing redshifts. | 0:30 | 0:12 |
| 3 | A mass spectrum supplies statistical redshifts | Two schematic inputs, detector-frame mass from phase and luminosity distance from amplitude. Connect an ensemble mass scale to redshift. | 0:40 | 0:14 |
| 4 | A larger H₀ shifts a fixed peak to higher masses | Deterministic redshift curves at fixed source peak. Read horizontally at fixed distance and explain the negative joint degeneracy. | 0:35 | 0:13 |
| 5 | Stage A simulates 150 detections per catalog | Editable population → redshift → select → measure → catalog diagram. Show the two free variables, fixed model, and split sizes. | 0:38 | 0:14 |
| 6 | Bayesian inference accounts for catalog selection | Prior × likelihood and the conditional likelihood. Explain latent variables and the selection normalization in words. | 0:42 | 0:17 |
| 7 | Each training example is a whole catalog | Show the training and inference directions with the same held-out task. Explain why training needs injection labels. | 0:35 | 0:12 |
| 8 | DeepSets reads a set and the flow returns a distribution | Shared encoder, mean/SD aggregation, embedding, flow, and posterior draws. Separate model architecture from training objective. | 0:38 | 0:15 |
| 9 | DeepSets tracks the numerical HBI posteriors | 68% and 95% joint contours for #0 and #3. Report the mean and worst W₁ and refer to the refined worst-case exhibit. | 0:48 | 0:21 |
| 10 | Held-out calibration tests check different aspects | Original rank plots and an editable coverage table. Separate marginal ranks, joint TARP, and per-catalog agreement. | 0:50 | 0:25 |
| 11 | What 150 detections tell us about H₀ | Distribution of fractional posterior SD and example #0 prior/posterior. Interpret interval width, prior reduction, KL, and RMSE separately. | 0:55 | 0:24 |
| 12 | Training shifts the cost of repeated inference | Recorded CPU times, explicit outputs, one-time training, and latency ratio. | 0:27 | 0:15 |
| 13 | Calibration is less stable in the 4D tests | First test and independent confirmation of two trained 4D models. Explain how fixed mass scales and population freedom matter. | 0:40 | 0:17 |
| 14 | The GWTC-5.0 audit exposes a simulation gap | Candidate/PE availability and W₁-to-simulation percentile ratios. Explain PE proxy and selection mismatches. | 0:42 | 0:16 |
| 15 | The result is a calibrated simulation constraint | Answer the research question with scope, precision, numerical comparison and prerequisites for real catalogs. | 0:30 | 0:16 |

## Backup

| ID | Title | Use |
|:--|:--|:--|
| B1 | Stage A population and prior | Complete population values, observer-time redshift prior and the source-frame mass distribution. |
| B2 | Conditioning on a fixed count | Derive the numerator, denominator and coordinate Jacobians. |
| B3 | Why the flow estimates a posterior | Conditional KL interpretation, change of variables and finite Monte Carlo box mass. |
| B4 | Refining the HBI integrals | Separate outer-grid, selection and event quadrature checks. |
| B5 | All 25 benchmark catalogs | Median and width scatter, joint divergence and stratification. |
| B6 | The benchmark outliers | Worst distance, median and width cases, including refined HBI for #1. |
| B7 | Coverage across nominal levels | Original and repeat coverage curves, rank tests, TARP design and limits. |
| B8 | Independent checks in four and ten dimensions | Show original, fresh and partial outcomes with the 10D reference-chain issue. |
| B9 | Sample size and recombination | Compare like four-parameter models, show the individual gates and derive the prior correction. |
| B10 | Mass evolution, cutoffs and propagation | Distinguish physical degeneracies, diagnostic ablations and incomplete gates. |
| B11 | GWTC-5.0 availability and sensitivity | Counts, file checksums, per-run injection recoveries, and provenance of the published-posterior replay. |
| B12 | References | Publication records and official data release. |
