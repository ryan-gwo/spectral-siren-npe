---
title: "Spectral-siren cosmology with simulation-based inference"
subtitle: "Course research report · Cosmology and Galaxy Formation"
date: "5 December 2026"
lang: en-US
documentclass: scrartcl
fontsize: 11pt
geometry: margin=25mm
colorlinks: true
linkcolor: MidnightBlue
urlcolor: MidnightBlue
---

# Abstract

We test whether amortized inference can recover the Hubble constant from the mass spectrum of a detected binary black hole population. An O4a-calibrated simulator and a conditional hierarchical likelihood share the population model, selection criterion and observation kernel. Two-dimensional grid inference validates the numerical likelihood. In a four-dimensional experiment with 150 detections per catalog, Summary+NSF, DeepSets and Set Transformer posteriors pass the recorded coverage criteria. DeepSets has a median 68% $H_0$ interval width of $16.91\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ compared with $21.84\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ for the summary encoder, conditional on the simulator and its priors. Increasing training data and recalibrating the 10D models on a separate split still leave coverage failures. The GWTC-5.0 release audit retains all 1,886 search candidates and identifies 104 with public parameter-estimation summaries. Relative event-integral checks and injection sensitivity are feasible with the released data. The all-candidate cosmology comparison remains unidentified because most candidates have no released joint posterior and the selected sample requires a background likelihood.

# 1 · Physical model

A GW waveform constrains detector-frame masses and luminosity distance. In general relativity the chirp mass transforms as ${\cal M}_\mathrm{det}=(1+z){\cal M}_\mathrm{src}$. The redshift of an individual binary remains degenerate with its source-frame masses. A population feature with a common source-frame scale can break that degeneracy statistically. At low redshift, $z\simeq H_0d_L/c$, which gives a first-order distance dependence to the observed mass feature. At a fixed detector-frame mass, a larger $H_0$ implies a smaller inferred source-frame mass. The controlled distance bins in Figure 1 show this effect in the forward model. Farther bins also change the detected population through selection.

![Experiment 1. Detector-frame peak in distance bins at controlled values of $H_0$. The curves come from simulated catalogs.](results/phase1/exp1_dL_binned_peak.png){width=82%}

The reference mass model mixes a normalized truncated power law and a normalized truncated Gaussian peak over a common mass interval. The secondary mass enters through a conditional density in $q=m_2/m_1$, with $q\ge m_{\min}/m_1$. In component-mass coordinates this gives $p(m_1,m_2)=p(m_1,q)/m_1$. The redshift density is proportional to $(1+z)^{\kappa-1}\mathrm{d}V_c/\mathrm{d}z$ on a finite interval. We use $z_{\max}=4$ for the baseline, 6 for wide-prior audits, and 8 for the modified-propagation extension. The tail check extends to $z=10$.

# 2 · Inference and validation

We condition on the number of detected events. For run $r$, each observation contributes $p_r(x_i,\mathrm{det}\mid\Lambda)/P_{\mathrm{det},r}(\Lambda)$. The corresponding catalog likelihood is

$$
{\cal L}(\Lambda\mid\mathcal D,\{N_r\})
\propto \prod_r \left[P_{\mathrm{det},r}(\Lambda)^{-N_r}
\prod_{i\in r}p_r(x_i,\mathrm{det}\mid\Lambda)\right].
$$

The simulation draws until the required fixed number of events passes the noisy-SNR selection. The event representation comprises log detector-frame chirp mass, mass ratio, log distance and log-distance uncertainty. The simulated uncertainties are heteroscedastic. The numerical reference integrates the same event kernel and selection. Stage A uses a two-dimensional grid. Stage B and Stage C use boundary-aligned Gaussian quadrature inside an ensemble MCMC. A second numerical method evaluates the same likelihood with defensive importance proposals and repeats the estimate with independent proposal draws. Its effective sample size measures the reliability of the importance reference.

The neural alternatives feed a hand-crafted summary, a DeepSets encoder or a Set Transformer into a conditional neural spline flow. We also evaluate XGBoost as a point estimator. The high-dimensional flows use a probit coordinate map to preserve the prior box. On a fresh simulated catalog, simulation-based calibration (SBC) compares the injected parameter with posterior draws. We check all marginal central intervals at 50%, 68% and 90% against exact binomial confidence intervals and test joint coverage with TARP. The recalibration experiments additionally report marginal rank tests with Holm control within each model's family of tests. Log scores reward posterior density assigned to the injected parameter. We interpret interval widths with the calibration results and compare posterior distances against the numerical reference.

For the 10D follow-up we froze the previously trained flow weights. The correction fits a Gaussian base in the flow's latent coordinates, either with a constant mean or a mean depending linearly on the encoder output. We fit on 8,000 catalogs from the original validation split and selected by mean log density on another 4,000 validation catalogs. The 1,000 final test catalogs use a new simulation seed, independent of both sets. The correction defines a density, including the original flow transformation and its Jacobian.

# 3 · Calibration and the mass spectrum

The detected-tail fractions at the prespecified extreme corners are $0.0838\%$, $0.1694\%$ and $0.1484\%$ at $z_{\max}=4,6,8$, respectively. All fall below the $0.5\%$ tolerance. Changing the baseline from 4 to 6 shifts the $H_0$ posterior median by $0.00131\sigma$ and its 68% width by $0.00013\sigma$. The older $3\to4$ median shift is $0.121\sigma$ and remains in the diagnostic record. Grid refinement at Stage A changes the numerical result by a maximum relative $0.284\%$.

| Stage B method, $N=150$ | Coverage checks passed | $H_0$ 68% width | Mean true log density | Mean $H_0$ $W_1/\sigma_\mathrm{HBI}$ |
|:--|--:|--:|--:|--:|
| Summary+NSF, two seeds | 15/15 | 21.84 | −5.491 | 0.555 |
| DeepSets+NSF, two seeds | 15/15 | 16.91 | −4.999 | 0.219 |
| Set Transformer | 15/15 | 18.01 | −5.118 | 0.253 |

The widths are medians over 1,000 held-out catalogs in $\mathrm{km\,s^{-1}\,Mpc^{-1}}$. $W_1$ denotes the mean first Wasserstein distance over the existing HBI benchmarks. Its denominator is the corresponding HBI posterior standard deviation. The two-seed mixture gives equal weight to each fitted posterior. The table refers to the original Stage B split. On the fresh Exp 3 calibration catalogs, the same DeepSets mixture passes 13/15 checks, with failures at the 50% and 90% calibration levels for the redshift-rate exponent. This limits the generality of the original representation ranking. XGBoost is assessed with point-estimate errors separately from the density estimates.

![Stage B calibration on held-out synthetic catalogs. Each panel compares nominal and empirical coverage.](results/phase3/exp2_stage_b_sbc_coverage.png){width=96%}

In the 10D experiment the largest direct training split contains 320,000 catalogs. Summary, DeepSets and Set Transformer pass 30, 32 and 31 out of 33 coverage checks in that run. The follow-up latent correction selects the context-dependent Gaussian for all three models by validation log density. It passes 28, 30 and 29 checks on the fresh SBC split. The prespecified rank tests produce no Holm rejections in the follow-up. The original Stage C MCMC has a worst split-(hat R) of 1.902. These results leave the 10D representation gate closed.

Experiment 3 varies the upper mass limit, both mass limits and low-mass smoothing. Its factorial design crosses the use of a mass peak with fixed or free mass limits. For the original matched fiducial sets, freeing the limits increases the median $H_0$ interval width by 12.02 with the peak and 25.25 without it. The estimated interaction is $13.23\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, with a bootstrap interval from 11.57 to 14.76. The calibration failures in these fits make this a diagnostic result for the specified simulator. The raw metrics and the bootstrap contrast are retained with the coverage counts.

![Experiment 3. Factorial interaction in matched simulated catalogs. The uncertainty bars describe the empirical diagnostic across catalogs.](results/phase3/exp3_2x2_interaction.png){width=90%}

# 4 · Sample size, evolution and propagation

For Experiment 4, independent Summary+NSF fits are trained at each fixed sample size. Test catalogs use separate simulations, with 1,000 catalogs for each $N\in\{50,100,300,600,1000\}$. At $N=300,600,1000$, the recombination experiment splits each catalog into nonoverlapping 100-event subsets. It evaluates each normalized subset posterior and removes $K-1$ factors of the common prior when combining $K$ subsets. Importance resampling uses a defensive proposal and records effective sample size alongside the SBC and coverage results. The nominal $3\sigma$ differences of 1.87 and $1.55\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ describe the stated Planck–SH0ES reference calculation. Catalog results near those benchmarks require a calibrated joint fit.

Experiment 5 isolates specified redshift evolution from changes in the mass-spectrum family. We simulate fixed and coevolving mass limits. Matched models release the base mass limits and, for bounded evolution, the parameter $\gamma_z$ in $\mu_m(z)=\mu_{m,0}+\gamma_z z/(1+z)$. The simulated peak stays inside the physical mass interval. We also fit a single-peak model to double-peak data and a pure power law to data generated with a peak. The reported bias statistic divides the shift between the posterior median and the injected $H_0$ by the posterior standard deviation. The spread of this statistic across catalogs is distinct from posterior uncertainty in any individual fit.

For Experiment 7 the GW luminosity-distance law is $d_L^\mathrm{GW}/d_L^\mathrm{EM}=\Xi_0+(1-\Xi_0)(1+z)^{-n}$, with $n=1.91$. This distance controls SNR and the event distance kernel. The background expansion controls the comoving volume. The lower-$\Xi_0$ tail passes the detection check after the redshift ceiling is moved to 8. The 12D simulations use their own coverage gate in addition to the Stage C dependency. The real-catalog propagation gate remains closed.

<!-- PHASE4_RESULTS -->

# 5 · GWTC-5.0 release audit and external comparison

The project uses the GWOSC version 9 results-paper release. Its public search table covers O4b and the preceding engineering period, with 1,841 and 45 candidates, respectively. The O1–O4b sensitivity file has a wider observing scope. The summary contains 373 waveform-result rows across 104 events. All 104 match candidates in the 1,886-row table. The FAR thresholds of 1 and 0.25 per year mark 105 and 95 candidates. The larger recorded set includes terrestrial triggers and 1,782 candidates without a released PE summary. A sample restricted to available PE would implement a different inclusion rule.

The sensitivity audit separates semianalytic O1/O2 $\mathrm{SNR}>10$ from recovered search injections in O3 and O4. It evaluates the two FAR thresholds and the candidate-release threshold of two per day. For a new cosmology we hold the detector-frame masses and luminosity distance fixed and evaluate the target mass and rate densities at the mapped source masses and redshift. The Jacobian includes the square of the ratio of $1+z$ factors for the two masses and the ratio of the luminosity-distance derivatives. The estimate uses the official injection draw densities and mixture weights. The per-period values give contributions to the released campaign normalization.

The event audit tests a Bilby prior that is uniform in the detector-frame component masses over its declared support and uniform in source-frame time and comoving volume for the distance. We verify the analytic prior family and spin bounds before using a file. At a given population parameter vector the relative event integral is an average of $p_\mathrm{pop}(m_1^\mathrm{det},m_2^\mathrm{det},d_L\mid\Lambda)/\pi_\mathrm{PE}$ across the joint draws. This ratio is evaluated in a common set of coordinates. An event normalization constant cancels in changes with $\Lambda$. The all-candidate analysis also needs the corresponding observed variables and a terrestrial likelihood for triggers outside the PE subset.

![Domain shift on the 104 candidates with PE summaries. The observed summaries use detector-frame mass and mass-ratio proxies, while the reference consists of simulated catalogs at the fixed fiducial parameters.](results/phase5/gwtc5_domain_shift.png){width=88%}

The observed mass-ratio median is 0.701 compared with 0.813 in the simulated catalogs. Three discrepancies exceed the 95th percentile of the simulated-reference Wasserstein statistic, in mass ratio, log distance and log-distance uncertainty. The chirp-mass proxy lies within that diagnostic range. The comparison reflects the fiducial model, the observing-period difference and the use of PE summary proxies. It therefore measures a discrepancy against this simulator without identifying its cause.

Magaña Hernandez and Palmese analyze 152 BBH detections from GWTC-4.0 at FAR below one per year after excluding GW231123. Their model and sample provide an external comparison for the paired-mass likelihood. The LVK GWTC-5.0 analysis uses 236 CBC detections across observing runs and combines mass information with GW170817 and DES Year 6 for its $H_0=71.7^{+9.4}_{-7.5}\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ result. The equal-weight mixture of the public GWTC-5.0 FullPop-4.0 pure-spectral pipeline draws gives a median of 70.08 and a 68.3% interval of [56.67, 85.22], compared with the values [56.8, 70.1, 85.2] in Appendix D. The same replay for the public GWTC-4.0 power-law-plus-peak runs yields a median of 113.42, compared with 112.7 in that paper. The replays use the published posterior draws. A new fit of the Magaña Hernandez and Palmese 152-event sample is outstanding.

# 6 · Conclusions

The controlled simulations show how the detector-frame spectrum encodes the relationship between distance and redshift. The four-dimensional fixed-count experiment is the best controlled comparison. All three neural estimators meet the original split coverage requirement. The independent follow-up leaves some calibration departures and therefore limits the conclusions to that initial comparison. Allowing more mass-spectrum freedom increases both the calibration burden and the numerical convergence requirements. The GWTC-5.0 audit localizes the all-candidate blocker to the available event information and to the sample-matched terrestrial component. The project reports no cosmological posterior under that selection.

# Reproducibility

The versioned configurations in `configs/`, the simulation and audit entry points in `scripts/`, and the numerical outputs in `results/` form the computational record. Each follow-up uses separate training, calibration and final test seeds recorded in the output. The README gives the commands for reconstructing the release, verifying HDF files and rerunning the experiments. Official PE and injection files are obtained from Zenodo and verified with the released checksums. Simulated and real-catalog diagnostics have separate outputs.

# References

Ezquiaga, J. M., and Holz, D. E. 2022. “Spectral Sirens: Cosmology from the Full Mass Distribution of Compact Binaries.” *Physical Review Letters* 129, 061102. [doi:10.1103/PhysRevLett.129.061102](https://doi.org/10.1103/PhysRevLett.129.061102).

Leyde, K., Green, S. R., Toubiana, A., and Gair, J. 2024. “Gravitational Wave Populations and Cosmology with Neural Posterior Estimation.” *Physical Review D* 109, 064056. [doi:10.1103/PhysRevD.109.064056](https://doi.org/10.1103/PhysRevD.109.064056).

Talts, S., Betancourt, M., Simpson, D., Vehtari, A., and Gelman, A. 2018. “Validating Bayesian Inference Algorithms with Simulation-Based Calibration.” [arXiv:1804.06788](https://arxiv.org/abs/1804.06788).

Lemos, P., Coogan, A., Hezaveh, Y., and Perreault-Levasseur, L. 2023. “Sampling-Based Accuracy Testing of Posterior Estimators for General Inference.” [arXiv:2302.03026](https://arxiv.org/abs/2302.03026).

Magaña Hernandez, I., and Palmese, A. 2025. “Spectral Siren Cosmology from Gravitational-Wave Observations in GWTC-4.0.” [arXiv:2509.03607](https://arxiv.org/abs/2509.03607).

Abac, A. G., et al. 2026. “GWTC-5.0: Constraints on the Cosmic Expansion Rate and Modified Gravitational-Wave Propagation.” [arXiv:2605.27227v2](https://arxiv.org/abs/2605.27227v2).

LIGO, Virgo and KAGRA Collaborations. 2026. GWTC-5.0 results-paper candidate and PE releases. Zenodo [20348004](https://doi.org/10.5281/zenodo.20348004), [20348005](https://doi.org/10.5281/zenodo.20348005), and [20348006](https://doi.org/10.5281/zenodo.20348006). Search sensitivity, Zenodo [19500064](https://doi.org/10.5281/zenodo.19500064) and [19500052](https://doi.org/10.5281/zenodo.19500052).
