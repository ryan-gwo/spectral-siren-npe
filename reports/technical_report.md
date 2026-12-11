---
title: "Spectral-Siren Inference of the Hubble Constant"
subtitle: "Simulation validation and neural posterior calibration"
date: "Course presentation · 7 December 2026"
lang: en-US
documentclass: scrartcl
fontsize: 11pt
geometry: margin=24mm
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \raggedbottom
---

# Abstract

We construct a controlled test of Hubble-constant inference from the mass distribution of detected binary black holes. An O4a-calibrated semi-analytic simulator generates fixed-count catalogs. A numerical hierarchical Bayesian inference (HBI) calculation and a DeepSets neural posterior estimator use the same population assumptions, selection rule and observation kernel. The principal experiment infers $H_0$ and the source-frame peak position $\mu_m$ from 150 detections per catalog, with all other population parameters fixed. On 1,000 held-out simulated catalogs, the DeepSets $H_0$ intervals have empirical coverage of 49.6%, 67.2% and 90.1% at nominal probabilities of 50%, 68% and 90%. Both marginal SBC rank tests and the recorded joint TARP checks pass. Across 25 selected HBI benchmarks, the mean $H_0$ Wasserstein distance is 0.151 HBI posterior standard deviations and the mean 68% width ratio is 1.010. This agreement supports a validated simulation benchmark. Independent four-dimensional checks reveal coverage departures, and ten-dimensional comparisons remain incomplete or fail their recorded gates. A GWTC-5.0 audit retains all 1,886 released O4b and engineering-period candidates but finds public PE summaries for only 104. The course result is the two-dimensional validation and the measured limits of its extension.

# 1. Physical question

Gravitational-wave observations constrain detector-frame masses and luminosity distance. For a source at redshift $z$,

$$
m^{\mathrm{det}}=(1+z)m^{\mathrm{src}},
\qquad
\mathcal M^{\mathrm{det}}=(1+z)\mathcal M^{\mathrm{src}}.
$$

A binary without a host redshift therefore has a mass-redshift degeneracy. A population feature can provide a statistical source-frame mass scale, while the gravitational-wave amplitude supplies distance. Spectral-siren cosmology uses the joint mass and distance distribution to infer cosmic expansion [1]. A real population can contain several relevant mass features, and its evolution and selection must enter the analysis.

For a fixed source feature $\mu_m$ at low redshift, its detector-frame location is approximately $\mu_m(1+H_0d_L/c)$. At fixed luminosity distance, increasing $H_0$ increases the predicted detector-frame feature mass. Conversely, at fixed observed mass and distance it decreases the inferred source mass. This accounts for the negative $H_0$–$\mu_m$ correlation in the posterior. Figure 1 isolates the redshift map. It is a deterministic illustration with $\Omega_m=0.315$, before measurement noise and detection selection.

![A source-frame feature at $35\,M_\odot$ redshifts to larger detector-frame mass at increasing luminosity distance. Curves use the project cosmology, with $H_0=50,70,90$ km s$^{-1}$ Mpc$^{-1}$.](figures/mass_scale.png){width=86%}

Experiment 1 also generated detected catalogs and measured the primary-mass feature in distance bins. Those binned modes depend on detection selection and measurement noise, in addition to the redshift map. The original plots are retained in results/phase1/. This distinction prevents the deterministic feature curve from being interpreted as a measured cosmological relation.

# 2. A fixed-count simulation benchmark

## 2.1. Population and observations

The reference primary-mass distribution combines a truncated power law and a truncated Gaussian peak. Both components are normalized over $[m_{\min},m_{\max}]$ before mixing. A conditional mass-ratio density $p(q\mid m_1)\propto q^{\beta_q}$ is normalized on $[m_{\min}/m_1,1]$. The source redshift density satisfies

$$
p(z\mid\kappa,\Omega_m)\propto
(1+z)^{\kappa-1}\frac{\mathrm dV_c}{\mathrm dz},
\qquad 0\le z\le z_{\max}.
$$

The factor $(1+z)^{-1}$ converts source-frame time to detector-frame time. The finite upper redshift is part of this model. The two-dimensional benchmark uses $z_{\max}=4$ throughout simulation and inference.

| Quantity | Stage A setting |
|:--|:--|
| Free parameters | $H_0\sim\mathcal U(40,120)$ km s$^{-1}$ Mpc$^{-1}$, $\mu_m\sim\mathcal U(25,45)\,M_\odot$ |
| Fixed mass population | $\alpha=3.4$, $\lambda_{\mathrm{peak}}=0.04$, $\sigma_m=3.5\,M_\odot$, $\beta_q=1.1$ |
| Fixed boundaries | $m_{\min}=5\,M_\odot$, $m_{\max}=85\,M_\odot$, $\delta_m=0$ |
| Fixed rate and cosmology | $\kappa=2.7$, $\Omega_m=0.315$, $\Xi_0=1$ |
| Detected events per catalog | $N=150$ |
| Training, validation, test catalogs | 54,000, 6,000, 1,000 |
| Independent simulation seeds | 1001, 2002, 3003 |

The observation vector is $x=(\ln\mathcal M^{\mathrm{obs}},q^{\mathrm{obs}},\ln d_L^{\mathrm{obs}},\sigma_{\ln d_L})$. The observation kernel depends on SNR and source orientation. A smooth distribution of distance uncertainty supplies a heteroscedastic covariate. The detection rule is $\rho_{\mathrm{obs}}\ge8$, with $\rho_{\mathrm{obs}}=\rho_{\mathrm{opt}}+\epsilon_\rho$ and $\epsilon_\rho\sim\mathcal N(0,1)$.

The SNR model is calibrated against official O4a injection sensitivities for a FAR threshold of one per year. This produces a semi-analytic approximation to search selection. The simulation benchmark tests inference under that approximation. The calibration metadata retain nonzero residuals relative to injections, and a synthetic observation kernel does not establish agreement with real event posteriors.

## 2.2. The likelihood shared by HBI and NPE

The simulator generates exactly $N$ detections, with $N$ set independently of population parameters. The corresponding conditional likelihood is

$$
\mathcal L(\Lambda\mid\mathcal D,N)
=
P_{\mathrm{det}}(\Lambda)^{-N}
\prod_{i=1}^{N} p(x_i,\mathrm{det}\mid\Lambda).
$$

Here $p(x_i,\mathrm{det}\mid\Lambda)$ includes measurement noise and detection. The same detection probability normalizes both the simulator and numerical HBI. The mass-coordinate Jacobian must also be included. For $q=m_2/m_1$, $p(m_1,m_2)=p(m_1,q)/m_1$. If events from multiple runs are analyzed in future, the conditional likelihood will use a distinct efficiency factor for each run and its observed count.

The HBI reference evaluates a two-dimensional posterior grid. A 120-by-120 grid is used in the benchmark. The refinement audit compares 60, 120 and 240 nodes per axis on five catalogs. Between 120 and 240 nodes, the maximum relative change among the reported marginal summaries is 0.284%, occurring in an $H_0$ 68% interval width. This is a parameter-grid discretization check on those five catalogs. It does not bound every numerical error in the observation kernel or establish convergence for every possible catalog.

# 3. Neural posterior estimation and calibration

DeepSets provides a permutation-invariant representation of an unordered event catalog [3]. The project aggregates the mean and standard deviation of learned event features, together with $\ln N$, and feeds that context into a conditional neural spline flow [4]. The model is trained on simulated parameter-catalog pairs by minimizing negative log posterior density,

$$
\mathbb E_{\Lambda,\mathcal D}\!
\left[-\log q_\phi\!\left(\Lambda\mid s_\psi(\mathcal D)\right)\right].
$$

The Stage A checkpoint has 329,830 parameters and five spline transforms. Its head uses a linear map and box-truncated flow. The later higher-dimensional experiments use a probit transformation. The primary result uses the original Stage A checkpoint. Learned posterior estimation for gravitational-wave population inference has been demonstrated by Leyde et al. [2], who also emphasize the limitations of combining approximate subpopulation posteriors.

Calibration is evaluated on 1,000 simulated catalogs held out from training and validation, with 1,000 posterior draws per catalog. For each parameter, SBC ranks count posterior draws below the injected value. Correct inference gives a uniform rank distribution when averaged over draws from the prior predictive model [5]. Figure 2 shows the retained histograms. The individual shaded bands are pointwise binomial ranges, and the KS tests use the complete rank distribution.

![Stage A DeepSets SBC ranks on 1,000 held-out catalogs. The KS p-values are 0.452 for $H_0$ and 0.675 for $\mu_m$. Shading is a 95% pointwise binomial range for each histogram bin.](figures/stage_a_ranks.png){width=90%}

The coverage audit inverts an exact two-sided Clopper–Pearson interval for the observed number of hits. A gate passes when the nominal probability lies inside the resulting 95% interval. Joint normalized-parameter-space coverage is checked with TARP [6]. Finite tests over an aggregate prior predictive sample can fail to detect local inaccuracies. We therefore also compare posterior shapes against numerical HBI.

# 4. Results of the two-dimensional validation

## 4.1. Posterior agreement

The HBI comparison uses 25 predetermined catalogs, comprising 20 interior cases and five cases near the prior boundaries. Figure 3 shows the first interior and first boundary case under this selection rule. Contours are reconstructed from the stored HBI grids and the existing DeepSets checkpoint, with 68% and 95% enclosed probability. The displayed NPE density is normalized on the same plotting grid.

![Posterior comparison for catalog 0 and catalog 3, selected by the existing interior/boundary rule. The two methods show the same $H_0$–$\mu_m$ degeneracy, including the prior-truncated boundary case.](figures/stage_a_overlay.png){width=93%}

| Numerical comparison across the 25 catalogs | Recorded value |
|:--|--:|
| Mean $H_0$ Wasserstein distance / HBI SD | 0.151 |
| Maximum $H_0$ Wasserstein distance / HBI SD | 0.496 |
| Mean absolute $H_0$ median difference / HBI SD | 0.154 |
| Mean ratio of $H_0$ 68% widths, NPE/HBI | 1.010 |
| Mean ratio of $\mu_m$ 68% widths, NPE/HBI | 0.995 |
| Mean two-dimensional Jensen–Shannon divergence | 0.0115 nats |

The aggregate values describe close agreement on the selected numerical benchmarks. The mean does not imply the same error for each catalog. The reported maximum $H_0$ distance is approximately half an HBI posterior standard deviation. Figure 4 retains every benchmark in the median and width comparisons.

![All 25 selected Stage A benchmarks. The diagonal marks equality between grid HBI and DeepSets posterior summaries. Axes are in km s$^{-1}$ Mpc$^{-1}$.](figures/stage_a_benchmark.png){width=89%}

## 4.2. Coverage and rank diagnostics

The DeepSets model passes all nine recorded coverage gates, covering two marginal parameters and joint TARP at three levels. The complete ranks also give $\chi^2$ p-values of 0.930 and 0.904 for $H_0$ and $\mu_m$.

| Nominal probability | $H_0$ coverage | $\mu_m$ coverage | Joint TARP |
|:--|--:|--:|--:|
| 50% | 49.6% | 50.1% | 49.5% |
| 68% | 67.2% | 67.8% | 67.4% |
| 90% | 90.1% | 90.1% | 88.2% |

All nine nominal values lie within the corresponding 95% exact binomial intervals. A 1,000-catalog test has a binomial standard error of approximately 1.6 percentage points at nominal 50% coverage, so exact equality is not expected. Figure 5 shows the full curves. These diagnostics support the accuracy of the Stage A posterior under the declared priors and simulator.

![Marginal and joint coverage. Shading shows a 95% pointwise binomial range under nominal coverage. The metric files retain the exact Clopper–Pearson gate calculation.](figures/stage_a_coverage.png){width=97%}

The Summary+NSF baseline also passes these nine interval checks, but its SBC KS p-value for $\mu_m$ is $3.85\times10^{-4}$. Interval checks at three probabilities therefore do not suffice to declare the summary posterior calibrated. This finding restricts architecture comparisons based on relative interval widths. The main quantitative conclusion is agreement between DeepSets and numerical HBI.

The original CPU timing record gives 27.31 seconds for a single grid calculation and 71.84 milliseconds for one trained DeepSets call drawing 5,000 samples. The DeepSets training took 1,967 seconds, approximately 32.8 minutes. Training and data generation are excluded from the per-call number. These measurements illustrate amortization within the recorded experiment and do not establish universal hardware performance.

# 5. What the extensions currently establish

Stage B releases the power-law slope and redshift-rate exponent in addition to $H_0$ and $\mu_m$. Its first 1,000-catalog test reports all 15 coverage checks passing for the three neural methods. A new independent confirmation split, evaluated before the pause, records 14/15 for Summary+NSF and 12/15 for DeepSets. The Set Transformer confirmation was interrupted. A separate Exp 3 split gives 13/15 for the same DeepSets mixture. Figure 6 shows the complete Summary and DeepSets results from the first confirmation. Isolated failures can occur under pointwise testing, so these counts do not by themselves identify their cause. They do prevent claiming a robust all-model calibration gate under the agreed protocol.

![Stage B original and independent confirmation counts. Both use 1,000 catalogs, with 15 marginal/joint coverage checks. The confirmation is complete for the two shown models.](figures/stage_b_confirmation.png){width=84%}

The ten-dimensional 320,000-training-catalog run passes 30/33, 32/33 and 31/33 checks for Summary, DeepSets and Set Transformer. Its original MCMC reference has a maximum split-$\hat R$ of 1.902. The first post-training latent calibration audit fails some coverage checks. A second, independently seeded follow-up has completed 33/33 checks for Summary and DeepSets, with no adjusted rank rejection. The Set Transformer portion was interrupted. The second result is retained as partial progress. Choosing between these test sets after observing their outcomes would overstate the evidence. In particular, neither a complete three-model confirmation nor a converged full HBI reference has been demonstrated.

| Extension at the 5 December pause | Completed computation | Interpretation |
|:--|:--|:--|
| Mass-boundary ablation | Fresh SBC completed for six fitted variants | Some cells fail, so the factorial comparison gate stays closed |
| Direct sample-size experiment | $N=50,100,300$ metrics completed | $N=600,1000$ runs remain incomplete |
| $N=300$ subset recombination | Three disjoint 100-event subsets, 1,000 tests | 8/15 coverage checks pass, 23 tests have importance ESS below 100 |
| Peak evolution recovery | Static free-boundary fit completed, evolving fit interrupted | Joint bias correction is pending |
| Modified propagation | $N=150$ 12D fit completed with 36/39 checks | $N=600$ and joint forecast are incomplete |
| Exp 7 $z=8\to10$ audit | $H_0$ slice evaluated, $\Xi_0$ slice interrupted | Full propagation stability gate is pending |

The $H_0$ slice in the last row changes by 0.0487 posterior standard deviations in its median and 0.0692 in its width, exceeding the 0.02 tolerance. This is a fixed-nuisance diagnostic recorded in the log, with the full output interrupted. It also illustrates why a small integrated detection tail alone cannot certify posterior stability. The baseline Stage A model and its validation remain the scope of the main inference result.

# 6. GWTC-5.0 and the conditions for a real-data result

The GWOSC documentation distinguishes O4b event information from earlier catalogs and points to Stable Release v9 parameter-estimation products [7]. The downloaded v9 search table has 1,886 unique candidates, including 1,841 from O4b and 45 from its preceding engineering period. Its PE summary has 373 waveform-result rows for 104 of those candidates. Consequently, 1,782 candidates have no matching released PE summary. The cumulative injection product spans O1 through O4b and has a different observing scope from this candidate table.

The manifest retains every candidate, as specified for this project. FAR below one and 0.25 per year are sensitivity-audit flags, marking 105 and 95 candidates. At the freeze, 39 of the 104 public PE files had verified checksum receipts (the remaining 65 files were not yet downloaded), and the last completed analytic-prior audit covers 34 event files. Both official injection files have verified checksums. No selection rule has been silently changed to produce a smaller scientific analysis sample.

For a real event, the independent HBI baseline requires joint PE posterior draws and reweighting by the corresponding PE prior in the same coordinates, alongside either a matched FAR selection threshold on the injections or an astrophysical-plus-background likelihood covering all 1,886 triggers. Even on the 104 released PE-summary proxies, our domain-shift audit shows Wasserstein distances in mass ratio, log distance, and distance uncertainty exceeding the 95th percentile of simulated catalog fluctuations around the fixed-fiducial O4a simulator. Because neither the complete public PE download nor a domain-matched selection/background likelihood is finished, the project reports a data-availability and domain-shift audit for GWTC-5.0 rather than an independently inferred real-catalog $H_0$ posterior.

The retained PE-summary comparison also changes observing sensitivity and representation relative to O4a simulations, so it cannot isolate a single physical cause. The replay of public LVK cosmological posterior files is an external consistency check on the released summaries. It does not replace inference from event posteriors and injections under a matched sample rule.

# 7. Conclusions and next steps

The two-dimensional experiment demonstrates a reproducible connection between forward simulation, selection-normalized HBI and amortized neural inference. DeepSets agrees with the grid posterior on 25 selected catalogs and passes the recorded rank and coverage diagnostics on 1,000 held-out catalogs. This is a controlled inference validation with fixed nuisance population parameters.

Higher-dimensional extensions expose limits that require further work. The next research steps are to investigate repeated calibration departures with independent validation, finish numerical-reference convergence checks, and test sample-size recombination at its intended event counts. Real-catalog work requires a common observed sample, validated event priors, matching selection and a background model for the all-candidate policy. Those requirements determine how the full Proposal Phase 1–5 program can proceed after the course delivery.

# Computational record

The course figures were rebuilt by reports/build_delivery_assets.py, which reads stored metrics, the Stage A HBI cache and its trained checkpoint. It performs no training or new catalog generation. The linear Stage A checkpoint predates two derived buffers added to the shared model head. Those buffers are reconstructed from the stored prior bounds when loading it, without changing learned weights.

The file reports/delivery_evidence.json records source paths and SHA-256 hashes, the core configuration, calibration metrics and receipt-verified local-data count. The original experiment metrics remain unchanged. Training, HBI jobs and downloads were stopped on 5 December. The file reports/README.md documents the course artifacts and their rebuild commands. The accompanying Chinese notes contain slide timings, a complete speaking script and questions for discussion.

# References

[1] Ezquiaga, J. M., and Holz, D. E. 2022. Spectral sirens: cosmology from the full mass distribution of compact binaries. *Physical Review Letters* 129, 061102. [doi:10.1103/PhysRevLett.129.061102](https://doi.org/10.1103/PhysRevLett.129.061102).

[2] Leyde, K., Green, S. R., Toubiana, A., and Gair, J. 2024. Gravitational wave populations and cosmology with neural posterior estimation. *Physical Review D* 109, 064056. [doi:10.1103/PhysRevD.109.064056](https://doi.org/10.1103/PhysRevD.109.064056).

[3] Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., and Smola, A. 2017. Deep Sets. *Advances in Neural Information Processing Systems* 30. [arXiv:1703.06114](https://arxiv.org/abs/1703.06114).

[4] Durkan, C., Bekasov, A., Murray, I., and Papamakarios, G. 2019. Neural Spline Flows. *Advances in Neural Information Processing Systems* 32. [arXiv:1906.04032](https://arxiv.org/abs/1906.04032).

[5] Talts, S., Betancourt, M., Simpson, D., Vehtari, A., and Gelman, A. 2018. Validating Bayesian Inference Algorithms with Simulation-Based Calibration. Preprint, revised 2020. [arXiv:1804.06788](https://arxiv.org/abs/1804.06788).

[6] Lemos, P., Coogan, A., Hezaveh, Y., and Perreault-Levasseur, L. 2023. Sampling-Based Accuracy Testing of Posterior Estimators for General Inference. *Proceedings of Machine Learning Research* 202, 19256–19273. [arXiv:2302.03026](https://arxiv.org/abs/2302.03026).

[7] Gravitational Wave Open Science Center. GWTC-5.0 Data Release Documentation, Stable Release v9. Accessed 5 December 2026. [GWOSC documentation](https://gwosc.org/GWTC-5.0/). Candidate release, Zenodo [20348004](https://doi.org/10.5281/zenodo.20348004). PE releases, Zenodo [20348005](https://doi.org/10.5281/zenodo.20348005) and [20348006](https://doi.org/10.5281/zenodo.20348006). Sensitivity releases, Zenodo [19500064](https://doi.org/10.5281/zenodo.19500064) and [19500052](https://doi.org/10.5281/zenodo.19500052).
