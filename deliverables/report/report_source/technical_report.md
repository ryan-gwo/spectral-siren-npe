---
title: "Spectral-Siren Inference of the Hubble Constant"
subtitle: "Simulation validation and neural posterior calibration"
author: Yuze Guo
date: "Cosmology and Galaxy Formation · 7 December 2026"
lang: en-US
documentclass: scrartcl
fontsize: 11pt
geometry: margin=22mm
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{htbp}
  - \usepackage[section]{placeins}
  - \raggedbottom
---

# Abstract

We test how well a mass and distance catalog of 150 detected binary black holes constrains the Hubble constant when the source-frame mass peak is unknown and the remaining population parameters are fixed. Numerical hierarchical Bayesian inference (HBI) and DeepSets neural posterior estimation (NPE) use the same Stage A population and a semi-analytic observation and selection model. Across 1,000 held-out simulated catalogs, the median marginal $H_0$ posterior standard deviation is $8.26\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, or 10.95% of the posterior median for the median catalog (interquartile range 8.70%--12.59%). The median full 68% interval width is $16.78\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ and median binned marginal information gain is 0.883 nats. The original marginal SBC and nine coverage checks, including joint TARP, pass, and a fresh draw repeat on the same catalogs passes the same checks. Twenty-five selected HBI comparisons yield a mean $H_0$ Wasserstein distance of 0.151 HBI posterior standard deviations and a maximum of 0.496. Refining the event and selection quadrature in three targeted catalogs changed the median by at most 0.0144 HBI standard deviations. Higher-dimensional coverage and numerical-reference issues persist. GWTC-5.0 file and distribution audits identify gaps in the observation model and catalog information required for real inference.

# 1. Scientific motivation and spectral sirens

The *Planck 2018* CMB analysis published in 2020 found $H_0=67.4\pm0.5$ km s$^{-1}$ Mpc$^{-1}$ assuming base flat $\Lambda$CDM [8]. The SH0ES Cepheid--Type Ia supernova distance ladder published in 2022 found $73.04\pm1.04$ in the same units [9]. These historical measurements motivate a probe that infers distance directly from the gravitational-wave signal. GW170817 provided a standard siren with a host redshift [10]. Binary black hole (BBH) events typically lack such an identification, creating the opportunity for a statistical redshift probe.

Gravitational-wave observations constrain detector-frame masses and luminosity distance. For a source at redshift $z$,

$$
m^{\mathrm{det}}=(1+z)m^{\mathrm{src}},
\qquad
\mathcal M^{\mathrm{det}}=(1+z)\mathcal M^{\mathrm{src}}.
$$

A binary without a host redshift therefore has a mass-redshift degeneracy. A population feature can provide a statistical source-frame mass scale, while the gravitational-wave amplitude supplies distance. Spectral-siren cosmology uses the joint mass and distance distribution to infer cosmic expansion [1]. A real population can contain several relevant mass features, and its evolution and selection must enter the analysis.

In the flat matter-plus-$\Lambda$ cosmology used here, this relation is
$$
d_L(z;H_0,\Omega_m)=\frac{c(1+z)}{H_0}
\int_0^z\frac{\mathrm dz'}{\sqrt{\Omega_m(1+z')^3+1-\Omega_m}} .
$$
The waveform amplitude depends on $d_L$ and orientation, so the distance channel is noisy. Several distance ranges separate a global source mass scale from a distance-dependent redshift distortion, subject to the population model.

For a fixed source feature $\mu_m$ at low redshift, its detector-frame location is approximately $\mu_m(1+H_0d_L/c)$. At fixed luminosity distance, increasing $H_0$ increases the predicted detector-frame feature mass. Conversely, at fixed observed mass and distance it decreases the inferred source mass. This accounts for the negative $H_0$–$\mu_m$ correlation in the posterior. Figure 1 isolates the redshift map. It is a deterministic illustration with $\Omega_m=0.315$, before measurement noise and detection selection.

![A source-frame feature at $35\,M_\odot$ redshifts to larger detector-frame mass at increasing luminosity distance. Curves use the project cosmology, with $H_0=50,70,90$ km s$^{-1}$ Mpc$^{-1}$.](../../figures/publication_quality/mass_scale.pdf){width=86%}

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

The SNR model is calibrated against official O4a injection sensitivities for a FAR threshold of one per year. This produces a semi-analytic approximation to search selection. The simulation benchmark tests inference under that approximation. The calibration metadata retain nonzero residuals relative to injections. Real event posteriors also carry parameter correlations and priors absent from these simulated summaries.

## 2.2. The likelihood shared by HBI and NPE

The simulator generates exactly $N$ detections, with $N$ set independently of population parameters. The corresponding conditional likelihood is

$$
\mathcal L(\Lambda\mid\mathcal D,N)
=
P_{\mathrm{det}}(\Lambda)^{-N}
\prod_{i=1}^{N} p(x_i,\mathrm{det}\mid\Lambda).
$$

The single-event numerator integrates the source prior over masses and redshift and averages a joint observation and detection kernel over orientation and $\rho_\mathrm{obs}\ge8$. The observation kernel depends on the same $\rho_\mathrm{obs}$ and orientation as selection. Integrating the numerator over all summaries yields $P_\mathrm{det}(\Lambda)$, so the loss or gain of detections enters the fixed-count posterior through the change in the distribution of detected events. A total-rate term drops out when conditioning on $N$. The reference has constant prior density inside the declared box and zero density outside it. Runs with different rules require a separate $P_{\mathrm{det},r}^{-N_r}$ factor per run.

For $q=m_2/m_1$, $p(m_1,m_2)=p(m_1,q)/m_1$. Stage A evaluates the numerator in detector-frame chirp mass, $q$ and luminosity distance. Its separate Jacobians are
$$
\left|\frac{\partial m_1}{\partial\mathcal M_\mathrm{det}}\right|
=\frac{(1+q)^{1/5}}{q^{3/5}(1+z)},
\qquad
\left|\frac{\partial z}{\partial d_L}\right|=\left|\frac{\partial d_L}{\partial z}\right|^{-1}.
$$
The integration code clips quadrature to physical mass and redshift support before evaluating the population. The accelerated simulator uses interpolated inverse CDFs for its rejection proposals. These are finite numerical approximations to the same generative model.

The HBI reference evaluates a two-dimensional posterior grid. A 120-by-120 grid is used in the benchmark. The refinement audit compares 60, 120 and 240 nodes per axis on five catalogs. Between 120 and 240 nodes, the maximum relative change among the reported marginal summaries is 0.284%, occurring in an $H_0$ 68% interval width. This is a parameter-grid discretization check on those five catalogs. Section 4.3 tests a different source of error by holding the parameter grid fixed and refining the internal quadrature.

# 3. Neural posterior estimation and calibration

DeepSets provides a permutation-invariant representation of an unordered event catalog [3]. The project aggregates the mean and standard deviation of learned event features, together with $\ln N$, and feeds that context into a conditional neural spline flow [4]. The model is trained on simulated parameter-catalog pairs by minimizing negative log posterior density,

$$
\mathbb E_{\Lambda,\mathcal D}\!
\left[-\log q_\phi\!\left(\Lambda\mid s_\psi(\mathcal D)\right)\right].
$$

The Stage A checkpoint has 329,830 parameters and five spline transforms. Cross-entropy decomposes into conditional entropy plus an expected KL divergence from the simulator posterior given the embedding to the learned density. An embedding can discard information about the full catalog. The legacy linear head optimizes the base flow likelihood in scaled coordinates without a box-mass term in the training loss. At inference the sampler rejects draws outside the box, and the reported physical density divides by the linear Jacobian and a Monte Carlo estimate of the box mass. The later higher-dimensional experiments use a probit transform with numerical endpoint clipping. The primary result uses the original Stage A checkpoint. Learned posterior estimation for gravitational-wave population inference has been demonstrated by Leyde et al. [2], who also emphasize the limitations of combining approximate subpopulation posteriors.

Calibration is evaluated on 1,000 simulated catalogs held out from training and validation, with 1,000 posterior draws per catalog. For each parameter, SBC ranks count posterior draws below the injected value. Correct inference gives a uniform rank distribution when averaged over draws from the prior predictive model [5]. Figure 2 shows the retained histograms. The individual shaded bands are pointwise binomial ranges, and the KS tests use the complete rank distribution.

![Stage A DeepSets SBC ranks on 1,000 held-out catalogs. The KS p-values are 0.452 for $H_0$ and 0.675 for $\mu_m$. Shading is a 95% pointwise binomial range for each histogram bin.](../../figures/publication_quality/sbc_ranks.pdf){width=90%}

The coverage audit inverts an exact two-sided Clopper–Pearson interval for the observed number of hits. A gate passes when the nominal probability lies inside the resulting 95% interval. Joint normalized-parameter-space coverage is checked with TARP [6]. Finite tests over an aggregate prior predictive sample can fail to detect local inaccuracies. We therefore also compare posterior shapes against numerical HBI.

# 4. Results of the two-dimensional validation

## 4.1. Posterior agreement

The HBI comparison uses 25 predetermined catalogs, comprising 20 interior cases and five cases near the prior boundaries. Figure 3 shows the first interior and first boundary case under this selection rule. Contours enclose 68% and 95% joint probability to numerical resolution. The NPE plotting grid uses 481 nodes per axis for the boundary case after the density audit in Section 4.3. The comparison metrics retain their original grid and draw counts.

![Posterior comparison for catalog 0 and catalog 3, selected by the existing interior/boundary rule. The two methods show the same $H_0$–$\mu_m$ degeneracy, including the prior-truncated boundary case.](../../figures/publication_quality/posterior_agreement.pdf){width=93%}

| Numerical comparison across the 25 catalogs | Recorded value |
|:--|--:|
| Mean $H_0$ Wasserstein distance / HBI SD | 0.151 |
| Maximum $H_0$ Wasserstein distance / HBI SD | 0.496 |
| Mean absolute $H_0$ median difference / HBI SD | 0.154 |
| Mean ratio of $H_0$ 68% widths, NPE/HBI | 1.010 |
| Mean ratio of $\mu_m$ 68% widths, NPE/HBI | 0.995 |
| Mean two-dimensional Jensen–Shannon divergence | 0.0115 nats |

The aggregate values describe close agreement on the selected numerical benchmarks. The mean does not imply the same error for each catalog. The reported maximum $H_0$ distance is approximately half an HBI posterior standard deviation. Figure 4 retains every benchmark in the median and width comparisons.

![All 25 selected Stage A benchmarks. The diagonal marks equality between grid HBI and DeepSets posterior summaries. Axes are in km s$^{-1}$ Mpc$^{-1}$.](../../figures/publication_quality/benchmark.pdf){width=89%}

## 4.2. Coverage and rank diagnostics

The DeepSets model passes all nine recorded coverage gates, covering two marginal parameters and joint TARP at three levels. The complete ranks also give $\chi^2$ p-values of 0.930 and 0.904 for $H_0$ and $\mu_m$.

| Nominal probability | $H_0$ coverage | $\mu_m$ coverage | Joint TARP |
|:--|--:|--:|--:|
| 50% | 49.6% | 50.1% | 49.5% |
| 68% | 67.2% | 67.8% | 67.4% |
| 90% | 90.1% | 90.1% | 88.2% |

All nine nominal values lie within the corresponding 95% exact binomial intervals. At nominal 50% coverage the binomial standard error under the reference is about 1.6 percentage points. A new draw stream on the same holdout, using the same first 1,000 draws per catalog and the original rank-jitter/TARP seed, returned $H_0$ coverage 48.2%, 68.2%, 90.0%, and TARP 49.6%, 67.4%, 88.4%. It passed 9/9 checks. The $H_0$ and $\mu_m$ KS p-values were 0.362 and 0.526. Figure 5 compares the curves. This repeat checks finite posterior-sampling variability. It shares the catalog sample with the original validation. The finite tests average over the prior-predictive population, so sensitivity to local errors is limited.

![Marginal and joint coverage. Shading shows 95% pointwise binomial ranges under nominal coverage. The repeat reuses the held-out catalogs. The metric files retain the exact Clopper–Pearson gate calculation.](../../figures/publication_quality/coverage.pdf){width=97%}

The Summary+NSF baseline also passes these nine interval checks, but its SBC KS p-value for $\mu_m$ is $3.85\times10^{-4}$. Interval checks at three probabilities therefore do not suffice to declare the summary posterior calibrated. This finding restricts architecture comparisons based on relative interval widths. The main quantitative conclusion is agreement between DeepSets and numerical HBI.

\clearpage

## 4.3. Internal quadrature and flow density

On the same 120-by-120 parameter grid, we examined the first interior case (#0), first edge case (#3) and highest recorded normalized Wasserstein case (#1). At each of two refinement levels we increased the event quadrature orders in detector-frame mass, $q$, distance, orientation and noisy SNR, as well as the number of distance-spline knots and source-mass projection nodes. The selection calculation independently increased the redshift, mass, mass-ratio and orientation orders from $(56,56,16,16)$ to $(80,80,24,32)$ and then to $(112,112,32,48)$. Maximum relative changes in $P_\mathrm{det}$ over the parameter grid were $8.38\times10^{-5}$ and $7.93\times10^{-7}$. We held the original selection denominator while refining the event numerator and then changed the denominator separately. Table values are combined shifts from the original to finest result.

| Catalog | $\Delta$ median / original HBI SD | $\Delta$ full 68% width | Joint JSD (nats) |
|:--|--:|--:|--:|
| #0 | +0.00233 | +0.366% | $1.06\times10^{-5}$ |
| #3 | +0.01433 | $-0.287$% | $4.07\times10^{-5}$ |
| #1 | +0.00449 | +0.373% | $1.69\times10^{-5}$ |

From the intermediate to the finest combined setting the largest median and width changes were 0.00545 HBI SD and 0.170%, respectively. Nine point probes at low, median and high proxy SNR checked the coupled $K_\mathrm{obs}$ at the observed-coordinate plug-in. Original to high-order point values changed by at most 0.105%, including a wider noisy-SNR window in the final point probe. The event integrals over the allowed coordinates and selection changed the normalized joint densities by less than 0.008 in total variation in these three catalogs. The cached 25 and the three refined posteriors integrate to unity within numerical precision. The tests retain existing tail cutoffs and the cosmology interpolation in the catalog integral. The results constrain numerical error in the tested cases.

The physical flow density was zero outside the prior box for the tested probes. On the original 120-by-120 grid, numerical integration of the Monte Carlo-scaled flow density departed from unity by up to 2.53%, concentrated near the narrow structure in catalog #3. On the four largest-discrepancy cases, increasing the grid to 481-by-481 and estimating box mass with 262,144 base draws reduced the largest difference to 0.0792%. This supports the box Jacobian and rejection sampling treatment and identifies coarse integration as the principal source of the observed normalization discrepancy. The original joint JSD measures grid-level agreement at its reported resolution.

## 4.4. The largest discrepancies

The worst recorded $H_0$ Wasserstein case is #1, with $W_1/\sigma_\mathrm{HBI}=0.496$ and a signed median difference of $-4.29$ km s$^{-1}$ Mpc$^{-1}$ ($-0.575$ original HBI SD). Its injection $(55.71,33.41)$ lies in the interior stratum. The HBI marginal has positive skewness 0.329, a median 2.33 SD from the lower boundary, and joint correlation $-0.691$ compared with a benchmark median of $-0.794$. In the 25 comparisons, its median log distance is lowest and the interquartile ranges of log distance and log chirp mass are largest. An exploratory comparison against the 80 other holdout catalogs within 10 Hubble units and $3\,M_\odot$ of its injected parameters puts both spreads near the 99th percentile and its median log distance near the 45th percentile. A broad catalog is a candidate explanation. This comparison does not establish that these features caused the local neural error. The refined HBI median moves by $+0.0335$ km s$^{-1}$ Mpc$^{-1}$ in #1, so the tested quadrature changes explain little of the discrepancy. Local flow approximation or information loss in the set representation remain plausible. The comparison does not distinguish them.

Case #29 has the largest absolute median difference (4.47 km s$^{-1}$ Mpc$^{-1}$) and #24 the largest absolute 68% width difference (1.86 in the same units). Case #19 has the largest fractional width difference (12.5%). Its HBI median is 1.13 SD from the closest prior boundary and its marginal skewness is $-0.870$. Boundary truncation and non-Gaussianity plausibly affect individual cases. The three targeted HBI refinements do not cover #19, #24, or #29.

![Three worst cases under distinct recorded metrics. Solid contours show the original HBI and dashed contours DeepSets. The dotted 68% HBI refinement for case #1 lies near the original HBI contour.](../../figures/publication_quality/worst_cases.pdf){width=99%}

# 5. Cosmological constraining power for 150 detections

We sampled 8,192 posterior draws from the retained Stage A model for each of the original 1,000 test catalogs. No weight fitting or catalog selection was performed. Let $m_i$, $s_i$ and $h_i$ be the posterior median, posterior SD and injected $H_0$ for catalog $i$. The equal-tailed full width for mass $p$ is $Q_{(1+p)/2}-Q_{(1-p)/2}$. The uniform $[40,120]$ prior has SD $80/\sqrt{12}=23.09$ km s$^{-1}$ Mpc$^{-1}$. Prior reduction is $1-s_i/23.09$. KL is measured on 40 equal-width bins as $\sum_j p_j\ln(40p_j)$, with posterior sample fractions $p_j$ and equal prior bin probabilities. Catalog bootstraps quantify the repeat-sample uncertainty of the median, conditional on the fitted model and the Stage A prior. The IQR describes differences among catalogs.

| Quantity | Median | 25th--75th percentiles | 95% bootstrap CI on median |
|:--|--:|--:|--:|
| Posterior SD | 8.26 | 6.68--9.66 | 8.13--8.41 |
| Full 68% width | 16.78 | 13.48--19.63 | 16.41--17.13 |
| Full 90% width | 26.97 | 21.62--31.74 | 26.50--27.50 |
| Fractional SD, $s_i/m_i$ | 10.95% | 8.70%--12.59% | 10.68%--11.16% |
| Fractional SD, $s_i/h_i$ | 10.66% | 8.49%--12.55% | 10.47%--10.91% |
| Signed median error, $m_i-h_i$ | $-0.04$ | $-5.76$--5.32 | $[-0.92, 0.47]$ |
| Absolute relative error, $\lvert m_i-h_i\rvert/h_i$ | 7.10% | 3.22%--12.05% | 6.73%--7.52% |
| Reduction in prior SD | 64.25% | 58.17%--71.09% | 63.57%--64.82% |
| Marginal binned KL (nats) | 0.883 | 0.714--1.133 | 0.862--0.907 |

Dimensional values in the table use km s$^{-1}$ Mpc$^{-1}$. The fractional SD based on $m_i$ is the precision one could report without access to truth. The injection denominator is a simulation-only diagnostic. For $s_i/m_i$, the 5th--95th percentile range is 5.46%--14.59%. Median binned KL is 0.874, 0.883 and 0.887 nats at 20, 40 and 80 bins, respectively. This marginal comparison measures concentration relative to this prior.

The RMSE of the posterior medians over catalogs was 8.35 km s$^{-1}$ Mpc$^{-1}$ (95% catalog bootstrap interval 7.98--8.73). This is a point-estimation performance metric. The signed mean error was $-0.35$ in the same units (95% CI $[-0.84,0.18]$). It changes from $+2.27$ for injected $H_0\in[40,60)$ to $-4.23$ for $[100,120)$. Finite prior support and posterior shrinkage can contribute to the latter trend even under an exactly specified model. The distribution of $(m_i-h_i)/s_i$ has median $-0.005$ and 5th--95th percentiles $[-1.680,1.548]$. We interpret this as an error diagnostic for bounded, possibly asymmetric posteriors.

![Fractional posterior SD across all test catalogs and one illustrative inference. The first preset benchmark (#0) has an injected $H_0=99.85$, posterior median 85.98 and central 68% interval [76.06, 96.95] km s$^{-1}$ Mpc$^{-1}$. The truth lies inside its central 90% interval.](../../figures/publication_quality/h0_precision.pdf){width=99%}

![Injected versus inferred $H_0$ for all catalogs with central 68% intervals (left) and standardized median errors (right).](../../figures/publication_quality/h0_errors.pdf){width=99%}

# 6. Computational performance

The original CPU timing record gives 27.31 seconds for a single grid calculation and 71.84 milliseconds for one trained DeepSets call drawing 5,000 samples. The DeepSets training took 1,967 seconds, approximately 32.8 minutes. Training and data generation are excluded from the per-call number. The latency ratio is about 380, comparing the mean of two uncontended HBI grid calls with the median of ten warmed DeepSets sampling calls. The output types, integration orders and dimensions matter. These measurements illustrate amortization for repeated catalogs under the same assumptions.

# 7. Limitations and astrophysical systematics

These constraints use the redshifted positions of the fixed lower and upper mass edges as well as the fitted peak. A known $\sigma_m$ supplies an additional scale, $\lambda_\mathrm{peak}$ sets feature contrast, and $\alpha$ affects how many events lie near each feature. The rate exponent $\kappa$ changes the distribution of sampled distances. All of these interact with mass- and distance-dependent detection. At fixed $\mu_m$ and low $z$ the redshifted peak evolves as $(1+z)\mu_m$. For the implemented linear and bounded models, $\mu_m(z)=\mu_{m,0}+\gamma_z f(z)$ with $f(z)=z$ or $z/(1+z)$. Both yield a leading detector-frame peak slope of $(\mu_{m,0}+\gamma_z)H_0/c$ near $z=0$. This local expansion illustrates the degeneracy. The Exp 3 factorial gate is closed and Exp 5's joint evolution recovery is incomplete, so the strength of the individual contributions remains uncertain.

Stage B releases the power-law slope and redshift-rate exponent in addition to $H_0$ and $\mu_m$. Its first 1,000-catalog test reports all 15 coverage checks passing for the three neural methods. A new independent confirmation split, evaluated before the pause, records 14/15 for Summary+NSF and 12/15 for DeepSets. The Set Transformer confirmation was interrupted. A separate Exp 3 split gives 13/15 for the same DeepSets mixture. The first confirmation isolates coverage departures in nuisance parameters for both models. Isolated failures can occur under pointwise testing, so these counts do not by themselves identify their cause. They do prevent claiming a robust all-model calibration gate under the agreed protocol.


The ten-dimensional 320,000-training-catalog run passes 30/33, 32/33 and 31/33 checks for Summary, DeepSets and Set Transformer. Its original MCMC reference has a maximum split-$\hat R$ of 1.902. The first post-training latent calibration audit fails some coverage checks. A second, independently seeded follow-up has completed 33/33 checks for Summary and DeepSets, with no adjusted rank rejection. The Set Transformer portion was interrupted. The second result is retained as partial progress. Choosing between these test sets after observing their outcomes would overstate the evidence. In particular, neither a complete three-model confirmation nor a converged full HBI reference has been demonstrated.

| Extension at the 5 December pause | Completed computation | Interpretation |
|:--|:--|:--|
| Mass-boundary ablation | Fresh SBC completed for six fitted variants | Some cells fail, so the factorial comparison gate stays closed |
| Direct sample-size experiment | $N=50,100,300$ separately fitted under Stage B | Only $N=50$ clears coverage and rank checks |
| $N=300$ subset recombination | Three disjoint 100-event subsets, 1,000 tests | 8/15 coverage checks pass, 23 tests have importance ESS below 100 |
| Peak evolution recovery | Static free-boundary fit completed, evolving fit interrupted | Joint bias correction is pending |
| Modified propagation | $N=150$ 12D fit completed with 36/39 checks | $N=600$ and joint forecast are incomplete |
| Exp 7 $z=8\to10$ audit | $H_0$ slice evaluated, $\Xi_0$ slice interrupted | Full propagation stability gate is pending |

The three direct sample-size runs use the same Stage B four-parameter prior, $z_{\max}=4$, static population and independent 1,000-catalog tests. Their median SD / posterior median values are 21.28%, 17.07% and 10.79%, respectively. The corresponding coverage counts are 15/15, 8/15 and 15/15, with a Holm-adjusted rejection decision for the $\mu_m$ $\chi^2$ rank test in the $N=300$ experiment (raw $p=0.00156$). These outputs indicate decreasing reported widths and provide one calibrated sample-size point. They do not support an empirical scaling law or a population-based event-count target for the Hubble tension. The Stage A $N=150$ result uses a different prior and parameter space. The earlier checkpoint-transfer experiment is a distinct diagnostic.

For conditionally independent subsets $D_k$, exact subset posteriors give $p(\Lambda\mid D)\propto\prod_k p(\Lambda\mid D_k)/p(\Lambda)^{K-1}$. Approximation errors can compound where the subset densities overlap, and importance weights can concentrate on a few proposed draws. The $N=300$ recombination results therefore diagnose an unvalidated computational strategy rather than a stronger constraint.

The $H_0$ slice in the last row changes by 0.0487 posterior standard deviations in its median and 0.0692 in its width, exceeding the 0.02 tolerance. This is a fixed-nuisance diagnostic recorded in the log, with the full output interrupted. It also illustrates why a small integrated detection tail alone cannot certify posterior stability. The baseline Stage A model and its validation remain the scope of the main inference result.

# 8. GWTC-5.0 and the conditions for a real-data result

The GWOSC documentation distinguishes O4b event information from earlier catalogs and points to Stable Release v9 parameter-estimation products [7]. The downloaded v9 search table has 1,886 unique candidates, including 1,841 from O4b and 45 from its preceding engineering period. Its PE summary has 373 waveform-result rows for 104 of those candidates. Consequently, 1,782 candidates have no matching released PE summary. The cumulative injection product spans O1 through O4b and has a different observing scope from this candidate table.

The manifest retains every candidate, as specified for this project. FAR below one and 0.25 per year are sensitivity-audit flags, marking 105 and 95 candidates. At the freeze, 39 of the 104 public PE files had verified checksum receipts (the remaining 65 files were not yet downloaded), and the last completed analytic-prior audit covers 34 event files. We recomputed MD5 directly for the two HDF5 summaries, 39 local joint PE files, and two official injection files. Replaying the injection audit confirmed 2,504,653 and 2,959,534 released rows (cumulative and O4ab). Both products recover 482,163 O4a and 504,666 O4b injections at FAR below one per year. These are sensitivity-audit counts under a specified threshold.

For a real event, the independent HBI baseline requires joint PE posterior draws and reweighting by the corresponding PE prior in the same coordinates, alongside either a matched FAR selection threshold on the injections or an astrophysical-plus-background likelihood covering all 1,886 triggers. Even on the 104 released PE-summary proxies, our domain-shift audit shows Wasserstein distances in mass ratio, log distance, and distance uncertainty exceeding the 95th percentile of simulated catalog fluctuations around the fixed-fiducial O4a simulator. Because neither the complete public PE download nor a domain-matched selection/background likelihood is finished, the project reports a data-availability and domain-shift audit for GWTC-5.0 rather than an independently inferred real-catalog $H_0$ posterior.

The retained PE-summary comparison also changes observing sensitivity and representation relative to O4a simulations, so it cannot isolate a single physical cause. The equal-pipeline-weight replay of LVK's public FullPop-4.0 spectral-only files yields $70.08$ with a 68.3% equal-tailed interval $[56.67,85.22]$ km s$^{-1}$ Mpc$^{-1}$, close to the versioned paper's Table 11 [11]. It tests the published sample representation. The independent project likelihood has yet to meet its real-catalog gate.

![Observed Wasserstein distances in PE-summary proxies relative to the 95th percentile of fixed-fiducial simulated catalog variation. Each ratio uses its own feature scale.](../../figures/publication_quality/domain_shift.pdf){width=88%}

# 9. Conclusions

The two-dimensional experiment demonstrates a reproducible connection between forward simulation, selection-normalized HBI and amortized neural inference. DeepSets recovers the key two-parameter structure in a comparison with 25 numerical posteriors. The original and repeated held-out diagnostics support calibration under the specified prior prediction. For 150 detections, a typical fractional posterior SD is 10.95% under the fixed nuisance population and an O4a-inspired observation model. The selected HBI refinements support using the numerical grids as a reference with known limits, and they leave the worst recorded local offset evident. These results establish a controlled inference benchmark with measured cosmological information.

Higher-dimensional extensions expose limits that require further work. The next research steps are to investigate repeated calibration departures with independent validation, finish numerical-reference convergence checks, and test sample-size recombination at its intended event counts. Real-catalog work requires a common observed sample, validated event priors, matching selection and a background model for the all-candidate policy. Those requirements determine how the full Proposal Phase 1–5 program can proceed after the course delivery.

# Computational record


This revision retains the original simulation snapshots and weights. The experiment source is \texttt{scripts/phase2\_stage\_a\_2d.py}, its configuration is \texttt{configs/stage\_a\_2d.yaml}, and the HBI, catalog simulator and flow heads are in \texttt{src/spectral\_siren\_npe}. The \texttt{deliverables/analysis} commands load the original checkpoint on CPU. They reconstruct two derived buffers from the saved bounds and preserve all trained weights. Separate split hashes and training-only normalization checks yielded no shared byte-identical catalogs and matched the archived training statistic buffers. Numerical convergence was audited with deterministic fresh integration, keeping the original results.

The analysis uses the original holdout generation seed 3003, a posterior draw seed of 120705, the implementation's original calibration seed 502 for the repeat, and 2,500 catalog bootstrap resamples (seed 120706). The validation folder contains per-catalog CSV, posterior and convergence metrics, local data hashes, and source provenance. Reproduction starts in the project root using the README in the deliverables folder. No retraining, expanded observational fit or bulk downloading was part of the revision.

# References

[1] Ezquiaga, J. M., and Holz, D. E. 2022. Spectral sirens: cosmology from the full mass distribution of compact binaries. *Physical Review Letters* 129, 061102. [doi:10.1103/PhysRevLett.129.061102](https://doi.org/10.1103/PhysRevLett.129.061102).

[2] Leyde, K., Green, S. R., Toubiana, A., and Gair, J. 2024. Gravitational wave populations and cosmology with neural posterior estimation. *Physical Review D* 109, 064056. [doi:10.1103/PhysRevD.109.064056](https://doi.org/10.1103/PhysRevD.109.064056).

[3] Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., and Smola, A. 2017. Deep Sets. *Advances in Neural Information Processing Systems* 30. [arXiv:1703.06114](https://arxiv.org/abs/1703.06114).

[4] Durkan, C., Bekasov, A., Murray, I., and Papamakarios, G. 2019. Neural Spline Flows. *Advances in Neural Information Processing Systems* 32. [arXiv:1906.04032](https://arxiv.org/abs/1906.04032).

[5] Talts, S., Betancourt, M., Simpson, D., Vehtari, A., and Gelman, A. 2018. Validating Bayesian Inference Algorithms with Simulation-Based Calibration. Preprint, revised 2020. [arXiv:1804.06788](https://arxiv.org/abs/1804.06788).

[6] Lemos, P., Coogan, A., Hezaveh, Y., and Perreault-Levasseur, L. 2023. Sampling-Based Accuracy Testing of Posterior Estimators for General Inference. *Proceedings of Machine Learning Research* 202, 19256–19273. [arXiv:2302.03026](https://arxiv.org/abs/2302.03026).

[7] Gravitational Wave Open Science Center (2026). GWTC-5.0 Data Release Documentation, Stable Release v9. Accessed 5 December 2026. [GWOSC documentation](https://gwosc.org/GWTC-5.0/). Candidate release, Zenodo [20348004](https://doi.org/10.5281/zenodo.20348004). PE releases, Zenodo [20348005](https://doi.org/10.5281/zenodo.20348005) and [20348006](https://doi.org/10.5281/zenodo.20348006). Sensitivity releases, Zenodo [19500064](https://doi.org/10.5281/zenodo.19500064) and [19500052](https://doi.org/10.5281/zenodo.19500052).


[8] Planck Collaboration. 2020. Planck 2018 results. VI. Cosmological parameters. *Astronomy & Astrophysics* 641, A6. [doi:10.1051/0004-6361/201833910](https://doi.org/10.1051/0004-6361/201833910).

[9] Riess, A. G., Yuan, W., Macri, L. M., et al. 2022. A Comprehensive Measurement of the Local Value of the Hubble Constant with 1 km s$^{-1}$ Mpc$^{-1}$ Uncertainty from the Hubble Space Telescope and the SH0ES Team. *Astrophysical Journal Letters* 934, L7. [doi:10.3847/2041-8213/ac5c5b](https://doi.org/10.3847/2041-8213/ac5c5b).

[10] Abbott, B. P., et al. 2017. A gravitational-wave standard siren measurement of the Hubble constant. *Nature* 551, 85--88. [arXiv:1710.05835](https://arxiv.org/abs/1710.05835).

[11] LIGO Scientific Collaboration, Virgo Collaboration and KAGRA Collaboration. 2026. GWTC-5.0: Constraints on the Cosmic Expansion Rate and Modified Gravitational-wave Propagation. Version used for the spectral-only comparison is [arXiv:2605.27227v2](https://arxiv.org/abs/2605.27227v2), Appendix D, Table 11. Sample release [doi:10.5281/zenodo.20378418](https://doi.org/10.5281/zenodo.20378418).
