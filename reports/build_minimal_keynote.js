// Build a minimalist white-paper / black-text academic Keynote deck inside the user's .key file.
// Idempotent: always resets target .key from the preserved original archive copy before building.

ObjC.import("Foundation");

const ROOT = "/Users/ryan/Courses/Cosmology and Galaxy Formation/spectral-siren-npe";
const ORIGINAL_BAK = ROOT + "/reports/archive/Inference_of_H0_original_20261205.key";
const TARGET_KEY = ROOT + "/Inference of Based on BHB Mass Spectrum.key";
const QA_DIR = "/tmp/keynote_qa";
const QA_PDF = QA_DIR + "/minimal_deck.pdf";

const BURGUNDY = [30451, 0, 3981];
const BLACK = [0, 0, 0];
const GRAY = [23000, 23000, 23000];

const FONT_REG = "TeXGyreTermes-Regular";
const FONT_BOLD = "TeXGyreTermes-Bold";
const FONT_ITALIC = "TeXGyreTermes-Italic";

function runShell(cmd) {
  const task = $.NSTask.alloc.init;
  task.launchPath = "/bin/bash";
  task.arguments = ["-c", cmd];
  const pipe = $.NSPipe.pipe;
  task.standardOutput = pipe;
  task.standardError = pipe;
  task.launch;
  task.waitUntilExit;
  const data = pipe.fileHandleForReading.readDataToEndOfFile;
  const out = $.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding).js;
  if (task.terminationStatus !== 0) {
    throw new Error("Shell failed (" + task.terminationStatus + "): " + out);
  }
  return out;
}

function pngDimensions(absPath) {
  const data = $.NSData.dataWithContentsOfFile(absPath);
  const bytes = ObjC.unwrap(data);
  const ptr = data.bytes;
  // Read PNG width/height from big-endian bytes 16..24 via quick sips call
  const out = runShell('sips -g pixelWidth -g pixelHeight "' + absPath + '"');
  const wMatch = out.match(/pixelWidth:\s*(\d+)/);
  const hMatch = out.match(/pixelHeight:\s*(\d+)/);
  return { w: Number(wMatch[1]), h: Number(hMatch[1]) };
}

function setTitle(slide, text, size = 62) {
  const dt = slide.defaultTitleItem();
  dt.position = { x: 96, y: 54 };
  dt.width = 1728;
  dt.height = 112;
  dt.objectText = text;
  dt.objectText.font = FONT_BOLD;
  dt.objectText.size = size;
  dt.objectText.color = BURGUNDY;
}

function pushTextItem(Keynote, slide, text, x, y, w) {
  const ti = Keynote.TextItem({
    objectText: text,
    position: { x: x, y: y },
    width: w,
    height: 120,
  });
  slide.textItems.push(ti);
  // Note: Keynote keeps defaultTitleItem/defaultBodyItem as the last 2 items,
  // so scan backwards to locate the exact pushed TextItem rather than indexing length - 1.
  const all = slide.textItems();
  for (let idx = all.length - 1; idx >= 0; idx--) {
    if (String(all[idx].objectText()) === text) {
      return slide.textItems[idx];
    }
  }
  return slide.textItems[Math.max(0, all.length - 3)];
}

function addBullets(Keynote, slide, bullets, x, y, w, _unusedMaxH, size = 30, gap = 16) {
  let curY = y;
  for (let i = 0; i < bullets.length; i++) {
    const line = "•  " + bullets[i];
    const inserted = pushTextItem(Keynote, slide, line, x, curY, w);
    inserted.objectText.font = FONT_REG;
    inserted.objectText.size = size;
    inserted.objectText.color = BLACK;

    const colonIdx = line.indexOf(":");
    if (colonIdx > 2 && colonIdx < 70) {
      try {
        const chs = inserted.objectText.characters;
        for (let k = 2; k <= colonIdx; k++) {
          chs[k].font = FONT_BOLD;
        }
      } catch (e) {}
    }

    inserted.width = w;
    inserted.position = { x: x, y: curY };
    const hActual = inserted.height();
    curY += hActual + gap;
  }
  return { topY: y, bottomY: curY - gap };
}

function addTextBox(Keynote, slide, text, x, y, w, _unusedH, opts = {}) {
  const { font = FONT_REG, size = 24, color = BLACK } = opts;
  const inserted = pushTextItem(Keynote, slide, text, x, y, w);
  inserted.objectText.font = font;
  inserted.objectText.size = size;
  inserted.objectText.color = color;
  inserted.width = w;
  inserted.position = { x: x, y: y };
  return { box: inserted, bottomY: inserted.position().y + inserted.height() };
}

function addEqPlaceholder(Keynote, slide, displayText, y, size = 25) {
  return addTextBox(Keynote, slide, displayText, 110, y, 1700, 62, {
    font: FONT_ITALIC,
    size: size,
    color: GRAY,
  });
}

function addFitImage(Keynote, slide, relPath, boxX, boxY, maxW, maxH) {
  const absPath = ROOT + "/" + relPath;
  const dims = pngDimensions(absPath);
  const scale = Math.min(maxW / dims.w, maxH / dims.h);
  const drawW = Math.round(dims.w * scale);
  const drawH = Math.round(dims.h * scale);
  const drawX = Math.round(boxX + (maxW - drawW) / 2);
  const drawY = Math.round(boxY + (maxH - drawH) / 2);
  const im = Keynote.Image({
    file: Path(absPath),
    position: { x: drawX, y: drawY },
    width: drawW,
    height: drawH,
  });
  slide.images.push(im);
  return { x: drawX, y: drawY, w: drawW, h: drawH };
}

function main() {
  const Keynote = Application("/Applications/Keynote Creator Studio.app");
  Keynote.activate();

  // Close target document if already open (without saving stale state)
  for (let i = Keynote.documents.length - 1; i >= 0; i--) {
    const d = Keynote.documents[i];
    const nm = d.name();
    if (nm.includes("Inference of Based on BHB Mass Spectrum") || nm.includes("work")) {
      d.close({ saving: "no" });
    }
  }

  const WORK_KEY = QA_DIR + "/work.key";
  runShell('mkdir -p "' + QA_DIR + '" && cp -f "' + ORIGINAL_BAK + '" "' + WORK_KEY + '"');
  const doc = Keynote.open(Path(WORK_KEY));
  const titleOnlyLayout = doc.slideLayouts.whose({ name: "Title Only" })()[0];

  // =========================================================================
  // SLIDE 1 (Preserved intact + note)
  // =========================================================================
  const s1 = doc.slides[0];
  s1.presenterNotes =
    "Timing: 20s\n\n" +
    "[Notes] Introduce the goal: breaking the mass-redshift degeneracy in dark-siren GW observations using BBH population mass features, closing the Stage A 2D validation loop, and auditing high-D & real-data boundaries.\n\n" +
    "[Tip] Note on Slide 1: your title currently says 'BHB' — consider changing 'BHB' -> 'BBH' if desired.";

  // =========================================================================
  // SLIDE 2 (Preserve user's Title + Display Eq + Inline Eq Bullet 1; add right plot & remaining bullets)
  // =========================================================================
  const boundsReport = [];
  const s2 = doc.slides[1];
  const s2Body = s2.defaultBodyItem();
  s2Body.objectText.size = 30;
  s2Body.width = 835;
  s2Body.height = 230;
  s2Body.position = { x: 96, y: 318 };
  const b2 = addBullets(
    Keynote,
    s2,
    [
      "Spectral sirens: Population mass features (~35 M☉ Gaussian peak) provide a statistical source-frame ruler across events.",
      "Origin of H₀–μₘ anti-correlation: At fixed observed (m_det, d_L), larger H₀ implies higher z and lower inferred source mass.",
      "Joint fit (this work): Infer H₀ and μₘ jointly (right plot shows deterministic cosmology map before noise & selection).",
    ],
    96,
    555,
    835,
    0,
    28,
    16
  );
  const img2 = addFitImage(Keynote, s2, "reports/figures/mass_scale.png", 955, 325, 875, 425);
  const cap2 = addTextBox(
    Keynote,
    s2,
    "Deterministic cosmology map (Ωₘ = 0.315, fixed μₘ = 35 M☉) prior to O4a selection & noise.",
    960,
    img2.y + img2.h + 18,
    865,
    0,
    { font: FONT_ITALIC, size: 22, color: GRAY }
  );
  boundsReport.push({ slide: 2, bulletsBottom: Math.round(b2.bottomY), capBottom: Math.round(cap2.bottomY), imgBottom: img2.y + img2.h });
  s2.presenterNotes =
    "Timing: 65s\n\n" +
    "[Tip] Consider changing 'Single event degeneration' -> 'Single-event degeneracy' in the preserved first bullet.\n" +
    "Explain why higher H0 gives higher z at fixed d_L, shifting the inferred source-frame mass downward (causing the H0-mu_m anti-correlation ridge).";

  function newSlide(titleText, titleSize = 62) {
    const s = Keynote.Slide({ baseLayout: titleOnlyLayout });
    doc.slides.push(s);
    const inserted = doc.slides[doc.slides.length - 1];
    setTitle(inserted, titleText, titleSize);
    return inserted;
  }

  // =========================================================================
  // SLIDE 3 · Forward Model & Selection-Normalized Likelihood (60s)
  // =========================================================================
  {
    const s = newSlide("Forward Model & Selection-Normalized Likelihood", 60);
    const eq3 = addEqPlaceholder(
      Keynote,
      s,
      "[Equation Placeholder — Cmd+Option+E:   L(Λ | D, N) = P_det(Λ)^(-N) Π_(i=1..N) p(x_i, det | Λ),   p(m₁, m₂) = p(m₁, q) / m₁]",
      182,
      25
    );
    const b3 = addBullets(
      Keynote,
      s,
      [
        "Population model: Power Law + Peak primary mass, conditional mass ratio p(q | m₁) ∝ q^(β_q), and rate (1+z)^(κ−1) dVc/dz (z ≤ 4).",
        "Observables & trigger rule: Detector tuple x = (ln M_c, q, ln d_L, σ(ln d_L)); retain events with noisy SNR ρ_obs ≥ 8 until N = 150.",
        "O4a sensitivity calibration: Semi-analytic SNR model fitted to Zenodo 16740117 (FAR < 1 yr⁻¹); 1.59% shape error across 48 populations (7.51% mean offset).",
        "Exact closure: Simulator and numerical HBI share the exact same selection efficiency P_det(Λ), observation kernel, and mass-ratio Jacobian.",
      ],
      96,
      Math.round(eq3.bottomY + 34),
      1728,
      0,
      31,
      24
    );
    boundsReport.push({ slide: 3, bulletsBottom: Math.round(b3.bottomY) });
    s.presenterNotes =
      "Timing: 60s\n\n" +
      "Copy-paste LaTeX for Cmd+Option+E equation:\n" +
      "\\mathcal{L}(\\Lambda\\mid\\mathcal{D},N)=P_{\\mathrm{det}}(\\Lambda)^{-N}\\prod_{i=1}^{N} p(x_i,\\mathrm{det}\\mid\\Lambda), \\qquad p(m_1,m_2)=\\frac{p(m_1,q)}{m_1}\n\n" +
      "Notes: Emphasize conditional fixed-N normalization P_det(Lambda)^(-N) and O4a semi-analytic calibration residual disclosure.";
  }

  // =========================================================================
  // SLIDE 4 · Stage A (2D) Benchmark & DeepSets + NSF (50s)
  // =========================================================================
  {
    const s = newSlide("Stage A (2D) Benchmark & DeepSets + NSF", 62);
    const eq4 = addEqPlaceholder(
      Keynote,
      s,
      "[Equation Placeholder — Cmd+Option+E:   min_(φ,ψ) E_(Λ,D)[ −log q_φ(Λ | s_ψ(D)) ],   Λ = (H₀, μₘ)]",
      182,
      25
    );
    const b4 = addBullets(
      Keynote,
      s,
      [
        "Free priors (2D): Uniform box priors H₀ ~ U(40, 120) km s⁻¹ Mpc⁻¹ and peak position μₘ ~ U(25, 45) M☉.",
        "Fixed nuisance parameters: α = 3.4, λ_peak = 0.04, σ_m = 3.5 M☉, β_q = 1.1, m_min = 5 M☉, m_max = 85 M☉, δ_m = 0, κ = 2.7, Ωₘ = 0.315, z_max = 4.",
        "Independent catalog splits: 54,000 train / 6,000 validation / 1,000 held-out SBC catalogs (N = 150 each; seeds 1001, 2002, 3003).",
        "Permutation-invariant encoder: DeepSets maps each event to ℝ¹²⁸, pools mean + std + ln N, and conditions a 5-layer Neural Spline Flow (329,830 params).",
        "Numerical HBI reference: 120 × 120 grid; refinement to 240 × 240 on 5 catalogs changes all marginal summaries by at most 0.284%.",
      ],
      96,
      Math.round(eq4.bottomY + 30),
      1728,
      0,
      29,
      18
    );
    boundsReport.push({ slide: 4, bulletsBottom: Math.round(b4.bottomY) });
    s.presenterNotes =
      "Timing: 50s\n\n" +
      "Copy-paste LaTeX for Cmd+Option+E equation:\n" +
      "\\min_{\\phi,\\psi}\\,\\mathbb{E}_{\\Lambda,\\mathcal{D}}\\left[-\\log q_\\phi\\left(\\Lambda\\mid s_\\psi(\\mathcal{D})\\right)\\right], \\qquad \\Lambda=(H_0,\\mu_m)";
  }

  // =========================================================================
  // SLIDE 5 · Result I: 2D Posterior Shape vs. Grid HBI (55s)
  // =========================================================================
  {
    const s = newSlide("Result I: 2D Posterior Shape vs. Grid HBI", 62);
    const img5 = addFitImage(Keynote, s, "reports/figures/stage_a_overlay.png", 160, 170, 1600, 530);
    const b5 = addBullets(
      Keynote,
      s,
      [
        "Degeneracy & boundary accuracy: DeepSets+NSF (teal dashed) reproduces the H₀–μₘ anti-correlated ridge (Catalog #0) and prior truncation (Catalog #3).",
        "Grid convergence check: 120 × 120 vs. 240 × 240 parameter grid refinement shifts marginal summaries by ≤ 0.284% (max in H₀ 68% width).",
      ],
      96,
      img5.y + img5.h + 26,
      1728,
      0,
      30,
      20
    );
    boundsReport.push({ slide: 5, imgBottom: img5.y + img5.h, bulletsBottom: Math.round(b5.bottomY) });
    s.presenterNotes =
      "Timing: 55s\n\n" +
      "Point out solid navy = 120x120 exact Grid HBI, dashed teal = DeepSets+NSF, gold star = injected truth (68% and 95% credible contours).";
  }

  // =========================================================================
  // SLIDE 6 · Result II: SBC Rank Uniformity on 1,000 Held-Out Catalogs (50s)
  // =========================================================================
  {
    const s = newSlide("Result II: SBC Ranks on 1,000 Held-Out Catalogs", 58);
    const img6 = addFitImage(Keynote, s, "reports/figures/stage_a_ranks.png", 190, 168, 1540, 460);
    const b6 = addBullets(
      Keynote,
      s,
      [
        "Setup: 1,000 unseen test catalogs × 1,000 posterior draws each; all 20 rank histogram bins stay within 95% pointwise binomial bands.",
        "DeepSets+NSF passes both rank tests: Kolmogorov–Smirnov p = 0.452 (H₀), 0.675 (μₘ); χ² uniformity p = 0.930 (H₀), 0.904 (μₘ).",
        "Baseline caveat (Summary+NSF): Passes 9/9 interval coverage too, yet fails μₘ rank uniformity (KS p = 3.85 × 10⁻⁴) — coverage alone misses bias.",
      ],
      96,
      img6.y + img6.h + 24,
      1728,
      0,
      28,
      16
    );
    boundsReport.push({ slide: 6, imgBottom: img6.y + img6.h, bulletsBottom: Math.round(b6.bottomY) });
    s.presenterNotes =
      "Timing: 50s\n\n" +
      "Highlight the methodological takeaway: Summary+NSF passes all 3-level coverage checks but fails SBC rank uniformity on mu_m (KS p = 3.85e-4).";
  }

  // =========================================================================
  // SLIDE 7 · Result III: Marginal & Joint TARP Coverage (45s)
  // =========================================================================
  {
    const s = newSlide("Result III: Marginal & Joint TARP Coverage", 60);
    const img7 = addFitImage(Keynote, s, "reports/figures/stage_a_coverage.png", 110, 168, 1700, 460);
    const b7 = addBullets(
      Keynote,
      s,
      [
        "All 9/9 Clopper–Pearson checks pass: Exact two-sided 95% binomial intervals cover nominal 50%, 68%, and 90% for H₀, μₘ, and 2D Joint TARP.",
        "Empirical coverage rates: H₀ = 49.6% / 67.2% / 90.1%;  μₘ = 50.1% / 67.8% / 90.1%;  Joint TARP = 49.5% / 67.4% / 88.2%.",
        "Interpretation: Unbiased credible uncertainties globally over the Stage A prior (binomial SE ≈ 1.58 percentage points at nominal 50%).",
      ],
      96,
      img7.y + img7.h + 24,
      1728,
      0,
      28,
      16
    );
    boundsReport.push({ slide: 7, imgBottom: img7.y + img7.h, bulletsBottom: Math.round(b7.bottomY) });
    s.presenterNotes =
      "Timing: 45s\n\n" +
      "Note that 1,000 test catalogs give ~1.58 percentage-point binomial standard error at nominal 50%, and all 9 exact Clopper-Pearson intervals contain their nominal levels.";
  }

  // =========================================================================
  // SLIDE 8 · Result IV: 25-Catalog HBI Agreement & Amortization (55s)
  // =========================================================================
  {
    const s = newSlide("Result IV: 25-Catalog HBI Agreement & Speedup", 58);
    const img8 = addFitImage(Keynote, s, "reports/figures/stage_a_benchmark.png", 160, 168, 1600, 460);
    const b8 = addBullets(
      Keynote,
      s,
      [
        "25 predetermined HBI benchmarks (20 interior + 5 boundary): Mean H₀ Wasserstein = 0.151 σ_HBI (max 0.496 σ); mean 2D JSD = 0.0115 nats.",
        "Credible width & median fidelity: Mean 68% width ratio (NPE / HBI) = 1.010 (H₀) and 0.995 (μₘ); mean |Δmedian| = 0.154 σ_HBI.",
        "Amortized inference vs. upfront cost: 5,000 draws take 71.8 ms vs. 27.31 s per CPU grid (~380× faster), excluding 32.8 min offline training.",
      ],
      96,
      img8.y + img8.h + 24,
      1728,
      0,
      28,
      16
    );
    boundsReport.push({ slide: 8, imgBottom: img8.y + img8.h, bulletsBottom: Math.round(b8.bottomY) });
    s.presenterNotes =
      "Timing: 55s\n\n" +
      "Be transparent about amortization: ~380x per-catalog speedup applies to repeated inference after paying 32.8 min training + simulation upfront cost.";
  }

  // =========================================================================
  // SLIDE 9 · Extension Limits: High-D Calibration & GWTC-5.0 Audit (90s)
  // =========================================================================
  {
    const s = newSlide("Extension Limits: High-D Calibration & GWTC-5.0", 58);
    const img9L = addFitImage(Keynote, s, "reports/figures/stage_b_confirmation.png", 96, 166, 900, 395);
    const img9R = addFitImage(Keynote, s, "results/phase5/gwtc5_domain_shift.png", 1060, 166, 764, 395);
    const img9Bottom = Math.max(img9L.y + img9L.h, img9R.y + img9R.h);
    const b9 = addBullets(
      Keynote,
      s,
      [
        "4D Stage B confirmation (seed 3251): Drops from 15/15 to Summary 14/15 & DeepSets 12/15 — H₀ & TARP still pass; misses are nuisance α, μₘ (≤ 3.6%).",
        "10D Stage C bottleneck: Adaptive latent calibration reaches 33/33 (Summary, DeepSets), yet original 10D MCMC HBI has max R̂ = 1.902 (gates closed).",
        "GWTC-5.0 v9 completeness: 1,886 triggers total, 104 have PE summaries (105 at FAR < 1 yr⁻¹); 39/104 local PE files (8.96 GB) + 2 injections (4.08 GB) verified.",
        "Quantitative domain shift: Observed (q, ln d_L, σ(ln d_L)) exceed the 95th percentile of O4a simulations → no independent real-catalog H₀ claimed yet.",
      ],
      96,
      img9Bottom + 22,
      1728,
      0,
      26,
      14
    );
    boundsReport.push({ slide: 9, imgBottom: img9Bottom, bulletsBottom: Math.round(b9.bottomY) });
    s.presenterNotes =
      "Timing: 90s (split 45s left high-D / 45s right GWTC-5.0)\n\n" +
      "Key defense points: (1) Stage B misses are nuisance alpha/mu_m while H0 & TARP pass; (2) Real-data H0 is withheld because only 39/104 PE files were downloaded at freeze AND quantitative domain shift exceeds 95th percentile of O4a simulations.";
  }

  // =========================================================================
  // SLIDE 10 · Conclusions & Next Steps (40s)
  // =========================================================================
  {
    const s = newSlide("Conclusions & Next Steps", 64);
    const b10 = addBullets(
      Keynote,
      s,
      [
        "Physical & likelihood closure: BBH spectral features break the single-event mass–redshift degeneracy when selection P_det(Λ) and Jacobians match identically.",
        "Validated 2D inference benchmark: DeepSets+NSF passes 9/9 Clopper–Pearson checks, SBC rank uniformity (p = 0.452 / 0.675), and matches 25 HBI grids to 0.151 σ.",
        "Explicit generalization boundaries: Independent 4D confirmation isolates nuisance-parameter dispersion; 10D HBI convergence (R̂ = 1.902) and GWTC-5.0 domain shift gate further claims.",
        "Next steps: Converge 10D MCMC references, complete large-N & evolution checks, and assemble all 104 GWTC-5.0 PE files with domain-matched selection.",
      ],
      96,
      215,
      1728,
      0,
      31,
      24
    );
    const thanks10 = addTextBox(Keynote, s, "Thank you — Questions & Discussion", 96, Math.round(b10.bottomY + 50), 1728, 0, {
      font: FONT_BOLD,
      size: 40,
      color: BURGUNDY,
    });
    boundsReport.push({ slide: 10, bulletsBottom: Math.round(b10.bottomY), thanksBottom: Math.round(thanks10.bottomY) });
    s.presenterNotes =
      "Timing: 40s\n\n" +
      "Total main talk planned time: 9 min 10 sec (550s), leaving a 50s margin inside a strict 10-minute slot. Backup slides 11-14 follow.";
  }

  // =========================================================================
  // SLIDE 11 · Backup A: Stage A Parameters & Staged z_max Audit
  // =========================================================================
  {
    const s = newSlide("Backup A: Stage A Fixed Parameters & Staged z_max", 56);
    const b11 = addBullets(
      Keynote,
      s,
      [
        "Free parameters (Stage A 2D): H₀ ~ U(40, 120) km s⁻¹ Mpc⁻¹, μₘ ~ U(25, 45) M☉; N = 150 detections per catalog.",
        "Fixed mass & rate parameters: α = 3.4, λ_peak = 0.04, σ_m = 3.5 M☉, β_q = 1.1, m_min = 5 M☉, m_max = 85 M☉, δ_m = 0, κ = 2.7, Ωₘ = 0.315, Ξ₀ = 1.",
        "Staged z_max tail-fraction gates (target < 0.5%): Baseline z > 4 at Stage C corner = 0.0838%; Wide-prior H₀ ≤ 220 (z > 6) = 0.1694%; Exp 7 Ξ₀ = 0.3 (z > 8) = 0.1484%.",
        "Matched-catalog posterior drift: Baseline z = 4 → 6 shifts H₀ median by 0.00131 σ (pass < 0.02 σ); Exp 7 z = 8 → 10 fixed-nuisance H₀ slice shifts by 0.0487 σ (pending).",
      ],
      96,
      215,
      1728,
      0,
      31,
      24
    );
    boundsReport.push({ slide: 11, bulletsBottom: Math.round(b11.bottomY) });
    s.presenterNotes = "Backup A (configs/stage_a_2d.yaml, results/phase1/zmax_audit.json, results/logs/exp7_zmax_drift.log).";
  }

  // =========================================================================
  // SLIDE 12 · Backup B: 4D Corner Overlay & Exp 3 Boundary Ablation
  // =========================================================================
  {
    const s = newSlide("Backup B: Stage B 4D Corner & Exp 3 Ablation", 56);
    const img12L = addFitImage(Keynote, s, "results/phase3/exp2_stage_b_corner_overlay.png", 96, 168, 680, 510);
    const img12R = addFitImage(Keynote, s, "results/phase3/exp3_2x2_interaction.png", 820, 168, 1004, 510);
    const img12Bottom = Math.max(img12L.y + img12L.h, img12R.y + img12R.h);
    const b12 = addBullets(
      Keynote,
      s,
      [
        "4D posterior structure (left): DeepSets and Set Transformer closely trace the 4D MCMC HBI correlations across (H₀, μₘ, α, κ) on Catalog #0.",
        "Exp 3 Peak × Cutoff diagnostic (right): Freeing (m_min, m_max) widens H₀ 68% CI by +12.02 (with peak) vs. +25.25 (pure power-law); interaction = +13.23 [11.57, 14.76] (pure_pl_free 16/18 keeps gate closed).",
      ],
      96,
      img12Bottom + 22,
      1728,
      0,
      27,
      16
    );
    boundsReport.push({ slide: 12, imgBottom: img12Bottom, bulletsBottom: Math.round(b12.bottomY) });
    s.presenterNotes = "Backup B (results/phase3/exp2_stage_b_corner_overlay.png, results/phase3/exp3_metrics.json, results/phase3_calibrated/exp3_fresh_calibration.json).";
  }

  // =========================================================================
  // SLIDE 13 · Backup C: Phase 4 Extensions (Frozen Pause Status)
  // =========================================================================
  {
    const s = newSlide("Backup C: Phase 4 Partial Extensions (Paused Status)", 56);
    const eq13 = addEqPlaceholder(
      Keynote,
      s,
      "[Equation Placeholder — Cmd+Option+E:   p(Λ | D) ∝ Π_(k=1..K) p(Λ | D_k) / p(Λ)^(K−1)]",
      182,
      25
    );
    const b13 = addBullets(
      Keynote,
      s,
      [
        "Exp 4 direct large-N: N = 50 passes 15/15 (w₆₈ = 32.8), N = 100 passes 8/15 (under-calibrated), N = 300 passes 15/15 (w₆₈ = 17.7); N = 600 & 1,000 pending.",
        "Exp 4 N = 300 recombination (3 × 100 disjoint subsets): Passes 8/15 with 23 catalogs at importance ESS < 100 (min 2.21) — multiplying 3 noisy N = 100 posteriors amplifies base error (Leyde et al. 2024).",
        "Exp 5 mass evolution & mismatch: Static free-boundary 6D reference passes 20/21 (H₀/TARP pass); joint μₘ(z) evolution and BPL+2P mismatch fits paused.",
        "Exp 7 modified GW propagation (12D): N = 150 passes 36/39 (H₀/TARP pass at z_max = 8); N = 600 forecast and Ξ₀ z = 8 → 10 slice remain pending.",
      ],
      96,
      Math.round(eq13.bottomY + 32),
      1728,
      0,
      29,
      20
    );
    boundsReport.push({ slide: 13, bulletsBottom: Math.round(b13.bottomY) });
    s.presenterNotes =
      "Backup C.\n\nCopy-paste LaTeX for recombination equation:\n" +
      "p(\\Lambda\\mid\\mathcal{D})\\propto \\frac{\\prod_{k=1}^{K} p(\\Lambda\\mid\\mathcal{D}_k)}{p(\\Lambda)^{K-1}}";
  }

  // =========================================================================
  // SLIDE 14 · Backup D: Published LVK Posterior Replay & References
  // =========================================================================
  {
    const s = newSlide("Backup D: Published LVK Replay & References", 58);
    const img14 = addFitImage(Keynote, s, "results/phase5/gwtc5_published_spectral_reference.png", 160, 168, 1600, 390);
    const b14 = addBullets(
      Keynote,
      s,
      [
        "Published spectral-only replays: GWTC-5.0 FullPop-4.0 equal-weight H₀ = 70.08 [56.67, 85.22] km s⁻¹ Mpc⁻¹; GWTC-4.0 PL+P = 113.42 [76.63, 163.64] (external check only).",
        "Verified Zenodo injections (4.084 GB): Both files MD5-verified; at FAR < 1 yr⁻¹, O4a recovers 482,163 and O4b recovers 504,666 injections (matched across releases).",
        "Key references: [1] Ezquiaga & Holz (2022, PRL 129); [2] Leyde et al. (2024, PRD 109); [3] Zaheer et al. (2017, Deep Sets); [4] Durkan et al. (2019, NSF); [5] Talts et al. (2018) & Lemos et al. (2023, TARP); [6] GWOSC GWTC-5.0 v9.",
      ],
      96,
      img14.y + img14.h + 24,
      1728,
      0,
      27,
      16
    );
    boundsReport.push({ slide: 14, imgBottom: img14.y + img14.h, bulletsBottom: Math.round(b14.bottomY) });
    s.presenterNotes = "Backup D (results/phase5/gwtc_literature_reference.json, results/phase5/gwtc5_injection_audit.json).";
  }

  // Save work .key, export PDF for visual QA, close, and atomically move into TARGET_KEY
  const nSlides = doc.slides.length;
  doc.save();
  doc.export({ to: Path(QA_PDF), as: "PDF" });
  doc.close({ saving: "yes" });
  runShell('cp "' + WORK_KEY + '" "' + TARGET_KEY + '"');
  return JSON.stringify({ nSlides, target: TARGET_KEY, boundsReport });
}

main();
