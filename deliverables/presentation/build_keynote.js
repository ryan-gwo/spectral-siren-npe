// Run with macOS osascript -l JavaScript. Scientific charts remain vector PDFs.
ObjC.import("Foundation");
ObjC.import("AppKit");

const W = 1600, H = 900, L = 80, R = 1520;
const COL = {ink: "#132B3A", muted: "#4E666F", teal: "#007B73", amber: "#A75617", red: "#A74740"};
const FONT = {reg: "HelveticaNeue", bold: "HelveticaNeue-Bold", light: "HelveticaNeue-Light",
              medium: "HelveticaNeue-Medium", italic: "HelveticaNeue-Italic"};
const UNIT = "km s⁻¹ Mpc⁻¹";
const RGB = color => (COL[color] || color).replace("#", "").match(/../g).map(c => 257 * parseInt(c, 16));
const rnd = Math.round;
const f = (x, n=2) => Number(x).toFixed(n);
const pct = (x, n=1) => f(x*100,n) + "%";
const signed = (x,n=2) => (x < 0 ? "−" : "+") + f(Math.abs(x),n);
const count = x => String(x).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
const normalizedNote = text => String(text).normalize("NFC").replace(/\s+/g, " ").trim();

function read(path) {
  const string = $.NSString.stringWithContentsOfFileEncodingError(path, $.NSUTF8StringEncoding, null);
  const value = ObjC.unwrap(string);
  if (typeof value !== "string") throw Error("Cannot read " + path);
  return value;
}

function run(args) {
  const [root, keyPath, pdfPath] = args;
  if (!root || !keyPath || !pdfPath) throw Error("Pass project root, new Keynote path, and new PDF path");
  const fm = $.NSFileManager.defaultManager;
  if (fm.fileExistsAtPath(keyPath) || fm.fileExistsAtPath(pdfPath)) throw Error("Choose fresh output paths");
  const keynote = Application("com.apple.Keynote");
  const d = keynote.Document({documentTheme: keynote.themes.byName("Basic White"), width: W, height: H});
  keynote.documents.push(d);
  const blank = d.slideLayouts.byName("Blank");
  const project = path => JSON.parse(read(root + "/" + path));
  const p = project("deliverables/validation/stage_a_precision.json");
  const historical = project("results/phase2/stage_a_metrics.json");
  const hbi = project("deliverables/validation/hbi_refinement.json");
  const flow = project("deliverables/validation/flow_box_refinement.json");
  const raw = project("deliverables/validation/gwtc5_reaudit.json");
  const b4 = project("results/phase3_calibrated/stage_b_independent_confirmation.json");
  const exp4 = project("results/phase4_full/exp4_fixed_n.json");
  const joint = historical.sbc_deepsets_nsf;
  const repeat = p.repeat_calibration_1000_draws_original_catalogs;
  const comp = historical.hbi_comparison_deepsets_nsf;
  const summaries = p.precision;
  const maxInner = Math.max(...hbi.catalogs.map(c => Math.abs(c.combined_0_to_final.H0_median_delta_sigma)));
  const maxInnerWidth = Math.max(...hbi.catalogs.map(c => Math.abs(c.combined_0_to_final.H0_width68_relative_delta)));
  const metrics = [];
  const textOverlaps = [];
  // Use section starts and offsets so blank lines are retained in native notes.
  const notesFile = read(root + "/deliverables/presentation/speaker_notes_zh.md");
  const starts = Array.from(notesFile.matchAll(/^## (\d{2}|B\d{2}) · ([^\n]+)$/gm));
  const notes = Object.fromEntries(starts.map((s,i) => [s[1],
    notesFile.slice(s.index + s[0].length, i+1<starts.length ? starts[i+1].index : notesFile.length)
      .trim().replace(/\*\*/g, "")]));
  if (starts.length !== 27) throw Error("Expected 27 slide note blocks, got " + starts.length);
  let slide;
  let used;

  function txt(string,x,y,w,size=35,face="reg",color="ink", rowLimit=0) {
    const t=keynote.TextItem({objectText:string, width:rnd(w), position:{x:rnd(x),y:rnd(y)}});
    slide.textItems.push(t);
    t.objectText.font = FONT[face];
    t.objectText.size = size;
    t.objectText.color = RGB(color);
    t.width = rnd(w);
    t.position = {x:rnd(x),y:rnd(y)};
    const height = t.height();
    if (x < 0 || x+w > W || y < 0 || y+height > H || (rowLimit && height>rowLimit)) {
      textOverlaps.push({slide:metrics.length,text:string, x,y,w,height,rowLimit});
    }
    used.push({text:string,x,y,w,height,size});
    return y+height;
  }

  function rule(x1,y,x2) {
    const line=keynote.Line({startPoint:{x:rnd(x1),y:rnd(y)},endPoint:{x:rnd(x2),y:rnd(y)}});
    slide.lines.push(line);
  }

  function next(title, source, options={}) {
    const i=metrics.length+1;
    slide=i===1 ? d.slides[0] : keynote.Slide({baseLayout:blank});
    if (i===1) slide.baseLayout=blank;
    else d.slides.push(slide);
    slide.titleShowing=false;
    slide.bodyShowing=false;
    const id=i<=15 ? String(i).padStart(2,"0") : "B" + String(i-15).padStart(2,"0");
    if (!notes[id]) throw Error("Missing notes " + id);
    const fullNotes = notes[id] + (source ? "\n\nSources\n" + source : "");
    slide.presenterNotes = fullNotes;
    used=[];
    metrics.push({id,title,objects:used,fullNotes});
    if (i===1) return;
    const backup=i>15;
    if (backup) txt("BACKUP  " + String(i-15).padStart(2,"0"),L,34,480,22,"bold","teal",38);
    txt(title,L,backup?78:52,R-L,options.headerSize || 51,"bold","ink",80);
    if (options.subtitle) txt(options.subtitle,L,backup?151:133,R-L,30,"reg","muted",55);
    rule(L,826,R);
    if (source) txt(source,L,841,1330,19,"reg","muted",42);
    txt(backup ? id : id + " / 15",1410,841,110,19,"medium","muted",42);
  }

  function img(name,x,y,w,h,description) {
    const file=root + "/deliverables/figures/presentation_quality/" + name + ".pdf";
    const asset = $.NSImage.alloc.initWithContentsOfFile(file);
    if (!asset || !asset.size.width) throw Error("Unreadable figure " + file);
    const dims=asset.size;
    const scale=Math.min(w/dims.width,h/dims.height);
    const dw=rnd(dims.width*scale), dh=rnd(dims.height*scale);
    const px=rnd(x+(w-dw)/2),py=rnd(y+(h-dh)/2);
    const object=keynote.Image({file:Path(file), position:{x:px,y:py}, width:dw, height:dh});
    slide.images.push(object);
    object.width=dw;
    object.height=dh;
    object.position={x:px,y:py};
    object.description=description;
    used.push({figure:name,x:px,y:py,width:dw,height:dh});
  }

  function label(title, body, x,y,w=630,bodySize=33) {
    txt(title,x,y,w,27,"bold","teal",47);
    txt(body,x,y+53,w,bodySize);
  }

  function math(parts, x, y, size=63, color="teal") {
    // Native text objects let Keynote preserve typographic subscripts and editability.
    const leftInset = 7;
    let pos = x;
    for (const [part, lower=false, extra=0] of parts) {
      const pts = lower ? Math.round(size * .56) : size;
      const font = $.NSFont.fontWithNameSize(FONT.italic, pts);
      const attr = $.NSDictionary.dictionaryWithObjectForKey(font, $.NSFontAttributeName);
      const measure = $.NSString.alloc.initWithUTF8String(part).sizeWithAttributes(attr).width;
      txt(part,pos-leftInset,y+(lower?Math.round(size*.49):0),measure+37,pts,"italic",color);
      pos += measure + extra;
    }
  }

  function value(number, caption,x,y,w=450) {
    txt(number,x,y,w,62,"bold","teal",96);
    txt(caption,x,y+88,w,27,"reg","ink");
  }

  function table(headers, rows, xs, widths, y, leading=72, size=29) {
    headers.forEach((label,i) => txt(label,xs[i],y,widths[i],24,"bold","muted",64));
    rule(xs[0],y+51,xs[xs.length-1]+widths[widths.length-1]);
    rows.forEach((row,k) => row.forEach((cell,i) => {
      txt(String(cell),xs[i],y+65+k*leading,widths[i],size,i===0?"medium":"reg","ink",leading);
    }));
  }

  next("Spectral-Siren Inference of the Hubble Constant", "");
  txt("COSMOLOGY AND GALAXY FORMATION",L,91,1320,25,"bold","teal",45);
  txt("Spectral-Siren Inference\nof the Hubble Constant",L,205,1410,94,"bold","ink",274);
  txt("Simulation Validation and Neural Posterior Calibration",L,486,1420,43,"reg","muted",78);
  rule(L,610,650);
  txt("Yuze Guo",L,646,720,37,"medium","ink",64);
  txt("7 December 2026",L,714,720,28,"italic","muted",50);

  next("Gravitational waves offer a separate route to H₀",
       "Planck Collaboration (2020) • Riess et al. (2022) • Abbott et al. (2017)",
       {subtitle:"Two historical benchmarks motivate an independent distance measurement"});
  // All axes and interval marks here are Keynote text and line objects.
  const xvalue = h => 744 + (h-64)*57;
  txt("CMB + flat ΛCDM",L,277,510,36,"bold");
  txt("Planck 2020     67.4 ± 0.5",L,328,590,31,"reg","muted");
  txt("Cepheids + supernovae",L,444,620,36,"bold");
  txt("SH0ES 2022     73.04 ± 1.04",L,495,620,31,"reg","muted");
  [[67.4,.5,331,"teal"],[73.04,1.04,498,"amber"]].forEach(([m,e,y,c]) => {
    rule(xvalue(m-e),y,xvalue(m+e));
    txt("●",xvalue(m)-17,y-20,48,34,"reg",c,55);
  });
  rule(xvalue(64),620,xvalue(77));
  for (const h of [64,66,68,70,72,74,76]) txt(String(h),xvalue(h)-17,636,65,25,"reg","muted");
  txt("H₀ [" + UNIT + "]",961,692,490,27,"reg","muted");
  txt("A binary black hole usually has no directly identified host redshift.",L,745,1420,34,"medium");

  next("A mass spectrum supplies statistical redshifts", "Abbott et al. (2017) • Ezquiaga & Holz (2022)");
  label("Waveform phase","Measures redshifted masses",L,227,625,37);
  label("Waveform amplitude","Constrains luminosity distance\nwith an inclination degeneracy",831,227,685,37);
  math([["m"],["det",true,13],["= (1 + z) m"],["src",true]],L+7,405);
  math([["d"],["L",true,13],["= d"],["L",true,4],["(z; H₀, Ωₘ)"]],838,405);
  rule(L,580,R);
  txt("Shared source-frame mass features give an ensemble a redshift scale.",L,626,1420,39,"medium");
  txt("Fit the mass and distance distribution of many detections together.",L,704,1420,34,"reg","muted");

  next("A larger H₀ shifts a fixed peak to higher masses", "Stage A cosmology table • deterministic redshift map",
       {subtitle:"Source-frame peak fixed at 35 solar masses for this illustration"});
  img("mass_scale",L,203,910,586,"Theoretical detector-frame peak versus distance for H0 of 50, 70 and 90");
  label("At fixed luminosity distance","Larger H₀ implies larger z,\nso the predicted peak moves up.",1015,249,505,32);
  label("At fixed observed mass","A larger H₀ can be offset\nby a smaller source peak μₘ.",1015,451,505,32);
  txt("This produces a negative H₀–μₘ correlation.",1015,662,505,31,"medium");

  next("Stage A simulates 150 detections per catalog", "Stage A simulation configuration • O4a injection-calibrated SNR");
  const forward = [
    ["Population","Draw m₁, q, z"],
    ["Redshift","Map mass and distance"],
    ["Select","Noisy SNR ≥ 8"],
    ["Measure","Add SNR-dependent noise"],
    ["Catalog","Keep 150 detections"],
  ];
  forward.forEach(([heading, body], i) => {
    const x=L+i*293;
    label(heading,body,x,235,232,30);
    if (i<4) txt("→",x+228,245,62,43,"medium","teal");
  });
  rule(L,449,R);
  label("Two free parameters","H₀ ∈ [40, 120] " + UNIT + "\nμₘ ∈ [25, 45] solar masses",L,498,685,34);
  label("Fixed population and cosmology","Mass limits 5 and 85 solar masses\nFixed peak shape, rate, Ωₘ and z_max = 4",831,498,690,32);
  txt("54,000 training     6,000 validation     1,000 independent test catalogs",L,735,1410,32,"medium");

  next("Bayesian inference accounts for catalog selection", "Stage A HBI likelihood • noise and selection share the same noisy SNR",
       {subtitle:"Hierarchical Bayesian inference (HBI) integrates over unknown event properties"});
  txt("Posterior ∝ Likelihood × Prior",L,217,1430,67,"medium","teal",108);
  label("Each event contributes a probability","Integrate over its unknown masses,\ndistance and orientation.",L,379,690,35);
  label("Each catalog contains N detections","Correct for the fraction that would\nenter the catalog at those parameters.",831,379,687,35);
  rule(L,635,R);
  txt("Fixed count    ℒ(Λ) = ∏ᵢ p(xᵢ, det | Λ) / P_det(Λ)ᴺ",L,672,1415,44,"medium","ink",87);

  next("Each training example is a whole catalog", "Stage A forward simulations • Leyde et al. (2024)",
       {subtitle:"Simulation-based inference (SBI) learns from mock catalogs and injected parameters"});
  label("Training","Draw known H₀ and μₘ from the prior.",L,222,1400,36);
  txt("Known parameters   →   simulator   →   detected catalog",L,342,1420,52,"medium","teal",94);
  rule(L,476,R);
  label("Inference","Use one unseen catalog to condition the trained estimator.",L,516,1400,36);
  txt("Detected catalog   →   trained model   →   joint posterior",L,650,1420,50,"medium","teal",94);

  next("DeepSets reads a set and the flow returns a distribution",
       "Zaheer et al. (2017) • Durkan et al. (2019) • Stage A DeepSets + NSF", {headerSize:47});
  label("Unordered input","150 sets of four\nevent summaries",L,222,275,32);
  label("DeepSets","Same event encoder\nMean, SD and log N",480,222,420,32);
  label("Neural spline flow","Catalog embedding conditions\nan invertible probability map",1010,222,507,32);
  txt("→",355,267,90,50,"medium","teal");
  txt("→",885,267,90,50,"medium","teal");
  rule(L,453,R);
  label("Neural posterior estimation (NPE)","Raise the density assigned to the injected H₀ and μₘ across the training catalogs.",L,498,1410,34);
  label("Output","Joint posterior draws preserve uncertainty, correlations and prior boundaries.",L,657,1410,34);

  next("DeepSets tracks the numerical HBI posteriors", "Stage A • joint enclosed mass 68% and 95% • 20 interior + 5 boundary benchmarks",
       {subtitle:"Both methods recover the negative H₀–μₘ degeneracy in the selected examples"});
  img("posterior_agreement",55,188,1082,550,"Grid HBI and DeepSets contours for interior catalog #0 and boundary catalog #3");
  value(f(comp.mean_w1_H0_sigma,3)+" σ", "Mean H₀ Wasserstein distance",1133,275,375);
  value(f(comp.max_w1_H0_sigma,3)+" σ", "Largest distance (#1)",1133,468,375);
  txt("σ is the HBI posterior SD for each catalog.",1133,678,365,25,"reg","muted");

  next("Held-out calibration tests check different aspects", "1,000 Stage A test catalogs • original 1,000 draws each • Talts et al. (2018) • Lemos et al. (2023)");
  img("sbc_ranks",64,215,864,390,"Original Stage A marginal SBC rank histograms and KS p values");
  table(["Nominal","H₀","μₘ","TARP"],[0.5,.68,.9].map(a => {
    const k=pct(a,0);
    return [k, pct(joint.marginal_coverage.H0.gates[k].empirical),pct(joint.marginal_coverage.mu_m.gates[k].empirical),
            pct(joint.tarp.gates[k].empirical)];
  }),[940,1109,1233,1370],[156,112,112,144],242,80,29);
  txt("9 / 9 original coverage checks passed",940,590,566,27,"bold","teal");
  txt("SBC checks ranks of the truths. TARP checks joint coverage using random reference points.",
      L,702,1405,32,"medium");

  next("What 150 detections tell us about H₀",
       "Stage A • 1,000 catalogs × 8,192 draws • source peak fitted and other population parameters fixed");
  img("h0_precision",60,176,1020,560,"Distribution of relative H0 posterior standard deviations and the prior and posterior for catalog #0");
  value(pct(summaries.fractional_sd_over_median["0.5"],2), "Median posterior SD / median H₀",1090,220,425);
  value(f(summaries.width68["0.5"],1), "Median full 68% interval width\n["+UNIT+"]",1090,410,425);
  txt("Marginal KL ≈ " + f(summaries.KL_40bin_nats["0.5"],2) + " nats",1090,630,420,31,"bold","teal");
  txt("Typical gain over the uniform H₀ prior",1090,681,414,27);
  txt("Posterior SD shrinks by " + pct(summaries.prior_std_reduction["0.5"],0)
      + " relative to the prior for the median catalog.",L,755,1430,29,"medium");

  next("Training shifts the cost of repeated inference", "Original Stage A CPU benchmark • HBI mean of 2 calls • DeepSets median of 10 calls");
  value(f(historical.timing.hbi_single_sec,1)+" s","Numerical HBI for one catalog\n120 × 120 posterior grid",L,250,450);
  value(f(historical.timing.deepsets_5k_ms,1)+" ms","Trained DeepSets for one catalog\n5,000 posterior draws",560,250,470);
  value("≈"+f(historical.timing.hbi_single_sec/(historical.timing.deepsets_5k_ms/1000),0)+"×","Recorded per-catalog\nlatency ratio",1100,250,418);
  rule(L,495,R);
  label("Up-front cost", "32.8 minutes of CPU training plus simulation and validation.",L,545,1400,37);
  txt("The ratio compares the two recorded outputs and excludes the up-front cost.",L,725,1430,30,"reg","muted");

  next("Calibration is less stable in the 4D tests",
       "Stage B • 1,000 new catalogs on the independent confirmation split",
       {subtitle:"Stage B also infers the mass slope α and rate exponent κ"});
  table(["Model","First test","Independent test"],
        [["Summary + NSF","15 / 15",b4.models.summary_nsf.sbc.coverage_pass_count+" / 15"],
         ["DeepSets + NSF","15 / 15",b4.models.deepsets_nsf.sbc.coverage_pass_count+" / 15"]],
        [L,632,1034],[510,360,485],236,91,36);
  label("Where coverage slipped","The DeepSets departures are in μₘ and α. The H₀ and joint TARP gates pass.",L,507,1410,34);
  label("Why model freedom matters","Fixed mass edges supply mass scales. Redshift evolution can imitate part of the cosmological shift.",L,666,1420,32);

  next("The GWTC-5.0 audit exposes a simulation gap",
       "GWOSC Stable Release v9 • PE-summary proxies versus a fixed-fiducial O4a simulation",
       {subtitle:"The completeness and domain-shift checks use different subsets"});
  value(count(raw.candidate_count),"Search candidates",L,222,450);
  value(count(raw.pe_summary_event_count),"Candidates with public PE summaries",L,413,460);
  txt("Selection needs the same observing runs and candidate rule.",L,640,525,34,"medium");
  img("domain_shift",625,206,892,546,
      "Three of four GWTC-5.0 summary features exceed the 95th percentile of simulated Wasserstein distances");

  next("The result is a calibrated simulation constraint", "Stage A • simulated 150-detection catalogs");
  label("Cosmological information", "Joint masses and distances constrain H₀ when the population model sets the mass scales.",L,205,1420,36);
  label("Numerical and statistical validation",
        "The median fractional posterior SD is " + pct(summaries.fractional_sd_over_median["0.5"],2)
        + ". DeepSets tracks HBI across the benchmark and passes the held-out coverage checks.",L,375,1420,36);
  label("Conditions for observations",
        "Allow mass-spectrum freedom, match the detection rule and retain joint event-level PE information.",L,599,1420,36);

  next("Stage A population and prior", "Stage A configuration • full table in the technical report");
  table(["Component","Stage A setting"],
    [["Free and uniform","H₀ = 40–120 " + UNIT + "     μₘ = 25–45 M☉"],
     ["Primary mass","Truncated PL + truncated Gaussian peak"],
     ["Mass shape","α = 3.4     λ_peak = 0.04     σₘ = 3.5 M☉"],
     ["Mass limits and ratio","5–85 M☉     δₘ = 0     β_q = 1.1"],
     ["Distance and rate","Ωₘ = 0.315     κ = 2.7     z_max = 4     Ξ₀ = 1     γ_z = 0"],
     ["Observed summary","log chirp mass, q, log distance, log-distance SD"]],
    [L,520],[410,990],218,68,31);
  txt("Redshift prior    p(z) ∝ (1 + z)^(κ − 1) × dV_c/dz",L,737,1430,35,"medium","teal");

  next("Conditioning on a fixed count", "Stage A numerical HBI and simulator • same idealized data model");
  txt("p(x | det, Λ) = p(x, det | Λ) / P_det(Λ)",L,214,1430,54,"medium","teal");
  label("One detection","The numerator integrates orientation and noisy SNR above threshold.\nThe measured summaries depend on that same SNR and orientation.",L,326,1430,32);
  label("A catalog of N detections","Multiply the single-event conditional densities. The denominator is P_det(Λ)ᴺ.\nFuture run-specific rules require one efficiency factor per run and count.",L,510,1430,32);
  txt("p(m₁,m₂) = p(m₁,q)/m₁     •     ∂m₁/∂ℳ_det = (1 + q)^(1/5) / [q^(3/5)(1 + z)]",
      L,726,1430,31,"medium","teal");

  next("Why the flow estimates a posterior", "DeepSets (Zaheer et al. 2017) • NSF (Durkan et al. 2019) • Stage A linear head");
  label("Training uses simulated parameter–catalog pairs",
        "Expected −log q(Λ | embedding) equals conditional entropy plus a KL error.\nThe ideal optimizer recovers the posterior given the embedding.",L,216,1420,32);
  label("The change of variables gives a normalized density",
        "q(Λ | context) = base density × absolute inverse Jacobian.\nStage A trains an untruncated density in linearly scaled coordinates.",L,391,1420,32);
  label("The prior box is applied at inference",
        "Reject outside draws and divide physical density by the estimated mass inside the box.\nBox integral error was "
        + pct(p.benchmark.max_abs_flow_integral_error,2) + " on 120² nodes and at most "
        + pct(Math.max(...flow.map(r => Math.abs(r.raw_density_481_cell_integral_after_box_mc_correction-1))),2)
        + " in four 481² rechecks.",L,576,1420,30);

  next("Refining the HBI integrals", "Fixed 120 × 120 parameter grid for the inner audit • first interior, first boundary and largest recorded W₁",
       {subtitle:"Outer-grid refinement and internal integration probe different numerical errors"});
  table(["Catalog","Δ median / HBI SD","Δ 68% width","Joint JSD (nats)"],
        hbi.catalogs.map(c=>["#"+c.catalog_id,
                              signed(c.combined_0_to_final.H0_median_delta_sigma,3),
                              signed(100*c.combined_0_to_final.H0_width68_relative_delta,2)+"%",
                              c.combined_0_to_final.joint_jsd_nats.toExponential(2)]),
        [L,377,847,1196],[249,435,300,310],236,66,29);
  label("Parameter grid","120 → 240 nodes changed the original five-catalog marginal summaries by ≤0.284%.",
        L,520,1420,29);
  label("Internal quadrature","Selection and event integrals were refined twice. The largest combined median shift was "
        + f(maxInner,3) + " σ. The largest full-width change was " + pct(maxInnerWidth,2) + ".",
        L,662,1420,28);

  next("All 25 benchmark catalogs", "Stage A • axes in km s⁻¹ Mpc⁻¹ • 20 interior + 5 near-prior-edge injections");
  img("benchmark",58,169,1030,604,"H0 median and interval width comparisons for all 25 benchmark catalogs");
  value(f(comp.mean_jsd_2d_nats,4),"Mean joint JSD [nats]",1111,254,410);
  value(f(comp.mean_w68_ratio_H0,3),"Mean 68% width ratio\nDeepSets / HBI",1111,483,410);

  next("The benchmark outliers", "Stage A recorded rankings • refined HBI plotted for #1 • 68% and 95% contours");
  img("worst_cases",60,174,1480,503,"Joint posteriors for cases 1, 29 and 24, showing refined HBI in case 1");
  txt("#1   W₁ = 0.496 σ       #29   |Δ median| = 4.47       #24   |Δ width| = 1.86 " + UNIT,
      L,685,1420,31,"medium","teal",64);
  txt("#19 has the largest fractional width difference (12.5%). Strong degeneracy is common across the cases.",
      L,756,1425,26,"reg");

  next("Coverage across nominal levels",
       "Stage A • Talts et al. (2018) and Lemos et al. (2023) • pointwise binomial bands");
  img("coverage",65,189,1468,485,"Original and repeat Stage A marginal coverage and joint TARP");
  txt("Original draw stream 9 / 9 • repeat draw stream "
      + repeat.coverage_pass_count + " / 9, same 1,000 catalogs",L,679,1420,33,"medium");
  txt("TARP uses distances to random reference points in prior-scaled coordinates.",L,753,1420,30);

  next("Independent checks in four and ten dimensions", "Stage B independent confirmation • Stage C recalibration and HBI refinement");
  table(["Model","4D confirmation","10D first fresh test","10D adaptive test"],
        [["Summary + NSF","14 / 15","28 / 33","33 / 33"],
         ["DeepSets + NSF","12 / 15","30 / 33","33 / 33"],
         ["Set Transformer","Interrupted","29 / 33","Interrupted"]],
        [L,533,833,1202],[430,273,340,310],239,77,28);
  label("10D reference","Original maximum split R̂ = 1.902. Importance-sampling refinement finished 4 of 8 cases.",
      L,583,1420,32);
  txt("All-model and numerical-reference validation remain incomplete.",
      L,754,1410,28,"reg","muted");

  next("Sample size and recombination", "Exp 4 • separate direct fits with a common Stage B prior • 1,000 test catalogs per N");
  table(["Detected N","Median SD / median","Coverage","Rank review"],
        ["50","100","300"].map(n => {
          const r=exp4.direct[n];
          return [n,pct(r.sbc.marginal_coverage.H0.std_over_median_median),
                  r.sbc.coverage_pass_count+" / 15",
                  r.holm_rank_rejections.length ? "μₘ departs" : "No rejection"];
        }),[L,307,752,1130],[210,411,330,384],218,63,30);
  txt("Only N = 50 passed both checks. Larger-N validation is incomplete.",L,491,1420,29,"medium","teal");
  label("Catalog recombination at N = 300",
        "Multiply three subset posteriors and divide by the prior twice.\nCoverage passes 8 / 15. Importance ESS falls below 100 for 23 catalogs.",
        L,585,1400,31);

  next("Mass evolution, cutoffs and propagation", "Exp 3 fresh calibration • Exp 5 evolution • Exp 7 propagation diagnostics");
  label("Fixed scales","The lower and upper boundaries can both carry redshift information.\nThe ablation comparisons missed their joint calibration gate.",L,213,1420,33);
  label("Redshift evolution","A drifting source peak can mimic cosmological redshifting.\nThe joint evolution fit is incomplete.",L,406,1420,33);
  label("Modified GW propagation","The N = 150 fit reached 36 / 39 coverage checks. A fixed-nuisance H₀ slice\nexceeded the 0.02σ redshift-stability tolerance. Joint forecasts remain incomplete.",
        L,597,1420,32);

  next("GWTC-5.0 availability and sensitivity",
       "GWOSC Stable Release v9 • Zenodo records 20348004/05/06 and 19500052/64");
  table(["Data layer","Audit finding"],
        [["Search candidates","1,841 O4b + 45 earlier engineering triggers"],
         ["PE summaries","373 waveform rows for 104 events"],
         ["Joint PE files","39 verified by MD5 (34 prior audits completed)"],
         ["Injection recoveries","482,163 O4a and 504,666 O4b at FAR < 1 yr⁻¹"],
         ["All-candidate HBI","Requires matched selection and terrestrial background"],
         ["Published posterior replay","LVK public spectral samples are an external check"]],
        [L,508],[410,990],210,74,30);
  txt("FAR flags for sensitivity: 105 at < 1 yr⁻¹ and 95 at < 0.25 yr⁻¹.",L,747,1420,28,"medium","teal");

  next("References", "Versioned data records and DOI/arXiv entries are linked in the technical report");
  const refs = [
    "Planck Collaboration (2020), Planck 2018 cosmological parameters  ·  arXiv:1807.06209",
    "Riess et al. (2022), SH0ES Cepheid–SN Ia distance ladder  ·  arXiv:2112.04510",
    "Abbott et al. (2017), GW170817 standard siren  ·  doi:10.1038/nature24471",
    "Ezquiaga & Holz (2022), Spectral Sirens  ·  doi:10.1103/PhysRevLett.129.061102",
    "Leyde et al. (2024), GW populations with NPE  ·  doi:10.1103/PhysRevD.109.064056",
    "Zaheer et al. (2017), Deep Sets  ·  arXiv:1703.06114",
    "Durkan et al. (2019), Neural Spline Flows  ·  arXiv:1906.04032",
    "Talts et al. (2018), Simulation-Based Calibration  ·  arXiv:1804.06788",
    "Lemos et al. (2023), TARP coverage  ·  arXiv:2302.03026",
    "GWOSC (2026), GWTC-5.0 Stable Release v9  ·  LVK cosmology arXiv:2605.27227v2",
  ];
  refs.forEach((s,i)=>txt(s,L,192+60*i,1420,29,"reg","ink",58));

  d.currentSlide=d.slides[0];
  d.save({in:Path(keyPath)});
  d.close({saving:"no"});
  const saved=keynote.open(Path(keyPath));
  if (saved.width()!==W || saved.height()!==H || saved.slides.length!==27) throw Error("Unexpected saved deck geometry");
  const stored=saved.slides().map((s,i)=>({
    id:metrics[i].id, title:metrics[i].title,
    noteCharacters:String(s.presenterNotes()).length,
    notesMatch:normalizedNote(s.presenterNotes())===normalizedNote(metrics[i].fullNotes),
    textItems:s.textItems.length, nativeLines:s.lines.length, vectorImages:s.images.length,
  }));
  const incomplete = stored.filter(s=>s.noteCharacters<25 || !s.notesMatch || s.textItems<4);
  if (incomplete.length) {
    saved.close({saving:"no"});
    throw Error("Incomplete saved deck notes or text objects " + JSON.stringify(incomplete));
  }
  saved.export({to:Path(pdfPath), as:"PDF"});
  saved.close({saving:"no"});
  return JSON.stringify({deckWidth:W,deckHeight:H,slides:stored,
    objects:metrics.map(({id,title,objects})=>({id,title,objects})),geometryFlags:textOverlaps});
}
