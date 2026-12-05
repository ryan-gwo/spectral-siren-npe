// Use osascript -l JavaScript to edit the user's saved, native Keynote document.
ObjC.import("Foundation");
ObjC.import("AppKit");

const REG = "TeXGyreTermes-Regular";
const BOLD = "TeXGyreTermes-Bold";
const INK = [11051, 12336, 13621];
const MUTE = [25700, 26985, 28527];
const BURGUNDY = [35723, 4112, 4626];
const norm = text => String(text).normalize("NFC").replace(/\u00ad/g, "").replace(/\s+/g, " ").trim();

const references = [
  ["Cosmology and data", [
    ["Planck Collaboration (2020)", "Cosmological parameters · A&A 641, A6", "10.1051/0004-6361/201833910"],
    ["Riess et al. (2022)", "SH0ES distance ladder · ApJL 934, L7", "10.3847/2041-8213/ac5c5b"],
    ["Abbott et al. (2017)", "GW170817 standard siren · Nature 551, 85", "10.1038/nature24471"],
    ["Ezquiaga & Holz (2022)", "Spectral sirens · PRL 129, 061102", "10.1103/PhysRevLett.129.061102"],
    ["GWOSC (2026)", "GWTC-5.0 Stable Release v9 · Zenodo 20348004", "10.5281/zenodo.20348004"],
  ]],
  ["Inference and calibration", [
    ["Leyde et al. (2024)", "GW populations with NPE · PRD 109, 064056", "10.1103/PhysRevD.109.064056"],
    ["Zaheer et al. (2017)", "Deep Sets · arXiv:1703.06114", "10.48550/arXiv.1703.06114"],
    ["Durkan et al. (2019)", "Neural Spline Flows · arXiv:1906.04032", "10.48550/arXiv.1906.04032"],
    ["Talts et al. (2018)", "Simulation-based calibration · arXiv:1804.06788", "10.48550/arXiv.1804.06788"],
    ["Lemos et al. (2023)", "TARP coverage · PMLR 202, 19256–19273", "arXiv:2302.03026"],
  ]],
];

function read(path) {
  const text = ObjC.unwrap($.NSString.stringWithContentsOfFileEncodingError(path, $.NSUTF8StringEncoding, null));
  if (typeof text !== "string") throw Error("Cannot read " + path);
  return text;
}

function run([source, charts, notesPath, keyPath, pdfPath]) {
  if (![source, charts, notesPath, keyPath, pdfPath].every(Boolean)) {
    throw Error("Pass the user-edited Keynote, plot folder, notes, and two fresh output paths");
  }
  const fm = $.NSFileManager.defaultManager;
  if (fm.fileExistsAtPath(keyPath) || fm.fileExistsAtPath(pdfPath)) throw Error("Choose fresh output paths");
  const app = Application("com.apple.Keynote");
  const deck = app.open(Path(source));
  if (deck.width()!==1200 || deck.height()!==675 || deck.slides.length!==13) {
    deck.close({saving:"no"});
    throw Error("This edit is for the audited 13-slide user revision");
  }

  const mainSlides = deck.slides();
  const edits = [];
  const expectedNotes = [];
  let current;
  let number;
  function go(n) { current=mainSlides[n-1]; number=n; }
  function get(match) {
    const found=current.textItems().filter(item=>{
      const value=norm(item.objectText());
      return typeof match==="string" ? value===match : match.test(value);
    });
    if (found.length!==1) throw Error("Expected one match on slide "+number+": "+String(match)+" ("+found.length+")");
    return found[0];
  }
  function adjust(match, size, options={}) {
    const item=get(match);
    const label=norm(item.objectText());
    const old=item.objectText.size();
    const pos=item.position();
    if (options.text!==undefined) {
      item.objectText=options.text;
      item.objectText.font=options.bold ? BOLD : REG;
    }
    item.objectText.size=size;
    if (options.color) item.objectText.color=options.color;
    if (options.w!==undefined) item.width=options.w;
    if (options.x!==undefined || options.y!==undefined) {
      item.position={x:options.x ?? pos.x,y:options.y ?? pos.y};
    }
    edits.push({slide:number, before:label, after:norm(item.objectText()), oldPt:old, newPt:size});
  }
  function drop(match) { get(match).delete(); }
  function add(text, x, y, w, size, {bold=false,color=INK}={}) {
    const item=app.TextItem({objectText:text,width:w,position:{x,y}});
    current.textItems.push(item);
    const saved=get(text);
    saved.objectText.font=bold ? BOLD : REG;
    saved.objectText.size=size;
    saved.objectText.color=color;
    saved.width=w;
    saved.position={x,y};
  }
  function replaceChart(name,x,y,w,h) {
    const old=current.images().filter(image=>String(image.fileName())===name+".pdf");
    if (old.length!==1) throw Error("Missing original chart on slide "+number+": "+name);
    const path=charts+"/"+name+".pdf";
    const asset=$.NSImage.alloc.initWithContentsOfFile(path);
    if (!asset || !asset.size.width) throw Error("Missing projection chart "+path);
    const dim=asset.size;
    const ratio=Math.min(w/dim.width,h/dim.height);
    const width=Math.round(dim.width*ratio), height=Math.round(dim.height*ratio);
    const left=Math.round(x+(w-width)/2), top=Math.round(y+(h-height)/2);
    const description=old[0].description();
    const replacement=app.Image({file:Path(path),width,height,position:{x:left,y:top}});
    current.images.push(replacement);
    replacement.width=width;
    replacement.height=height;
    replacement.position={x:left,y:top};
    replacement.description=description;
    old[0].delete();
  }

  go(1);
  adjust(/^Yuze Guo/,31,{w:315});
  adjust("7 December 2026",26,{w:240,y:465});
  adjust("Calculated inspiral strain, normalized",24,{x:507,y:565,w:410});
  adjust("Time",22,{x:945,y:553,w:55});

  go(2);
  adjust("Gravitational waves provide an independent distance scale.",31,{w:485,y:346});
  adjust("But binary black holes usually lack an identified host redshift.",31,{w:505,y:448});
  adjust("Two historical estimates",32,{w:480});
  [["Planck 2020",215],["SH0ES 2022",341]].forEach(([t,y])=>adjust(t,28,{w:280,y:y-8}));
  [["CMB + flat ΛCDM",247],["Cepheids and supernovae",373]].forEach(([t,y])=>adjust(t,25,{w:330,y}));
  [["67.4 ± 0.5",233],["73.04 ± 1.04",359]].forEach(([t,y])=>adjust(t,31,{x:926,y,w:192}));
  [["64",608],["67",721],["70",834],["73",948],["76",1061]].forEach(([t,x])=>{
    adjust(t,24,{x,y:503,w:45});
  });
  adjust(/Mpc.1\]$/,26,{w:270,x:722,y:539});

  go(3);
  adjust("Waveform",33,{w:230});
  adjust("A population of mergers",33,{w:490});
  adjust("Phase evolution",27,{w:235,y:230});
  adjust("Detector-frame mass",24,{w:240,y:266});
  adjust("Amplitude",27,{w:225,y:230});
  adjust("Luminosity distance",24,{w:240,y:266});
  adjust("Calculated inspiral strain",24,{x:181,y:446,w:275});
  adjust("Source feature",27,{w:195,y:247});
  adjust("Redshifted feature",27,{w:255,y:247});
  adjust("Mass",22,{x:1024,y:432,w:70});
  adjust("Shared mass features supply a statistical redshift scale.",33,{w:1040,y:559});

  go(4);
  adjust("One mass scale, two coupled parameters",50,{w:1050});
  adjust(/^A fixed source peak at /,33,{w:565});
  adjust("AT FIXED DISTANCE",25,{w:350,y:210});
  adjust(/^Higher .* implies$/,30,{w:320,y:247});
  adjust("higher redshift.",30,{w:330,y:285});
  adjust("AT FIXED MASS AND DISTANCE",25,{w:330,y:348,text:"AT FIXED MASS\nAND DISTANCE",bold:true,color:BURGUNDY});
  adjust("The same signal implies",29,{w:350,y:418});
  adjust("a lighter source peak.",29,{w:335,y:455});
  adjust(/^Deterministic redshift map/,27,{x:94,y:596,w:670});
  const degeneracy=current.images().find(image=>String(image.fileName())==="negative_degeneracy.pdf");
  degeneracy.position={x:837,y:521};
  replaceChart("redshift_tracks",70,174,716,416);

  go(5);
  ["Source population","Redshift map","Selection and noise","Detected catalog"].forEach(t=>adjust(t,29,{w:251}));
  adjust("Source mass spectrum",25,{w:260,y:331});
  adjust("Source redshift distribution",24,{w:278,y:488});
  adjust("Redshifted mass",25,{w:230,y:399});
  adjust("vs. distance",24,{w:220,y:431});
  adjust("Detection probability",25,{w:267,y:331});
  adjust("Distance at fixed source mass",24,{w:260,y:365,text:"At fixed source mass"});
  adjust("SNR-dependent measurement noise",24,{w:260,y:465});
  adjust("Log distance",23,{x:965,y:431,w:130});
  adjust("Log chirp mass",22,{w:160,y:211});
  adjust("150 detections",28,{w:215,y:463});
  adjust(/^Fit .*the source peak with the other population parameters fixed\.$/,31,{w:1070,y:550});

  go(6);
  adjust("Hierarchical Bayesian inference",35,{w:515});
  adjust("Simulation-based inference",35,{w:515});
  ["Prior","Likelihood","Posterior"].forEach(t=>adjust(t,27,{w:139,y:369}));
  adjust("Integrate over each event’s unknown properties.",28,{w:505,y:519,text:"Integrate over unknown event properties."});
  adjust("Recalculate the likelihood across parameters.",28,{w:505,y:558,text:"Evaluate likelihoods across parameters."});
  adjust("TRAINING",25,{w:185,y:238});
  adjust("INFERENCE",25,{w:195,y:403});
  adjust("Known parameters",28,{w:235,x:620,text:"Known parameters",bold:true});
  adjust("Mock catalogs",28,{w:205,x:900});
  adjust("New catalog",28,{w:204,x:621});
  adjust("Joint posterior",28,{w:220,x:900});
  adjust("One parameter pair per simulated catalog",26,{w:502,y:327});
  adjust("The trained estimator returns a distribution",26,{w:512,y:492});

  go(7);
  const upper = ["Unordered","Shared event","Catalog","Conditional","Joint"];
  const lower = ["event catalog","encoding","embedding","transformation","posterior"];
  upper.forEach(t=>adjust(t,26,{w:170,y:184}));
  lower.forEach(t=>adjust(t,26,{w:170,y:215}));
  adjust("Permutation-",26,{w:188,y:184,text:"Order invariant",bold:true});
  adjust("invariant pooling",26,{w:165,y:215,text:"pooling",bold:true});
  adjust("H0",21,{x:1092,y:401,w:52});
  adjust("μm",21,{x:972,y:253,w:57});
  adjust("DeepSets reads the catalog",28,{w:440,y:490});
  adjust("Neural spline flow represents the posterior",26,{w:405,x:763,y:490,text:"Spline flow models the posterior",bold:true});
  adjust("Neural posterior estimation (NPE) learns the conditional distribution.",32,{w:1080,y:563});

  go(8);
  adjust("The neural posterior follows the Bayesian reference",50,
         {w:1050,text:"Neural and numerical posteriors",bold:true,color:BURGUNDY});
  ["Interior injection","Near a prior boundary"].forEach(t=>adjust(t,30,{w:365,y:116}));
  adjust("Numerical HBI",25,{w:162,y:558});
  adjust("Neural posterior",25,{w:177,y:558});
  adjust("Injected truth",25,{w:165,y:558});
  adjust("68% and 95% probability contours",25,{w:320,y:558,text:"68% and 95% contours"});
  replaceChart("joint_posteriors",52,154,1082,395);

  go(9);
  adjust("Draw a new catalog.",36,{w:500,y:206});
  adjust("Check where its truth lands.",36,{w:490,y:252});
  adjust("The diagonal is the expected",30,{w:435,y:313});
  adjust("coverage under calibration.",30,{w:430,y:350});
  adjust(/^90\.1% Marginal H0$/,30,{w:380,y:406});
  adjust(/^88\.2% Joint TARP$/,30,{w:380,y:454});
  adjust("At the 90% nominal level",25,{w:333,y:510});
  replaceChart("coverage",542,124,570,506);

  go(10);
  adjust("10.95%",54,{w:400,x:70,y:174,color:INK});
  adjust("Median fractional posterior SD",32,{w:460,y:250});
  adjust("8.70%–12.59% for the middle half of catalogs",27,
         {w:462,y:300,text:"Middle half of catalogs\n8.70%–12.59%"});
  adjust(/^16\.8 km .* full 68% interval$/,28,{w:435,y:399});
  adjust("≈64% reduction from the prior SD",28,{w:440,y:448});
  adjust("≈0.88 nats of marginal KL gain",28,{w:440,y:497});
  adjust("Simulated catalogs with a fitted source peak and otherwise fixed population parameters.",25,
         {x:70,y:595,w:1067,color:INK});
  replaceChart("precision_histogram",503,160,637,393);

  go(11);
  adjust("Training lowers the cost of repeated inference",50,
         {w:1080,text:"Computational cost per catalog",bold:true,color:BURGUNDY});
  adjust("Recorded CPU times for one catalog",27,{w:580,text:"Recorded CPU benchmark",color:MUTE});
  adjust("71.8 ms",44,{w:252,y:208,color:INK});
  adjust("27.3 s",44,{w:201,x:928,y:208,color:INK});
  adjust("Trained DeepSets · 5,000 posterior draws",26,{w:475,y:276});
  adjust("Numerical HBI · 120 × 120 grid",26,{x:773,w:340,y:276});
  ["50 ms","100 ms","1 s","10 s","50 s"].forEach(t=>adjust(t,25,{w:85,y:390}));
  drop("difference in per-catalog latency after training");
  adjust("≈380×",29,{x:72,y:470,w:1055,text:"The per-catalog times differ by about 380× after training.",color:INK});
  adjust("32.8 minutes of CPU training up front. Simulation and validation add separate costs.",27,
         {x:72,y:538,w:1080});

  go(12);
  adjust("The population can change",32,{w:520});
  adjust("Mass cutoffs supply additional scales.",27,{w:502});
  adjust("An evolving source peak can mimic redshift.",26,{w:508});
  adjust("Illustrative source mass peaks",23,{w:420,y:395});
  adjust("Calibration can deteriorate",31,{w:500,y:458});
  adjust("DeepSets passed 12 of 15 independent 4D coverage checks.",25,
         {w:522,y:511,text:"4D DeepSets passed 12 of 15 coverage checks."});
  adjust("The 10D HBI chains showed poor convergence.",25,{w:520,y:553});
  adjust("Observed summaries differ",32,{w:520});
  adjust("104 GWTC-5.0 parameter-estimation summaries",25,
         {w:530,y:210,text:"104 GWTC-5.0 event summaries"});
  ["Log chirp mass","Mass ratio","Log distance","Distance uncertainty"].forEach(t=>adjust(t,25,{w:223}));
  ["0.66×","3.02×","1.10×","4.53×"].forEach(t=>adjust(t,23,{x:1100,w:72}));
  adjust("1×",22,{x:883,y:501,w:45});
  add("Wasserstein distance / simulated 95th percentile",614,551,544,24);

  go(13);
  const conclusions = ["Physical information","Validated inference","Toward real observations"];
  conclusions.forEach(t=>adjust(t,29,{w:647}));
  [["Mass features across distance carry",245],["statistical redshift information.",283],
   ["Neural inference recovers the joint structure",375],["with calibrated coverage in simulation.",413],
   ["Fit a more flexible population with matched",505],["selection and joint event posteriors.",543]
  ].forEach(([t,y])=>adjust(t,32,{w:685,y}));
  adjust("150",40,{x:834,y:310,w:334,text:"150 detections",bold:true,color:INK});
  adjust("detections per catalog",29,{x:836,y:369,w:324,text:"per simulated catalog",color:INK});
  adjust(/^≈11% fractional H0 SD$/,30,{x:836,y:445,w:340,color:INK});
  adjust("Under the fixed population model",25,
         {x:836,y:494,w:320,text:"Under the fixed\npopulation model",color:INK});

  const referencesSlide=app.Slide({baseLayout:mainSlides[mainSlides.length-1].baseLayout()});
  deck.slides.push(referencesSlide);
  current=deck.slides[13];
  number=14;
  current.titleShowing=false;
  current.bodyShowing=false;
  add("References",65,47,1040,52,{bold:true,color:BURGUNDY});
  references.forEach(([section,entries],col)=>{
    const x=col ? 626 : 68;
    add(section,x,139,512,30,{bold:true,color:BURGUNDY});
    entries.forEach(([author,short],i)=>{
      const top=196+i*86;
      add(author,x,top,514,28,{bold:true});
      add(short,x,top+34,514,24);
    });
  });

  const notes=read(notesPath);
  const sections=[...notes.matchAll(/^## (\d{2}) · (.+)$/gm)];
  if (sections.length!==14) throw Error("Expected 14 notes sections");
  for(const [i,match] of sections.entries()) {
    const s=deck.slides[i];
    const stop=sections[i+1]?.index ?? notes.length;
    const body=notes.slice(match.index+match[0].length,stop).trim().replace(/\*\*/g,"");
    const sources=i<13
      ? String(s.presenterNotes()).split("\n\nSources\n")[1] || ""
      : references.flatMap(([,items])=>items.map(([author,short,id])=>author+" — "+short+" ("+id+")")).join("\n");
    const value=body+(sources?"\n\nSources\n"+sources:"");
    s.presenterNotes=value;
    expectedNotes.push(value);
  }

  deck.currentSlide=deck.slides[0];
  deck.save({in:Path(keyPath)});
  deck.close({saving:"no"});
  const saved=app.open(Path(keyPath));
  const slides=saved.slides().map((s,i)=>({
    id:sections[i][1],title:sections[i][2],skipped:s.skipped(),
    textItems:s.textItems.length,nativeShapes:s.shapes.length,
    vectorImages:s.images.length,notesMatch:norm(s.presenterNotes())===norm(expectedNotes[i]),
  }));
  const faults=slides.filter(s=>s.skipped || !s.notesMatch || s.textItems<3);
  if (slides.length!==14 || faults.length) {
    saved.close({saving:"no"});
    throw Error("Native Keynote round-trip mismatch "+JSON.stringify(faults));
  }
  saved.export({to:Path(pdfPath),as:"PDF"});
  const result={keynoteVersion:app.version(),deckWidth:saved.width(),deckHeight:saved.height(),slides,edits};
  saved.close({saving:"no"});
  return JSON.stringify(result,null,2);
}
