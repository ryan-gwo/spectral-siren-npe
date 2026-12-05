import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [root, pptxPath, placementsPath, artifactModule] = process.argv.slice(2);
if (![root, pptxPath, placementsPath, artifactModule].every(Boolean)) {
  throw Error("Pass repository root, temporary PPTX path, asset map path and artifact_tool.mjs path");
}
const { Presentation, PresentationFile } = await import(pathToFileURL(artifactModule).href);
const W = 1600, H = 900;
const C = {
  paper:"#F8F7F3", dark:"#171F29", ink:"#192432", mute:"#46566A", ruler:"#78879A",
  soft:"#D7DCE3", blue:"#284C9A", pale:"#E8EEF9", haze:"#CFDDF4", mid:"#7698D3",
  ice:"#ADC7FA", cream:"#F8F7F3", faint:"#B9C4D4", night:"#2F4058",
  warm:"#A5542D", softWarm:"#F3E5D9", white:"#FFFFFF",
};
const M = "AvenirNext-DemiBold";
const R = "Avenir Next";
const data = relative => JSON.parse(readFileSync(path.join(root,relative), "utf8"));
const records = data("deliverables/validation/final_metrics.json");
const original = data("results/phase2/stage_a_metrics.json");
const release = data("deliverables/validation/gwtc5_reaudit.json");
const curveData = data("deliverables/figures/presentation_quality/editorial/editable_curves.json");
const dists = curveData.physical_distributions;
const precision = records.h0_precision;
const round = (value,n=1) => Number(value).toFixed(n);
const percent = (value,n=1) => round(100*value,n)+"%";
const p = Presentation.create({slideSize:{width:W,height:H}});
const placements = [];
let slide, spec, serial;
const noLine = {style:"solid",fill:"none",width:0};

function page(title, source="", dark=false) {
  slide = p.slides.add();
  slide.background.fill = dark ? C.dark : C.paper;
  spec = {title,source,figures:[], text:[]};
  placements.push(spec);
  serial = 0;
}

function txt(text,x,y,w,size=32,options={}) {
  const o = slide.shapes.add({
    name:options.name || "Text " + (++serial),
    geometry:"textbox",position:{left:x,top:y,width:w,height:options.h ?? (size*1.30+8)},
    fill:"none",line:noLine,
  });
  o.text=text;
  o.text.style={
    typeface:options.font || R,fontSize:size, color:options.color || C.ink,
    bold:!!options.bold,italic:!!options.italic,alignment:options.align || "left",
    insets:0,verticalAlignment:"top",autoFit:"none",wrap:"none",
  };
  spec.text.push({name:options.name || "Text "+serial,text,x,y,w,size});
  return o;
}
function lineText(strings,x,y,w,size=30,leading=size*1.22,options={}) {
  strings.forEach((s,i)=>txt(s,x,y+i*leading,w,size,options));
}
function title(text,x=89,y=62,w=1430,size=65) {
  txt(text,x,y,w,size,{font:M,name:"Title"});
}
function small(text,x,y,w,color=C.mute) { txt(text,x,y,w,21,{color}); }
function capsuleText(text,x,y,w,color=C.blue) {txt(text,x,y,w,21,{color,font:M});}

function rect(x,y,w,h,fill, name="Rectangle", stroke="none", width=0) {
  return slide.shapes.add({name,geometry:"rect",position:{left:x,top:y,width:w,height:h},
                           fill,line:{style:"solid",fill:stroke,width}});
}
function ellipse(x,y,w,h,fill,stroke="none",width=0,name="Ellipse",rotation=0) {
  return slide.shapes.add({name,geometry:"ellipse",position:{left:x,top:y,width:w,height:h,rotation},
                           fill,line:{style:"solid",fill:stroke,width}});
}
function vector(commands,x,y,w,h,color,width=2,fill="none",name="Path") {
  return slide.shapes.add({name,geometry:"custom",
    position:{left:x,top:y,width:w,height:h},fill,
    line:{style:"solid",fill:color,width},customPaths:[{width:w,height:h,commands}],
  });
}
function polyline(points,color=C.ruler,width=2,fill="none",name="Line",closed=false) {
  const x = Math.min(...points.map(pt=>pt[0]));
  const y = Math.min(...points.map(pt=>pt[1]));
  const w = Math.max(1,Math.max(...points.map(pt=>pt[0]))-x);
  const h = Math.max(1,Math.max(...points.map(pt=>pt[1]))-y);
  const commands=points.map(([xx,yy],i)=>({[i?"lineTo":"moveTo"]:{x:xx-x,y:yy-y}}));
  if(closed) commands.push({close:{}});
  return vector(commands,x,y,w,h,color,width,fill,name);
}
function line(x1,y1,x2,y2,color=C.ruler,width=2,name="Line") {
  return polyline([[x1,y1],[x2,y2]],color,width,"none",name);
}
function arrow(x,y,x2,y2,color=C.ruler,width=2.4,size=10,name="Connector") {
  const theta = Math.atan2(y2-y,x2-x);
  const base=[x2-size*Math.cos(theta), y2-size*Math.sin(theta)];
  line(x,y,base[0],base[1],color,width,name);
  polyline([[x2,y2],
            [base[0]-size*.54*Math.sin(theta),base[1]+size*.54*Math.cos(theta)],
            [base[0]+size*.54*Math.sin(theta),base[1]-size*.54*Math.cos(theta)]],
           "none",0,color,name+" arrowhead",true);
}
function dots(x,y,r,fill,name) {
  return ellipse(x-r,y-r,2*r,2*r,fill,"none",0,name);
}
function diamond(x,y,r,fill,name) {
  return polyline([[x,y-r],[x+r,y],[x,y+r],[x-r,y]],"none",0,fill,name,true);
}
function series(values,x,y,w,h,color,width=2.8,name="Density curve", [low,high]=[Math.min(...values),Math.max(...values)]) {
  const pts=values.map((v,i)=>[x+i*w/(values.length-1),y+(high-v)*h/(high-low)]);
  return polyline(pts,color,width,"none",name);
}
function normalAt(value,mu,sigma) {return Math.exp(-.5*((value-mu)/sigma)**2);}
const samples = (count,fn)=>Array.from({length:count},(_,i)=>fn(i/(count-1)));
function waveform(x,y,w,h,{envelope=true,dark=false}={}) {
  const wave=curveData.chirp.wave;
  const env=curveData.chirp.envelope;
  line(x,y+h/2,x+w,y+h/2,dark?C.night:C.soft,1.2,"Zero strain");
  if(envelope) {
    const ec=dark?C.ruler:C.mid;
    series(env,x,y,w,h,ec,1.25,"Positive amplitude envelope",[-1.08,1.08]);
    series(env.map(z=>-z),x,y,w,h,ec,1.25,"Negative amplitude envelope",[-1.08,1.08]);
  }
  series(wave,x,y,w,h,dark?C.ice:C.blue,dark?3.5:3.2,"Calculated inspiral strain",[-1.08,1.08]);
}
function asset(name,x,y,w,h,alt) {spec.figures.push({name,x,y,w,h,alt});}
function keyLine(x,y,label,color=C.ink,type="solid",fs=23,w=260) {
  if(type==="dash") {
    for(let i=0;i<3;i++) line(x+i*20,y+14,x+12+i*20,y+14,color,3.1,"Legend dash");
  } else if(type==="diamond") {
    diamond(x+22,y+14,8,color,"Legend truth");
  } else if(type==="square") {
    rect(x+14,y+6,16,16,C.paper,"Legend square",color,2.8);
  } else if(type==="circle") {
    dots(x+22,y+14,7,color,"Legend circle");
  } else {
    line(x,y+14,x+51,y+14,color,3.1,"Legend stroke");
  }
  txt(label,x+68,y,w,fs,{color:C.ink});
}
function miniAxes(x,y,w,h) {
  line(x,y+h,x+w,y+h,C.ruler,1.35,"Mini chart baseline");
  line(x,y,x,y+h,C.ruler,1.35,"Mini chart axis");
}
function markTicks(x0,x1,y,values,scale) {
  values.forEach(v=>line(scale(v),y-5,scale(v),y+7,C.ruler,1.5,"Scale tick"));
  line(x0,y,x1,y,C.ruler,1.3,"Scale baseline");
}

page("Spectral-Siren Inference of the Hubble Constant",
     "Newtonian inspiral illustration, computed for detector-frame chirp mass 30 solar masses. See GWOSC GW150914 signal tutorial and render_editorial.py.",true);
capsuleText("COSMOLOGY AND GALAXY FORMATION",91,80,750,C.ice);
lineText(["Spectral-Siren","Inference of the","Hubble Constant"],
         84,143,1200,105,103,{font:M,color:C.cream,name:"Title"});
txt("Simulation validation and neural posterior calibration",92,504,1320,36,{color:C.faint});
waveform(580,580,918,232,{dark:true});
small("Calculated inspiral strain, normalized",580,833,535,C.faint);
arrow(1387,842,1495,842,C.ruler,1.55,8,"Time direction");
small("Time",1327,830,80,C.faint);
txt("Yuze Guo",91,687,410,33,{font:M,color:C.cream});
txt("7 December 2026",91,737,450,28,{italic:true,color:C.faint});

page("A separate route to the Hubble constant",
     "Planck Collaboration (2020), doi:10.1051/0004-6361/201833910. Riess et al. (2022), doi:10.3847/2041-8213/ac5c5b. Abbott et al. (2017), doi:10.1038/nature24471.");
lineText(["A separate route","to the Hubble","constant"],87,162,704,78,81,{font:M,name:"Title"});
lineText(["Gravitational waves provide","an independent distance scale."],93,473,700,36,48);
lineText(["Binary black holes usually lack","an identified host redshift."],93,665,675,31,40,{color:C.mute});
const histStart=841, histEnd=1496, hx=v=>histStart+(v-64)*(histEnd-histStart)/13;
txt("Two historical estimates",842,189,660,34,{font:M});
[[67.4,.5,390,C.blue,"Planck 2020","CMB + flat ΛCDM","67.4 ± 0.5"],
 [73.04,1.04,558,C.warm,"SH0ES 2022","Cepheids and supernovae","73.04 ± 1.04"]]
.forEach(([v,e,y,c,name,method,result])=>{
  txt(name,842,y-103,480,31,{font:M,color:C.ink});
  txt(method,842,y-63,482,25,{color:C.mute});
  txt(result,1230,y-74,262,35,{font:M,align:"right"});
  line(hx(v-e),y,hx(v+e),y,c,4.5,name+" error bar");
  line(hx(v-e),y-9,hx(v-e),y+9,c,2.7,name+" left cap");
  line(hx(v+e),y-9,hx(v+e),y+9,c,2.7,name+" right cap");
  dots(hx(v),y,10,c,name+" value");
});
markTicks(histStart,histEnd,660,[64,67,70,73,76],hx);
[64,67,70,73,76].forEach(v=>txt(String(v),hx(v)-26,673,52,23,{align:"center",color:C.mute}));
txt("H₀  [km s⁻¹ Mpc⁻¹]",1045,723,440,26,{align:"center",color:C.mute});
small("Planck Collaboration (2020)  ·  Riess et al. (2022)  ·  Abbott et al. (2017)",92,829,1385);

page("Where the redshift information comes from",
     "Abbott et al. (2017), standard sirens. Ezquiaga & Holz (2022), doi:10.1103/PhysRevLett.129.061102. Wave and population graphics are labeled illustrations.");
title("Where the redshift information comes from",88,62,1430,65);
txt("One waveform",94,223,605,38,{font:M});
txt("A population of mergers",818,223,675,38,{font:M});
txt("Phase evolution",110,324,276,26,{font:M});
small("Detector-frame mass",110,360,288);
txt("Amplitude",460,324,276,26,{font:M});
small("Luminosity distance",460,360,256);
waveform(105,421,608,163);
line(289,431,339,431,C.ruler,1.7,"One cycle");
line(289,426,289,436,C.ruler,1.7,"Cycle start");
line(339,426,339,436,C.ruler,1.7,"Cycle end");
arrow(254,393,311,429,C.ruler,1.9,10,"Phase annotation");
arrow(583,394,649,444,C.ruler,1.9,10,"Amplitude annotation");
small("Calculated inspiral strain",105,617,550);
const featureX=825, featureY=417, featureW=642, featureH=153;
line(featureX,featureY+featureH,featureX+featureW,featureY+featureH,C.ruler,1.25,"Shared mass axis");
series(samples(77,t=>normalAt(t,.33,.101)),featureX,featureY,featureW,featureH,C.ink,3.4,"Source feature",[-.02,1.07]);
series(samples(77,t=>.75*normalAt(t,.68,.135)),featureX,featureY,featureW,featureH,C.warm,3.5,"Redshifted feature",[-.02,1.07]);
arrow(1055,407,1239,407,C.warm,2.4,11,"Feature shift");
txt("Source feature",858,339,310,26,{font:M});
txt("Redshifted feature",1182,339,340,26,{font:M,color:C.warm});
small("Mass",1399,583,110);
asset("redshift_equation",848,627,585,71,"Detector-frame mass equals source-frame mass times one plus redshift");
txt("Shared mass features supply a statistical redshift scale.",92,751,1420,39,{font:M});
small("Illustrative mass features  ·  Abbott et al. (2017)  ·  Ezquiaga & Holz (2022)",92,830,1430);

page("One mass scale, two coupled parameters",
     "Deterministic flat-ΛCDM redshift map from CosmologyTable, Ωm=0.315 and a fixed 35-solar-mass source peak. Graph excludes selection and measurement noise.");
title("One mass scale, two coupled parameters",89,62,1420,65);
txt("A fixed source peak at 35 solar masses",91,156,1130,31,{color:C.mute});
asset("redshift_tracks",53,232,1035,555,"Theoretical curves of redshifted peak mass versus luminosity distance for H0 of 50, 70, and 90; each marked at 2 Gpc");
capsuleText("AT FIXED DISTANCE",1106,285,412);
lineText(["Higher H₀ implies","higher redshift."],1105,325,415,34,44,{font:M});
capsuleText("AT FIXED MASS AND DISTANCE",1106,479,450);
lineText(["The same signal implies","a lighter source peak."],1105,519,445,32,40);
asset("negative_degeneracy",1103,651,348,62,"A larger H0 pairs with a smaller intrinsic mass peak");
small("Deterministic redshift map  ·  flat ΛCDM, Ωₘ = 0.315",93,828,1200);

page("From the source population to 150 detections",
     "Stage A simulator (configs/stage_a_2d.yaml). The intrinsic mass spectrum is shown in log coordinates. Redshift density and efficiency use the audited simulator. The efficiency curve uses m1=26 solar masses and q=0.8 with H0=70. The scatter uses every observed chirp mass and distance pair in test catalog #24. The center panel illustrates a fixed source mass with H0=70.");
title("From the source population to 150 detections",89,65,1428,62);
txt("Source population",94,213,332,32,{font:M});
txt("Redshift map",480,213,278,32,{font:M});
txt("Selection and noise",786,213,355,32,{font:M});
txt("Detected catalog",1177,213,352,32,{font:M});

miniAxes(96,302,265,129);
series(dists.log10_primary_mass_density,96,314,265,107,C.ink,3,"Source log primary mass density");
small("Source mass spectrum",96,443,338);
miniAxes(96,516,265,116);
series(dists.redshift_density,96,533,265,87,C.blue,3,"Source redshift density",[0,Math.max(...dists.redshift_density)*1.04]);
small("Source redshift distribution",96,646,355);

miniAxes(475,345,224,168);
line(485,496,689,496,C.ruler,2.0,"Fixed source mass");
series(dists.detector_peak_mass_ratio,485,365,204,131,C.blue,3.7,"Detector-frame mass with redshift");
const mapPoint=49;
const mapMin=Math.min(...dists.detector_peak_mass_ratio), mapMax=Math.max(...dists.detector_peak_mass_ratio);
const px=485+204*mapPoint/(dists.detector_peak_mass_ratio.length-1);
const py=365+131*(mapMax-dists.detector_peak_mass_ratio[mapPoint])/(mapMax-mapMin);
dots(px,py,7,C.blue,"Redshifted mass example");
arrow(px,491,px,py+7,C.warm,2.2,9,"Redshifted mass increment");
small("Redshifted mass",475,530,245,C.mute);
small("vs. distance",475,561,245,C.mute);
arrow(380,432,444,432,C.ruler,2.6,12,"Source to cosmology");
arrow(711,432,763,432,C.ruler,2.6,12,"Cosmology to selection");

miniAxes(789,305,246,126);
series(dists.selection_efficiency,790,318,244,107,C.blue,3.5,"O4a-calibrated detection efficiency",[0,1]);
small("Detection probability",789,443,315);
small("Distance at fixed source mass",789,474,338);
line(804,577,1020,577,C.ruler,1.15,"Distance error axis");
line(843,577,987,577,C.mid,4.1,"Example distance uncertainty");
line(843,569,843,585,C.mid,2.1,"Lower sample interval");
line(987,569,987,585,C.mid,2.1,"Upper sample interval");
dots(916,577,8,C.warm,"Noisy detected estimate");
small("SNR-dependent measurement noise",789,620,380);
arrow(1053,432,1152,432,C.ruler,2.6,12,"Measurement to catalog");

rect(1158,280,362,396,C.pale,"Catalog field");
miniAxes(1203,320,274,260);
const ex=curveData.catalog_24;
const xExtent=[Math.min(...ex.map(r=>r[0]))-.1,Math.max(...ex.map(r=>r[0]))+.10];
const yExtent=[Math.min(...ex.map(r=>r[1]))-.10,Math.max(...ex.map(r=>r[1]))+.10];
const coords=ex.map(([x,y])=>[(x-xExtent[0])*274/(xExtent[1]-xExtent[0]),
                             (yExtent[1]-y)*260/(yExtent[1]-yExtent[0])]);
const scatterPath=[];
for(const [x,y] of coords) {
  const r=2.9;
  scatterPath.push({moveTo:{x,y:y-r}},{lineTo:{x:x+r,y}},{lineTo:{x,y:y+r}},
                   {lineTo:{x:x-r,y}},{close:{}});
}
vector(scatterPath,1203,320,274,260,"none",0,C.blue,"All 150 measured mass and distance pairs");
small("Log distance",1308,585,176,C.mute);
small("Log chirp mass",1205,289,220,C.mute);
txt("150 detections",1203,627,295,32,{font:M});

txt("Fit H₀ and the source peak. Hold the other population parameters fixed.",92,779,1427,31,{font:M});
small("Model curves and one simulated catalog  ·  O4a-calibrated selection",92,838,1350);

page("Two ways to infer the same parameters",
     "Stage A numerical fixed-count HBI and simulation-based inference, both under the same prior and simulator. Prior, likelihood and posterior curves are explanatory illustrations. Leyde et al. (2024), doi:10.1103/PhysRevD.109.064056.");
title("Two ways to infer the same parameters",90,63,1430,65);

txt("Hierarchical Bayesian inference",95,220,705,37,{font:M});
const drawShape=(x, kind, color)=>{
  miniAxes(x,345,151,132);
  if(kind==="prior") {
    polyline([[x+2,477],[x+18,477],[x+18,388],[x+127,388],[x+127,477],[x+150,477]],
             color,3.1,"none","Prior density");
  } else {
    let vals=samples(75,t=>normalAt(t,.60,.16)*(kind==="posterior" && (t<.12||t>.84)?0:1));
    series(vals,x,360,151,117,color,3.3,kind+" curve",[0,1.06]);
  }
};
drawShape(97,"prior",C.ink);
drawShape(314,"likelihood",C.warm);
drawShape(531,"posterior",C.blue);
txt("Prior",98,492,160,25,{font:M});
txt("Likelihood",315,492,175,25,{font:M});
txt("Posterior",532,492,175,25,{font:M});
txt("×",266,398,40,33,{color:C.mute});
txt("→",482,399,45,35,{color:C.mute});
asset("bayes_equation",98,565,632,74,"The posterior density is proportional to the likelihood times the prior");
lineText(["Integrate over each event’s unknown properties.","Recalculate the likelihood across parameters."],
         97,698,686,28,40,{color:C.mute});

rect(795,197,721,589,C.pale,"Simulation-based inference panel");
txt("Simulation-based inference",840,221,660,37,{font:M});
capsuleText("TRAINING",844,327,380);
txt("Known parameters",844,379,317,29,{font:M});
arrow(1110,399,1164,399,C.blue,2.6,10,"Simulation direction");
txt("Mock catalogs",1200,379,307,29,{font:M});
small("One parameter pair per simulated catalog",847,434,620,C.mute);
capsuleText("INFERENCE",844,546,380);
txt("New catalog",844,598,285,29,{font:M});
arrow(1110,619,1164,619,C.blue,2.6,10,"Inference direction");
txt("Joint posterior",1200,598,285,29,{font:M});
small("The trained estimator returns a distribution",847,654,630,C.mute);
small("Bayes curves are schematic  ·  Same population model and prior for both methods",94,834,1450);

page("From an event set to a joint posterior",
     "Deep Sets (Zaheer et al. 2017, arXiv:1703.06114). Neural Spline Flows (Durkan et al. 2019, arXiv:1906.04032). Architecture schematic follows the Stage A DeepSets+NSF checkpoint.");
title("From an event set to a joint posterior",89,62,1430,65);
const sx=[93,343,585,818,1058,1301];
const stepHeads=[
  ["Unordered","event catalog"],["Shared event","encoding"],["Permutation-","invariant pooling"],
  ["Catalog","embedding"],["Conditional","transformation"],["Joint","posterior"],
];
stepHeads.forEach((r,i)=>lineText(r,sx[i],248,246,27,35,{font:M}));
const heat=[C.haze,"#B5C9EE","#91AEE0",C.mid,C.blue,"#4A71B4"];
const tiles=[[1,4,2,3],[4,2,5,1],[3,0,4,5],[2,5,1,3]];
const encoded=[[2,4,0,1],[4,3,2,4],[2,5,3,0],[1,2,1,3]];
for(let j=0;j<4;j++) {
  for(let k=0;k<4;k++) {
    rect(sx[0]+11+k*33,370+j*36,24,19,heat[tiles[j][k]],"Event summary");
    rect(sx[1]+22+k*33,370+j*36,24,19,heat[encoded[j][k]],"Learned feature");
  }
  dots(sx[1]+11,379+j*36,3.7,C.blue,"Shared encoder mark");
}
for(let k=0;k<4;k++) {
  [0,1,2,3].forEach(j=>line(sx[2]+17+k*34,371+j*16,sx[2]+17+k*34,437,
                              C.mid,.9,"Pooling links"));
  rect(sx[2]+5+k*34,449,25,26,heat[[1,3,4,2][k]],"Pooled feature");
}
miniAxes(sx[3]+7,365,149,139);
[67,39,112,82,59,102].forEach((v,i)=>rect(sx[3]+16+i*22,504-v,14,v,heat[[2,4,1,2,5,3][i]],"Embedding component"));

rect(sx[4]+5,360,159,147,C.pale,"Conditional flow coordinate field");
for(let j=0;j<4;j++){
  const yy=381+j*27;
  vector([{moveTo:{x:0,y:yy-360}},{cubicBezTo:{x1:59,y1:yy-353,x2:82,y2:yy-392+j*8,x:126,y:yy-389+j*9}}],
         sx[4]+19,360,126,147,j===2?C.blue:C.mid,2.4,"none","Warped coordinate line");
}
for(let j=0;j<4;j++){
  const xx=19+j*32;
  vector([{moveTo:{x:xx,y:12}},{cubicBezTo:{x1:xx-11,y1:45,x2:xx+14,y2:76,x:xx+8,y:124}}],
         sx[4]+5,360,159,147,C.mid,1.45,"none","Warped coordinate line");
}
miniAxes(sx[5]+5,368,203,163);
ellipse(sx[5]+30,399,157,72,C.pale,C.mid,2.1,"Schematic joint posterior 95% region",26);
ellipse(sx[5]+50,412,112,44,C.haze,C.blue,2.2,"Schematic joint posterior 68% region",26);
[[68,423],[81,431],[92,448],[110,449],[120,455],[136,467],[148,456]].forEach(([x,y])=>dots(sx[5]+x,y,3.5,C.blue,"Posterior sample"));
small("H₀",sx[5]+168,535,66);
small("μₘ",sx[5]+3,342,66);
for(let i=0;i<5;i++) arrow(sx[i]+161,426,sx[i+1]-18,426,C.ruler,2.0,10,"Architecture connector");

line(sx[1],637,sx[3]+150,637,C.mid,2.6,"DeepSets boundary");
txt("DeepSets reads the catalog",sx[1],654,646,27,{font:M,color:C.blue});
line(sx[4],637,1506,637,C.mid,2.6,"Normalizing flow boundary");
txt("Neural spline flow represents the posterior",sx[4],654,495,23,{font:M,color:C.blue});
txt("Neural posterior estimation learns the conditional distribution.",94,772,1428,33,{font:M});
small("Architecture schematic  ·  Zaheer et al. (2017)  ·  Durkan et al. (2019)",94,837,1375);

page("The neural posterior follows the Bayesian reference",
     "Stage A benchmark. First interior and first boundary catalogs from frozen selection, test IDs 0 and 3. HBI from the archived 120×120 grids. Re-evaluated original DeepSets checkpoint using 120 and 481 nodes. The mean and maximum W1 compare all 25 stored catalogs.");
title("The neural posterior follows the Bayesian reference",89,58,1440,57);
txt("Interior injection",208,162,550,31,{font:M});
txt("Near a prior boundary",921,162,591,31,{font:M});
asset("joint_posteriors",57,205,1467,527,"Joint Hubble constant and source peak posteriors for interior and boundary test catalogs, with injection and HBI and NPE contours");
keyLine(102,753,"Numerical HBI",C.ink,"solid",23,232);
keyLine(399,753,"Neural posterior",C.blue,"dash",23,264);
keyLine(733,753,"Injected truth",C.warm,"diamond",23,212);
small("68% and 95% probability contours",1130,755,450);
const comp = original.hbi_comparison_deepsets_nsf;
const review4d = records.stage_b_confirmation_coverage.deepsets_nsf;
txt("25 catalogs   ·   Mean H₀ W₁  " + round(comp.mean_w1_H0_sigma,3) +
    " HBI SD   ·   Maximum  " + round(comp.max_w1_H0_sigma,3)+" HBI SD",93,823,1405,25,{font:M});

page("Do 90% regions cover 90% of truths?",
     "Original held-out Stage A diagnostics with 1,000 catalogs and 1,000 draws per catalog. SBC: Talts et al. (2018), arXiv:1804.06788. Joint TARP: Lemos et al. (2023), arXiv:2302.03026.");
title("Do 90% regions cover 90% of truths?",88,66,1460,65);
lineText(["Draw a new catalog.","Check where its truth lands."],93,277,650,42,57,{font:M});
lineText(["The diagonal is the expected","coverage under calibration."],95,418,640,32,40,{color:C.mute});
const sbc=original.sbc_deepsets_nsf;
keyLine(98,553,percent(sbc.marginal_coverage.H0.gates["90%"].empirical)+"   Marginal H₀",C.blue,"circle",31,531);
keyLine(98,614,percent(sbc.tarp.gates["90%"].empirical)+"   Joint TARP",C.warm,"square",31,531);
small("At the 90% nominal level",99,682,508);
asset("coverage",712,165,781,674,"Empirical coverage versus nominal probability of H0 marginal and joint TARP credibility, with a 95% pointwise binomial band");
small("1,000 held-out simulated catalogs  ·  SBC ranks also compatible with uniformity",95,831,1450);

page("What 150 detections tell us about H₀",
     "1,000 original Stage A test catalogs with 8,192 draws each. See stage_a_catalog_precision.csv and final_metrics.json for the fractional SD distribution, interval widths, prior SD reduction and KL. Cosmological uncertainty conditional on the simulated population.");
title("What 150 detections tell us about H₀",87,62,1457,66);
txt(percent(precision.fractional_sd_over_median["0.5"],2),81,202,645,169,{font:M,color:C.blue,h:215,name:"Fractional uncertainty"});
txt("Median fractional posterior SD",94,421,670,34,{font:M});
txt(percent(precision.fractional_sd_over_median["0.25"],2)+"–"+
    percent(precision.fractional_sd_over_median["0.75"],2)+" for the middle half of catalogs",95,478,683,26,{color:C.mute});
lineText([
  round(precision.width68["0.5"],1)+" km s⁻¹ Mpc⁻¹ full 68% interval",
  "≈"+percent(precision.prior_std_reduction["0.5"],0)+" reduction from the prior SD",
"≈"+round(precision.KL_40bin_nats["0.5"],2)+" nats of marginal KL gain",
],95,590,635,29,52);
asset("precision_histogram",693,237,829,515,"Distribution of fractional H0 posterior standard deviation over 1,000 catalogs, shading the central half and marking the median");
txt("Simulated catalogs with a fitted source peak and otherwise fixed population parameters.",91,825,1425,23,{color:C.mute});

page("Training lowers the cost of repeated inference",
     "Original Stage A CPU timing. HBI mean of two grid calculations. DeepSets median of ten warmed calls to draw 5,000 samples. Measurement excludes training, generating data and validation. Checkpoint reports 1,967.2 s training.");
title("Training lowers the cost of repeated inference",90,65,1445,62);
txt("Recorded CPU times for one catalog",91,157,1428,29,{color:C.mute});
const tm=records.timing;
const sec=tm.deepsets_5k_ms/1000;
const xl=170, xr=1465, min=-1.36, max=1.76;
const logx=v=>xl+(Math.log10(v)-min)*(xr-xl)/(max-min);
const yTime=503;
txt(round(tm.deepsets_5k_ms,1)+" ms",94,252,590,92,{font:M,color:C.blue});
small("Trained DeepSets · 5,000 posterior draws",100,378,663);
txt(round(tm.hbi_single_sec,1)+" s",965,252,539,92,{font:M,align:"right"});
txt("Numerical HBI · 120 × 120 grid",920,378,565,22,{align:"right",color:C.mute});
line(logx(sec),441,logx(sec),yTime,C.blue,2.4,"Neural time stem");
line(logx(tm.hbi_single_sec),441,logx(tm.hbi_single_sec),yTime,C.ink,2.4,"HBI time stem");
line(xl,yTime,xr,yTime,C.soft,2.25,"Logarithmic time axis");
for(const x of [.05,.1,1,10,50]) {
  line(logx(x),yTime-7,logx(x),yTime+8,C.ruler,1.5,"Log axis tick");
  txt(x<1 ? String(Math.round(x*1000))+" ms" : x+" s",logx(x)-48,523,96,23,{align:"center",color:C.mute});
}
dots(logx(sec),yTime,11,C.blue,"Measured neural inference time");
dots(logx(tm.hbi_single_sec),yTime,11,C.ink,"Measured numerical inference time");
txt("≈"+round(tm.per_call_ratio,0)+"×",94,618,394,83,{font:M,color:C.blue});
txt("difference in per-catalog latency after training",455,653,1051,38,{font:M});
txt(round(tm.training_sec/60,1)+" minutes of CPU training up front. Simulation and validation add separate costs.",97,802,1428,26,{color:C.mute});

page("What changes in a real catalog?",
     "GWTC-5.0 Stable Release v9. Domain-shift distances from gwtc5_domain_shift.json, audit replayed locally. Stage B independent DeepSets confirmation: 12/15 with H0 and joint TARP passing. Original 10D HBI max split-Rhat 1.902.");
title("What changes in a real catalog?",88,64,1440,65);
txt("The population can change",93,221,660,37,{font:M});
lineText(["Mass cutoffs supply additional scales.","An evolving source peak can mimic redshift."],
         94,282,678,28,41);
const fx=96, fy=409, fw=557, fh=102;
line(fx,fy+fh,fx+fw,fy+fh,C.ruler,1.4,"Population mass axis");
series(samples(75,t=>normalAt(t,.37,.111)),fx,fy,fw,fh,C.ink,2.8,"Illustration of static peak",[0,1.05]);
series(samples(75,t=>normalAt(t,.63,.135)),fx,fy,fw,fh,C.warm,3.1,"Illustration of a shifted peak",[0,1.05]);
arrow(fx+fw*.408,fy+6,fx+fw*.583,fy+6,C.warm,2.0,9,"Peak motion");
small("Illustrative source mass peaks",96,532,648);

txt("Calibration can deteriorate",94,629,705,34,{font:M});
lineText(["DeepSets passed "+review4d+" of 15 independent 4D coverage checks.","The 10D HBI chains showed poor convergence."],
         95,686,683,25,41,{color:C.mute});

txt("Observed summaries differ",815,220,691,37,{font:M});
small(release.pe_summary_event_count+" GWTC-5.0 parameter-estimation summaries",816,284,697);
const dr=release.domain_shift_recomputed.features;
const bx=1116, bw=365, br=k=>bw*k/4.8;
const shiftItems=[
 ["Log chirp mass","ln detector-frame chirp mass"],
 ["Mass ratio","mass ratio q"],
 ["Log distance","ln luminosity distance"],
 ["Distance uncertainty","ln-distance uncertainty"],
];
line(bx,349,bx,655,C.ruler,1.45,"Domain-shift zero axis");
for(let i=0;i<shiftItems.length;i++){
  const [label,key]=shiftItems[i];
  const r=dr[key].observed_wasserstein/dr[key].simulated_wasserstein_95th_percentile;
  const yy=374+70*i;
  txt(label,817,yy-8,291,25,{color:C.ink});
  rect(bx,yy,br(r),20,r>1?C.blue:C.ruler,label+" Wasserstein distance ratio");
  txt(round(r,2)+"×",bx+bw+12,yy-6,66,23,{font:M,color:C.ink,align:"right"});
}
line(bx+br(1),339,bx+br(1),657,C.warm,2.1,"Simulated 95th percentile reference");
txt("1×",bx+br(1)-25,672,54,22,{font:M,align:"center",color:C.warm});
small("Wasserstein distance / simulated 95th percentile",817,720,700);
small("Real inference needs matched selection and joint event posteriors.",818,794,723);

page("What the simulation establishes",
     "Stage A summary and GWTC-5.0 domain-shift audit. See final_metrics.json and the separate technical report.",true);
txt("What the simulation establishes",88,98,1460,78,{font:M,color:C.cream,name:"Title"});
const takeaways=[
  ["Physical information",["Mass features across distance carry","statistical redshift information."]],
  ["Validated inference",["Neural inference recovers the joint structure","with calibrated coverage in simulation."]],
  ["Toward real observations",["Fit a more flexible population with matched","selection and joint event posteriors."]],
];
takeaways.forEach(([head,body],i)=>{
  const y=279+172*i;
  txt(head,91,y,858,31,{font:M,color:C.ice});
  lineText(body,91,y+50,930,35,44,{color:C.cream});
});
line(1075,288,1075,750,C.night,1.8,"Conclusion separation");
txt("150",1107,349,402,180,{font:M,color:C.cream,h:222,name:"Detections"});
txt("detections per catalog",1125,558,407,31,{color:C.faint});
txt("≈11% fractional H₀ SD",1125,631,410,28,{font:M,color:C.ice});
small("Under the fixed population model",1125,680,409,C.faint);

if (placements.length !== 13) throw Error("Expected 13 formal slides");
writeFileSync(placementsPath, JSON.stringify(placements,null,2)+"\n");
const deck = await PresentationFile.exportPptx(p);
await deck.save(pptxPath);
