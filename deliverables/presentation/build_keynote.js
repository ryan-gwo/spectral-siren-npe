// macOS JavaScript for Automation. Import editable geometry, then insert vector exhibits.
ObjC.import("Foundation");
ObjC.import("AppKit");

function read(path) {
  const text = $.NSString.stringWithContentsOfFileEncodingError(path, $.NSUTF8StringEncoding, null);
  const value = ObjC.unwrap(text);
  if (typeof value !== "string") throw Error("Cannot read " + path);
  return value;
}
function normal(text) {
  return String(text).normalize("NFC").replace(/\u00ad/g,"").replace(/\s+/g," ").trim();
}
function run([source, placementsPath, notesPath, figuresPath, keyPath, pdfPath]) {
  if (![source, placementsPath, notesPath, figuresPath, keyPath, pdfPath].every(Boolean)) {
    throw Error("Pass the source PPTX, figure map, presenter notes, figures directory, new Keynote and PDF paths");
  }
  const fm = $.NSFileManager.defaultManager;
  if (fm.fileExistsAtPath(keyPath) || fm.fileExistsAtPath(pdfPath)) {
    throw Error("Use fresh output paths");
  }
  const keynote = Application("com.apple.Keynote");
  const input = JSON.parse(read(placementsPath));
  const notes = read(notesPath);
  const slots = [...notes.matchAll(/^## (\d{2}) · ([^\n]+)$/gm)];
  if (slots.length !== 13 || input.length !== 13) throw Error("Expected thirteen formal slides");
  const imported = keynote.open(Path(source));
  const sx = imported.width() / 1600;
  const sy = imported.height() / 900;
  if (imported.slides.length !== 13 || Math.abs(sx-sy)>1e-9) {
    imported.close({saving:"no"});
    throw Error("Unexpected Keynote geometry");
  }
  const round = Math.round;
  const expectedNotes = [];
  const sizes = [];
  for(let i=0; i<slots.length; i++) {
    const s = imported.slides[i];
    const match=slots[i], stop=slots[i+1]?.index ?? notes.length;
    const id=String(i+1).padStart(2,"0");
    if(match[1]!==id || match[2]!==input[i].title) throw Error("Notes order or title mismatch at " + id);
    const body = notes.slice(match.index+match[0].length,stop).trim().replace(/\*\*/g,"");
    const note = body + "\n\nSources\n" + input[i].source;
    expectedNotes.push(note);
    s.presenterNotes=note;
    s.skipped=false;
    const figures=[];
    for(const figure of input[i].figures) {
      const file=figuresPath+"/"+figure.name+".pdf";
      const asset=$.NSImage.alloc.initWithContentsOfFile(file);
      if (!asset || !asset.size.width) throw Error("Missing figure "+file);
      const dim=asset.size;
      const scale=Math.min(figure.w*sx/dim.width,figure.h*sy/dim.height);
      const w=round(dim.width*scale), h=round(dim.height*scale);
      const x=round(figure.x*sx+(figure.w*sx-w)/2);
      const y=round(figure.y*sy+(figure.h*sy-h)/2);
      if(x<0 || y<0 || x+w>imported.width() || y+h>imported.height()) throw Error("Figure outside the slide");
      const image=keynote.Image({file:Path(file),position:{x,y},width:w,height:h});
      s.images.push(image);
      image.width=w;
      image.height=h;
      image.position={x,y};
      image.description=figure.alt;
      figures.push({name:figure.name,x,y,w,h});
    }
    sizes.push(figures);
  }
  imported.currentSlide=imported.slides[0];
  imported.save({in:Path(keyPath)});
  imported.close({saving:"no"});
  const saved=keynote.open(Path(keyPath));
  const slides = saved.slides().map((s,i)=>({
    id:slots[i][1],title:input[i].title,skipped:s.skipped(),
    textItems:s.textItems.length,nativeShapes:s.shapes.length,
    vectorImages:s.images.length,figures:sizes[i],
    notesMatch:normal(s.presenterNotes())===normal(expectedNotes[i]),
  }));
  const faults = slides.filter(s=>s.skipped || !s.notesMatch || s.textItems<3 || s.vectorImages!==s.figures.length);
  if (faults.length || slides.length!==13) {
    saved.close({saving:"no"});
    throw Error("Native Keynote round-trip check failed: "+JSON.stringify(faults));
  }
  const receipt={keynoteVersion:keynote.version(),deckWidth:saved.width(),deckHeight:saved.height(),slides};
  saved.export({to:Path(pdfPath),as:"PDF"});
  saved.close({saving:"no"});
  return JSON.stringify(receipt);
}
