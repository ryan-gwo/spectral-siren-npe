// osascript -l JavaScript write_presenter_notes.js deck.key notes.md
// The sole presentation edit is assigning each slide's native presenterNotes property.
ObjC.import("Foundation");

function run([file, markdown]) {
  const app = Application("com.apple.Keynote");
  const source = ObjC.unwrap($.NSString.stringWithContentsOfFileEncodingError(markdown, $.NSUTF8StringEncoding, null));
  const starts = Array.from(source.matchAll(/^## (\d{2}) · (.+)$/gm));
  const canonical = value => String(value).normalize("NFC").replace(/\r\n?/g, "\n").trim();
  const titleText = value => canonical(value).replace(/₀/g, "0").replace(/\s+/g, " ");
  const filePath = d => ObjC.unwrap($(String(d.file())).stringByStandardizingPath);
  const existing = app.documents().find(d => filePath(d) === file);
  const doc = existing || app.open(Path(file));
  if (doc.modified()) throw Error("Document has other pending edits: " + file);
  const slides = doc.slides();
  if (!starts.length || slides.length !== starts.length) throw Error("Number of slides and notes differs");
  const notes = starts.map((m, i) => {
    const s = slides[i];
    const title = titleText(m[2]);
    const fields = s.textItems().map(t => titleText(t.objectText()));
    // The user manually split the first two titles into adjacent text items.
    if (s.skipped() || !fields.join(" ").includes(title) || Number(m[1]) !== i + 1) {
      throw Error("Slide or title mismatch at " + m[1] + ": " + title);
    }
    const end = i + 1 < starts.length ? starts[i+1].index : source.length;
    return canonical(source.slice(m.index + m[0].length, end));
  });
  const current = doc.currentSlide().slideNumber();
  for (let i = 0; i < slides.length; ++i) slides[i].presenterNotes = notes[i];
  doc.save();
  for (let i=0; i<slides.length; ++i) {
    if (canonical(slides[i].presenterNotes()) !== notes[i]) throw Error("Note readback mismatch on slide " + (i+1));
  }
  if (!existing) doc.close({saving:"no"});
  return JSON.stringify({pages:notes.length,selected:current,matched:notes.map(n=>n.length)});
}
