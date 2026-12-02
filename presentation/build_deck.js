// Builds presentation/QC-with-Models-in-the-Loop.pptx
//
//   .venv/bin/python presentation/prep_assets.py      # once, makes presentation/assets/
//   NODE_PATH=<dir with pptxgenjs>/node_modules node presentation/build_deck.js
//
// Design system: ~/yale-designs/designs/yale.md (LUX). Cool-gray canvas, white cards,
// Yale Blue surfaces, black image mats, serif display at regular weight, sharp corners,
// "Bold label value" metadata, uppercase tracked captions for stats and identifiers.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const APPLY_THEME = process.env.APPLY_THEME_JS;
const HERE = __dirname;
const A = (f) => path.join(HERE, "assets", f);
const OUT = path.join(HERE, "QC-with-Models-in-the-Loop.pptx");

// ---- theme -----------------------------------------------------------------
const THEME = {
  name: "Yale LUX",
  headFontFace: "YaleNew", // Yale's own typeface (the design file's Newsreader is its free stand-in)
  bodyFontFace: "Avenir Next", // ships with macOS and is visible to PowerPoint (stand-in for Work Sans)
  colors: {
    dk1: "1F2A37", // ink
    lt1: "FFFFFF", // card
    dk2: "0C2340", // Yale Blue
    lt2: "F1F1F3", // canvas
    accent1: "286DC0", // link blue
    accent2: "3B7D8F", // teal (title slide only)
    accent3: "2F7A4D", // success
    accent4: "A87018", // warning
    accent5: "A02828", // error
    accent6: "5B6470", // muted
    hlink: "286DC0",
    folHlink: "1D4F8F",
  },
};
// colors with no slot in a 12-color theme
const X = {
  black: "000000",
  hair: "D8DADD",
  hairSoft: "E6E7EA",
  body: "3A4655",
  mutedSoft: "8B919C",
  onDarkSoft: "C3CAD5",
  teal2: "2C6273",
  hairDark: "3A5676",
  dot: "C9CED6",
};
const SERIF = "+mj-lt"; // theme heading font
const MONO = "Menlo"; // identifiers (stand-in for Space Grotesk)

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Quality Control with Models in the Loop";
pres.author = "William Mattingly";
pres.company = "Yale University";
pres.subject = "Digital Object Authenticity Working Group, November 10, 2026";
const C = pres.SchemeColor;
const INK = C.text1, YB = C.text2, WHITE = C.background1, CANVAS = C.background2;
const LINK = C.accent1, TEAL = C.accent2, ERR = C.accent5, MUTED = C.accent6;

const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX;

// ---- layouts ---------------------------------------------------------------
const pageNo = (color) => ({ x: W - MX - 0.8, y: 6.93, w: 0.8, h: 0.3, fontFace: MONO, fontSize: 10, color, align: "right" });
const wordmark = (color) => ({
  text: { text: "Yale", options: { x: MX, y: 6.8, w: 1.4, h: 0.45, fontFace: SERIF, fontSize: 22, color, margin: 0, valign: "middle" } },
});

pres.defineSlideMaster({
  title: "Hero",
  background: { color: X.black },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.5, w: 4.55, h: 3.0, fontSize: 42, color: WHITE, align: "left", valign: "top", margin: 0, bold: false }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Canvas",
  background: { color: THEME.colors.lt2 },
  objects: [
    wordmark(YB),
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.9, w: CW, h: 0.95, fontSize: 36, color: INK, align: "left", valign: "top", margin: 0, bold: false }, text: "" } },
  ],
  slideNumber: pageNo(THEME.colors.accent6),
});
pres.defineSlideMaster({
  title: "Mat",
  background: { color: X.black },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0, w: 8.4, h: 1.05, fontSize: 28, color: WHITE, align: "left", valign: "middle", margin: 0, bold: false }, text: "" } },
  ],
  slideNumber: pageNo(X.onDarkSoft),
});
pres.defineSlideMaster({
  title: "Dark",
  background: { color: THEME.colors.dk2 },
  objects: [
    wordmark(WHITE),
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.0, w: 6.9, h: 1.7, fontSize: 54, color: WHITE, align: "left", valign: "top", margin: 0, bold: false }, text: "" } },
  ],
  slideNumber: pageNo(X.onDarkSoft),
});
pres.defineSlideMaster({
  title: "Closing",
  background: { color: THEME.colors.dk2 },
  objects: [
    wordmark(WHITE),
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 1.35, w: 11.5, h: 3.0, fontSize: 54, color: WHITE, align: "left", valign: "top", margin: 0, bold: false }, text: "" } },
  ],
  slideNumber: pageNo(X.onDarkSoft),
});

// ---- helpers ---------------------------------------------------------------
function imgSize(file) {
  const b = fs.readFileSync(file);
  if (b[0] === 0x89 && b[1] === 0x50) return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
  let i = 2;
  while (i < b.length) {
    if (b[i] !== 0xff) { i++; continue; }
    const m = b[i + 1];
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return { h: b.readUInt16BE(i + 5), w: b.readUInt16BE(i + 7) };
    i += 2 + b.readUInt16BE(i + 2);
  }
  throw new Error("no size for " + file);
}
/** Fit an image inside a box, centred, keeping its proportions. */
function place(s, file, bx, by, bw, bh, name, alt) {
  const { w, h } = imgSize(A(file));
  const r = Math.min(bw / w, bh / h);
  const iw = w * r, ih = h * r;
  s.addImage({ path: A(file), x: bx + (bw - iw) / 2, y: by + (bh - ih) / 2, w: iw, h: ih, objectName: name, altText: alt });
}
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, valign: "top", ...o });
/** Uppercase tracked caption (the design's caption-uppercase). */
const caps = (s, t, o) => text(s, t.toUpperCase(), { fontSize: 12, charSpacing: 1.6, color: MUTED, h: 0.3, ...o });
/** Small uppercase line above a canvas/dark title. */
const kicker = (s, t, color = MUTED) => caps(s, t, { x: MX, y: 0.5, w: 7.5, color, objectName: "Kicker" });
/** Uppercase line at the right end of the kicker row. */
const aside = (s, t, color = MUTED) => caps(s, t, { x: W - MX - 6.5, y: 0.5, w: 6.5, align: "right", color, objectName: "Aside" });
/** White card with a hairline border. */
const card = (s, x, y, w, h, name) =>
  s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: WHITE }, line: { color: X.hair, width: 0.75 }, objectName: name });
const mat = (s, x, y, w, h, name) => s.addShape(pres.ShapeType.rect, { x, y, w, h, fill: { color: X.black }, line: { color: X.black, width: 0 }, objectName: name });
const rule = (s, x, y, w, color = X.hairSoft, name = "Rule") =>
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0, line: { color, width: 0.75 }, objectName: name });
const vrule = (s, x, y, h, color = X.hairSoft, name = "Rule") =>
  s.addShape(pres.ShapeType.line, { x, y, w: 0, h, line: { color, width: 0.75 }, objectName: name });
/** Arrow from left to right (or, with `back`, right to left). */
function arrow(s, x, y, w, name, { back = false, color = X.mutedSoft } = {}) {
  const line = { color, width: 1.5 };
  line[back ? "beginArrowType" : "endArrowType"] = "triangle";
  s.addShape(pres.ShapeType.line, { x, y, w, h: 0, line, objectName: name });
}
/** Serif numeral over an uppercase label (the design's stat block cell). */
function stat(s, x, y, w, value, label, { size = 66, color = YB, align = "left", name = "Stat" } = {}) {
  const vh = (size * 1.25) / 72;
  text(s, value, { x, y, w, h: vh, fontFace: SERIF, fontSize: size, color, align, valign: "middle", objectName: name + " value" });
  caps(s, label, { x, y: y + vh + 0.08, w, align, objectName: name + " label" });
}
/** "Bold label  value" metadata row. */
function kv(s, x, y, w, label, value, { mono = false, size = 17, h = 0.42, labelW = 1.75, name } = {}) {
  text(s, label, { x, y, w: labelW, h, fontSize: size, bold: true, color: INK, objectName: (name || label) + " label" });
  text(s, value, {
    x: x + labelW, y: mono ? y + 0.03 : y, w: w - labelW, h, color: X.body, objectName: (name || label) + " value",
    fontSize: mono ? size - 3.5 : size, ...(mono ? { fontFace: MONO } : {}),
  });
}
/** Yale Blue tag block behind the title of a mat slide. */
const tag = (s, w) => s.addShape(pres.ShapeType.rect, { x: 0, y: 0, w, h: 1.05, fill: { color: YB }, line: { color: YB, width: 0 }, objectName: "Tag block" });
const matAside = (s, t) => caps(s, t, { x: W - MX - 6.2, y: 0.37, w: 6.2, align: "right", color: X.onDarkSoft, objectName: "Aside" });

let SECTION = "";
function section(title) { SECTION = title; pres.addSection({ title }); }
function slide(masterName, title, notes) {
  const s = pres.addSlide({ masterName, sectionTitle: SECTION });
  s._title = title;
  s.addNotes(notes.trim().replace(/\n\s+/g, "\n"));
  return s;
}
const title = (s) => s.addText(s._title, { placeholder: "title" });

// =============================================================================
section("Opening");

// 1 — Title -------------------------------------------------------------------
{
  const s = slide("Hero", "Quality Control\nwith Models\nin the Loop", `
    [20 s] Thank you for having me. Today: how we put machine learning into the quality-control step of digitization, the small computer it runs on, and CHAI, the framework that takes over once a scan is good.
    Image: a page from GEN MSS 1457, one of the scans that went through this pipeline.`);
  s.addImage({ path: A("hero.jpg"), x: 5.6, y: 0, w: W - 5.6, h: H, objectName: "Manuscript page", altText: "A handwritten nineteenth-century manuscript page beginning 'The following Parable is not to be found in any of the canonical books'" });
  s.addShape(pres.ShapeType.rect, { x: 0, y: 0, w: 5.6, h: H, fill: { color: TEAL }, line: { color: TEAL, width: 0 }, objectName: "Teal panel" });
  s.addShape(pres.ShapeType.rect, { x: 0, y: 6.3, w: 5.6, h: 1.2, fill: { color: X.teal2 }, line: { color: X.teal2, width: 0 }, objectName: "Teal band" });
  s.addShape(pres.ShapeType.rect, { x: 0, y: 0, w: 4.55, h: 0.95, fill: { color: YB }, line: { color: YB, width: 0 }, objectName: "Tag block" });
  text(s, "DOAWG · November 10, 2026", { x: MX, y: 0, w: 3.9, h: 0.95, fontFace: SERIF, fontSize: 20, color: WHITE, valign: "middle", objectName: "Event" });
  title(s);
  text(s, "William Mattingly", { x: MX, y: 4.85, w: 4.5, h: 0.4, fontSize: 20, color: WHITE, objectName: "Speaker" });
  text(s, "Yale University", { x: MX, y: 5.28, w: 4.5, h: 0.35, fontSize: 16, color: WHITE, objectName: "Affiliation" });
  text(s, "Digital Object Authenticity Working Group", { x: MX, y: 6.3, w: 4.8, h: 1.2, fontSize: 14, color: WHITE, valign: "middle", objectName: "Venue" });
  s.addShape(pres.ShapeType.rect, { x: W - 3.75, y: H - 0.45, w: 3.75, h: 0.45, fill: { color: YB }, line: { color: YB, width: 0 }, objectName: "Image credit block" });
  text(s, "GEN MSS 1457 · box 10, folder 568", { x: W - 3.75, y: H - 0.45, w: 3.75, h: 0.45, fontFace: MONO, fontSize: 10, color: WHITE, align: "center", valign: "middle", objectName: "Image credit" });
}

// 2 — Find the bad scan -------------------------------------------------------
{
  const s = slide("Mat", "Find the bad scan", `
    [20 s] Before any models. Here are 44 captures from our digitization studio. Some of them have to be redone. Take a few seconds and find them.
    (Pause. Let people look.)`);
  tag(s, 4.45);
  title(s);
  matAside(s, "44 scans");
  s.addImage({ path: A("wall.jpg"), x: 0.78, y: 1.3, w: 11.78, h: 5.5, objectName: "Wall of scans", altText: "A grid of 44 scanned letters and documents on a black background" });
}

// 3 — There are three ---------------------------------------------------------
{
  const s = slide("Mat", "There are three", `
    [20 s] Three. The hand is easy. The motion blur you might catch. Almost nobody sees that the last one is upside down.
    This is the job today: a person looking at walls of thumbnails at the end of a shift. It is slow, and tired eyes miss things.`);
  tag(s, 4.1);
  title(s);
  matAside(s, "Hand in frame · Motion blur · Upside down");
  s.addImage({ path: A("wall_reveal.jpg"), x: 0.78, y: 1.3, w: 11.78, h: 5.5, objectName: "Wall of scans, three highlighted", altText: "The same grid dimmed, with three scans outlined: one with a hand in the frame, one blurred, one upside down" });
}

// 4 — What goes wrong ---------------------------------------------------------
{
  const s = slide("Mat", "What goes wrong", `
    [45 s] These are real captures that reviewers sent back. A hand left in the frame. Motion blur. A color cast with banding. Underexposure. A page upside down.
    In our reviewers' notes the most common problems are exposure and discoloration, not the dramatic ones.`);
  tag(s, 4.2);
  title(s);
  const items = [
    ["bad_hand.jpg", "Hand in frame", "A letter with a hand resting on its lower left corner"],
    ["bad_blur.jpg", "Motion blur", "A letter smeared by motion during capture"],
    ["bad_cast.jpg", "Color cast", "A page with a strong blue cast and orange banding"],
    ["bad_dark.jpg", "Too dark", "A badly underexposed capture of a small page"],
    ["bad_upside.jpg", "Upside down", "A handwritten letter captured upside down"],
  ];
  const bw = 2.1, gap = (CW - items.length * bw) / (items.length - 1);
  items.forEach(([f, label, alt], i) => {
    const x = MX + i * (bw + gap);
    place(s, f, x, 1.6, bw, 4.15, label, alt);
    text(s, label, { x: x - 0.1, y: 5.95, w: bw + 0.2, h: 0.4, fontSize: 17, color: WHITE, align: "center", objectName: label + " label" });
  });
}

// 5 — First attempt -----------------------------------------------------------
{
  const s = slide("Canvas", "288 flags, 12 real problems", `
    [60 s] Our first version ran in real time, with a separate detector for each problem: focus, obstruction, orientation, dust, skew.
    Reviewers judged 288 of its flags. Twelve were real. 276 were false alarms, and it still missed eight real problems.
    A tool that is wrong 96 percent of the time gets ignored. So we stopped asking five narrow questions and started asking one.`);
  kicker(s, "First attempt · one model per problem");
  title(s);
  card(s, MX, 2.1, CW, 4.45, "Card");
  place(s, "dots.png", MX + 0.45, 2.5, 7.4, 3.65, "288 dots, 12 dark", "A grid of 288 dots; the first 12 are dark blue and the other 276 are pale grey");
  vrule(s, 9.0, 2.5, 3.65);
  stat(s, 9.45, 2.55, 3.0, "12", "Real problems", { size: 72, name: "Real" });
  stat(s, 9.45, 4.4, 3.0, "276", "False alarms", { size: 72, color: X.mutedSoft, name: "False" });
}

// =============================================================================
section("The loop");

// 6 — The loop ----------------------------------------------------------------
{
  const s = slide("Canvas", "One question, asked in a loop", `
    [45 s] This is the whole idea. Scans land in a folder. A model asks one question of each: is this a bad scan? A person answers the same question. Where the two disagree, we keep the scan. Those disagreements retrain the model, and the next pass uses the new version.
    The model does not replace the reviewer. It decides what the reviewer looks at first.`);
  kicker(s, "Models in the loop");
  title(s);
  const steps = [
    ["1", "Capture", "staging folder"],
    ["2", "Flag", "model: bad scan?"],
    ["3", "Review", "person: yes or no"],
    ["4", "Keep", "disagreements"],
    ["5", "Retrain", "new version"],
  ];
  const cw = 2.1, ch = 2.2, y = 2.35, gap = (CW - steps.length * cw) / (steps.length - 1);
  const xs = steps.map((_, i) => MX + i * (cw + gap));
  steps.forEach(([n, label, sub], i) => {
    const x = xs[i];
    card(s, x, y, cw, ch, `Step ${n} card`);
    text(s, n, { x: x + 0.25, y: y + 0.18, w: 1, h: 0.7, fontFace: SERIF, fontSize: 40, color: YB, valign: "middle", objectName: `Step ${n} number` });
    text(s, label, { x: x + 0.25, y: y + 1.05, w: cw - 0.4, h: 0.4, fontSize: 19, bold: true, color: INK, objectName: `Step ${n} label` });
    text(s, sub, { x: x + 0.25, y: y + 1.5, w: cw - 0.3, h: 0.4, fontSize: 14, color: MUTED, objectName: `Step ${n} note` });
    if (i < steps.length - 1) arrow(s, x + cw + 0.07, y + ch / 2, gap - 0.14, `Arrow ${n}`);
  });
  // return path: Retrain -> back to Model flags
  const yb = y + ch, yl = 5.45, x5 = xs[4] + cw / 2, x2 = xs[1] + cw / 2;
  const ln = { color: X.mutedSoft, width: 1.5 };
  s.addShape(pres.ShapeType.line, { x: x5, y: yb, w: 0, h: yl - yb, line: { ...ln }, objectName: "Return down" });
  s.addShape(pres.ShapeType.line, { x: x2, y: yl, w: x5 - x2, h: 0, line: { ...ln }, objectName: "Return across" });
  s.addShape(pres.ShapeType.line, { x: x2, y: yb + 0.05, w: 0, h: yl - yb - 0.05, line: { ...ln, beginArrowType: "triangle" }, objectName: "Return up" });
  caps(s, "The next pass runs the new model", { x: x2, y: yl + 0.15, w: x5 - x2, align: "center", objectName: "Return label" });
}

// 7 — Capture -----------------------------------------------------------------
{
  const s = slide("Canvas", "A pass sweeps the staging folder", `
    [30 s] Captures land in a staging folder on the studio share. A pass sweeps it, nightly or on demand, and only looks at files it has not seen. Each pass is numbered and records which model versions it ran.
    In the pilot: 22 passes, 1,177 scans, 37 flagged for a person. About three percent.
    (Numbers are from the development database, 20 August to 15 October 2026.)`);
  kicker(s, "The loop · 1 Capture");
  aside(s, "Pilot · Aug–Oct 2026");
  title(s);
  mat(s, MX, 2.1, CW, 1.6, "Mat");
  s.addImage({ path: A("strip.jpg"), x: MX + 0.3, y: 2.15, w: 11.53, h: 1.5, objectName: "Strip of scans", altText: "A row of twelve scanned letters" });
  card(s, MX, 4.0, CW, 2.5, "Stat card");
  const cw = CW / 3;
  [["22", "Passes"], ["1,177", "Scans checked"], ["37", "Flagged for a person"]].forEach(([v, l], i) => {
    stat(s, MX + i * cw + 0.45, 4.25, cw - 0.6, v, l, { name: l });
    if (i) vrule(s, MX + i * cw, 4.3, 1.9);
  });
}

// 8 — Model -------------------------------------------------------------------
{
  const s = slide("Mat", "Is this a bad scan?", `
    [45 s] The model is small: a YOLO nano image classifier, a few megabytes. It answers one question with a confidence. Bad scan, or fine.
    It does not say why. That turned out not to matter: the person looking at the flag sees why in a second.
    badscan-v011 is the eleventh version. Each one came out of this loop.`);
  tag(s, 4.75);
  title(s);
  matAside(s, "The loop · 2 Flag");
  place(s, "bad_hand.jpg", 2.75, 1.45, 3.0, 4.55, "Flagged scan", "A letter with a hand resting on its corner");
  place(s, "clean_letter.jpg", 7.58, 1.45, 3.0, 4.55, "Passed scan", "A clean capture of a handwritten letter");
  text(s, "Bad scan", { x: 2.75, y: 6.12, w: 3.0, h: 0.5, fontFace: SERIF, fontSize: 26, color: WHITE, align: "center", objectName: "Bad scan label" });
  text(s, "Fine", { x: 7.58, y: 6.12, w: 3.0, h: 0.5, fontFace: SERIF, fontSize: 26, color: WHITE, align: "center", objectName: "Fine label" });
  text(s, "badscan-v011", { x: 5.2, y: 6.9, w: 2.93, h: 0.3, fontFace: MONO, fontSize: 12, color: X.onDarkSoft, align: "center", objectName: "Model id" });
}

// 9 — Page type ---------------------------------------------------------------
{
  const s = slide("Mat", "What kind of page?", `
    [45 s] A second model asks what kind of page this is: typed, handwriting, photograph, or blank. That decides what happens next. Only handwriting goes to the handwriting reader.
    This one is a region detector, not a classifier. It finds blocks of type, handwriting and photographs, and the largest wins. A page with no regions is blank.
    We switched because the earlier classifier called 1,049 of 1,051 pages handwriting. On 37 reviewer-labeled scans the detector got 32 right; the classifier got 22.`);
  tag(s, 4.75);
  title(s);
  matAside(s, "The loop · 2 Flag");
  const items = [
    ["pt_typed.jpg", "Typed", "A typewritten transcript of a letter"],
    ["pt_hand.jpg", "Handwriting", "A handwritten manuscript page"],
    ["pt_photo.jpg", "Photograph", "An expedition photograph of riders and pack animals, mounted on a grey card"],
    ["pt_blank.jpg", "Blank", "A blank sheet of paper"],
  ];
  const bw = 2.7, gap = (CW - items.length * bw) / (items.length - 1);
  items.forEach(([f, label, alt], i) => {
    const x = MX + i * (bw + gap);
    place(s, f, x, 1.5, bw, 4.1, label, alt);
    text(s, label, { x, y: 5.8, w: bw, h: 0.5, fontFace: SERIF, fontSize: 24, color: WHITE, align: "center", objectName: label + " label" });
  });
  text(s, "pagetype-v003", { x: 5.2, y: 6.9, w: 2.93, h: 0.3, fontFace: MONO, fontSize: 12, color: X.onDarkSoft, align: "center", objectName: "Model id" });
}

// 10 — Person -----------------------------------------------------------------
{
  const s = slide("Canvas", "A person answers the same question", `
    [50 s] The next day a reviewer works through the flags. The interface asks one thing: is this a bad scan? Yes, rescan. No, it is fine.
    Reviewers never see the words false positive. The app compares the answer with what the model said and works out the category itself.
    Here the model flagged a color target. The reviewer said no.`);
  kicker(s, "The loop · 3 Review");
  title(s);
  mat(s, MX, 2.1, 6.3, 4.45, "Mat");
  place(s, "fp_checker.jpg", MX + 0.3, 2.3, 5.7, 4.05, "Flagged color target", "A color calibration target on a black background");
  const cx = 7.3, cw = W - MX - cx;
  card(s, cx, 2.1, cw, 4.45, "Review card");
  caps(s, "The model said", { x: cx + 0.45, y: 2.5, w: cw - 0.9, objectName: "Model said label" });
  text(s, "Bad scan", { x: cx + 0.45, y: 2.85, w: cw - 0.9, h: 0.6, fontFace: SERIF, fontSize: 30, color: ERR, valign: "middle", objectName: "Model said value" });
  rule(s, cx + 0.45, 3.75, cw - 0.9);
  text(s, "Is this a bad scan?", { x: cx + 0.45, y: 4.05, w: cw - 0.9, h: 0.7, fontFace: SERIF, fontSize: 32, color: INK, valign: "middle", objectName: "Question" });
  const bw = (cw - 0.9 - 0.25) / 2;
  s.addText("Yes, rescan", { isTextBox: true, x: cx + 0.45, y: 5.3, w: bw, h: 0.65, shape: pres.ShapeType.rect, fill: { color: YB }, line: { color: YB, width: 0.75 }, color: WHITE, fontSize: 16, align: "center", valign: "middle", margin: 0, objectName: "Yes button" });
  s.addText("No, it is fine", { isTextBox: true, x: cx + 0.45 + bw + 0.25, y: 5.3, w: bw, h: 0.65, shape: pres.ShapeType.rect, fill: { color: WHITE }, line: { color: X.hair, width: 0.75 }, color: INK, fontSize: 16, align: "center", valign: "middle", margin: 0, objectName: "No button" });
}

// 11 — Keep -------------------------------------------------------------------
{
  const s = slide("Mat", "The model was wrong about these", `
    [60 s] Every one of these was flagged by the model and cleared by a reviewer. A color target. Bindings. A pastedown. It had mostly seen loose letters, so anything else looked wrong.
    In the pilot, reviewers judged 17 flags: 7 real, 10 false alarms.
    The staging folder is temporary, so this is what we keep for the long term: only the scans where the person and the model disagreed, with the model version, its confidence, the reviewer, the time and any note. The mistakes are the training data.`);
  tag(s, 7.1);
  title(s);
  matAside(s, "The loop · 4 Keep");
  const items = [
    ["fp_checker.jpg", "Color target", "A color calibration target"],
    ["fp_binding.jpg", "Tooled leather binding", "The front cover of a tooled brown leather binding"],
    ["fp_pastedown.jpg", "Pastedown", "The inside of a worn book cover with a paper pastedown"],
    ["fp_backcover.jpg", "Back cover", "A dark leather back cover with a clasp"],
  ];
  const bw = 2.7, gap = (CW - items.length * bw) / (items.length - 1);
  items.forEach(([f, name, alt], i) => place(s, f, MX + i * (bw + gap), 1.5, bw, 4.2, name, alt));
  caps(s, "Flagged by the model  ·  Cleared by a reviewer  ·  Kept as training data", { x: MX, y: 6.1, w: CW, fontSize: 13, align: "center", color: X.onDarkSoft, objectName: "Caption" });
}

// 12 — Retrain ----------------------------------------------------------------
{
  const s = slide("Canvas", "A new model in 38 seconds", `
    [45 s] Retraining is a button. It builds a dataset from every confirmed bad scan, every past model error and a sample of clean pages, freezes it as a numbered version, and trains.
    This run: 90 examples, 50 epochs, 38 seconds on the DGX Spark. The validation line is jumpy because there are only 13 validation images.
    Model versions and dataset versions are both kept, so any pass can be re-run and compared.`);
  kicker(s, "The loop · 5 Retrain");
  title(s);
  card(s, MX, 2.1, 4.6, 4.45, "Stat card");
  text(s, "38", { x: MX + 0.4, y: 2.25, w: 3.8, h: 1.75, fontFace: SERIF, fontSize: 110, color: YB, valign: "middle", objectName: "Seconds value" });
  caps(s, "Seconds on the DGX Spark", { x: MX + 0.4, y: 4.05, w: 3.8, objectName: "Seconds label" });
  rule(s, MX + 0.4, 4.55, 3.8);
  kv(s, MX + 0.4, 4.78, 3.8, "Model", "badscan-v011", { mono: true, labelW: 1.3 });
  kv(s, MX + 0.4, 5.28, 3.8, "Dataset", "badscan-ds-v009", { mono: true, labelW: 1.3 });
  kv(s, MX + 0.4, 5.78, 3.8, "Examples", "90", { labelW: 1.3 });
  const cx = 5.5, cw = W - MX - cx;
  card(s, cx, 2.1, cw, 4.45, "Chart card");
  const train = [0.53, 0.478, 0.392, 0.421, 0.417, 0.362, 0.3, 0.319, 0.249, 0.181, 0.234, 0.234, 0.292, 0.192, 0.21, 0.327, 0.191, 0.286, 0.221, 0.357, 0.225, 0.286, 0.193, 0.225, 0.31, 0.216, 0.233, 0.274, 0.3, 0.313, 0.221, 0.161, 0.214, 0.299, 0.315, 0.21, 0.191, 0.187, 0.188, 0.123, 0.167, 0.21, 0.134, 0.123, 0.184, 0.269, 0.102, 0.113, 0.1, 0.146];
  const val = [0.229, 0.169, 0.232, 0.483, 0.393, 0.239, 0.136, 0.16, 0.314, 0.328, 0.337, 0.101, 0.079, 0.067, 0.06, 0.065, 0.167, 0.278, 0.48, 0.498, 0.555, 0.458, 0.17, 0.036, 0.635, 0.969, 1.278, 1.166, 0.73, 0.782, 0.635, 0.329, 0.226, 0.137, 0.12, 0.036, 0.04, 0.042, 0.054, 0.043, 0.049, 0.056, 0.05, 0.044, 0.044, 0.042, 0.05, 0.045, 0.045, 0.04];
  const epochs = train.map((_, i) => String(i + 1));
  s.addChart(pres.charts.LINE, [
    { name: "Training loss", labels: epochs, values: train },
    { name: "Validation loss", labels: epochs, values: val },
  ], {
    x: cx + 0.25, y: 2.25, w: cw - 0.5, h: 4.15, objectName: "Loss chart",
    chartColors: [THEME.colors.dk2, X.mutedSoft], lineSize: 2.25, lineDataSymbol: "none",
    showTitle: true, title: "Loss by epoch, badscan-v011", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: THEME.colors.accent6,
    showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: THEME.colors.accent6,
    catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 11, catAxisLabelColor: THEME.colors.accent6, catAxisLabelFrequency: 7,
    valAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: THEME.colors.accent6, valAxisMinVal: 0, valAxisLabelFormatCode: "0.0",
    valGridLine: { color: X.hairSoft, size: 0.75 }, catGridLine: { style: "none" },
    catAxisLineShow: true, valAxisLineShow: false,
  });
}

// 13 — Lessons ----------------------------------------------------------------
{
  const s = slide("Canvas", "Real examples beat everything else", `
    [70 s] Two things the loop taught us.
    One. We had very few real bad scans, so we manufactured them: added blur, dust, rotation. The model scored 0.85 recall on our fake damage and 0.20 on real bad scans. It had learned our fakes. We deleted the synthetic data.
    Two. A model trained mostly on loose letters flagged about 91 percent of page spreads from bound volumes in another series. Eighty real examples of that material took it to zero of 188, with 148 of those held out of training.
    The fix was never a cleverer model. It was a reviewer's verdict on real material.`);
  kicker(s, "What the loop taught us");
  title(s);
  const cw = (CW - 0.33) / 2;
  const cards = [
    { x: MX, head: "Synthetic damage", a: ["0.85", "Recall on fake damage"], b: ["0.20", "Recall on real bad scans"], bc: ERR },
    { x: MX + cw + 0.33, head: "Material it had never seen", a: ["91%", "False alarms, bound volumes"], b: ["0", "After 80 real examples"], bc: YB },
  ];
  cards.forEach((c, i) => {
    card(s, c.x, 2.1, cw, 4.45, `Lesson ${i + 1} card`);
    text(s, c.head, { x: c.x + 0.45, y: 2.45, w: cw - 0.9, h: 0.5, fontFace: SERIF, fontSize: 24, color: INK, valign: "middle", objectName: `Lesson ${i + 1} heading` });
    rule(s, c.x + 0.45, 3.2, cw - 0.9);
    const half = (cw - 0.9) / 2;
    stat(s, c.x + 0.45, 3.95, half - 0.5, c.a[0], c.a[1], { size: 66, color: X.mutedSoft, name: `Lesson ${i + 1} before` });
    arrow(s, c.x + 0.45 + half - 0.45, 4.52, 0.5, `Lesson ${i + 1} arrow`);
    stat(s, c.x + 0.45 + half + 0.3, 3.95, half - 0.3, c.b[0], c.b[1], { size: 66, color: c.bc, name: `Lesson ${i + 1} after` });
  });
}

// =============================================================================
section("The hardware");

// 14 — DGX Spark --------------------------------------------------------------
{
  const s = slide("Dark", "NVIDIA DGX Spark", `
    [20 s] All of this runs on one machine, and this is how big it is. The square is its footprint, drawn at half size on a sheet of letter paper: 150 millimeters a side, 50 millimeters tall, 1.2 kilograms. It fits on the corner of a desk.`);
  kicker(s, "The hardware", X.onDarkSoft);
  title(s);
  text(s, "The whole loop runs on this.", { x: MX, y: 3.1, w: 6.0, h: 0.5, fontSize: 22, color: X.onDarkSoft, objectName: "Subtitle" });
  // to scale, 1:2 — US Letter 8.5 x 11 in; DGX Spark 150 mm = 5.906 in square
  const px = 7.75, py = 0.85, pw = 4.25, ph = 5.5, sq = 2.953;
  s.addShape(pres.ShapeType.rect, { x: px, y: py, w: pw, h: ph, fill: { color: THEME.colors.dk2 }, line: { color: X.onDarkSoft, width: 1 }, objectName: "Letter paper outline" });
  caps(s, "Letter paper", { x: px + 0.3, y: py + 0.28, w: 3, color: X.onDarkSoft, objectName: "Paper label" });
  const sx = px + 0.4, sy = py + ph - 0.4 - sq;
  s.addShape(pres.ShapeType.rect, { x: sx, y: sy, w: sq, h: sq, fill: { color: WHITE }, line: { color: WHITE, width: 0 }, objectName: "DGX Spark footprint" });
  text(s, "150 × 150 mm", { x: sx + 0.3, y: sy + 0.95, w: sq - 0.6, h: 0.5, fontFace: SERIF, fontSize: 24, color: YB, valign: "middle", objectName: "Footprint size" });
  caps(s, "50.5 mm tall · 1.2 kg", { x: sx + 0.3, y: sy + 1.55, w: sq - 0.5, color: MUTED, objectName: "Height and weight" });
  caps(s, "Shown at half size", { x: px, y: py + ph + 0.15, w: pw, color: X.onDarkSoft, objectName: "Scale note" });
}

// 15 — Specs ------------------------------------------------------------------
{
  const s = slide("Canvas", "One chip, one pool of memory", `
    [45 s] Inside is one chip, the NVIDIA GB10: twenty Arm cores and a Blackwell GPU that share 128 gigabytes of memory. That sharing is the point. On an ordinary workstation the GPU has its own, much smaller memory, and that limits which models you can load.
    Four terabytes of storage. And it sips power: this morning the GPU was drawing four watts at idle.
    It is not as fast as a data-center GPU. But it is ours, it is here, and it is on all the time.`);
  kicker(s, "The hardware");
  title(s);
  card(s, MX, 2.1, CW, 2.6, "Stat card");
  const cells = [["128", "GB unified memory"], ["20", "Arm CPU cores"], ["4", "TB solid-state storage"], ["4", "Watts, GPU at idle"]];
  const cw = CW / cells.length;
  cells.forEach(([v, l], i) => {
    stat(s, MX + i * cw + 0.4, 2.35, cw - 0.5, v, l, { size: 66, name: l });
    if (i) vrule(s, MX + i * cw, 2.45, 1.9);
  });
  text(s, "The GPU can use all 128 GB, so large open-source models fit on a desk.", { x: MX, y: 5.15, w: CW, h: 0.5, fontSize: 22, color: INK, valign: "middle", objectName: "Point" });
  text(s, "NVIDIA GB10 · DGX OS 7 · Ubuntu 24.04", { x: MX, y: 5.85, w: CW, h: 0.35, fontFace: MONO, fontSize: 13, color: MUTED, valign: "middle", objectName: "System line" });
}

// 16 — One box ----------------------------------------------------------------
{
  const s = slide("Canvas", "One box runs all of it", `
    [60 s] Three things run on it. The QC web app and its database. The trainer, which is where the 38 seconds came from. And the reader: an open two-billion-parameter vision model fine-tuned for archival handwriting, served with vLLM. It transcribes a page in about four seconds with six pages going at once. The same model on a laptop takes about 25.
    Why this matters for us: the scans never leave our network, there is no per-page bill, and nothing depends on a vendor keeping a model available.`);
  kicker(s, "The hardware");
  aside(s, "On premises · No per-page cost");
  title(s);
  const y0 = 2.1, hh = 4.45;
  // studio
  card(s, MX, 3.35, 2.3, 1.95, "Studio card");
  text(s, "Studio", { x: MX + 0.25, y: 3.95, w: 1.9, h: 0.4, fontSize: 18, bold: true, color: INK, objectName: "Studio label" });
  text(s, "staging folder", { x: MX + 0.25, y: 4.4, w: 1.9, h: 0.35, fontSize: 14, color: MUTED, objectName: "Studio note" });
  arrow(s, MX + 2.3 + 0.08, 4.32, 0.44, "Arrow in");
  // the box
  const bx = 3.5, bw = 6.33;
  s.addShape(pres.ShapeType.rect, { x: bx, y: y0, w: bw, h: hh, fill: { color: YB }, line: { color: YB, width: 0 }, objectName: "DGX Spark" });
  text(s, "DGX Spark", { x: bx + 0.35, y: y0 + 0.2, w: 4, h: 0.5, fontFace: SERIF, fontSize: 24, color: WHITE, valign: "middle", objectName: "DGX Spark label" });
  const rows = [["QC app", "web app · database"], ["Trainer", "a new model in 38 s"], ["Reader", "handwriting · about 4 s a page"]];
  rows.forEach(([l, n], i) => {
    const ry = y0 + 0.95 + i * 1.12;
    s.addShape(pres.ShapeType.rect, { x: bx + 0.35, y: ry, w: bw - 0.7, h: 0.95, fill: { color: WHITE }, line: { color: WHITE, width: 0 }, objectName: l + " card" });
    text(s, l, { x: bx + 0.65, y: ry, w: 1.8, h: 0.95, fontSize: 19, bold: true, color: INK, valign: "middle", objectName: l + " label" });
    text(s, n, { x: bx + 2.3, y: ry, w: bw - 0.7 - 2.25, h: 0.95, fontSize: 15, color: MUTED, align: "right", valign: "middle", objectName: l + " note" });
  });
  arrow(s, bx + bw + 0.08, 4.32, 0.44, "Arrow out");
  // reviewer
  const rx = bx + bw + 0.6;
  card(s, rx, 3.35, W - MX - rx, 1.95, "Reviewer card");
  text(s, "Reviewer", { x: rx + 0.25, y: 3.95, w: 1.9, h: 0.4, fontSize: 18, bold: true, color: INK, objectName: "Reviewer label" });
  text(s, "any browser", { x: rx + 0.25, y: 4.4, w: 1.9, h: 0.35, fontSize: 14, color: MUTED, objectName: "Reviewer note" });
}

// =============================================================================
section("CHAI");

// 17 — CHAI -------------------------------------------------------------------
{
  const s = slide("Dark", "CHAI", `
    [40 s] Quality control is the first step. Once a scan is good, the question becomes what to do with it. That is CHAI, the framework we built for AI work on cultural heritage collections.
    A workflow is one JSON file: a tree of components that provide, classify, gate, transcribe, describe, extract and store. The model is one string in that file, so the same step can call a frontier model or an open one on our own hardware. And every intermediate result is kept.
    There is an engine, a drag-and-drop workflow builder, and a builder for review interfaces.`);
  kicker(s, "The framework", X.onDarkSoft);
  title(s);
  text(s, "A workflow engine for AI\nin cultural heritage", { x: MX, y: 3.1, w: 5.6, h: 0.9, fontSize: 22, color: X.onDarkSoft, objectName: "Subtitle" });
  const lines = ["One JSON file", "Any model", "Every step recorded"];
  const lx = 7.75, lw = W - MX - lx;
  lines.forEach((l, i) => {
    const y = 1.75 + i * 1.3;
    if (i) rule(s, lx, y, lw, X.hairDark, `Divider ${i}`);
    text(s, l, { x: lx, y, w: lw, h: 1.3, fontFace: SERIF, fontSize: 34, color: WHITE, valign: "middle", objectName: `Point ${i + 1}` });
  });
}

// 18 — Routing ----------------------------------------------------------------
{
  const s = slide("Canvas", "Sort each image, then send it to the right model", `
    [90 s] This is a workflow we run now. A fast, cheap model looks at each image and says what kind of reading it needs. Then gates route it.
    Photographs get alt-text. Printed pages, newspapers and clear handwriting go to Chandra OCR 2, an open-source model running on our own machine. Only hard handwriting, such as medieval script or cramped diaries, goes to a stronger frontier model.
    On twenty images from LUX: four photographs, thirteen to local OCR, three to the frontier model. The whole run cost three cents and 0.28 machine-hours. Hosted calls are recorded in dollars, local calls in hours on a named machine. (That run was on a laptop, 26 to 434 seconds a page.)
    A gate is a guarantee, not a suggestion. The expensive model only ever sees the pages that need it. The same pattern keeps pages with personal data on local hardware.`);
  kicker(s, "CHAI · Routing");
  aside(s, "20 images · $0.03 · 0.28 machine-hours");
  title(s);
  // classifier
  const kx = MX, kw = 2.75, ky = 3.3, kh = 2.05;
  card(s, kx, ky, kw, kh, "Classifier card");
  caps(s, "Classify", { x: kx + 0.25, y: ky + 0.22, w: kw - 0.5, objectName: "Classifier caption" });
  text(s, "What kind of image?", { x: kx + 0.25, y: ky + 0.6, w: kw - 0.5, h: 0.8, fontFace: SERIF, fontSize: 21, color: INK, valign: "top", objectName: "Classifier question" });
  text(s, "gemini-3.1-flash-lite", { x: kx + 0.25, y: ky + 1.52, w: kw - 0.5, h: 0.3, fontFace: MONO, fontSize: 11, color: MUTED, objectName: "Classifier model" });
  // lanes
  const lx = 4.05, lw = W - MX - lx, lh = 1.38, ly0 = 2.1, lgap = 0.155;
  const lanes = [
    ["pt_photo.jpg", "Photograph", "4 images", "Alt-text", "gemini-3.1-flash-lite", "Frontier · Hosted", "An expedition photograph mounted on card"],
    ["chai_broadside.jpg", "Print, clear hands", "13 images", "OCR", "chandra-ocr-2", "Open-source · Local", "A printed broadside announcing a lecture by Frederick Douglass"],
    ["chai_legendary.jpg", "Hard handwriting", "3 images", "HTR", "gemini-3.8-flash", "Frontier · Hosted", "A fragment of a medieval manuscript in Caroline script"],
  ];
  const spineX = kx + kw + 0.5;
  const centers = lanes.map((_, i) => ly0 + i * (lh + lgap) + lh / 2);
  const ln = { color: X.mutedSoft, width: 1.5 };
  s.addShape(pres.ShapeType.line, { x: kx + kw + 0.06, y: ky + kh / 2, w: spineX - (kx + kw + 0.06), h: 0, line: { ...ln }, objectName: "Connector out" });
  s.addShape(pres.ShapeType.line, { x: spineX, y: centers[0], w: 0, h: centers[2] - centers[0], line: { ...ln }, objectName: "Connector spine" });
  lanes.forEach(([f, kind, n, task, model, where, alt], i) => {
    const y = ly0 + i * (lh + lgap);
    s.addShape(pres.ShapeType.line, { x: spineX, y: centers[i], w: lx - 0.07 - spineX, h: 0, line: { ...ln, endArrowType: "triangle" }, objectName: `Connector lane ${i + 1}` });
    card(s, lx, y, lw, lh, `Lane ${i + 1} card`);
    mat(s, lx, y, lh, lh, `Lane ${i + 1} mat`);
    place(s, f, lx + 0.1, y + 0.1, lh - 0.2, lh - 0.2, `Lane ${i + 1} example`, alt);
    text(s, kind, { x: lx + lh + 0.3, y: y + 0.3, w: 2.4, h: 0.4, fontSize: 18, bold: true, color: INK, valign: "middle", objectName: `Lane ${i + 1} kind` });
    caps(s, n, { x: lx + lh + 0.3, y: y + 0.78, w: 2.6, objectName: `Lane ${i + 1} count` });
    arrow(s, lx + lh + 2.7, y + lh / 2, 0.45, `Lane ${i + 1} arrow`);
    text(s, task, { x: lx + lh + 3.4, y: y + 0.24, w: 1.5, h: 0.5, fontFace: SERIF, fontSize: 26, color: YB, valign: "middle", objectName: `Lane ${i + 1} task` });
    text(s, model, { x: lx + lh + 3.4, y: y + 0.82, w: 2.4, h: 0.3, fontFace: MONO, fontSize: 11, color: MUTED, objectName: `Lane ${i + 1} model` });
    caps(s, where, { x: lx + lw - 2.95, y: y + lh / 2 - 0.13, w: 2.7, align: "right", color: where.startsWith("Open") ? LINK : MUTED, objectName: `Lane ${i + 1} where` });
  });
}

// 19 — Extraction -------------------------------------------------------------
{
  const s = slide("Canvas", "A label becomes a record", `
    [40 s] The third task is metadata. This is a Yale Herbarium sheet. One extractor step with a schema reads the printed label and returns a structured record: name, family, date, locality, barcode.
    Four sheets cost a third of a cent and took fourteen seconds. Every field matched the label.
    The schema is part of the workflow file, and each record is checked against it.`);
  kicker(s, "CHAI · Metadata extraction");
  title(s);
  mat(s, MX, 2.1, 4.3, 4.45, "Mat");
  place(s, "chai_herbarium.jpg", MX + 0.2, 2.25, 3.9, 4.15, "Herbarium sheet", "A pressed plant specimen on a herbarium sheet with a printed label and barcode");
  const cx = 5.2, cw = W - MX - cx;
  card(s, cx, 2.1, cw, 4.45, "Record card");
  const rx = cx + 0.45, rw = cw - 0.9, lw = 2.1;
  kv(s, rx, 2.45, rw, "Scientific name", "Viburnum acutifolium Benth.", { labelW: lw });
  kv(s, rx, 2.97, rw, "Family", "ADOXACEAE", { labelW: lw });
  kv(s, rx, 3.49, rw, "Collected", "2019-11-14", { labelW: lw });
  kv(s, rx, 4.01, rw, "Locality", "United States. Connecticut. New Haven County. New Haven. Yale Greenhouse.", { labelW: lw, h: 0.8 });
  kv(s, rx, 4.92, rw, "Barcode", "YU.190608", { labelW: lw, mono: true });
  rule(s, rx, 5.55, rw);
  text(s, "gemini-3.1-flash-lite · $0.0009 · 8 s", { x: rx, y: 5.75, w: rw, h: 0.35, fontFace: MONO, fontSize: 12, color: MUTED, valign: "middle", objectName: "Run line" });
}

// 20 — Provenance -------------------------------------------------------------
{
  const s = slide("Canvas", "Every result knows where it came from", `
    [75 s] This is the part I most wanted to bring to this group. Nothing a model produces in CHAI is a loose string. Every result is a row, and this is a real one.
    The value: the first line of this medieval fragment as the model read it. The input file and the hash of its content, so we know exactly which image was read. Where in that image, when it is a region or a line. Which step of which workflow. Which model. What it cost and how long it took. When. For a local model, which machine and how many hours.
    That is technical process metadata for a derived object, written at the moment the object is made, not reconstructed afterwards.`);
  kicker(s, "CHAI · Process metadata");
  title(s);
  mat(s, MX, 2.1, 4.3, 4.45, "Mat");
  place(s, "chai_legendary.jpg", MX + 0.2, 2.25, 3.9, 4.15, "Manuscript fragment", "A fragment of a medieval Latin manuscript in Caroline script");
  const cx = 5.2, cw = W - MX - cx;
  card(s, cx, 2.1, cw, 4.45, "Result card");
  const rx = cx + 0.45, rw = cw - 0.9, lw = 1.75, st = 0.5, r0 = 3.42;
  text(s, "Value", { x: rx, y: 2.42, w: lw, h: 0.42, fontSize: 17, bold: true, color: INK, objectName: "Value label" });
  text(s, "quirere. & erat mirainterntio inter artifices & philosophos.", { x: rx + lw, y: 2.4, w: rw - lw, h: 0.7, fontFace: SERIF, fontSize: 17, italic: true, color: INK, objectName: "Value" });
  rule(s, rx, 3.2, rw);
  kv(s, rx, r0, rw, "Input", "18-legendary-fragment.jpg", { mono: true, labelW: lw });
  kv(s, rx, r0 + 1 * st, rw, "Input hash", "2a76c230ba99bd38c9934d7852910ac6", { mono: true, labelW: lw });
  kv(s, rx, r0 + 2 * st, rw, "Step", "gemini_htr", { mono: true, labelW: lw });
  kv(s, rx, r0 + 3 * st, rw, "Model", "vertex_ai/gemini-3.8-flash", { mono: true, labelW: lw });
  kv(s, rx, r0 + 4 * st, rw, "Cost, time", "$0.0030 · 7.1 s", { labelW: lw });
  kv(s, rx, r0 + 5 * st, rw, "Recorded", "2026-10-28 20:42 UTC", { labelW: lw });
}

// 21 — Corrections ------------------------------------------------------------
{
  const s = slide("Canvas", "A correction is a new row", `
    [40 s] And when a person fixes what the model read, nothing is edited in place. The correction is a row of its own. It points back at the row it corrects, and it records who made it: a named person, or another model.
    So you can always answer three questions about any piece of text attached to a digital object. What did the machine say. What did a person change. And in what order.`);
  kicker(s, "CHAI · Human review");
  title(s);
  const cw = 4.6, y = 2.5, h = 2.9, lx = 1.2, rx = W - 1.2 - cw;
  [[lx, "Result", "What the model read", "model: gemini-3.8-flash"], [rx, "Correction", "What a person changed", "editor: a named user"]].forEach(([x, cap, head, id]) => {
    card(s, x, y, cw, h, cap + " card");
    caps(s, cap, { x: x + 0.45, y: y + 0.4, w: cw - 0.9, objectName: cap + " caption" });
    text(s, head, { x: x + 0.45, y: y + 0.9, w: cw - 0.9, h: 0.6, fontFace: SERIF, fontSize: 28, color: INK, valign: "middle", objectName: cap + " heading" });
    rule(s, x + 0.45, y + 1.85, cw - 0.9);
    text(s, id, { x: x + 0.45, y: y + 2.1, w: cw - 0.9, h: 0.3, fontFace: MONO, fontSize: 13, color: MUTED, objectName: cap + " id" });
  });
  arrow(s, lx + cw + 0.1, y + h / 2, rx - lx - cw - 0.2, "Points back", { back: true });
  text(s, "previous_id", { x: lx + cw, y: y + h / 2 - 0.5, w: rx - lx - cw, h: 0.3, fontFace: MONO, fontSize: 13, color: MUTED, align: "center", objectName: "previous_id" });
  caps(s, "The original is never overwritten", { x: MX, y: 5.85, w: CW, fontSize: 13, align: "center", objectName: "Point" });
}

// =============================================================================
section("Close");

// 22 — Whole path -------------------------------------------------------------
{
  const s = slide("Canvas", "From the scanner to the record", `
    [40 s] Put together. A capture is checked. If it is bad, it goes back to be rescanned, the same day or the next. If it is good, it is routed by page type to the right model, read or described or mined for metadata, and the result is recorded with its history.
    Two things are true at every step. A person can overrule the model. And what happened is written down.
    (If the hand-off from the QC app into CHAI is still a manual step, say so here.)`);
  kicker(s, "Putting it together");
  title(s);
  const steps = [["Capture", "scanner"], ["Check", "bad scan?"], ["Route", "by page type"], ["Read", "describe · extract"], ["Record", "with its history"]];
  const cw = 2.1, ch = 1.45, y = 2.75, gap = (CW - steps.length * cw) / (steps.length - 1);
  const xs = steps.map((_, i) => MX + i * (cw + gap));
  // group labels
  const g1 = [xs[0], xs[1] + cw], g2 = [xs[2], xs[4] + cw];
  [[g1, "Quality control"], [g2, "CHAI"]].forEach(([[a, b], l]) => {
    caps(s, l, { x: a, y: 2.1, w: b - a, objectName: l + " group label" });
    rule(s, a, 2.45, b - a, X.mutedSoft, l + " group rule");
  });
  steps.forEach(([l, n], i) => {
    card(s, xs[i], y, cw, ch, l + " card");
    text(s, l, { x: xs[i] + 0.25, y: y + 0.32, w: cw - 0.4, h: 0.4, fontSize: 19, bold: true, color: INK, valign: "middle", objectName: l + " label" });
    text(s, n, { x: xs[i] + 0.25, y: y + 0.8, w: cw - 0.3, h: 0.35, fontSize: 14, color: MUTED, valign: "middle", objectName: l + " note" });
    if (i < steps.length - 1) arrow(s, xs[i] + cw + 0.06, y + ch / 2, gap - 0.12, l + " arrow");
  });
  // rescan loop: Check -> back to Capture
  const yb = y + ch, yl = yb + 0.45, xa = xs[0] + cw / 2, xb = xs[1] + cw / 2;
  const ln = { color: X.mutedSoft, width: 1.5 };
  s.addShape(pres.ShapeType.line, { x: xb, y: yb, w: 0, h: yl - yb, line: { ...ln }, objectName: "Rescan down" });
  s.addShape(pres.ShapeType.line, { x: xa, y: yl, w: xb - xa, h: 0, line: { ...ln }, objectName: "Rescan across" });
  s.addShape(pres.ShapeType.line, { x: xa, y: yb + 0.05, w: 0, h: yl - yb - 0.05, line: { ...ln, beginArrowType: "triangle" }, objectName: "Rescan up" });
  caps(s, "Rescan", { x: xa, y: yl + 0.1, w: xb - xa, align: "center", objectName: "Rescan label" });
  // the takeaway band
  s.addShape(pres.ShapeType.rect, { x: MX, y: 5.45, w: CW, h: 0.95, fill: { color: YB }, line: { color: YB, width: 0 }, objectName: "Takeaway band" });
  text(s, "Reviewed by people. Recorded at every step.", { x: MX + 0.45, y: 5.45, w: CW - 0.9, h: 0.95, fontFace: SERIF, fontSize: 24, color: WHITE, valign: "middle", objectName: "Takeaway" });
}

// 23 — Close ------------------------------------------------------------------
{
  const s = slide("Closing", "Models flag\nPeople decide\nEverything is recorded", `
    [20 s] That is the talk in three lines. Both projects are public. I would like to hear what process metadata this group would want recorded that we are not yet recording. Thank you.`);
  kicker(s, "Thank you", X.onDarkSoft);
  title(s);
  rule(s, MX, 4.75, 6.4, X.hairDark, "Divider");
  text(s, "github.com/project-lux/yale-scanning-qc", { x: MX, y: 4.98, w: 8, h: 0.35, fontFace: MONO, fontSize: 15, color: WHITE, valign: "middle", objectName: "QC repository" });
  text(s, "github.com/yale-ch/chai-engine", { x: MX, y: 5.4, w: 8, h: 0.35, fontFace: MONO, fontSize: 15, color: WHITE, valign: "middle", objectName: "CHAI repository" });
  text(s, "William Mattingly · Yale University", { x: MX, y: 5.98, w: 8, h: 0.35, fontSize: 16, color: X.onDarkSoft, valign: "middle", objectName: "Speaker" });
}

// ---- write -----------------------------------------------------------------
(async () => {
  // write beside the target and rename, so a half-written deck is never on disk under its real name
  const TMP = path.join(HERE, ".building.pptx");
  await pres.writeFile({ fileName: TMP });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(TMP, THEME);
  } else {
    console.warn("APPLY_THEME_JS not set: theme colors were not written (scheme colors will show Office defaults)");
  }
  fs.renameSync(TMP, OUT);
  console.log("wrote", OUT);
})();
