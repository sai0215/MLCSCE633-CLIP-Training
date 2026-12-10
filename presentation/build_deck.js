// Builds CLIP_presentation.pptx: the 16-slide project talk with speaker notes.
//
//   NODE_PATH=<folder with node_modules/pptxgenjs> node build_deck.js
//   python3 postprocess.py CLIP_presentation.pptx
//
// Speaker notes come from notes.json. Numbers on the slides are validation results from
// results_table_full.md. postprocess.py styles chart series that pptxgenjs cannot style
// one by one (the AdamW reference lines and the iSogCLR points).

const path = require("path");
const pptxgen = require("pptxgenjs");
const notes = require("./notes.json");

const OUT = path.join(__dirname, "CLIP_presentation.pptx");

// Final submitted model: greedy soup of independent SGD runs (validation, %).
const FINAL = { avg: "20.85", i2t: "19.18", t2i: "12.79", inet: "30.58", n: 11,
  gain: "+4.30 points (+26%)", file: "best_module_soup_v6.pt",
  // Bars of the soup-progress chart (slide 14); the last one is the final model.
  progress: [["Best single run (A)", 19.68], ["TDWA, same batches", 19.85], ["Greedy soup 1", 20.47],
    ["+ more data orders", 20.67], ["+ faster τ step run", 20.71], ["Greedy soup (8 runs)", 20.78], ["Final: per-side soup", 20.85]] };
for (const k of Object.keys(notes))
  notes[k] = notes[k].replace(/\{(\w+)\}/g, (m, key) => (key in FINAL ? String(FINAL[key]) : m));
const APPLY_THEME = process.env.APPLY_THEME; // path to the pptx skill's scripts/apply_theme.js

const THEME = {
  name: "Small-Batch CLIP",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "4A5568", lt2: "EEF2F7",
    accent1: "257DE0", accent2: "F47230", accent3: "1757AC", accent4: "7D8899",
    accent5: "C2501A", accent6: "DCE6F5", hlink: "1757AC", folHlink: "1757AC",
  },
};
const HEX = THEME.colors;
const NIGHT_BODY = "C9D3E3";
const NIGHT_CARD = "22335A";
const ACCENT_CARD = "2A68BD";
const GRID = "E3E3E3";
const MUTED = "666666";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Improving Small-Batch CLIP Training";
pres.subject = "CSCE 633 course project presentation";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

const W = 13.333, L = 0.75, CW = W - 2 * L; // content width 11.833
const TOP = 2.25; // content starts below a title of up to two lines
const FOLIO = "CSCE 633 · Improving Small-Batch CLIP Training";

// ---------- layouts ----------
function contentLayout(name, bg) {
  pres.defineSlideMaster({
    title: name,
    background: { color: bg },
    objects: [
      { placeholder: { options: { name: "eyebrow", type: "body", x: L, y: 0.5, w: CW, h: 0.35,
          fontSize: 12, bold: true, color: C.accent3, charSpacing: 2, margin: 0, valign: "top" }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: L, y: 0.88, w: CW, h: 1.25,
          fontSize: 36, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
      { text: { text: FOLIO, options: { x: L, y: 6.92, w: 8, h: 0.3, fontSize: 10, color: C.text2, margin: 0, valign: "top" } } },
    ],
    slideNumber: { x: W - L - 1, y: 6.92, w: 1, h: 0.3, fontSize: 10, color: C.text2, align: "right", margin: 0 },
  });
}
contentLayout("CONTENT", C.background1);
contentLayout("CONTENT_MIST", C.background2);

pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: L, y: 1.55, w: 7.8, h: 0.35,
        fontSize: 12, bold: true, color: C.accent2, charSpacing: 2, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: L, y: 2.0, w: 7.8, h: 1.75,
        fontSize: 44, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "ACCENT",
  background: { color: C.accent3 },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: L, y: 0.75, w: CW, h: 0.4,
        fontSize: 14, bold: true, color: C.accent6, charSpacing: 2, margin: 0, valign: "top" }, text: "" } },
    { text: { text: FOLIO, options: { x: L, y: 6.92, w: 8, h: 0.3, fontSize: 10, color: C.accent6, margin: 0, valign: "top" } } },
  ],
  slideNumber: { x: W - L - 1, y: 6.92, w: 1, h: 0.3, fontSize: 10, color: C.accent6, align: "right", margin: 0 },
});

// ---------- helpers ----------
let shapeCount = 0;
function card(slide, x, y, w, h, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, fill: { color }, line: { type: "none" },
    objectName: name || `card ${++shapeCount}`,
  });
}
function txt(slide, text, opts) {
  slide.addText(text, { isTextBox: true, margin: 0, valign: "top", fontSize: 16, color: C.text2, ...opts });
}
function newSlide(layout, section, eyebrow, title) {
  const s = pres.addSlide({ masterName: layout, sectionTitle: section });
  if (eyebrow !== undefined) s.addText(eyebrow.toUpperCase(), { placeholder: "eyebrow" });
  if (title !== undefined) s.addText(title, { placeholder: "title" });
  return s;
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

const S1 = "The problem", S2 = "Method", S3 = "Results", S4 = "Final model and conclusions";

// ---------- 1. cover ----------
pres.addSection({ title: S1 });
{
  const s = newSlide("DARK", S1, "CSCE 633 · Machine Learning · Fall 2026", "Improving Small-Batch CLIP Training");
  txt(s, "Global contrastive losses, temperatures and learning rates at batch size 128",
    { x: L, y: 3.9, w: 7.4, h: 0.9, fontSize: 20, color: NIGHT_BODY });
  txt(s, [
    { text: "Harshal Muthiyan", options: { breakLine: true } },
    { text: "Surya Venkata Naga Sai Vignesh Guturu", options: { breakLine: true } },
    { text: "Manikanta Naga Pavan Sai Preetam Jonnakuti", options: { breakLine: true } },
    { text: "Texas A&M University", options: { paraSpaceBefore: 6 } },
  ], { x: L, y: 4.95, w: 7.4, h: 1.35, fontSize: 15, color: NIGHT_BODY, valign: "top" });
  card(s, 8.95, 3.25, 3.63, 2.9, NIGHT_CARD, "final score card");
  txt(s, FINAL.avg, { x: 9.3, y: 3.55, w: 3.0, h: 1.0, fontSize: 60, bold: true, fontFace: "+mj-lt", color: C.accent2 });
  txt(s, "validation average of our final model, against 16.55 for the course SogCLR baseline",
    { x: 9.3, y: 4.7, w: 3.0, h: 1.2, fontSize: 14, color: NIGHT_BODY });
  s.addNotes(notes.cover);
}

// ---------- 2. setting ----------
{
  const s = newSlide("CONTENT", S1, "The problem", "CLIP learns by contrast, and 128 pairs\nis a small batch");
  txt(s, "Each image is pulled toward its own caption and pushed away from the other captions in its batch. "
    + "CLIP used 32,768 pairs per batch; this project fixes it at 128.", { x: L, y: TOP, w: 10.5, h: 0.85 });
  const facts = [["128", "pairs per batch, so 127 negatives per anchor"], ["30", "epochs of training"],
    ["100k", "image–caption pairs from Conceptual Captions"], ["2", "pretrained encoders: ResNet-50 and DistilBERT"]];
  const fw = (CW - 3 * 0.3) / 4;
  facts.forEach(([num, label], i) => {
    const x = L + i * (fw + 0.3);
    card(s, x, 3.3, fw, 1.85, C.background2, `fact ${num}`);
    txt(s, num, { x: x + 0.3, y: 3.5, w: fw - 0.6, h: 0.7, fontSize: 40, bold: true, fontFace: "+mj-lt", color: C.text1 });
    txt(s, label, { x: x + 0.3, y: 4.25, w: fw - 0.6, h: 0.75, fontSize: 14 });
  });
  card(s, L, 5.45, CW, 0.95, C.background2, "score definition");
  txt(s, [{ text: "Score", options: { bold: true, color: C.text1 } },
    { text: " = mean of COCO image→text R@1, COCO text→image R@1 and ImageNet zero-shot top-1 accuracy, all in %.",
      options: { color: C.text1 } }], { x: L + 0.35, y: 5.45, w: CW - 0.7, h: 0.95, valign: "middle" });
  s.addNotes(notes.setting);
}

// ---------- 3. study ----------
{
  const s = newSlide("CONTENT_MIST", S1, "What we ran", "81 training runs of 30 epochs each");
  const cols = [
    ["Loss functions", ["CLIP, fixed τ", "CLIP, learned τ", "SigLIP", "DCL", "SogCLR", "iSogCLR"]],
    ["Optimizers", ["AdamW (course setting)", "Adam", "RAdam", "Lion, 5 learning rates", "SGD, 7 learning rates",
      "AdamW, slower backbones"]],
    ["Ablations and ideas", ["Fixed and warm-start τ", "γ schedule, ρ, augmentation", "Encoder vs head learning rates",
      "New data orders, EMA, CyCLIP", "Weight averaging: TDWA, greedy soup"]],
  ];
  const cw = (CW - 2 * 0.3) / 3;
  cols.forEach(([head, items], i) => {
    const x = L + i * (cw + 0.3);
    card(s, x, TOP, cw, 3.45, C.background1, head);
    txt(s, head, { x: x + 0.35, y: TOP + 0.3, w: cw - 0.7, h: 0.45, fontSize: 20, bold: true, fontFace: "+mj-lt", color: C.text1 });
    txt(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.35, y: TOP + 0.9, w: cw - 0.7, h: 2.35, fontSize: 16, paraSpaceAfter: 4 });
  });
  txt(s, [{ text: "Written from scratch in PyTorch; one A100 per run on TAMU’s FASTER and Grace clusters. Our SogCLR reproduces the course baseline: " },
    { text: "17.03", options: { bold: true } }, { text: " against 16.55." }],
    { x: L, y: 6.0, w: CW, h: 0.6, color: C.text1 });
  s.addNotes(notes.study);
}

// ---------- 4. SogCLR ----------
pres.addSection({ title: S2 });
{
  const s = newSlide("CONTENT", S2, "Method", "SogCLR keeps a memory for every sample");
  const pw = (CW - 0.4) / 2;
  const panels = [
    ["Mini-batch loss · CLIP", "Normalizes each anchor by its 127 in-batch negatives, estimated fresh at every step. "
      + "With a small batch the gradient is noisy and biased."],
    ["Global loss · SogCLR", "Keeps a moving average of each sample’s negative term and weights its gradient by it. "
      + "The error does not grow as the batch shrinks."],
  ];
  panels.forEach(([tag, body], i) => {
    const x = L + i * (pw + 0.4);
    card(s, x, TOP, pw, 2.75, C.background2, tag);
    txt(s, tag.toUpperCase(), { x: x + 0.4, y: TOP + 0.35, w: pw - 0.8, h: 0.35, fontSize: 12, bold: true, color: C.accent3, charSpacing: 2 });
    txt(s, body, { x: x + 0.4, y: TOP + 0.8, w: pw - 0.8, h: 1.1 });
  });
  const fx = L + pw + 0.4 + 0.4;
  card(s, fx, TOP + 1.95, pw - 0.8, 0.55, C.background1, "update rule");
  const sub = (t) => ({ text: t, options: { subscript: true } });
  txt(s, [{ text: "u" }, sub("i"), { text: " ← (1 − γ)·u" }, sub("i"), { text: " + γ·g" }, sub("i"), { text: "(batch)" }],
    { x: fx + 0.25, y: TOP + 1.95, w: pw - 1.3, h: 0.55, valign: "middle", fontSize: 18, color: C.text1, fontFace: "+mj-lt" });
  card(s, L, 5.3, CW, 1.1, C.background2, "iSogCLR note");
  txt(s, [{ text: "iSogCLR", options: { bold: true } }, { text: " also learns a temperature τ" }, sub("i"),
    { text: " for every image and every text, starting at 0.01. We store log u" }, sub("i"),
    { text: ", because at τ = 0.01 the exponentials overflow 32-bit floats." }],
    { x: L + 0.4, y: 5.3, w: CW - 0.8, h: 1.1, valign: "middle", color: C.text1 });
  s.addNotes(notes.sogclr);
}

// ---------- 5. losses ----------
pres.addSection({ title: S3 });
{
  const s = newSlide("CONTENT_MIST", S3, "Results · loss functions", "Global losses beat every mini-batch loss\nby 2.2–3.8 points");
  // legend
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: L, y: TOP + 0.07, w: 0.22, h: 0.22, rectRadius: 0.04, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "legend global" });
  txt(s, "Global loss", { x: L + 0.32, y: TOP, w: 1.6, h: 0.36, fontSize: 14, valign: "middle" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: L + 2.0, y: TOP + 0.07, w: 0.22, h: 0.22, rectRadius: 0.04, fill: { color: C.accent4 }, line: { type: "none" }, objectName: "legend mini-batch" });
  txt(s, "Mini-batch loss", { x: L + 2.32, y: TOP, w: 2.0, h: 0.36, fontSize: 14, valign: "middle" });
  txt(s, "Validation average (%), all trained with AdamW", { x: L + 4.5, y: TOP, w: 5, h: 0.36, fontSize: 14, valign: "middle", color: MUTED });
  s.addChart(pres.charts.BAR, [{ name: "Validation average",
    labels: ["iSogCLR", "SogCLR", "CLIP, learned τ", "DCL", "SigLIP", "CLIP, fixed τ"],
    values: [17.88, 17.03, 14.79, 14.60, 14.36, 14.13] }], {
    x: L, y: TOP + 0.45, w: CW, h: 3.45, barDir: "bar", barGapWidthPct: 55,
    chartColors: [HEX.accent1, HEX.accent1, HEX.accent4, HEX.accent4, HEX.accent4, HEX.accent4],
    catAxisOrientation: "maxMin", catAxisLabelFontSize: 15, catAxisLabelColor: HEX.dk1, catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 20, valGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 14,
    dataLabelFontBold: true, dataLabelColor: HEX.dk1, showLegend: false, ...chartText,
    objectName: "loss comparison chart" });
  txt(s, "Learned CLIP temperature settles at 0.024, not 0.01. DCL’s best checkpoint is from epoch 5.",
    { x: L, y: 6.2, w: CW, h: 0.45, color: C.text1 });
  s.addNotes(notes.losses);
}

// ---------- 6. temperature ----------
{
  const s = newSlide("CONTENT", S3, "Finding 1", "Most of iSogCLR’s gain is a higher temperature");
  s.addChart(pres.charts.SCATTER, [
    { name: "Temperature", values: [0.01, 0.02, 0.025, 0.026, 0.026, 0.03, 0.05] },
    { name: "SogCLR, fixed τ", values: [17.03, 17.56, 17.43, null, null, 17.53, 16.33] },
    { name: "iSogCLR, learned τ ≈ 0.026 (two seeds)", values: [null, null, null, 17.88, 17.68, null, null] },
  ], {
    x: L - 0.1, y: TOP - 0.05, w: 7.6, h: 4.45,
    chartColors: [HEX.accent1, HEX.accent2], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 9,
    lineDataSymbolLineColor: "FFFFFF", lineDataSymbolLineSize: 1.5,
    valAxisMinVal: 16, valAxisMaxVal: 18.2, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
    catAxisMinVal: 0, catAxisMaxVal: 0.055, catAxisMajorUnit: 0.01, catAxisLabelFormatCode: "0.00",
    valAxisLabelFontSize: 12, catAxisLabelFontSize: 12, valAxisLabelColor: MUTED, catAxisLabelColor: MUTED,
    valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
    showValAxisTitle: true, valAxisTitle: "Validation average (%)", valAxisTitleFontSize: 12, valAxisTitleColor: MUTED,
    showCatAxisTitle: true, catAxisTitle: "Temperature τ", catAxisTitleFontSize: 12, catAxisTitleColor: MUTED,
    showLegend: true, legendPos: "t", legendFontSize: 13, legendColor: HEX.dk2,
    valAxisTitleFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", ...chartText,
    objectName: "temperature chart" });
  const ix = 8.75, iw = W - L - ix;
  const insights = [["With AdamW (chart)", "Fixed τ of 0.02–0.03: +0.40 to +0.53. iSogCLR: +0.65 to +0.85."],
    ["ImageNet top-1", "With AdamW, nearly all of the gain is temperature: 26.4 → 28.4."],
    ["With SGD", "A fixed τ of 0.02 recovers all of it: 19.58, against 19.58 and 19.68 for iSogCLR."]];
  insights.forEach(([h, t], i) => {
    const y = TOP + 0.15 + i * 1.4;
    txt(s, h, { x: ix, y, w: iw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
    txt(s, t, { x: ix, y: y + 0.42, w: iw, h: 0.85 });
  });
  s.addNotes(notes.temperature);
}

// ---------- 7. weight decay (cut from the 14-slide talk) ----------
if (false) {
  const s = newSlide("CONTENT_MIST", S3, "Finding 2", "Weight decay must be decoupled");
  txt(s, "Same learning rate, 2×10⁻⁴, and the same weight decay. The only difference is where the decay is applied.",
    { x: L, y: TOP, w: CW, h: 0.5 });
  const stats = [["17.03", C.text1, "AdamW · decay 0.02, applied separately from the update"],
    ["0.38", C.accent5, "Adam · decay 0.02 added to the gradient · collapsed to chance"],
    ["6.74", C.text1, "Adam · decay 10⁻⁴ added to the gradient · still 10 points behind"]];
  const sw = (CW - 2 * 0.3) / 3;
  stats.forEach(([num, color, cap], i) => {
    const x = L + i * (sw + 0.3);
    card(s, x, 2.95, sw, 2.05, C.background1, `stat ${num}`);
    txt(s, num, { x: x + 0.35, y: 3.2, w: sw - 0.7, h: 0.9, fontSize: 54, bold: true, fontFace: "+mj-lt", color });
    txt(s, cap, { x: x + 0.35, y: 4.15, w: sw - 0.7, h: 0.7, fontSize: 14 });
  });
  card(s, L, 5.3, CW, 1.1, C.background1, "explanation");
  txt(s, "In Adam, the decay term λw joins the gradient before the per-coordinate scaling. Wherever it dominates, "
    + "each step is about lr·sign(w), which drags the weights toward zero.",
    { x: L + 0.4, y: 5.3, w: CW - 0.8, h: 1.1, valign: "middle", color: C.text1 });
  s.addNotes(notes.decay);
}

// ---------- 8. learning rate ----------
{
  const s = newSlide("CONTENT", S3, "Finding 2", "The learning rate decides the optimizer ranking");
  const cw = (CW - 0.5) / 2;
  const panels = [
    ["SGD: climbs past AdamW, then levels off", "SGD", ["1", "2", "5", "10"], [15.05, 17.11, 18.82, 18.47], 14, 19.5, 1, "Learning rate (×10⁻²)"],
    ["Lion: levels off below AdamW", "Lion", ["0.5", "1", "2", "5", "10"], [16.66, 16.56, 15.99, 10.29, 0.05], 0, 20, 5, "Learning rate (×10⁻⁵)"],
  ];
  panels.forEach(([head, name, labels, values, min, max, unit, axisTitle], i) => {
    const x = L + i * (cw + 0.5);
    txt(s, head, { x, y: TOP, w: cw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
    s.addChart(pres.charts.LINE, [
      { name, labels, values },
      { name: "AdamW at the course setting: 17.03", labels, values: labels.map(() => 17.03) },
    ], {
      x: x - 0.1, y: TOP + 0.45, w: cw + 0.1, h: 3.3,
      chartColors: [HEX.accent1, "9C9C9C"], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 9,
      lineDataSymbolLineColor: "FFFFFF", lineDataSymbolLineSize: 1.5,
      valAxisMinVal: min, valAxisMaxVal: max, valAxisMajorUnit: unit,
      valAxisLabelFontSize: 12, catAxisLabelFontSize: 12, valAxisLabelColor: MUTED, catAxisLabelColor: MUTED,
      valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
      showCatAxisTitle: true, catAxisTitle: axisTitle, catAxisTitleFontSize: 12, catAxisTitleColor: MUTED,
      catAxisTitleFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.00", dataLabelFontSize: 12,
      dataLabelColor: HEX.dk1, showLegend: true, legendPos: "b", legendFontSize: 12, legendColor: HEX.dk2,
      ...chartText, objectName: `${name} learning-rate chart` });
  });
  txt(s, [{ text: "Validation average (%) of SogCLR against learning rate. " },
    { text: "Also: plain Adam, with weight decay added to the gradient, collapsed to 0.38; AdamW applies it separately and scores 17.03.", options: { color: HEX.dk1 } }],
    { x: L, y: 6.3, w: CW, h: 0.45, fontSize: 12, color: MUTED });
  s.addNotes(notes["learning-rate"]);
}

// ---------- 9. discriminative learning rates (cut) ----------
if (false) {
  const s = newSlide("CONTENT_MIST", S3, "Our change", "Slower encoders, faster heads");
  txt(s, "The encoders start pretrained and need gentle updates; the projection heads start random and need fast ones. "
    + "One shared learning rate can’t serve both.", { x: L, y: 1.85, w: 10.8, h: 0.8 });
  const layers = [["New · random initialization", "Projection heads to 256-d", "lr 5×10⁻⁴ · 2.5× the baseline", C.accent2],
    ["Pretrained", "ResNet-50 and DistilBERT", "lr 1×10⁻⁴ · 0.5× the baseline", C.accent1]];
  layers.forEach(([tag, head, lr, dot], i) => {
    const y = 2.9 + i * 1.6;
    card(s, L, y, 5.6, 1.35, C.background1, head);
    s.addShape(pres.shapes.OVAL, { x: L + 0.35, y: y + 0.42, w: 0.5, h: 0.5, fill: { color: dot }, line: { type: "none" }, objectName: `${head} marker` });
    txt(s, tag.toUpperCase(), { x: L + 1.1, y: y + 0.2, w: 4.2, h: 0.3, fontSize: 12, bold: true, color: C.accent3, charSpacing: 2 });
    txt(s, head, { x: L + 1.1, y: y + 0.5, w: 4.2, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
    txt(s, lr, { x: L + 1.1, y: y + 0.9, w: 4.2, h: 0.35, fontSize: 15 });
  });
  const gx = 7.3, gw = W - L - gx;
  const gains = [["+0.77", "on SogCLR with AdamW: 17.03 → 17.80", C.accent3],
    ["+1.28", "on iSogCLR with AdamW: 17.78 → 19.06, two seeds each", C.accent3],
    ["−0.68", "on iSogCLR with SGD: 19.63 → 18.95", C.accent5]];
  gains.forEach(([num, label, color], i) => {
    const y = 2.8 + i * 1.12;
    txt(s, num, { x: gx, y, w: gw, h: 0.62, fontSize: 38, bold: true, fontFace: "+mj-lt", color });
    txt(s, label, { x: gx, y: y + 0.64, w: gw, h: 0.4 });
  });
  txt(s, "With SGD we kept the same ratios. Both rates change at once; we did not separate their effects.",
    { x: L, y: 6.25, w: CW, h: 0.45, color: C.text1 });
  s.addNotes(notes.dlr);
}

// ---------- 10. best single run (cut) ----------
if (false) {
  const s = pres.addSlide({ masterName: "ACCENT", sectionTitle: S4 });
  s.addText([{ text: "BEST SINGLE RUN · ISOGCLR TRAINED WITH SGD AT 5×10" }, { text: "−2", options: { superscript: true } }],
    { placeholder: "eyebrow" });
  txt(s, "19.68", { x: L, y: 1.3, w: 5, h: 1.15, fontSize: 72, bold: true, fontFace: "+mj-lt", color: C.background1 });
  txt(s, "validation average (%)", { x: L, y: 2.5, w: 5, h: 0.4, color: C.accent6 });
  const tiles = [["17.92", "COCO image→text R@1"], ["11.53", "COCO text→image R@1"], ["29.60", "ImageNet zero-shot top-1"]];
  const tw = (CW - 2 * 0.3) / 3;
  tiles.forEach(([num, label], i) => {
    const x = L + i * (tw + 0.3);
    card(s, x, 3.2, tw, 1.45, ACCENT_CARD, label);
    txt(s, num, { x: x + 0.35, y: 3.38, w: tw - 0.7, h: 0.7, fontSize: 40, bold: true, fontFace: "+mj-lt", color: C.background1 });
    txt(s, label, { x: x + 0.35, y: 4.12, w: tw - 0.7, h: 0.4, fontSize: 14, color: C.accent6 });
  });
  txt(s, [{ text: "+3.13 points (+19%)", options: { bold: true } },
    { text: " over the course SogCLR baseline of 16.55. The gains add up: +0.85 for iSogCLR and +1.79 for tuned SGD predict 19.67." }],
    { x: L, y: 5.0, w: CW, h: 0.8, color: C.background1 });
  txt(s, "A second seed scored 19.58 (mean 19.63). Our best AdamW model, iSogCLR with slower encoders and faster heads, averages 19.06.",
    { x: L, y: 5.95, w: CW, h: 0.6, fontSize: 14, color: C.accent6 });
  s.addNotes(notes.final);
}

// ---------- 11. temperature warm start (cut) ----------
if (false) {
  const s = newSlide("CONTENT_MIST", S4, "Our idea 1 · temperature warm start",
    "Warm-starting τ trains faster, ties at the end,\nand shows the temperatures are still rising");
  const lw = 6.3;
  txt(s, "iSogCLR updates each τᵢ only when its sample is in a batch: 30 small steps in all, so τ spends "
    + "most of training below where it ends. We started it there: 0.02 with SGD, 0.025 with AdamW.",
    { x: L, y: TOP, w: lw, h: 1.0 });
  txt(s, "How far τ rose during training", { x: L, y: 3.4, w: lw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
  s.addChart(pres.charts.BAR, [
    { name: "Started at 0.01", labels: ["SGD", "AdamW"], values: [0.010, 0.016] },
    { name: "Warm start", labels: ["SGD", "AdamW"], values: [0.010, 0.014] },
  ], {
    x: L - 0.1, y: 3.8, w: lw + 0.1, h: 2.75, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70,
    chartColors: [HEX.accent1, HEX.accent2],
    catAxisLabelFontSize: 14, catAxisLabelColor: HEX.dk1, catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.02, valGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.000", dataLabelFontSize: 13,
    dataLabelFontBold: true, dataLabelColor: HEX.dk1,
    showLegend: true, legendPos: "t", legendFontSize: 13, legendColor: HEX.dk2, ...chartText,
    objectName: "temperature rise chart" });
  const ix = 7.6, iw = W - L - ix;
  const insights = [["Faster, not higher", "With SGD: 0.8–1.3 points ahead through epoch 20, then a tie at epoch 30 (19.63 vs 19.68)."],
    ["A different trade-off", "Best ImageNet (30.32) and text→image (11.82) of all 40 runs, but 1.2 lower on image→text."],
    ["τ has not converged", "It rises by the same amount from either start, so 30 steps decide where it ends, not the objective."]];
  insights.forEach(([h, t], i) => {
    const y = TOP + 0.05 + i * 1.42;
    txt(s, h, { x: ix, y, w: iw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
    txt(s, t, { x: ix, y: y + 0.42, w: iw, h: 0.85 });
  });
  s.addNotes(notes.warmstart);
}

// ---------- TDWA, our method ----------
pres.addSection({ title: S4 });
{
  const s = newSlide("CONTENT", S4, "Our method · temperature-diverse weight averaging (TDWA)",
    "Averaging runs trained at different temperatures\nbeats each of them");
  const lw = 5.7;
  const sub = (t) => ({ text: t, options: { subscript: true } });
  txt(s, "Our best runs tie on the average but split the three metrics differently, because of their temperature. "
    + "TDWA averages their weights into one network.", { x: L, y: TOP, w: lw, h: 0.9 });
  card(s, L, 3.25, lw, 0.7, C.background2, "TDWA formula");
  txt(s, [{ text: "θ" }, sub("TDWA"), { text: " = ⅓ θ" }, sub("A"), { text: " + ⅓ θ" }, sub("B"), { text: " + ⅓ θ" }, sub("C")],
    { x: L + 0.35, y: 3.25, w: lw - 0.7, h: 0.7, valign: "middle", fontSize: 20, color: C.text1, fontFace: "+mj-lt" });
  const ingredients = [["A", "iSogCLR, τᵢ from 0.01", "19.68"], ["B", "iSogCLR, τᵢ started at 0.02 (warm start)", "19.63"],
    ["C", "SogCLR, fixed τ = 0.02", "19.58"]];
  ingredients.forEach(([tag, name, score], i) => {
    const y = 4.1 + i * 0.55;
    s.addShape(pres.shapes.OVAL, { x: L, y: y + 0.05, w: 0.38, h: 0.38, fill: { color: C.accent3 }, line: { type: "none" }, objectName: `ingredient ${tag} badge` });
    txt(s, tag, { x: L, y: y + 0.05, w: 0.38, h: 0.38, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1 });
    txt(s, name, { x: L + 0.55, y, w: lw - 1.7, h: 0.48, valign: "middle", color: C.text1 });
    txt(s, score, { x: L + lw - 1.0, y, w: 1.0, h: 0.48, valign: "middle", align: "right", bold: true, color: C.text1 });
  });
  txt(s, "Same seed, data and optimizer; only τ differs.",
    { x: L, y: 5.8, w: lw, h: 0.35, fontSize: 14, color: MUTED });

  const rx = 7.0, rw = W - L - rx;
  txt(s, "Validation average (%) of blends of A and B", { x: rx, y: TOP, w: rw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
  s.addChart(pres.charts.LINE, [{ name: "TDWA blend of A and B",
    labels: ["A", "¾A + ¼B", "½A + ½B", "¼A + ¾B", "B"], values: [19.68, 19.78, 19.86, 19.77, 19.63] }], {
    x: rx - 0.1, y: TOP + 0.45, w: rw + 0.1, h: 3.1,
    chartColors: [HEX.accent2], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 9,
    lineDataSymbolLineColor: "FFFFFF", lineDataSymbolLineSize: 1.5,
    valAxisMinVal: 19.5, valAxisMaxVal: 20.0, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0",
    valAxisLabelFontSize: 12, catAxisLabelFontSize: 12, valAxisLabelColor: MUTED, catAxisLabelColor: MUTED,
    valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "t", dataLabelFormatCode: "0.00", dataLabelFontSize: 12,
    dataLabelColor: HEX.dk1, showLegend: false, ...chartText, objectName: "TDWA blend chart" });
  txt(s, [{ text: "First soup: A + B + C, ⅓ each = " }, { text: "19.85", options: { bold: true, color: C.text1 } }],
    { x: rx, y: 5.8, w: rw, h: 0.35, fontSize: 14 });
  txt(s, "One network, no extra training, one model’s inference cost. +0.17: every blend improves, but A, B and C saw the same batches, which limits the gain.",
    { x: L, y: 6.35, w: CW, h: 0.4, fontSize: 14, color: C.text1 });
  s.addNotes(notes.tdwa);
}


// ---------- 13. gamma schedule and temperature step ----------
{
  const s = newSlide("CONTENT_MIST", S4, "Finding 3 · FastCLIP’s γ schedule",
    "Decaying SogCLR’s γ, a faster τ step and CyCLIP\nlift the best recipe to 20.5");
  const lw = 6.6;
  txt(s, "Mean validation average (%) of iSogCLR + SGD runs, by γ", { x: L, y: TOP, w: lw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
  s.addChart(pres.charts.BAR, [{ name: "Mean validation average",
    labels: ["γ = 0.8 fixed (2)", "cosine 1 → 0.2 (2)", "1 → 0.3 (1)", "1 → 0.4 (9)", "1 → 0.5 (1)"],
    values: [19.68, 19.91, 19.87, 20.04, 19.99] }], {
    x: L - 0.1, y: TOP + 0.45, w: lw + 0.1, h: 3.4, barDir: "col", barGapWidthPct: 55,
    chartColors: [HEX.accent4, HEX.accent1, HEX.accent1, HEX.accent3, HEX.accent1],
    catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk1, catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 19.0, valAxisMaxVal: 20.3, valGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 13,
    dataLabelFontBold: true, dataLabelColor: HEX.dk1, showLegend: false, ...chartText,
    objectName: "gamma schedule chart" });
  txt(s, "All with a τ step of 3×10⁻⁴; (n) = runs, each with its own data order. Range of the 9 runs at 0.4: 19.95–20.21.",
    { x: L, y: 6.2, w: lw, h: 0.5, fontSize: 12, color: MUTED });
  const ix = 7.75, iw = W - L - ix;
  const steps = [["20.04", "γ from 1 to 0.4 over 15 epochs (FastCLIP): +0.36 over a fixed 0.8, mostly retrieval"],
    ["20.15", "plus a faster τ step, 4×10⁻⁴ instead of 3×10⁻⁴: τ ends near 0.039 (mean of 3 runs)"],
    ["20.54", "plus CyCLIP’s consistency terms (mean of 5 runs); best single run 20.65: 19.06 / 12.29 / 30.61"]];
  steps.forEach(([num, label], i) => {
    const y = TOP + i * 1.4;
    card(s, ix, y, iw, 1.2, C.background1, `recipe step ${i + 1}`);
    txt(s, num, { x: ix + 0.3, y: y + 0.15, w: 1.6, h: 0.6, fontSize: 30, bold: true, fontFace: "+mj-lt", color: i === 2 ? C.accent5 : C.accent3 });
    txt(s, label, { x: ix + 1.85, y: y + 0.15, w: iw - 2.1, h: 0.95, fontSize: 14 });
  });
  s.addNotes(notes.gamma);
}

// ---------- 14. greedy soup, our method 2 ----------
{
  const s = newSlide("CONTENT", S4, "Our method 2 · greedy soup of independent runs",
    "Runs that share their start but not their data\naverage far better");
  const lw = 5.6;
  txt(s, "Every earlier run used seed 42 for both the initial heads and the batch order, so they saw the same batches. "
    + "A separate data seed keeps the starting weights and changes only the order, augmentation and dropout.",
    { x: L, y: TOP, w: lw, h: 1.45, fontSize: 15 });
  card(s, L, 3.85, lw, 2.05, C.background2, "greedy soup rule");
  txt(s, [{ text: "Greedy soup (Wortsman et al., 2022)", options: { bold: true, color: C.text1, breakLine: true } },
    { text: "Sort runs by validation score. Start from the best; add each next run to the average only if the soup does not get worse.",
      options: { paraSpaceBefore: 6, breakLine: true } },
    { text: "Last step, per side: the image encoder and the text encoder choose their runs separately.",
      options: { paraSpaceBefore: 6, bold: true, color: C.text1 } }], { x: L + 0.35, y: 4.0, w: lw - 0.7, h: 1.8, fontSize: 15 });
  txt(s, "Uses only our own 30-epoch checkpoints; ingredients are chosen on validation data.",
    { x: L, y: 6.05, w: lw, h: 0.5, fontSize: 13, color: MUTED });
  const rx = 6.85, rw = W - L - rx;
  txt(s, "Validation average (%) of our best model over time", { x: rx, y: TOP, w: rw, h: 0.4, fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1 });
  s.addChart(pres.charts.BAR, [{ name: "Best model",
    labels: FINAL.progress.map((p) => p[0]), values: FINAL.progress.map((p) => p[1]) }], {
    x: rx - 0.1, y: TOP + 0.45, w: rw + 0.1, h: 3.9, barDir: "bar", barGapWidthPct: 45,
    chartColors: FINAL.progress.map((p, i) => (i < 2 ? HEX.accent4 : i === FINAL.progress.length - 1 ? HEX.accent2 : HEX.accent1)),
    catAxisOrientation: "maxMin", catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk1, catAxisLineShow: false,
    valAxisHidden: true, valAxisMinVal: 18.5, valAxisMaxVal: 21.2, valGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 13,
    dataLabelFontBold: true, dataLabelColor: HEX.dk1, showLegend: false, ...chartText,
    objectName: "soup progress chart" });
  s.addNotes(notes.greedy);
}

// ---------- 15. final model ----------
{
  const s = pres.addSlide({ masterName: "ACCENT", sectionTitle: S4 });
  s.addText(`FINAL MODEL · PER-SIDE GREEDY SOUP OF ${FINAL.n} SGD RUNS`, { placeholder: "eyebrow" });
  txt(s, FINAL.avg, { x: L, y: 1.3, w: 5, h: 1.15, fontSize: 72, bold: true, fontFace: "+mj-lt", color: C.background1 });
  txt(s, "validation average (%)", { x: L, y: 2.5, w: 5, h: 0.4, color: C.accent6 });
  const tiles = [[FINAL.i2t, "COCO image→text R@1"], [FINAL.t2i, "COCO text→image R@1"], [FINAL.inet, "ImageNet zero-shot top-1"]];
  const tw = (CW - 2 * 0.3) / 3;
  tiles.forEach(([num, label], i) => {
    const x = L + i * (tw + 0.3);
    card(s, x, 3.2, tw, 1.45, ACCENT_CARD, `final ${label}`);
    txt(s, num, { x: x + 0.35, y: 3.38, w: tw - 0.7, h: 0.7, fontSize: 40, bold: true, fontFace: "+mj-lt", color: C.background1 });
    txt(s, label, { x: x + 0.35, y: 4.12, w: tw - 0.7, h: 0.4, fontSize: 14, color: C.accent6 });
  });
  txt(s, [{ text: FINAL.gain, options: { bold: true } },
    { text: ` over the course SogCLR baseline of 16.55, and ${(parseFloat(FINAL.avg) - 19.85).toFixed(2)} over our first soup (TDWA, 19.85). Every ingredient is an iSogCLR run trained with SGD.` }],
    { x: L, y: 5.0, w: CW, h: 0.8, color: C.background1 });
  txt(s, "One checkpoint that loads and evaluates like any other; the instructor approved submitting a weight-averaged model. Chosen on validation data, so the test score will likely be a little lower.",
    { x: L, y: 5.95, w: CW, h: 0.6, fontSize: 14, color: C.accent6 });
  s.addNotes(notes.finalmodel);
}

// ---------- 12. robustness ----------
{
  const s = newSlide("CONTENT", S4, "Robustness checks", "What didn’t help, and how noisy one run is");
  const head = (t) => ({ text: t, options: { bold: true, color: HEX.dk1, fill: { color: HEX.lt2 } } });
  const num = (t) => ({ text: t, options: { bold: true, color: HEX.dk1 } });
  const rows = [
    [head("Change"), head("Average"), head("What it tells us")],
    ["Same recipe, 9 data orders", num("19.95 to 20.21"), "Noise is about ±0.15 per run"],
    ["Basic augmentation, ρ, τ annealing", num("−0.15 to 0.00"), "Not bottlenecks"],
    ["γ = 1, no memory (DCL)", num("−2.43"), "The memory is essential"],
    ["EMA of the weights (6 runs)", num("−0.38 to +0.13"), "Costs ImageNet; usually hurts"],
    ["Blend ResNet back to pretrained", num("−0.21 to 0.00"), "Lost ImageNet doesn’t come back"],
    ["Average AdamW with SGD runs", num("−1.89"), "Too far apart to average"],
    ["Learned soup weights", num("+0.03"), "Equal weights are as good"],
  ];
  s.addTable(rows, { x: L, y: TOP, w: CW, colW: [4.6, 2.6, CW - 7.2], rowH: 0.45, fontSize: 14, color: HEX.dk2,
    fontFace: "+mn-lt", valign: "middle", margin: [0, 0.15, 0, 0.15],
    border: { type: "solid", pt: 1, color: "DADFE7" }, objectName: "robustness table" });
  txt(s, "Each change is against its own base run. We treat gaps under about 0.3 as ties.",
    { x: L, y: 6.2, w: CW, h: 0.45, color: C.text1 });
  s.addNotes(notes.ablations);
}

// ---------- 13. takeaways ----------
{
  const s = newSlide("CONTENT_MIST", S4, "Conclusions", "Four takeaways for small-batch CLIP training");
  const items = [["Global losses win at batch 128", "+2.2 to +3.8 over every mini-batch loss."],
    ["iSogCLR’s gain is mostly τ", "A fixed τ recovers most of it with AdamW, all of it with SGD."],
    ["Tune optimizers and schedules", "Tuned SGD beats AdamW by 1.8; γ schedule, τ step and CyCLIP add 0.9 more."],
    ["Average independent runs", `Same start, different data orders: a greedy soup of ${FINAL.n} runs reaches ${FINAL.avg}.`]];
  const cw = (CW - 0.3) / 2;
  items.forEach(([h, t], i) => {
    const x = L + (i % 2) * (cw + 0.3), y = TOP + Math.floor(i / 2) * 1.85;
    card(s, x, y, cw, 1.6, C.background1, h);
    s.addShape(pres.shapes.OVAL, { x: x + 0.35, y: y + 0.35, w: 0.6, h: 0.6, fill: { color: C.accent3 }, line: { type: "none" }, objectName: `badge ${i + 1}` });
    txt(s, String(i + 1), { x: x + 0.35, y: y + 0.35, w: 0.6, h: 0.6, align: "center", valign: "middle", fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.background1 });
    txt(s, [{ text: h, options: { fontSize: 18, bold: true, fontFace: "+mj-lt", color: C.text1, breakLine: true } },
      { text: t, options: { paraSpaceBefore: 6 } }], { x: x + 1.2, y: y + 0.32, w: cw - 1.5, h: 1.1 });
  });
  txt(s, "Limits: soup ingredients and weights were selected on validation data, so test scores will likely be a little lower.",
    { x: L, y: 6.1, w: CW, h: 0.45, color: C.text1 });
  s.addNotes(notes.takeaways);
}

// ---------- 14. recap: from baseline to final model ----------
{
  const s = newSlide("CONTENT_MIST", S4, "Summary", "From the course baseline to our final model");
  const head = (t) => ({ text: t, options: { bold: true, color: HEX.dk1, fill: { color: HEX.lt2 } } });
  const fin = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.accent3 } } });
  const rows = [
    [head("Model"), head("COCO I→T R@1"), head("COCO T→I R@1"), head("ImageNet top-1"), head("Average")],
    ["Course SogCLR baseline", "14.38", "10.73", "24.54", "16.55"],
    ["Our SogCLR, AdamW", "13.86", "10.85", "26.38", "17.03"],
    ["iSogCLR with tuned SGD (run A)", "17.92", "11.53", "29.60", "19.68"],
    ["TDWA: A + B + C", "17.74", "11.77", "30.04", "19.85"],
    ["Best single run: γ schedule, τ step, CyCLIP", "19.06", "12.29", "30.61", "20.65"],
    [fin(`Final: greedy soup of ${FINAL.n} runs`), fin(FINAL.i2t), fin(FINAL.t2i), fin(FINAL.inet), fin(FINAL.avg)],
  ];
  s.addTable(rows, { x: L, y: TOP, w: CW, colW: [4.9, 1.75, 1.75, 1.75, CW - 10.15], rowH: 0.5, fontSize: 15, color: HEX.dk2,
    fontFace: "+mn-lt", valign: "middle", align: "left", margin: [0, 0.15, 0, 0.15],
    border: { type: "solid", pt: 1, color: "DADFE7" }, objectName: "results summary table" });
  txt(s, [{ text: "Validation scores (%). Soup ingredients were chosen on validation data, so test scores will likely be a little lower.  " },
    { text: "Thank you!", options: { bold: true, color: C.text1 } }],
    { x: L, y: 6.0, w: CW, h: 0.5, fontSize: 15 });
  s.addNotes(notes.recap);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
