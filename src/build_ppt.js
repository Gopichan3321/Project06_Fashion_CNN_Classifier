// build_ppt.js - presentation for Project 6: Fashion Image Classifier (Python + Deep Learning)
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = path.join(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "key_results.json")));
const IMG = f => path.join(ROOT, "images", f);
const OUT = path.join(ROOT, "presentation", "Fashion_CNN_Classifier_Presentation.pptx");
fs.mkdirSync(path.dirname(OUT), { recursive: true });

const THEME = {
  name: "Plum Runway", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "22223B", lt1: "FFFFFF", dk2: "3C1A5B", lt2: "F4F0F8",
    accent1: "5B2A86", accent2: "3BB273", accent3: "F2A541", accent4: "8E8AA0", accent5: "D9CDE8", accent6: "B00020",
    hlink: "1C6FB5", folHlink: "6B4E9B" },
};
const HEAD = "Cambria";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Fashion Product Image Classifier"; pres.author = "Data Analytics Portfolio";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Title Dark", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 7.6, h: 1.9, fontSize: 42, bold: true, color: C.background1, fontFace: HEAD, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 7.6, h: 1.2, fontSize: 19, color: C.accent5, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.text2, fontFace: HEAD, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Project 6 · Fashion Image Classifier · Python + Deep Learning", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "Closing Dark", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.background1, fontFace: HEAD, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

const chartBase = () => ({
  catAxisLabelColor: "22223B", valAxisLabelColor: "8E8AA0", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: "22223B",
  valGridLine: { color: "E6E1EE", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false, showTitle: true,
  titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "22223B",
});
function card(slide, x, y, w, h, head, lines, name, size = 15) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: name + " card" });
  slide.addText([{ text: head, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
    ...lines.map((t, i) => ({ text: t, options: { bullet: true, fontSize: size, color: C.text1, paraSpaceBefore: 8, breakLine: i < lines.length - 1 } }))],
  { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: h - 0.4, valign: "top", isTextBox: true, objectName: name + " text" });
}
function badge(slide, x, y, label, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.55, h: 0.55, fill: { color: fill }, line: { type: "none" }, objectName: name });
  slide.addText(String(label), { x, y, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 15, color: C.background1, margin: 0, isTextBox: true });
}
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const cmp = R.comparison, best = cmp[2], ann = cmp[0], simple = cmp[1];
const th = R.threshold;
const errCut = 1 - (1 - best.test_accuracy) / (1 - ann.test_accuracy);

// 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "Title Dark", sectionTitle: "Introduction" });
s.addText("Fashion Product Image Classifier", { placeholder: "title" });
s.addText(`Python + Deep Learning (CNN)  ·  70,000 real product images, 10 categories  ·  Portfolio Project 6`, { placeholder: "body" });
s.addImage({ path: IMG("01_sample_grid.png"), x: 9.0, y: 0.6, w: 3.6, h: 4.72, objectName: "sample grid", altText: "Grid of Fashion-MNIST sample images, 8 per class" });
s.addText(`${pct(best.test_accuracy)} test accuracy`, { x: 9.0, y: 5.5, w: 3.6, h: 0.5, fontSize: 20, bold: true, color: C.accent3, align: "center", margin: 0, isTextBox: true });
s.addNotes("A fashion marketplace needs every product photo in the right category. This project builds a CNN to do it automatically.");

// 2 problem
s = pres.addSlide({ masterName: "Content", sectionTitle: "Introduction" });
s.addText("Wrong categories hide products from buyers", { placeholder: "title" });
s.addText("Sellers upload thousands of photos a day and often pick the wrong category. A sneaker filed under \"Sandal\" never appears in the sneaker search. Manual checking doesn't scale.",
  { x: 0.6, y: 1.5, w: 5.4, h: 2.0, fontSize: 17, color: C.text1, valign: "top", margin: 0, isTextBox: true });
s.addText([{ text: "Goal", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Auto-tag product images with a CNN, and send only uncertain images to a human, keeping accuracy on auto-tags at 99% or above." }],
{ x: 0.6, y: 3.7, w: 5.4, h: 1.6, fontSize: 16, color: C.text1, valign: "top", margin: 0, isTextBox: true });
[["Explore", "70K images, balanced classes"], ["Preprocess", "Scale, stratified validation split"], ["Build 3 models", "ANN → simple CNN → improved CNN"],
  ["Evaluate", "Confusion matrix, error gallery"], ["Decide", "Confidence threshold + Grad-CAM"]].forEach(([h, d], i) => {
  const y = 1.5 + i * 1.05;
  badge(s, 6.9, y + 0.12, i + 1, i === 4 ? C.accent2 : C.accent1, "step " + i);
  s.addText([{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: d, options: { fontSize: 14, color: C.accent4 } }],
    { x: 7.65, y, w: 5, h: 0.8, valign: "middle", margin: 0, isTextBox: true });
});
s.addNotes("Frame the problem as a business decision, not just an accuracy number.");

// 3 data
pres.addSection({ title: "Data" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Data" });
s.addText("Real data: Zalando's Fashion-MNIST", { placeholder: "title" });
[["70,000", "grayscale product images"], ["28 × 28", "pixels per image"], ["10", "balanced classes, 7,000 each"]].forEach(([n, l], i) => {
  const x = 0.6 + i * 2.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 1.9, h: 1.7, fill: { color: i === 0 ? C.text2 : C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "data kpi " + i });
  s.addText(n, { x: x + 0.1, y: 1.65, w: 1.7, h: 0.8, fontSize: 28, bold: true, fontFace: HEAD, align: "center", color: i === 0 ? C.accent3 : C.text2, margin: 0, isTextBox: true });
  s.addText(l, { x: x + 0.1, y: 2.45, w: 1.7, h: 0.7, fontSize: 13, align: "center", color: i === 0 ? C.background1 : C.text1, margin: 0, isTextBox: true });
});
card(s, 0.6, 3.5, 6.0, 3.2, "Split used", [
  "54,000 train / 6,000 validation (stratified) / 10,000 test",
  "Test set used once, only at the very end",
  "Source: github.com/zalandoresearch/fashion-mnist (MIT licence), also on Kaggle",
], "split", 14);
s.addImage({ path: IMG("02_mean_images.png"), x: 6.9, y: 1.7, w: 5.8, h: 0.83, objectName: "mean images", altText: "Average image for each of the 10 classes" });
s.addText("Average image per class: Shirt, T-shirt, Pullover and Coat share almost the same outline. That is where the model will struggle.",
  { x: 6.9, y: 2.75, w: 5.8, h: 1.0, fontSize: 14, color: C.text1, margin: 0, isTextBox: true });
card(s, 6.9, 4.0, 5.8, 2.7, "Why this matters", [
  "Footwear and bags: very distinct, so expect almost no errors",
  "Upper-body garments: overlapping shapes, so most errors will be there",
], "why", 14);
s.addNotes("This is a real, widely benchmarked dataset, not synthetic. It was downloaded from Zalando's GitHub repository.");

// 4 architectures
pres.addSection({ title: "Models" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Models" });
s.addText("Three architectures, each fixing the last one's weakness", { placeholder: "title" });
[[ann, "Dense ANN", "Flattens 28×28 into 784 numbers", ["2 hidden layers (256, 128) + Dropout", "Loses where pixels are relative to each other"], C.accent4],
 [simple, "Simple CNN", "Convolutions learn local patterns", ["2 conv layers + max-pooling", "Sees edges, collars, laces", "Overfits after a few epochs"], C.accent3],
 [best, "Improved CNN", "VGG-style blocks + regularisation", ["BatchNorm for stable training", "Dropout 0.25 / 0.4", "Augmentation: random shifts and flips"], C.accent1]].forEach(([m, h, sub, pts, col], i) => {
  const x = 0.6 + i * 4.1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 3.8, h: 5.15, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "arch " + i });
  badge(s, x + 0.25, 1.8, i + 1, col, "arch badge " + i);
  s.addText(h, { x: x + 0.95, y: 1.8, w: 2.7, h: 0.55, fontSize: 20, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  s.addText(sub, { x: x + 0.25, y: 2.55, w: 3.3, h: 0.5, fontSize: 14, italic: true, color: C.accent4, margin: 0, isTextBox: true });
  s.addText(pts.map((p, k) => ({ text: p, options: { bullet: true, breakLine: k < pts.length - 1, paraSpaceAfter: 6 } })),
    { x: x + 0.25, y: 3.15, w: 3.3, h: 2.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  s.addText([{ text: m.parameters.toLocaleString("en-US"), options: { fontSize: 26, bold: true, fontFace: HEAD, color: C.text2, breakLine: true } }, { text: "trainable parameters", options: { fontSize: 12, color: C.accent4 } }],
    { x: x + 0.25, y: 5.45, w: 3.3, h: 1.0, margin: 0, isTextBox: true });
});

s.addNotes("The simple CNN has fewer parameters per useful pattern: convolutions share weights across the image. Architecture matters more than size.");

// 5 training curves
s = pres.addSlide({ masterName: "Content", sectionTitle: "Models" });
s.addText("Regularisation stops the CNN from memorising", { placeholder: "title" });
s.addImage({ path: IMG("03_training_curves.png"), x: 0.6, y: 1.5, w: 12.1, h: 3.23, objectName: "training curves", altText: "Training and validation accuracy per epoch for the three models" });
card(s, 0.6, 4.95, 5.9, 1.8, "Simple CNN", [`Train accuracy pulls away from validation (gap ${(R.final_gap.cnn_simple * 100).toFixed(1)} pts): overfitting`], "curve1", 14);
card(s, 6.8, 4.95, 5.9, 1.8, "Improved CNN", [`Validation ≥ training (gap ${(R.final_gap.cnn_improved * 100).toFixed(1)} pts): Dropout + augmentation work`, "EarlyStopping and ReduceLROnPlateau control training"], "curve2", 14);
s.addNotes("Explain why validation can be higher than training: dropout and augmentation are only active during training.");

// 6 results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
s.addText(`${pct(best.test_accuracy, 2)} on 10,000 unseen images`, { placeholder: "title" });
s.addChart(pres.charts.BAR, [{ name: "Accuracy", labels: cmp.map(c => c.model.replace("_", " ")), values: cmp.map(c => +(c.test_accuracy * 100).toFixed(2)) }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 7.4, h: 5.2, barDir: "col", chartColors: ["8E8AA0", "F2A541", "5B2A86"],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.00"%"', valAxisMinVal: 85, valAxisMaxVal: 95, valAxisLabelFormatCode: '0"%"',
  title: "Test accuracy (10,000 images)", objectName: "acc chart" });
s.addText([{ text: pct(errCut, 0), options: { fontSize: 54, bold: true, color: C.accent1, fontFace: HEAD, breakLine: true } },
  { text: "fewer errors than the dense ANN", options: { fontSize: 16, color: C.text1, breakLine: true } }, { text: " ", options: { fontSize: 12, breakLine: true } },
  { text: `${Math.round((1 - best.test_accuracy) * 1000)}`, options: { fontSize: 54, bold: true, color: C.text2, fontFace: HEAD, breakLine: true } },
  { text: `errors per 1,000 images (ANN: ${Math.round((1 - ann.test_accuracy) * 1000)})`, options: { fontSize: 16, color: C.text1, breakLine: true } }, { text: " ", options: { fontSize: 12, breakLine: true } },
  { text: `${best.ms_per_image.toFixed(2)} ms`, options: { fontSize: 40, bold: true, color: C.accent2, fontFace: HEAD, breakLine: true } },
  { text: "per image on a laptop CPU", options: { fontSize: 16, color: C.text1 } }],
{ x: 8.5, y: 1.5, w: 4.2, h: 5.2, valign: "top", margin: 0, isTextBox: true, objectName: "result callouts" });
s.addNotes("The jump from ANN to CNN shows the value of convolutions. Regularisation adds the final gain.");

// 7 per-class
s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
s.addText("Shoes and bags are near-perfect; shirts are the hard case", { placeholder: "title" });
const pc = Object.entries(R.per_class).sort((a, b) => b[1]["f1-score"] - a[1]["f1-score"]);
s.addChart(pres.charts.BAR, [{ name: "F1", labels: pc.map(p => p[0]), values: pc.map(p => +p[1]["f1-score"].toFixed(3)) }], {
  ...chartBase(), x: 0.6, y: 1.5, w: 7.4, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: pc.map(p => p[1]["f1-score"] < 0.85 ? "B00020" : p[1]["f1-score"] < 0.92 ? "F2A541" : "5B2A86"),
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.6, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0.0",
  title: "F1-score per class (improved CNN)", objectName: "f1 chart" });
const tc = R.top_confusions.slice(0, 4);
s.addTable([[{ text: "Actual", options: { bold: true, color: "FFFFFF", fill: { color: "3C1A5B" } } }, { text: "Predicted as", options: { bold: true, color: "FFFFFF", fill: { color: "3C1A5B" } } }, { text: "Count", options: { bold: true, color: "FFFFFF", fill: { color: "3C1A5B" }, align: "center" } }],
  ...tc.map(t => [t.actual, t.predicted_as, { text: String(t.count), options: { align: "center" } }])],
{ x: 8.4, y: 1.6, w: 4.3, colW: [1.6, 1.7, 1.0], fontSize: 14, color: "22223B", border: { type: "solid", pt: 0.5, color: "D9CDE8" }, rowH: 0.42, fontFace: "Calibri" });
s.addText("Top confusions all involve upper-body garments with near-identical outlines at 28×28. Higher-resolution photos would separate them.",
  { x: 8.4, y: 4.1, w: 4.3, h: 1.6, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("The confusion matrix confirms what the average images predicted.");

// 8 mistakes
s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
s.addText("The most confident mistakes are hard even for people", { placeholder: "title" });
s.addImage({ path: IMG("06_confident_mistakes.png"), x: 0.6, y: 1.5, w: 12.1, h: 3.91, objectName: "mistakes", altText: "16 misclassified test images with true and predicted labels" });
s.addText("Many \"errors\" are arguably label noise: a shirt drawn like a T-shirt, or a pullover that looks like a coat. Error analysis like this stops us from chasing accuracy the data can't support.",
  { x: 0.6, y: 5.6, w: 12.1, h: 1.0, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("Always look at the errors, not just the score.");

// 9 threshold
pres.addSection({ title: "Decision" });
s = pres.addSlide({ masterName: "Content", sectionTitle: "Decision" });
s.addText(`Auto-tag ${pct(th.coverage, 0)} of images at ${pct(th.accuracy, 1)} accuracy`, { placeholder: "title" });
s.addImage({ path: IMG("07_confidence_threshold.png"), x: 0.6, y: 1.5, w: 7.4, h: 3.66, objectName: "threshold chart", altText: "Coverage and accuracy as the confidence threshold increases" });
[[`≥ ${th.t.toFixed(2)}`, "confidence threshold", C.accent1], [pct(th.coverage, 0), "of images auto-tagged", C.accent2], [pct(1 - th.coverage, 0), "sent to human review", C.accent3]].forEach(([n, l, col], i) => {
  s.addText([{ text: n, options: { fontSize: 40, bold: true, color: col, fontFace: HEAD, breakLine: true } }, { text: l, options: { fontSize: 15, color: C.text1 } }],
    { x: 8.5, y: 1.5 + i * 1.6, w: 4.2, h: 1.4, valign: "top", margin: 0, isTextBox: true, objectName: "th stat " + i });
});
s.addText("The policy is built into predict.py: every prediction comes with AUTO-TAG or HUMAN REVIEW.",
  { x: 0.6, y: 5.4, w: 7.4, h: 0.8, fontSize: 14, color: C.accent4, margin: 0, isTextBox: true });
s.addNotes("This turns the model into a 99%-accurate system by letting people handle the uncertain cases.");

// 10 grad-cam
s = pres.addSlide({ masterName: "Content", sectionTitle: "Decision" });
s.addText("Grad-CAM: the CNN looks at the product itself", { placeholder: "title" });
s.addImage({ path: IMG("08_gradcam.png"), x: 0.6, y: 1.5, w: 12.1, h: 3.54, objectName: "gradcam", altText: "Grad-CAM heatmaps over 8 test images" });
s.addText("Heatmaps show which regions drove each prediction. The model looks at the garment itself (necklines, trouser legs, soles, the bag body and handle), not at empty background. That is evidence it learned the product, not artefacts.",
  { x: 0.6, y: 5.3, w: 12.1, h: 1.2, fontSize: 15, color: C.text1, margin: 0, isTextBox: true });
s.addNotes("Grad-CAM weights the last conv layer's feature maps by their gradients for the predicted class.");

// 11 recommendations
s = pres.addSlide({ masterName: "Closing Dark", sectionTitle: "Decision" });
s.addText("Recommendations", { placeholder: "title" });
[["Deploy with a confidence gate", `Auto-tag at confidence ≥ ${th.t.toFixed(2)} (${pct(th.coverage, 0)} of uploads); route the rest to a review queue.`],
  ["Fix the shirt problem with data", "Higher-resolution colour photos and more Shirt / T-shirt examples; relabel ambiguous items."],
  ["Upgrade with transfer learning", "Fine-tune a pre-trained model (MobileNet / EfficientNet) on real 224×224 catalogue photos."],
  ["Monitor in production", "Track the share sent to review and reviewer overrides; retrain when overrides rise."]].forEach(([h, d], i) => {
  const x = 0.6 + (i % 2) * 6.15, yy = 1.55 + Math.floor(i / 2) * 2.65;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yy, w: 5.95, h: 2.4, fill: { color: "54307A" }, line: { type: "none" }, rectRadius: 0.12, objectName: "rec " + i });
  badge(s, x + 0.3, yy + 0.3, i + 1, C.accent2, "rec badge " + i);
  s.addText(h, { x: x + 1.05, y: yy + 0.28, w: 4.6, h: 0.6, fontSize: 19, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.3, y: yy + 1.0, w: 5.35, h: 1.25, fontSize: 15, color: C.accent5, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("Each recommendation follows from a result: the threshold curve, the per-class F1, and the error gallery.");

// 12 skills
s = pres.addSlide({ masterName: "Content", sectionTitle: "Decision" });
s.addText("Deep learning skills shown in this project", { placeholder: "title" });
[["Image data", "Loading IDX files, scaling, stratified split"], ["Architectures", "Dense ANN vs CNN, Functional API"], ["Regularisation", "BatchNorm, Dropout, augmentation layers"],
  ["Training control", "EarlyStopping, ReduceLROnPlateau"], ["Evaluation", "Confusion matrix, F1, error gallery"], ["Explainability", "Grad-CAM, confidence thresholds"]].forEach(([h, d], i) => {
  const col = i % 3, row = Math.floor(i / 3), x = 0.6 + col * 4.1, yy = 1.8 + row * 2.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: yy, w: 3.8, h: 1.8, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.12, objectName: "skill " + i });
  badge(s, x + 0.25, yy + 0.25, i + 1, i % 2 ? C.accent2 : C.accent1, "skill badge " + i);
  s.addText(h, { x: x + 0.95, y: yy + 0.25, w: 2.7, h: 0.55, fontSize: 18, bold: true, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.25, y: yy + 0.95, w: 3.3, h: 0.7, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
});
s.addNotes("Map these to deep learning job descriptions.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
