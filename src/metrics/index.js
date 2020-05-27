import { mean, sum } from '../utils/math.js';

// ---------- regression ----------
export const mse = (yt, yp) => mean(yt.map((v, i) => (v - yp[i]) ** 2));
export const rmse = (yt, yp) => Math.sqrt(mse(yt, yp));
export const mae = (yt, yp) => mean(yt.map((v, i) => Math.abs(v - yp[i])));
export function r2(yt, yp) {
  const m = mean(yt);
  const ssTot = sum(yt.map((v) => (v - m) ** 2));
  const ssRes = sum(yt.map((v, i) => (v - yp[i]) ** 2));
  return ssTot === 0 ? 0 : 1 - ssRes / ssTot;
}

export function regressionReport(yt, yp) {
  return { r2: r2(yt, yp), rmse: rmse(yt, yp), mae: mae(yt, yp), mse: mse(yt, yp) };
}

// ---------- classification ----------
export const accuracy = (yt, yp) => yt.filter((v, i) => v === yp[i]).length / yt.length;

/** matrix[actual][predicted], over the given ordered list of labels. */
export function confusionMatrix(yt, yp, labels) {
  const idx = new Map(labels.map((l, i) => [l, i]));
  const m = labels.map(() => labels.map(() => 0));
  yt.forEach((t, i) => {
    const a = idx.get(t);
    const b = idx.get(yp[i]);
    if (a !== undefined && b !== undefined) m[a][b]++;
  });
  return m;
}

export function classificationReport(yt, yp, labels) {
  const cm = confusionMatrix(yt, yp, labels);
  const perClass = labels.map((label, c) => {
    const tp = cm[c][c];
    const fp = sum(cm.map((row) => row[c])) - tp;
    const fn = sum(cm[c]) - tp;
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, precision, recall, f1, support: tp + fn };
  });
  return {
    accuracy: accuracy(yt, yp),
    macroPrecision: mean(perClass.map((c) => c.precision)),
    macroRecall: mean(perClass.map((c) => c.recall)),
    macroF1: mean(perClass.map((c) => c.f1)),
    perClass,
    labels,
    confusionMatrix: cm,
  };
}

/** Primary single-number score used for cross-validation (higher is better). */
export const primaryMetric = (task) => (task === 'classification' ? 'accuracy' : 'r2');
