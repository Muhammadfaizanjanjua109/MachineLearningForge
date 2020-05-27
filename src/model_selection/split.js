import { createRng, shuffle } from '../utils/random.js';

/** Pick elements of `arr` at the given indices. */
export const pick = (arr, idx) => idx.map((i) => arr[i]);

/** Group indices by label (used for stratification). */
function groupByLabel(labels) {
  const groups = new Map();
  labels.forEach((l, i) => {
    const key = String(l);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  });
  return [...groups.values()];
}

/**
 * Train/test split on indices.
 * @param {number} n
 * @param {{testSize?: number, seed?: number, stratifyLabels?: any[]}} opts
 */
export function splitIndices(n, { testSize = 0.2, seed = 42, stratifyLabels } = {}) {
  if (!(testSize > 0 && testSize < 1)) throw new Error('testSize must be between 0 and 1.');
  const rng = createRng(seed);
  const test = [];
  const train = [];
  if (stratifyLabels) {
    for (const group of groupByLabel(stratifyLabels)) {
      const g = shuffle(group, rng);
      const nTest = Math.min(g.length - 1, Math.max(g.length > 1 ? 1 : 0, Math.round(g.length * testSize)));
      test.push(...g.slice(0, nTest));
      train.push(...g.slice(nTest));
    }
    return { train: shuffle(train, rng), test: shuffle(test, rng) };
  }
  const idx = shuffle([...Array(n).keys()], rng);
  const nTest = Math.max(1, Math.round(n * testSize));
  return { test: idx.slice(0, nTest), train: idx.slice(nTest) };
}

/** Convenience wrapper: split X (rows) and y together. */
export function trainTestSplit(X, y, opts = {}) {
  const { train, test } = splitIndices(X.length, opts);
  return { XTrain: pick(X, train), XTest: pick(X, test), yTrain: pick(y, train), yTest: pick(y, test), trainIdx: train, testIdx: test };
}

/** K-fold index generator (stratified when `stratifyLabels` given). */
export function kFoldIndices(n, k = 5, { seed = 42, stratifyLabels } = {}) {
  if (k < 2 || k > n) throw new Error(`k must be between 2 and n (got k=${k}, n=${n}).`);
  const rng = createRng(seed);
  const folds = Array.from({ length: k }, () => []);
  if (stratifyLabels) {
    let c = 0;
    for (const group of groupByLabel(stratifyLabels)) {
      for (const i of shuffle(group, rng)) folds[c++ % k].push(i);
    }
  } else {
    shuffle([...Array(n).keys()], rng).forEach((i, j) => folds[j % k].push(i));
  }
  return folds.map((test, f) => ({
    test,
    train: folds.filter((_, g) => g !== f).flat(),
  }));
}
