import { Model, checkXY } from './base.js';
import { argmax, mean, zeros } from '../utils/math.js';

/** CART decision tree. Classification uses Gini impurity, regression uses squared error. */
export class DecisionTree extends Model {
  constructor({ task = 'classification', maxDepth = 5, minSamplesSplit = 2, minSamplesLeaf = 1 } = {}) {
    super();
    this._task = task;
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.minSamplesLeaf = minSamplesLeaf;
    this.nClasses = 0;
    this.nFeatures = 0;
    this.root = null;
  }

  get task() {
    return this._task;
  }

  fit(X, y) {
    checkXY(X, y);
    this.nFeatures = X[0].length;
    this.nClasses = this._task === 'classification' ? Math.max(...y) + 1 : 0;
    this.root = this._build(X, y, [...Array(X.length).keys()], 0);
    return this;
  }

  _leaf(y, idx) {
    if (this._task === 'regression') return { leaf: true, value: mean(idx.map((i) => y[i])) };
    const counts = zeros(this.nClasses);
    for (const i of idx) counts[y[i]]++;
    return { leaf: true, value: counts.map((c) => c / idx.length) };
  }

  _build(X, y, idx, depth) {
    const n = idx.length;
    const pure = idx.every((i) => y[i] === y[idx[0]]);
    if (depth >= this.maxDepth || n < this.minSamplesSplit || pure) return this._leaf(y, idx);

    const split = this._bestSplit(X, y, idx);
    if (!split) return this._leaf(y, idx);

    const left = idx.filter((i) => X[i][split.feature] <= split.threshold);
    const right = idx.filter((i) => X[i][split.feature] > split.threshold);
    return {
      feature: split.feature,
      threshold: split.threshold,
      left: this._build(X, y, left, depth + 1),
      right: this._build(X, y, right, depth + 1),
    };
  }

  _bestSplit(X, y, idx) {
    const n = idx.length;
    const isClf = this._task === 'classification';
    let best = null;
    let parentCost;

    if (isClf) {
      const c = zeros(this.nClasses);
      for (const i of idx) c[y[i]]++;
      parentCost = n * gini(c, n);
    } else {
      let s = 0, sq = 0;
      for (const i of idx) (s += y[i]), (sq += y[i] * y[i]);
      parentCost = sq - (s * s) / n;
    }
    let bestCost = parentCost - 1e-12;

    for (let f = 0; f < this.nFeatures; f++) {
      const sorted = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
      const leftC = isClf ? zeros(this.nClasses) : null;
      const rightC = isClf ? zeros(this.nClasses) : null;
      let lS = 0, lSq = 0, tS = 0, tSq = 0;
      if (isClf) for (const i of sorted) rightC[y[i]]++;
      else for (const i of sorted) (tS += y[i]), (tSq += y[i] * y[i]);

      for (let p = 0; p < n - 1; p++) {
        const i = sorted[p];
        if (isClf) (leftC[y[i]]++, rightC[y[i]]--);
        else (lS += y[i]), (lSq += y[i] * y[i]);

        const v = X[i][f];
        const next = X[sorted[p + 1]][f];
        if (v === next) continue;
        const nl = p + 1;
        const nr = n - nl;
        if (nl < this.minSamplesLeaf || nr < this.minSamplesLeaf) continue;

        const cost = isClf
          ? nl * gini(leftC, nl) + nr * gini(rightC, nr)
          : lSq - (lS * lS) / nl + (tSq - lSq - ((tS - lS) * (tS - lS)) / nr);
        if (cost < bestCost) (bestCost = cost), (best = { feature: f, threshold: (v + next) / 2 });
      }
    }
    return best;
  }

  _leafFor(row) {
    let node = this.root;
    while (!node.leaf) node = row[node.feature] <= node.threshold ? node.left : node.right;
    return node.value;
  }

  predictProba(X) {
    return X.map((row) => this._leafFor(row));
  }

  predict(X) {
    return this._task === 'classification' ? X.map((row) => argmax(this._leafFor(row))) : X.map((row) => this._leafFor(row));
  }
}

function gini(counts, n) {
  let s = 0;
  for (const c of counts) s += (c / n) ** 2;
  return 1 - s;
}
