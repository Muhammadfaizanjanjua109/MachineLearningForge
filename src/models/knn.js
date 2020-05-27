import { Model, checkXY } from './base.js';
import { argmax, mean, zeros } from '../utils/math.js';

/** k-Nearest Neighbours for classification or regression (Euclidean distance). Features should be scaled. */
export class KNN extends Model {
  constructor({ task = 'classification', k = 5, weighted = false } = {}) {
    super();
    this._task = task;
    this.k = k;
    this.weighted = weighted;
    this.X = [];
    this.y = [];
    this.nClasses = 0;
  }

  get task() {
    return this._task;
  }

  fit(X, y) {
    checkXY(X, y);
    this.X = X;
    this.y = y;
    this.nClasses = this._task === 'classification' ? Math.max(...y) + 1 : 0;
    return this;
  }

  _neighbours(row) {
    const k = Math.min(this.k, this.X.length);
    const dists = this.X.map((x, i) => {
      let s = 0;
      for (let j = 0; j < row.length; j++) s += (x[j] - row[j]) ** 2;
      return { i, d: Math.sqrt(s) };
    });
    dists.sort((a, b) => a.d - b.d);
    return dists.slice(0, k);
  }

  _weight(d) {
    return this.weighted ? 1 / (d + 1e-9) : 1;
  }

  predictProba(X) {
    return X.map((row) => {
      const votes = zeros(this.nClasses);
      let total = 0;
      for (const { i, d } of this._neighbours(row)) {
        const w = this._weight(d);
        votes[this.y[i]] += w;
        total += w;
      }
      return votes.map((v) => v / total);
    });
  }

  predict(X) {
    if (this._task === 'classification') return this.predictProba(X).map(argmax);
    return X.map((row) => {
      const nb = this._neighbours(row);
      if (!this.weighted) return mean(nb.map(({ i }) => this.y[i]));
      let num = 0, den = 0;
      for (const { i, d } of nb) (num += this._weight(d) * this.y[i]), (den += this._weight(d));
      return num / den;
    });
  }
}
