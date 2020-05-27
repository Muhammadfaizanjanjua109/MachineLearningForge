import { Model, checkXY } from './base.js';
import { argmax, softmax, zeros } from '../utils/math.js';

/** Gaussian Naive Bayes classifier. */
export class GaussianNaiveBayes extends Model {
  constructor({ varSmoothing = 1e-9 } = {}) {
    super();
    this.varSmoothing = varSmoothing;
    this.nClasses = 0;
    this.logPriors = [];
    this.means = [];
    this.vars = [];
  }

  get task() {
    return 'classification';
  }

  fit(X, y) {
    checkXY(X, y);
    const n = X.length;
    const d = X[0].length;
    this.nClasses = Math.max(Math.max(...y) + 1, 2);
    const counts = zeros(this.nClasses);
    const means = Array.from({ length: this.nClasses }, () => zeros(d));
    const vars = Array.from({ length: this.nClasses }, () => zeros(d));

    X.forEach((row, i) => {
      counts[y[i]]++;
      row.forEach((v, j) => (means[y[i]][j] += v));
    });
    for (let c = 0; c < this.nClasses; c++) if (counts[c]) means[c] = means[c].map((v) => v / counts[c]);
    X.forEach((row, i) => row.forEach((v, j) => (vars[y[i]][j] += (v - means[y[i]][j]) ** 2)));

    let maxVar = 0;
    for (let c = 0; c < this.nClasses; c++) {
      if (!counts[c]) continue;
      vars[c] = vars[c].map((v) => v / counts[c]);
      maxVar = Math.max(maxVar, ...vars[c]);
    }
    const eps = this.varSmoothing * (maxVar || 1);
    this.vars = vars.map((vs) => vs.map((v) => v + eps));
    this.means = means;
    this.logPriors = counts.map((c) => (c ? Math.log(c / n) : -Infinity));
    return this;
  }

  predictProba(X) {
    return X.map((row) => {
      const logp = this.logPriors.map((lp, c) => {
        if (lp === -Infinity) return -Infinity;
        let s = lp;
        for (let j = 0; j < row.length; j++) {
          const v = this.vars[c][j];
          s += -0.5 * Math.log(2 * Math.PI * v) - (row[j] - this.means[c][j]) ** 2 / (2 * v);
        }
        return s;
      });
      return softmax(logp);
    });
  }

  predict(X) {
    return this.predictProba(X).map(argmax);
  }
}
