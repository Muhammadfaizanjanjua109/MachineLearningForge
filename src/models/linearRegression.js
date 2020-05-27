import { Model, checkXY } from './base.js';
import { solveLinearSystem } from '../utils/math.js';

/** Ordinary least squares / Ridge regression via the normal equation. `l2 = 0` is plain OLS. */
export class LinearRegression extends Model {
  constructor({ l2 = 1e-6 } = {}) {
    super();
    this.l2 = l2;
    this.weights = [];
    this.bias = 0;
  }

  fit(X, y) {
    checkXY(X, y);
    const n = X.length;
    const d = X[0].length;
    const size = d + 1; // last column = bias
    const A = Array.from({ length: size }, () => new Array(size).fill(0));
    const b = new Array(size).fill(0);

    for (let i = 0; i < n; i++) {
      const row = X[i];
      for (let p = 0; p < size; p++) {
        const xp = p < d ? row[p] : 1;
        b[p] += xp * y[i];
        for (let q = p; q < size; q++) A[p][q] += xp * (q < d ? row[q] : 1);
      }
    }
    for (let p = 0; p < size; p++) for (let q = 0; q < p; q++) A[p][q] = A[q][p];
    for (let p = 0; p < d; p++) A[p][p] += this.l2; // bias is not penalised

    const w = solveLinearSystem(A, b);
    this.weights = w.slice(0, d);
    this.bias = w[d];
    return this;
  }

  predict(X) {
    return X.map((row) => this.bias + row.reduce((s, v, j) => s + v * this.weights[j], 0));
  }
}
