import { Model, checkXY } from './base.js';
import { softmax, argmax, zeros } from '../utils/math.js';

/** Multinomial logistic regression (softmax) trained with batch gradient descent. Works for 2+ classes. */
export class LogisticRegression extends Model {
  constructor({ learningRate = 0.1, epochs = 500, l2 = 0.0 } = {}) {
    super();
    this.learningRate = learningRate;
    this.epochs = epochs;
    this.l2 = l2;
    this.weights = [];
    this.bias = [];
    this.nClasses = 0;
  }

  get task() {
    return 'classification';
  }

  fit(X, y) {
    checkXY(X, y);
    const n = X.length;
    const d = X[0].length;
    const k = Math.max(...y) + 1;
    this.nClasses = Math.max(k, 2);
    const W = Array.from({ length: this.nClasses }, () => zeros(d));
    const b = zeros(this.nClasses);

    for (let epoch = 0; epoch < this.epochs; epoch++) {
      const gW = Array.from({ length: this.nClasses }, () => zeros(d));
      const gb = zeros(this.nClasses);
      for (let i = 0; i < n; i++) {
        const z = W.map((w, c) => b[c] + w.reduce((s, wj, j) => s + wj * X[i][j], 0));
        const p = softmax(z);
        for (let c = 0; c < this.nClasses; c++) {
          const err = p[c] - (y[i] === c ? 1 : 0);
          gb[c] += err;
          for (let j = 0; j < d; j++) gW[c][j] += err * X[i][j];
        }
      }
      for (let c = 0; c < this.nClasses; c++) {
        b[c] -= (this.learningRate * gb[c]) / n;
        for (let j = 0; j < d; j++) W[c][j] -= this.learningRate * (gW[c][j] / n + this.l2 * W[c][j]);
      }
    }
    this.weights = W;
    this.bias = b;
    return this;
  }

  predictProba(X) {
    return X.map((row) => softmax(this.weights.map((w, c) => this.bias[c] + w.reduce((s, wj, j) => s + wj * row[j], 0))));
  }

  predict(X) {
    return this.predictProba(X).map(argmax);
  }
}
