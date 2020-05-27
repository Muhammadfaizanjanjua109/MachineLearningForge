/**
 * Base class for all models. Contract (same idea as scikit-learn):
 *   fit(X, y)        X: number[][]   y: number[] (classification: ints 0..k-1)
 *   predict(X)       -> number[]
 *   predictProba(X)  -> number[][]   (classifiers only)
 *
 * To add a new model: extend Model, implement fit/predict, register it in models/index.js.
 * Models keep their state as plain JSON-friendly fields so `toJSON` just works.
 */
export class Model {
  get task() {
    return 'regression';
  }

  fit() {
    throw new Error(`${this.constructor.name}.fit not implemented`);
  }

  predict() {
    throw new Error(`${this.constructor.name}.predict not implemented`);
  }

  predictProba() {
    throw new Error(`${this.constructor.name} does not support predictProba`);
  }

  toJSON() {
    return { type: this.constructor.name, data: { ...this } };
  }
}

export function checkXY(X, y) {
  if (!Array.isArray(X) || !X.length) throw new Error('X must be a non-empty array.');
  if (y && X.length !== y.length) throw new Error(`X has ${X.length} rows but y has ${y.length}.`);
}
