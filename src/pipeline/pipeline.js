import { Preprocessor } from '../preprocessing/preprocessor.js';
import { LabelEncoder } from '../preprocessing/labelEncoder.js';
import { createModel, modelFromJSON, defaultModelFor } from '../models/index.js';

/**
 * Pipeline = Preprocessor (+ LabelEncoder for classification) + Model.
 * Works directly on raw rows (objects) so you can save it and later call
 * `predict(newRows)` with the same raw column names - no manual preprocessing.
 */
export class Pipeline {
  constructor({ task, features, preprocessing = {}, model = {} } = {}) {
    if (!['classification', 'regression'].includes(task)) throw new Error('Pipeline: task must be "classification" or "regression".');
    this.task = task;
    this.features = features;
    this.preprocessingOptions = preprocessing;
    this.modelSpec = { name: model.name ?? defaultModelFor(task), params: model.params ?? {} };
    this.preprocessor = null;
    this.labelEncoder = null;
    this.model = null;
  }

  fit(rows, y) {
    this.preprocessor = new Preprocessor(this.preprocessingOptions);
    const X = this.preprocessor.fitTransform(rows, this.features);
    let target = y;
    if (this.task === 'classification') {
      this.labelEncoder = new LabelEncoder().fit(y);
      target = this.labelEncoder.encode(y);
    }
    this.model = createModel(this.modelSpec.name, this.task, this.modelSpec.params);
    this.model.fit(X, target);
    return this;
  }

  _assertFitted() {
    if (!this.model) throw new Error('Pipeline is not fitted.');
  }

  predict(rows) {
    this._assertFitted();
    const pred = this.model.predict(this.preprocessor.transform(rows));
    return this.task === 'classification' ? this.labelEncoder.decode(pred) : pred;
  }

  /** Classification only: array of { label: probability } per row. */
  predictProba(rows) {
    this._assertFitted();
    const classes = this.labelEncoder.classes;
    return this.model.predictProba(this.preprocessor.transform(rows)).map((p) => Object.fromEntries(classes.map((c, i) => [c, p[i] ?? 0])));
  }

  toJSON() {
    this._assertFitted();
    return {
      version: 1,
      task: this.task,
      features: this.features,
      preprocessingOptions: this.preprocessingOptions,
      modelSpec: this.modelSpec,
      preprocessor: this.preprocessor.toJSON(),
      labelEncoder: this.labelEncoder?.toJSON() ?? null,
      model: this.model.toJSON(),
    };
  }

  static fromJSON(json) {
    const p = new Pipeline({ task: json.task, features: json.features, preprocessing: json.preprocessingOptions, model: json.modelSpec });
    p.preprocessor = Preprocessor.fromJSON(json.preprocessor);
    p.labelEncoder = json.labelEncoder ? LabelEncoder.fromJSON(json.labelEncoder) : null;
    p.model = modelFromJSON(json.model);
    return p;
  }
}
