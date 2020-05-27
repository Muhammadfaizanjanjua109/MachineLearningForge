import { mean, std, median, min, max } from '../utils/math.js';
import { isMissing } from '../data/eda.js';

/**
 * Turns raw rows (objects) into a numeric feature matrix.
 *  - numeric columns : missing -> mean/median/zero, then standard / minmax / no scaling
 *  - text columns    : missing -> most frequent, then one-hot encoding
 *  - high-cardinality text columns (ids, names...) are dropped automatically
 *
 * Fit on TRAIN data only, then reuse `transform` for test / new data (no leakage).
 * All state is plain JSON so it can be saved with the model.
 */
export class Preprocessor {
  constructor({ numericImpute = 'mean', scale = 'standard', maxCategories = 20 } = {}) {
    this.options = { numericImpute, scale, maxCategories };
    this.specs = [];
    this.dropped = [];
    this.featureNames = [];
  }

  fit(rows, columns) {
    const { numericImpute, scale, maxCategories } = this.options;
    this.specs = [];
    this.dropped = [];

    for (const name of columns) {
      const values = rows.map((r) => r[name]).filter((v) => !isMissing(v));
      if (!values.length) {
        this.dropped.push({ column: name, reason: 'all values missing' });
        continue;
      }
      if (values.every((v) => typeof v === 'number')) {
        const fill = numericImpute === 'median' ? median(values) : numericImpute === 'zero' ? 0 : mean(values);
        const spec = { name, type: 'numeric', fill, center: 0, scale: 1 };
        if (scale === 'standard') (spec.center = mean(values)), (spec.scale = std(values) || 1);
        else if (scale === 'minmax') (spec.center = min(values)), (spec.scale = max(values) - min(values) || 1);
        this.specs.push(spec);
      } else {
        const counts = new Map();
        for (const v of values) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
        if (counts.size > maxCategories) {
          this.dropped.push({ column: name, reason: `too many categories (${counts.size} > ${maxCategories})` });
          continue;
        }
        const categories = [...counts.keys()].sort();
        const fill = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
        this.specs.push({ name, type: 'categorical', categories, fill });
      }
    }

    this.featureNames = this.specs.flatMap((s) => (s.type === 'numeric' ? [s.name] : s.categories.map((c) => `${s.name}=${c}`)));
    if (!this.featureNames.length) throw new Error('No usable feature columns after preprocessing.');
    return this;
  }

  transform(rows) {
    if (!this.specs.length) throw new Error('Preprocessor is not fitted.');
    return rows.map((row) => {
      const out = [];
      for (const s of this.specs) {
        let v = row[s.name];
        if (s.type === 'numeric') {
          if (isMissing(v) || typeof v !== 'number') v = s.fill;
          out.push((v - s.center) / s.scale);
        } else {
          const cat = isMissing(v) ? s.fill : String(v);
          for (const c of s.categories) out.push(c === cat ? 1 : 0); // unseen category -> all zeros
        }
      }
      return out;
    });
  }

  fitTransform(rows, columns) {
    return this.fit(rows, columns).transform(rows);
  }

  toJSON() {
    return { options: this.options, specs: this.specs, dropped: this.dropped, featureNames: this.featureNames };
  }

  static fromJSON(json) {
    const p = new Preprocessor(json.options);
    p.specs = json.specs;
    p.dropped = json.dropped;
    p.featureNames = json.featureNames;
    return p;
  }
}
