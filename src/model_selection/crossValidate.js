import { kFoldIndices, pick } from './split.js';
import { accuracy, r2 } from '../metrics/index.js';
import { mean, std } from '../utils/math.js';

/**
 * K-fold cross validation. A FRESH pipeline is built for every fold
 * (preprocessing is re-fitted on each train fold, so there is no leakage).
 *
 * @param {() => Pipeline} makePipeline factory returning an unfitted Pipeline
 */
export function crossValidate(makePipeline, rows, y, { folds = 5, seed = 42, stratify = true } = {}) {
  const task = makePipeline().task;
  const splits = kFoldIndices(rows.length, folds, { seed, stratifyLabels: task === 'classification' && stratify ? y : undefined });
  const scorer = task === 'classification' ? accuracy : r2;

  const scores = splits.map(({ train, test }) => {
    const pipe = makePipeline().fit(pick(rows, train), pick(y, train));
    return scorer(pick(y, test), pipe.predict(pick(rows, test)));
  });
  return { metric: task === 'classification' ? 'accuracy' : 'r2', scores, mean: mean(scores), std: std(scores) };
}
