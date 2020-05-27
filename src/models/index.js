import { LinearRegression } from './linearRegression.js';
import { LogisticRegression } from './logisticRegression.js';
import { KNN } from './knn.js';
import { DecisionTree } from './decisionTree.js';
import { GaussianNaiveBayes } from './naiveBayes.js';

/**
 * MODEL REGISTRY - add a new model here and it is instantly available
 * from the CLI / config files (`"model": {"name": "<key>"}`).
 */
export const MODEL_REGISTRY = {
  linear: { class: LinearRegression, tasks: ['regression'] },
  logistic: { class: LogisticRegression, tasks: ['classification'] },
  knn: { class: KNN, tasks: ['classification', 'regression'] },
  tree: { class: DecisionTree, tasks: ['classification', 'regression'] },
  naivebayes: { class: GaussianNaiveBayes, tasks: ['classification'] },
};

const CLASS_BY_NAME = Object.fromEntries(Object.values(MODEL_REGISTRY).map((m) => [m.class.name, m.class]));

export const defaultModelFor = (task) => (task === 'classification' ? 'logistic' : 'linear');

export function createModel(name, task, params = {}) {
  const entry = MODEL_REGISTRY[name];
  if (!entry) throw new Error(`Unknown model "${name}". Available: ${Object.keys(MODEL_REGISTRY).join(', ')}`);
  if (!entry.tasks.includes(task)) {
    const ok = Object.entries(MODEL_REGISTRY).filter(([, m]) => m.tasks.includes(task)).map(([k]) => k);
    throw new Error(`Model "${name}" does not support ${task}. Use one of: ${ok.join(', ')}`);
  }
  return new entry.class({ task, ...params });
}

/** Rebuild a model from `model.toJSON()` output. */
export function modelFromJSON({ type, data }) {
  const Cls = CLASS_BY_NAME[type];
  if (!Cls) throw new Error(`Cannot load unknown model type "${type}".`);
  return Object.assign(Object.create(Cls.prototype), data);
}

export { LinearRegression, LogisticRegression, KNN, DecisionTree, GaussianNaiveBayes };
