import fs from 'node:fs/promises';
import path from 'node:path';
import { loadData } from '../data/loader.js';
import { describe, dropDuplicates, isMissing } from '../data/eda.js';
import { splitIndices, pick } from '../model_selection/split.js';
import { crossValidate } from '../model_selection/crossValidate.js';
import { classificationReport, regressionReport, accuracy, rmse, r2 } from '../metrics/index.js';
import { Pipeline } from './pipeline.js';
import { DEFAULT_CONFIG, mergeConfig } from './defaults.js';
import { mean } from '../utils/math.js';

/** numeric target with many distinct values -> regression, otherwise classification. */
export function detectTask(y) {
  if (!y.every((v) => typeof v === 'number')) return 'classification';
  const unique = new Set(y).size;
  return unique > 20 && unique > y.length * 0.05 ? 'regression' : 'classification';
}

/**
 * The whole classical-ML workflow in one call:
 *  load -> clean -> EDA -> split -> preprocess -> train -> evaluate -> cross-validate -> save
 */
export async function runExperiment(userConfig, { log = () => {} } = {}) {
  const cfg = mergeConfig(DEFAULT_CONFIG, userConfig);
  if (!cfg.data) throw new Error('Config error: `data` (path or URL to dataset) is required.');
  if (!cfg.target) throw new Error('Config error: `target` (column to predict) is required.');

  // 1. LOAD
  log(`[1/8] Loading data from ${cfg.data}`);
  const dataset = await loadData(cfg.data, { delimiter: cfg.delimiter ?? undefined });
  if (!dataset.columns.includes(cfg.target)) {
    throw new Error(`Target column "${cfg.target}" not found. Columns: ${dataset.columns.join(', ')}`);
  }
  let rows = dataset.rows;
  const rawRowCount = rows.length;

  // 2. CLEAN
  log('[2/8] Cleaning');
  rows = rows.filter((r) => !isMissing(r[cfg.target]));
  const droppedMissingTarget = rawRowCount - rows.length;
  let removedDuplicates = 0;
  if (cfg.cleaning.dropDuplicates) {
    const res = dropDuplicates(rows, dataset.columns);
    rows = res.rows;
    removedDuplicates = res.removed;
  }
  if (rows.length < 10) throw new Error(`Only ${rows.length} usable rows - need at least 10.`);

  // 3. FEATURES + TASK
  const features = (cfg.features ?? dataset.columns).filter((c) => c !== cfg.target && !cfg.drop.includes(c));
  const missingCols = features.filter((c) => !dataset.columns.includes(c));
  if (missingCols.length) throw new Error(`Unknown feature column(s): ${missingCols.join(', ')}`);
  if (!features.length) throw new Error('No feature columns left to train on.');

  const y = rows.map((r) => r[cfg.target]);
  const task = cfg.task === 'auto' ? detectTask(y) : cfg.task;
  log(`[3/8] Task: ${task} | features: ${features.length} | rows: ${rows.length}`);

  // 4. EDA
  log('[4/8] Summarising data');
  const eda = describe(rows, [...features, cfg.target]);

  // 5. SPLIT (before any preprocessing -> no leakage)
  const { train, test } = splitIndices(rows.length, {
    testSize: cfg.split.testSize,
    seed: cfg.split.seed,
    stratifyLabels: task === 'classification' && cfg.split.stratify ? y : undefined,
  });
  const trainRows = pick(rows, train), testRows = pick(rows, test);
  const yTrain = pick(y, train), yTest = pick(y, test);
  log(`[5/8] Split: ${train.length} train / ${test.length} test`);

  // 6. TRAIN
  const makePipeline = () => new Pipeline({ task, features, preprocessing: cfg.preprocessing, model: cfg.model });
  const pipeline = makePipeline();
  log(`[6/8] Training model "${pipeline.modelSpec.name}"`);
  pipeline.fit(trainRows, yTrain);

  // 7. EVALUATE
  log('[7/8] Evaluating');
  const evaluate = (pipe, r, t) => {
    const pred = pipe.predict(r);
    return task === 'classification' ? classificationReport(t, pred, pipe.labelEncoder.classes) : regressionReport(t, pred);
  };
  const metrics = { train: evaluate(pipeline, trainRows, yTrain), test: evaluate(pipeline, testRows, yTest) };
  const baseline = computeBaseline(task, yTrain, yTest);

  // 8. CROSS-VALIDATE
  let cv = null;
  if (cfg.crossValidation.folds >= 2 && rows.length >= cfg.crossValidation.folds) {
    log(`[8/8] ${cfg.crossValidation.folds}-fold cross-validation`);
    cv = crossValidate(makePipeline, rows, y, { folds: cfg.crossValidation.folds, seed: cfg.split.seed, stratify: cfg.split.stratify });
  }

  const name = cfg.name ?? (path.basename(cfg.data.split(/[?#]/)[0].replace(/\\/g, '/')).replace(/\.[^.]+$/, '') || 'run');
  const report = {
    name,
    createdAt: new Date().toISOString(),
    dataset: { source: cfg.data, rawRows: rawRowCount, usedRows: rows.length, droppedMissingTarget, removedDuplicates },
    task,
    target: cfg.target,
    features,
    featuresDropped: pipeline.preprocessor.dropped,
    encodedFeatureCount: pipeline.preprocessor.featureNames.length,
    classes: pipeline.labelEncoder?.classes ?? null,
    model: pipeline.modelSpec,
    split: { train: train.length, test: test.length, ...cfg.split },
    baseline,
    metrics,
    crossValidation: cv,
    eda,
  };

  let savedTo = null;
  if (cfg.output.save) {
    savedTo = path.resolve(cfg.output.dir, name);
    await savePipeline(pipeline, savedTo, report);
    log(`Saved model + report to ${savedTo}`);
  }
  return { config: cfg, report, pipeline, savedTo };
}

function computeBaseline(task, yTrain, yTest) {
  if (task === 'classification') {
    const counts = new Map();
    for (const v of yTrain) counts.set(v, (counts.get(v) ?? 0) + 1);
    const majority = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
    return { strategy: `always predict "${majority}"`, accuracy: accuracy(yTest, yTest.map(() => majority)) };
  }
  const m = mean(yTrain);
  const pred = yTest.map(() => m);
  return { strategy: 'always predict the training mean', rmse: rmse(yTest, pred), r2: r2(yTest, pred) };
}

export async function savePipeline(pipeline, dir, report) {
  await fs.mkdir(dir, { recursive: true });
  await fs.writeFile(path.join(dir, 'model.json'), JSON.stringify(pipeline.toJSON()));
  if (report) await fs.writeFile(path.join(dir, 'report.json'), JSON.stringify(report, null, 2));
}

/** Load a saved pipeline from a run folder or directly from a model.json path. */
export async function loadPipeline(location) {
  const file = location.endsWith('.json') ? location : path.join(location, 'model.json');
  return Pipeline.fromJSON(JSON.parse(await fs.readFile(path.resolve(file), 'utf8')));
}
