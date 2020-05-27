import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {
  parseDelimited, loadData, Preprocessor, splitIndices, kFoldIndices, createModel, Pipeline, modelFromJSON,
  accuracy, r2, confusionMatrix, runExperiment, loadPipeline, MODEL_REGISTRY, createRng, randn,
} from '../src/index.js';

// ---------- helpers ----------
const rng = createRng(1);
function blobs(n = 200) {
  const rows = [], y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2 ? 'b' : 'a';
    const off = c === 'a' ? -2 : 2;
    rows.push({ x1: off + randn(rng) * 0.7, x2: off + randn(rng) * 0.7, color: i % 3 === 0 ? 'red' : 'blue' });
    y.push(c);
  }
  return { rows, y };
}
function line(n = 100) {
  const rows = [], y = [];
  for (let i = 0; i < n; i++) {
    const x = rng() * 10;
    rows.push({ x });
    y.push(3 * x + 5 + randn(rng) * 0.1);
  }
  return { rows, y };
}

// ---------- data ----------
test('CSV parser: quotes, missing tokens, numbers, BOM, CRLF', () => {
  const { columns, rows } = parseDelimited('﻿a,b,c\r\n1,"x, y",NA\r\n2.5,"he said ""hi""",\r\n');
  assert.deepEqual(columns, ['a', 'b', 'c']);
  assert.deepEqual(rows[0], { a: 1, b: 'x, y', c: null });
  assert.equal(rows[1].a, 2.5);
  assert.equal(rows[1].b, 'he said "hi"');
});

test('CSV parser: auto-detects ; and tab delimiters', () => {
  assert.deepEqual(parseDelimited('a;b\n1;2').rows[0], { a: 1, b: 2 });
  assert.deepEqual(parseDelimited('a\tb\n1\t2').rows[0], { a: 1, b: 2 });
});

test('loadData reads from an arbitrary absolute path (csv + json)', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ml-'));
  await fs.writeFile(path.join(dir, 'd.csv'), 'a,b\n1,x\n2,y\n');
  await fs.writeFile(path.join(dir, 'd.json'), JSON.stringify([{ a: 1, b: 'x' }, { a: 2 }]));
  const csv = await loadData(path.join(dir, 'd.csv'));
  const json = await loadData(path.join(dir, 'd.json'));
  assert.equal(csv.rows.length, 2);
  assert.equal(json.rows[1].b, null);
  await assert.rejects(loadData(path.join(dir, 'nope.csv')), /Cannot read data file/);
});

// ---------- preprocessing ----------
test('Preprocessor: impute, scale, one-hot, unseen category, drop high-cardinality', () => {
  const rows = [
    { n: 1, c: 'a', id: 'u1' }, { n: 3, c: 'b', id: 'u2' }, { n: null, c: 'a', id: 'u3' }, { n: 5, c: null, id: 'u4' },
  ];
  const p = new Preprocessor({ maxCategories: 3 });
  const X = p.fitTransform(rows, ['n', 'c', 'id']);
  assert.deepEqual(p.featureNames, ['n', 'c=a', 'c=b']);
  assert.equal(p.dropped[0].column, 'id');
  assert.ok(Math.abs(X.reduce((s, r) => s + r[0], 0)) < 1e-9, 'standardised column has mean 0 (missing imputed with mean)');
  assert.deepEqual(X[3].slice(1), [1, 0], 'missing category -> most frequent');
  assert.deepEqual(p.transform([{ n: 3, c: 'zzz' }])[0].slice(1), [0, 0]);
  const restored = Preprocessor.fromJSON(JSON.parse(JSON.stringify(p.toJSON())));
  assert.deepEqual(restored.transform(rows), X);
});

// ---------- splitting ----------
test('splitIndices: reproducible, disjoint, stratified', () => {
  const labels = Array.from({ length: 100 }, (_, i) => (i < 80 ? 'a' : 'b'));
  const s1 = splitIndices(100, { testSize: 0.2, seed: 3, stratifyLabels: labels });
  const s2 = splitIndices(100, { testSize: 0.2, seed: 3, stratifyLabels: labels });
  assert.deepEqual(s1, s2);
  assert.equal(new Set([...s1.train, ...s1.test]).size, 100);
  assert.equal(s1.test.filter((i) => labels[i] === 'b').length, 4);
});

test('kFoldIndices: every sample is tested exactly once', () => {
  const folds = kFoldIndices(23, 5, { seed: 1 });
  const seen = folds.flatMap((f) => f.test).sort((a, b) => a - b);
  assert.deepEqual(seen, [...Array(23).keys()]);
  for (const f of folds) assert.equal(f.train.length + f.test.length, 23);
});

// ---------- models ----------
for (const name of Object.keys(MODEL_REGISTRY)) {
  for (const task of MODEL_REGISTRY[name].tasks) {
    test(`model ${name} (${task}) learns and survives JSON round-trip`, () => {
      const { rows, y } = task === 'classification' ? blobs() : line();
      const feats = task === 'classification' ? ['x1', 'x2', 'color'] : ['x'];
      const pipe = new Pipeline({ task, features: feats, model: { name } }).fit(rows, y);
      const pred = pipe.predict(rows);
      if (task === 'classification') assert.ok(accuracy(y, pred) > 0.95, `accuracy ${accuracy(y, pred)}`);
      else assert.ok(r2(y, pred) > 0.9, `r2 ${r2(y, pred)}`);

      const restored = Pipeline.fromJSON(JSON.parse(JSON.stringify(pipe.toJSON())));
      assert.deepEqual(restored.predict(rows), pred);
    });
  }
}

test('createModel rejects wrong task / unknown model', () => {
  assert.throws(() => createModel('linear', 'classification'), /does not support/);
  assert.throws(() => createModel('banana', 'regression'), /Unknown model/);
});

test('modelFromJSON restores prediction behaviour', () => {
  const m = createModel('tree', 'classification').fit([[0], [1], [2], [3]], [0, 0, 1, 1]);
  assert.deepEqual(modelFromJSON(JSON.parse(JSON.stringify(m.toJSON()))).predict([[0.5], [2.5]]), [0, 1]);
});

// ---------- metrics ----------
test('confusionMatrix / accuracy', () => {
  assert.deepEqual(confusionMatrix(['a', 'a', 'b'], ['a', 'b', 'b'], ['a', 'b']), [[1, 1], [0, 1]]);
  assert.equal(accuracy([1, 1, 0, 0], [1, 0, 0, 0]), 0.75);
});

// ---------- end-to-end ----------
test('runExperiment end-to-end on a csv from a temp path, then reload + predict', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ml-e2e-'));
  const { rows, y } = blobs(150);
  const csv = ['x1,x2,color,label', ...rows.map((r, i) => `${r.x1},${r.x2},${r.color},${y[i]}`)].join('\n');
  const dataPath = path.join(dir, 'blobs.csv');
  await fs.writeFile(dataPath, csv);

  const { report, savedTo } = await runExperiment({ data: dataPath, target: 'label', model: { name: 'knn' }, output: { dir } });
  assert.equal(report.task, 'classification');
  assert.ok(report.metrics.test.accuracy > 0.9);
  assert.ok(report.crossValidation.mean > 0.9);

  const pipe = await loadPipeline(savedTo);
  assert.deepEqual(pipe.predict([{ x1: -2, x2: -2, color: 'red' }, { x1: 2, x2: 2, color: 'blue' }]), ['a', 'b']);
  assert.ok(Math.abs(Object.values(pipe.predictProba([{ x1: 0, x2: 0, color: 'red' }])[0]).reduce((s, v) => s + v, 0) - 1) < 1e-9);
});

test('runExperiment gives clear errors', async () => {
  await assert.rejects(runExperiment({ target: 'y' }), /`data`/);
  await assert.rejects(runExperiment({ data: 'data/sample/churn.csv', target: 'nope' }), /not found/);
});
