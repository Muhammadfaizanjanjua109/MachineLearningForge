#!/usr/bin/env node
import fs from 'node:fs/promises';
import path from 'node:path';
import { parseArgs } from './args.js';
import { loadData } from '../src/data/loader.js';
import { loadPipeline } from '../src/pipeline/experiment.js';

const HELP = `
Predict with a saved model.

Usage:
  node cli/predict.js --model outputs/<run> --data <path|url> [--out predictions.csv] [--proba]

  --model   run folder (or a model.json file) created by cli/train.js
  --data    new data with the same feature columns (target column not needed)
  --out     write predictions to this CSV (default: print first 20 rows)
  --proba   classification: also output class probabilities
`;

const args = parseArgs();
if (args.help || !args.model || !args.data) {
  console.log(HELP);
  process.exit(args.help ? 0 : 1);
}

try {
  const pipeline = await loadPipeline(args.model);
  const { rows, columns } = await loadData(args.data);
  const missing = pipeline.features.filter((f) => !columns.includes(f));
  if (missing.length) console.warn(`Warning: columns missing in new data (imputed): ${missing.join(', ')}`);

  const preds = pipeline.predict(rows);
  const probas = args.proba && pipeline.task === 'classification' ? pipeline.predictProba(rows) : null;
  const outRows = rows.map((r, i) => {
    const o = { ...r, prediction: preds[i] };
    if (probas) for (const [k, v] of Object.entries(probas[i])) o[`proba_${k}`] = +v.toFixed(4);
    return o;
  });

  if (args.out) {
    await fs.mkdir(path.dirname(path.resolve(args.out)), { recursive: true });
    await fs.writeFile(args.out, toCsv(outRows));
    console.log(`Wrote ${outRows.length} predictions to ${args.out}`);
  } else {
    console.table(outRows.slice(0, 20));
    if (outRows.length > 20) console.log(`... ${outRows.length - 20} more rows (use --out to save all)`);
  }
} catch (err) {
  console.error(`\nError: ${err.message}`);
  process.exit(1);
}

function toCsv(rows) {
  const cols = Object.keys(rows[0] ?? {});
  const esc = (v) => {
    const s = v === null || v === undefined ? '' : String(v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n') + '\n';
}
