#!/usr/bin/env node
import fs from 'node:fs/promises';
import { parseArgs, list } from './args.js';
import { runExperiment } from '../src/pipeline/experiment.js';
import { formatReport } from '../src/pipeline/reporter.js';

const HELP = `
Train + evaluate a classical ML model on ANY csv/tsv/json file (path or URL).

Usage:
  node cli/train.js --config config/classification.json
  node cli/train.js --data <path|url> --target <column> [options]

Options (CLI flags override the config file):
  --config <file>        JSON config (see config/*.json and src/pipeline/defaults.js)
  --data <path|url>      dataset file
  --target <column>      column to predict
  --task <t>             classification | regression | auto (default auto)
  --model <name>         linear | logistic | knn | tree | naivebayes
  --params '<json>'      model hyper-parameters, e.g. '{"k":7}'
  --features a,b,c       use only these columns
  --drop id,name         ignore these columns
  --scale <s>            standard | minmax | none
  --test-size <0-1>      default 0.2
  --seed <n>             default 42
  --folds <n>            cross-validation folds (0 = off)
  --out <dir>            output folder (default outputs)
  --name <run>           run name
  --no-save              do not write model.json / report.json
`;

const args = parseArgs();
if (args.help || args.h || process.argv.length <= 2) {
  console.log(HELP);
  process.exit(0);
}

try {
  const fileConfig = args.config ? JSON.parse(await fs.readFile(args.config, 'utf8')) : {};
  const cli = {
    name: args.name,
    data: typeof args.data === 'string' ? args.data : undefined,
    target: args.target,
    task: args.task,
    features: list(args.features),
    drop: list(args.drop),
    preprocessing: args.scale ? { scale: args.scale } : undefined,
    split: {
      testSize: args.testSize !== undefined ? Number(args.testSize) : undefined,
      seed: args.seed !== undefined ? Number(args.seed) : undefined,
    },
    model: {
      name: args.model,
      params: args.params ? JSON.parse(args.params) : undefined,
    },
    crossValidation: { folds: args.folds !== undefined ? Number(args.folds) : undefined },
    output: { dir: args.out, save: args.save === false ? false : undefined },
  };

  const { report } = await runExperiment(merge(fileConfig, cli), { log: (m) => console.log(m) });
  console.log(formatReport(report));
} catch (err) {
  console.error(`\nError: ${err.message}`);
  process.exit(1);
}

/** shallow-deep merge that ignores undefined values from the CLI layer */
function merge(base, over) {
  const out = { ...base };
  for (const [k, v] of Object.entries(over)) {
    if (v === undefined) continue;
    if (v && typeof v === 'object' && !Array.isArray(v)) out[k] = merge(base[k] ?? {}, v);
    else out[k] = v;
  }
  return out;
}
