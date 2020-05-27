#!/usr/bin/env node
import { parseArgs } from './args.js';
import { loadData } from '../src/data/loader.js';
import { describe, correlationsWithTarget } from '../src/data/eda.js';
import { formatEda } from '../src/pipeline/reporter.js';

const args = parseArgs();
if (args.help || typeof args.data !== 'string') {
  console.log('Usage: node cli/eda.js --data <path|url> [--target <column>]');
  process.exit(args.help ? 0 : 1);
}

try {
  const { rows, columns } = await loadData(args.data);
  console.log(`\n${rows.length} rows x ${columns.length} columns\n`);
  console.log(formatEda(describe(rows, columns)));
  if (typeof args.target === 'string') {
    console.log(`\nCorrelation with "${args.target}":`);
    console.table(correlationsWithTarget(rows, columns, args.target));
  }
} catch (err) {
  console.error(`\nError: ${err.message}`);
  process.exit(1);
}
