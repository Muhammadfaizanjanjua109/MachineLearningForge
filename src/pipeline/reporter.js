const f = (v, d = 4) => (typeof v === 'number' ? v.toFixed(d) : String(v));

/** Pretty console summary of a report produced by runExperiment. */
export function formatReport(r) {
  const L = [];
  L.push('', '='.repeat(60), ` ${r.name}  (${r.task})`, '='.repeat(60));
  L.push(`Data     : ${r.dataset.source}`);
  L.push(`Rows     : ${r.dataset.usedRows} used of ${r.dataset.rawRows} (missing target: ${r.dataset.droppedMissingTarget}, duplicates: ${r.dataset.removedDuplicates})`);
  L.push(`Target   : ${r.target}${r.classes ? `  classes: ${r.classes.join(', ')}` : ''}`);
  L.push(`Features : ${r.features.length} raw -> ${r.encodedFeatureCount} encoded`);
  for (const d of r.featuresDropped) L.push(`  ! dropped "${d.column}": ${d.reason}`);
  L.push(`Model    : ${r.model.name} ${JSON.stringify(r.model.params)}`);
  L.push(`Split    : ${r.split.train} train / ${r.split.test} test (seed ${r.split.seed})`);

  L.push('', '--- Test metrics ---');
  const t = r.metrics.test;
  if (r.task === 'classification') {
    L.push(`accuracy ${f(t.accuracy)} | macro precision ${f(t.macroPrecision)} | macro recall ${f(t.macroRecall)} | macro F1 ${f(t.macroF1)}`);
    L.push(`baseline (${r.baseline.strategy}): accuracy ${f(r.baseline.accuracy)}`);
    L.push('', 'Per class:');
    for (const c of t.perClass) L.push(`  ${String(c.label).padEnd(14)} P ${f(c.precision, 3)}  R ${f(c.recall, 3)}  F1 ${f(c.f1, 3)}  n=${c.support}`);
    L.push('', 'Confusion matrix (rows = actual, cols = predicted):');
    L.push('  ' + ''.padEnd(14) + t.labels.map((l) => String(l).padStart(8)).join(''));
    t.confusionMatrix.forEach((row, i) => L.push('  ' + String(t.labels[i]).padEnd(14) + row.map((v) => String(v).padStart(8)).join('')));
  } else {
    L.push(`R2 ${f(t.r2)} | RMSE ${f(t.rmse)} | MAE ${f(t.mae)}`);
    L.push(`baseline (${r.baseline.strategy}): RMSE ${f(r.baseline.rmse)}, R2 ${f(r.baseline.r2)}`);
  }
  const tr = r.metrics.train;
  L.push(`(train ${r.task === 'classification' ? 'accuracy ' + f(tr.accuracy) : 'R2 ' + f(tr.r2)} - a big gap vs test means overfitting)`);

  if (r.crossValidation) {
    const cv = r.crossValidation;
    L.push('', `--- ${cv.scores.length}-fold CV (${cv.metric}) ---`, `${f(cv.mean)} +/- ${f(cv.std)}   [${cv.scores.map((s) => f(s, 3)).join(', ')}]`);
  }
  return L.join('\n');
}

export function formatEda(eda) {
  const L = ['column'.padEnd(20) + 'type'.padEnd(13) + 'missing'.padEnd(10) + 'unique'.padEnd(8) + 'details'];
  for (const c of eda) {
    const details =
      c.type === 'numeric'
        ? `mean ${c.mean}  std ${c.std}  min ${c.min}  median ${c.median}  max ${c.max}`
        : c.top.map((t) => `${t.value}(${t.count})`).join(', ');
    L.push(c.name.padEnd(20) + c.type.padEnd(13) + `${c.missing} (${c.missingPct}%)`.padEnd(10) + String(c.unique).padEnd(8) + details);
  }
  return L.join('\n');
}
