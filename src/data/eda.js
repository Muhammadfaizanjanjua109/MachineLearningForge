import { mean, std, median, min, max } from '../utils/math.js';

const isMissing = (v) => v === null || v === undefined || v === '' || (typeof v === 'number' && Number.isNaN(v));

/** Per-column summary (type, missing, unique, stats / top values). */
export function describe(rows, columns) {
  return columns.map((name) => {
    const all = rows.map((r) => r[name]);
    const values = all.filter((v) => !isMissing(v));
    const missing = all.length - values.length;
    const base = { name, missing, missingPct: all.length ? +((missing / all.length) * 100).toFixed(1) : 0, unique: new Set(values).size };

    if (values.length && values.every((v) => typeof v === 'number')) {
      return {
        ...base,
        type: 'numeric',
        mean: round(mean(values)),
        std: round(std(values)),
        min: min(values),
        median: round(median(values)),
        max: max(values),
      };
    }
    const counts = new Map();
    for (const v of values) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
    const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5).map(([value, count]) => ({ value, count }));
    return { ...base, type: 'categorical', top };
  });
}

/** Remove exact duplicate rows. Returns { rows, removed }. */
export function dropDuplicates(rows, columns) {
  const seen = new Set();
  const out = [];
  for (const r of rows) {
    const key = JSON.stringify(columns.map((c) => r[c]));
    if (!seen.has(key)) (seen.add(key), out.push(r));
  }
  return { rows: out, removed: rows.length - out.length };
}

/** Pearson correlation of every numeric column with a numeric target. */
export function correlationsWithTarget(rows, columns, target) {
  const out = [];
  for (const c of columns) {
    if (c === target) continue;
    const pairs = rows.filter((r) => typeof r[c] === 'number' && typeof r[target] === 'number');
    if (pairs.length < 3) continue;
    const xs = pairs.map((r) => r[c]);
    const ys = pairs.map((r) => r[target]);
    const mx = mean(xs);
    const my = mean(ys);
    let num = 0, dx = 0, dy = 0;
    for (let i = 0; i < xs.length; i++) {
      num += (xs[i] - mx) * (ys[i] - my);
      dx += (xs[i] - mx) ** 2;
      dy += (ys[i] - my) ** 2;
    }
    if (dx && dy) out.push({ column: c, correlation: round(num / Math.sqrt(dx * dy)) });
  }
  return out.sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation));
}

const round = (v, d = 4) => +v.toFixed(d);
export { isMissing };
