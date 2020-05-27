import fs from 'node:fs/promises';
import path from 'node:path';

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', '?']);
const NUMBER_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;

/**
 * Load a dataset from ANY location:
 *   - relative or absolute file path   (./data/x.csv, D:\\data\\x.csv, /home/me/x.csv)
 *   - http(s) URL
 * Supported formats: .csv .tsv .txt (delimited) and .json (array of objects).
 *
 * @returns {Promise<{columns: string[], rows: object[], source: string}>}
 */
export async function loadData(source, options = {}) {
  if (!source || typeof source !== 'string') throw new Error('loadData: `source` path/URL is required.');

  let text;
  let name = source;
  if (/^https?:\/\//i.test(source)) {
    const res = await fetch(source);
    if (!res.ok) throw new Error(`Failed to download ${source}: HTTP ${res.status}`);
    text = await res.text();
    name = new URL(source).pathname;
  } else {
    const abs = path.resolve(source);
    try {
      text = await fs.readFile(abs, 'utf8');
    } catch (err) {
      throw new Error(`Cannot read data file "${abs}": ${err.message}`);
    }
  }

  const ext = path.extname(name).toLowerCase();
  const dataset = ext === '.json' ? parseJson(text) : parseDelimited(text, options);
  return { ...dataset, source };
}

export function parseJson(text) {
  const parsed = JSON.parse(text.replace(/^\uFEFF/, ''));
  const list = Array.isArray(parsed) ? parsed : parsed.data ?? parsed.rows;
  if (!Array.isArray(list)) throw new Error('JSON must be an array of objects (or {"data": [...]}).');
  const columns = [];
  const seen = new Set();
  for (const r of list) {
    for (const k of Object.keys(r)) if (!seen.has(k)) (seen.add(k), columns.push(k));
  }
  const rows = list.map((r) => {
    const o = {};
    for (const c of columns) o[c] = normalizeCell(r[c]);
    return o;
  });
  return { columns, rows: coerceColumnTypes(rows, columns) };
}

export function parseDelimited(text, { delimiter, header = true, columns: givenColumns } = {}) {
  text = text.replace(/^\uFEFF/, '');
  const delim = delimiter ?? detectDelimiter(text);
  const table = splitRows(text, delim).filter((r) => !(r.length === 1 && r[0].trim() === ''));
  if (!table.length) return { columns: [], rows: [] };

  let columns;
  let body;
  if (header) {
    columns = makeUnique(table[0].map((h, i) => h.trim() || `col_${i}`));
    body = table.slice(1);
  } else {
    columns = givenColumns ?? table[0].map((_, i) => `col_${i}`);
    body = table;
  }

  const rows = body.map((cells) => {
    const o = {};
    columns.forEach((c, i) => (o[c] = parseCell(cells[i])));
    return o;
  });
  return { columns, rows: coerceColumnTypes(rows, columns) };
}

function detectDelimiter(text) {
  const firstLine = text.split(/\r?\n/, 1)[0] ?? '';
  const candidates = [',', ';', '\t', '|'];
  let best = ',';
  let bestCount = -1;
  for (const d of candidates) {
    const n = firstLine.split(d).length - 1;
    if (n > bestCount) (best = d), (bestCount = n);
  }
  return best;
}

/** RFC-4180-ish splitter that supports quoted cells, escaped quotes and newlines in quotes. */
function splitRows(text, delim) {
  const rows = [];
  let row = [];
  let cell = '';
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') (cell += '"'), i++;
        else inQuotes = false;
      } else cell += ch;
    } else if (ch === '"') inQuotes = true;
    else if (ch === delim) (row.push(cell), (cell = ''));
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = '';
    } else cell += ch;
  }
  if (cell !== '' || row.length) (row.push(cell), rows.push(row));
  return rows;
}

function makeUnique(names) {
  const seen = new Map();
  return names.map((n) => {
    const count = seen.get(n) ?? 0;
    seen.set(n, count + 1);
    return count ? `${n}_${count}` : n;
  });
}

function parseCell(raw) {
  if (raw === undefined) return null;
  const t = String(raw).trim();
  if (MISSING_TOKENS.has(t.toLowerCase())) return null;
  if (NUMBER_RE.test(t)) return Number(t);
  return t;
}

function normalizeCell(v) {
  if (v === undefined || v === null) return null;
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'string') return parseCell(v);
  return typeof v === 'boolean' ? String(v) : JSON.stringify(v);
}

/** If a column mixes numbers and text, treat the whole column as text. */
function coerceColumnTypes(rows, columns) {
  for (const c of columns) {
    let hasString = false;
    for (const r of rows) {
      if (typeof r[c] === 'string') {
        hasString = true;
        break;
      }
    }
    if (hasString) {
      for (const r of rows) if (typeof r[c] === 'number') r[c] = String(r[c]);
    }
  }
  return rows;
}
