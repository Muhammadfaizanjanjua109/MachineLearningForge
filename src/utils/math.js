export const sum = (a) => a.reduce((s, v) => s + v, 0);

export const mean = (a) => (a.length ? sum(a) / a.length : NaN);

export function variance(a) {
  const m = mean(a);
  return a.length ? sum(a.map((v) => (v - m) ** 2)) / a.length : NaN;
}

export const std = (a) => Math.sqrt(variance(a));

export function median(a) {
  if (!a.length) return NaN;
  const s = a.slice().sort((x, y) => x - y);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

export function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

export const max = (a) => a.reduce((m, v) => (v > m ? v : m), -Infinity);
export const min = (a) => a.reduce((m, v) => (v < m ? v : m), Infinity);

/** Numerically stable softmax. */
export function softmax(z) {
  const m = max(z);
  const e = z.map((v) => Math.exp(v - m));
  const s = sum(e);
  return e.map((v) => v / s);
}

export const zeros = (n) => new Array(n).fill(0);

/**
 * Solve A x = b with Gaussian elimination + partial pivoting.
 * A is an n x n array of arrays; b has length n.
 */
export function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) throw new Error('Matrix is singular; try a larger `l2` (ridge) value.');
    [M[col], M[pivot]] = [M[pivot], M[col]];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / M[col][col];
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let j = i + 1; j < n; j++) s -= M[i][j] * x[j];
    x[i] = s / M[i][i];
  }
  return x;
}
