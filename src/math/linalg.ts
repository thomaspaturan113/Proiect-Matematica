/**
 * Pure TypeScript Linear Algebra Engine
 * Implements:
 *  - Symmetric Jacobi Eigendecomposition
 *  - Thin SVD (via Sirovich–Kirby dual Gram trick for m << n and m >= n)
 *  - Moore–Penrose Pseudoinverse A^+ and verification of all 4 Penrose conditions
 *  - Reconstruction / similarity metrics (PSNR, Frobenius norm, Pearson correlation)
 */

export interface Matrix {
  rows: number;
  cols: number;
  data: Float64Array;
}

export interface SVDResult {
  U: Matrix; // rows x r
  S: Float64Array; // length r, descending >= 0
  V: Matrix; // cols x r
  rank: number;
}

export interface PenroseResiduals {
  c1_AApA_minus_A: number;
  c2_ApAAp_minus_Ap: number;
  c3_AAp_symmetry: number;
  c4_ApA_symmetry: number;
  maxResidual: number;
}

export function createMatrix(rows: number, cols: number, values?: ArrayLike<number>): Matrix {
  const data = new Float64Array(rows * cols);
  if (values) {
    const len = Math.min(values.length, data.length);
    for (let i = 0; i < len; i++) data[i] = values[i];
  }
  return { rows, cols, data };
}

export function getAt(M: Matrix, r: number, c: number): number {
  return M.data[r * M.cols + c];
}

export function setAt(M: Matrix, r: number, c: number, v: number): void {
  M.data[r * M.cols + c] = v;
}

export function transpose(A: Matrix): Matrix {
  const T = createMatrix(A.cols, A.rows);
  for (let r = 0; r < A.rows; r++) {
    const rowOff = r * A.cols;
    for (let c = 0; c < A.cols; c++) {
      T.data[c * A.rows + r] = A.data[rowOff + c];
    }
  }
  return T;
}

export function matMul(A: Matrix, B: Matrix): Matrix {
  if (A.cols !== B.rows) {
    throw new Error(`matMul shape mismatch: (${A.rows}x${A.cols}) * (${B.rows}x${B.cols})`);
  }
  const C = createMatrix(A.rows, B.cols);
  for (let i = 0; i < A.rows; i++) {
    const aRow = i * A.cols;
    const cRow = i * B.cols;
    for (let k = 0; k < A.cols; k++) {
      const aik = A.data[aRow + k];
      if (aik === 0) continue;
      const bRow = k * B.cols;
      for (let j = 0; j < B.cols; j++) {
        C.data[cRow + j] += aik * B.data[bRow + j];
      }
    }
  }
  return C;
}

export function matVecMul(A: Matrix, x: ArrayLike<number>): Float64Array {
  const y = new Float64Array(A.rows);
  for (let r = 0; r < A.rows; r++) {
    let sum = 0;
    const off = r * A.cols;
    for (let c = 0; c < A.cols; c++) {
      sum += A.data[off + c] * x[c];
    }
    y[r] = sum;
  }
  return y;
}

export function matAdd(A: Matrix, B: Matrix, alpha = 1, beta = 1): Matrix {
  const C = createMatrix(A.rows, A.cols);
  for (let i = 0; i < C.data.length; i++) {
    C.data[i] = alpha * A.data[i] + beta * B.data[i];
  }
  return C;
}

export function frobeniusNorm(A: Matrix): number {
  let s = 0;
  for (let i = 0; i < A.data.length; i++) s += A.data[i] * A.data[i];
  return Math.sqrt(s);
}

export function vecNorm(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

export function vecDot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function vecDist(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

export function getColumn(M: Matrix, col: number): Float64Array {
  const v = new Float64Array(M.rows);
  for (let r = 0; r < M.rows; r++) v[r] = M.data[r * M.cols + col];
  return v;
}

export function sliceColumns(M: Matrix, k: number): Matrix {
  const cols = Math.min(k, M.cols);
  const out = createMatrix(M.rows, cols);
  for (let r = 0; r < M.rows; r++) {
    const srcOff = r * M.cols;
    const dstOff = r * cols;
    for (let c = 0; c < cols; c++) {
      out.data[dstOff + c] = M.data[srcOff + c];
    }
  }
  return out;
}

/**
 * Exact Jacobi eigendecomposition for real symmetric n x n matrix.
 * Returns eigenvalues sorted descending and orthonormal eigenvectors as columns of V.
 */
export function jacobiEigen(
  symA: Matrix,
  maxSweeps = 60,
  tol = 1e-12
): { eigenvalues: Float64Array; eigenvectors: Matrix } {
  const n = symA.rows;
  const A = new Float64Array(symA.data);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const val = Math.abs(A[p * n + q]);
        if (val > maxOff) maxOff = val;
      }
    }
    if (maxOff < tol) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) <= tol * 0.1) continue;

        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * n + p];
          const arq = A[r * n + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          A[r * n + p] = nrp;
          A[p * n + r] = nrp;
          A[r * n + q] = nrq;
          A[q * n + r] = nrq;
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((i, j) => A[j * n + j] - A[i * n + i]);

  const eigenvalues = new Float64Array(n);
  const eigenvectors = createMatrix(n, n);
  for (let col = 0; col < n; col++) {
    const src = indices[col];
    eigenvalues[col] = Math.max(0, A[src * n + src]);
    for (let r = 0; r < n; r++) {
      eigenvectors.data[r * n + col] = V[r * n + src];
    }
  }
  return { eigenvalues, eigenvectors };
}

/**
 * Re-orthogonalize columns of a matrix using Modified Gram–Schmidt.
 */
function orthogonalizeFill(target: Matrix, filledCols: number): void {
  const { rows, cols } = target;
  for (let j = filledCols; j < cols; j++) {
    // Deterministic seed basis vector e_k
    let bestNorm = -1;
    let bestVec: Float64Array | null = null;
    for (let trial = 0; trial < rows; trial++) {
      const v = new Float64Array(rows);
      v[(j + trial) % rows] = 1;
      for (let prev = 0; prev < j; prev++) {
        let dot = 0;
        for (let r = 0; r < rows; r++) dot += v[r] * target.data[r * cols + prev];
        for (let r = 0; r < rows; r++) v[r] -= dot * target.data[r * cols + prev];
      }
      const norm = vecNorm(v);
      if (norm > bestNorm) {
        bestNorm = norm;
        bestVec = v;
      }
      if (norm > 0.25) break;
    }
    if (bestVec && bestNorm > 1e-12) {
      for (let r = 0; r < rows; r++) {
        target.data[r * cols + j] = bestVec[r] / bestNorm;
      }
    }
  }
}

/**
 * Thin SVD A = U * diag(S) * V^T using Sirovich–Kirby dual Gram matrix.
 * Automatically picks A*A^T when rows <= cols, or A^T*A when rows > cols.
 */
export function thinSVD(A: Matrix, tol = 1e-10): SVDResult {
  const m = A.rows;
  const n = A.cols;
  const r = Math.min(m, n);

  if (m <= n) {
    // L = A * A^T (m x m)
    const L = matMul(A, transpose(A));
    const { eigenvalues, eigenvectors: U } = jacobiEigen(L);
    const S = new Float64Array(r);
    const V = createMatrix(n, r);
    const maxSig = Math.sqrt(eigenvalues[0] || 0);
    const sigEps = Math.max(tol, maxSig * 1e-10);
    let activeRank = 0;

    for (let k = 0; k < r; k++) {
      const sigma = Math.sqrt(Math.max(0, eigenvalues[k]));
      S[k] = sigma;
      if (sigma > sigEps) {
        // v_k = (A^T u_k) / sigma_k
        for (let j = 0; j < n; j++) {
          let sum = 0;
          for (let i = 0; i < m; i++) {
            sum += A.data[i * n + j] * U.data[i * r + k];
          }
          V.data[j * r + k] = sum / sigma;
        }
        // Re-orthogonalize against previous V columns for high numerical precision
        for (let p = 0; p < activeRank; p++) {
          let dot = 0;
          for (let j = 0; j < n; j++) dot += V.data[j * r + k] * V.data[j * r + p];
          for (let j = 0; j < n; j++) V.data[j * r + k] -= dot * V.data[j * r + p];
        }
        let norm = 0;
        for (let j = 0; j < n; j++) norm += V.data[j * r + k] * V.data[j * r + k];
        norm = Math.sqrt(norm);
        if (norm > 1e-12) {
          for (let j = 0; j < n; j++) V.data[j * r + k] /= norm;
        }
        activeRank++;
      } else {
        S[k] = 0;
      }
    }
    if (activeRank < r) {
      orthogonalizeFill(V, activeRank);
    }
    return { U, S, V, rank: activeRank };
  } else {
    // Dual: SVD(A^T) = V * S * U^T
    const svdT = thinSVD(transpose(A), tol);
    return { U: svdT.V, S: svdT.S, V: svdT.U, rank: svdT.rank };
  }
}

/**
 * Moore–Penrose Pseudoinverse A^+ = V * Sigma^+ * U^T
 */
export function pinv(A: Matrix, tol = 1e-9): { Aplus: Matrix; svd: SVDResult } {
  const svd = thinSVD(A, tol);
  const { U, S, V } = svd;
  const maxSig = S[0] || 0;
  const cutoff = Math.max(tol, maxSig * 1e-10);
  const r = S.length;

  const Aplus = createMatrix(A.cols, A.rows);
  for (let i = 0; i < A.cols; i++) {
    for (let j = 0; j < A.rows; j++) {
      let sum = 0;
      for (let k = 0; k < r; k++) {
        if (S[k] > cutoff) {
          sum += V.data[i * r + k] * (1 / S[k]) * U.data[j * r + k];
        }
      }
      Aplus.data[i * A.rows + j] = sum;
    }
  }
  return { Aplus, svd };
}

/**
 * Explicitly verifies the 4 Penrose axioms for A and A^+.
 */
export function verifyPenroseConditions(A: Matrix, Aplus: Matrix): PenroseResiduals {
  const AAp = matMul(A, Aplus);
  const ApA = matMul(Aplus, A);
  const AApA = matMul(AAp, A);
  const ApAAp = matMul(ApA, Aplus);

  const c1 = frobeniusNorm(matAdd(AApA, A, 1, -1));
  const c2 = frobeniusNorm(matAdd(ApAAp, Aplus, 1, -1));
  const c3 = frobeniusNorm(matAdd(transpose(AAp), AAp, 1, -1));
  const c4 = frobeniusNorm(matAdd(transpose(ApA), ApA, 1, -1));

  return {
    c1_AApA_minus_A: c1,
    c2_ApAAp_minus_Ap: c2,
    c3_AAp_symmetry: c3,
    c4_ApA_symmetry: c4,
    maxResidual: Math.max(c1, c2, c3, c4),
  };
}

export function computePSNR(original: ArrayLike<number>, reconstructed: ArrayLike<number>, maxVal = 1.0): number {
  let mse = 0;
  for (let i = 0; i < original.length; i++) {
    const d = original[i] - reconstructed[i];
    mse += d * d;
  }
  mse /= original.length;
  if (mse < 1e-12) return 99.9;
  return 10 * Math.log10((maxVal * maxVal) / mse);
}

export function computePearsonCorr(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  if (den < 1e-12) return 0;
  return num / den;
}

export function computeRelativeError(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let diff = 0;
  let norm = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    diff += d * d;
    norm += a[i] * a[i];
  }
  if (norm < 1e-12) return 0;
  return Math.sqrt(diff) / Math.sqrt(norm);
}

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
