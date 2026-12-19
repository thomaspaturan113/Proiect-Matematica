/**
 * Four Mathematical Signal Separation Methods from Course 9 (Slides 34–41)
 * Applied to observed prostate MRI slice A = I + H + E:
 *  1. SVD Mode Partitioning
 *  2. Robust PCA via Inexact Augmented Lagrange Multipliers (IALM): min ||L||_* + lambda ||S||_1
 *  3. Multiparametric Tensor HOSVD (mode-3 unfolding across T2, DWI, ADC, DCE)
 *  4. Non-Negative Matrix Factorization (NMF) via Lee–Seung multiplicative updates
 */

import {
  Matrix,
  computeRelativeError,
  createMatrix,
  frobeniusNorm,
  thinSVD,
} from './linalg';
import { IMG_SIZE, MriSequence, NUM_PIXELS } from './syntheticMri';

export interface SvdSeparationResult {
  dominant: Float64Array; // Rank <= r0 (structural benign/anatomy)
  residual: Float64Array; // Modes > r0 (inflammatory / focal / noise)
  singularValues: Float64Array;
  energyRetained: number; // 0..1
  relativeError: number;
}

export function separateSVD(image: Float64Array, splitRank: number): SvdSeparationResult {
  const A = createMatrix(IMG_SIZE, IMG_SIZE, image);
  const svd = thinSVD(A);
  const { U, S, V } = svd;
  const r = S.length;
  const k = Math.max(1, Math.min(splitRank, r));

  const dominant = new Float64Array(NUM_PIXELS);
  const residual = new Float64Array(NUM_PIXELS);

  let totalE = 0;
  let keptE = 0;
  for (let i = 0; i < r; i++) {
    totalE += S[i] * S[i];
    if (i < k) keptE += S[i] * S[i];
  }

  for (let row = 0; row < IMG_SIZE; row++) {
    for (let col = 0; col < IMG_SIZE; col++) {
      let dSum = 0;
      let rSum = 0;
      for (let m = 0; m < r; m++) {
        const contrib = U.data[row * r + m] * S[m] * V.data[col * r + m];
        if (m < k) dSum += contrib;
        else rSum += contrib;
      }
      const idx = row * IMG_SIZE + col;
      dominant[idx] = dSum;
      residual[idx] = rSum;
    }
  }

  return {
    dominant,
    residual,
    singularValues: S,
    energyRetained: totalE > 0 ? keptE / totalE : 0,
    relativeError: computeRelativeError(image, dominant),
  };
}

export interface RpcaResult {
  lowRank: Float64Array; // L (benign background anatomy)
  sparse: Float64Array; // S (localized anomaly: lesion / inflammation)
  sparseAbs: Float64Array; // |S| for visualization
  iterations: number;
  residualRatio: number; // ||A - L - S||_F / ||A||_F
  effectiveRankL: number;
  sparseRatio: number; // fraction of entries with |S| > 0.015
}

/**
 * Robust PCA solved via IALM:
 *   min_{L,S} ||L||_* + lambda ||S||_1   s.t.  A = L + S
 */
export function separateRobustPCA(
  image: Float64Array,
  lambdaScale = 1.0,
  maxIter = 45,
  tol = 1e-4
): RpcaResult {
  const n = IMG_SIZE;
  const A = createMatrix(n, n, image);
  const normA = frobeniusNorm(A) || 1;
  const lam = lambdaScale / Math.sqrt(n);

  let L = createMatrix(n, n);
  let S = createMatrix(n, n);

  // Dual variable initialization Y = A / max(||A||_2, ||A||_inf / lam)
  const svdA = thinSVD(A);
  const normTwo = svdA.S[0] || 1;
  let normInf = 0;
  for (let i = 0; i < A.data.length; i++) {
    const v = Math.abs(A.data[i]) / lam;
    if (v > normInf) normInf = v;
  }
  const dualNorm = Math.max(normTwo, normInf, 1e-12);

  const Y = createMatrix(n, n);
  for (let i = 0; i < Y.data.length; i++) Y.data[i] = A.data[i] / dualNorm;

  let mu = 1.25 / normTwo;
  const rho = 1.5;
  let residualRatio = 1;
  let iter = 0;
  let effectiveRankL = 0;

  const temp = createMatrix(n, n);

  for (iter = 1; iter <= maxIter; iter++) {
    const invMu = 1 / mu;

    // 1. Update L via Singular Value Thresholding (SVT)
    for (let i = 0; i < NUM_PIXELS; i++) {
      temp.data[i] = A.data[i] - S.data[i] + invMu * Y.data[i];
    }
    const svd = thinSVD(temp);
    const { U, S: sig, V } = svd;
    const r = sig.length;
    effectiveRankL = 0;
    const sigThr = new Float64Array(r);
    for (let k = 0; k < r; k++) {
      const val = Math.max(sig[k] - invMu, 0);
      sigThr[k] = val;
      if (val > 1e-6) effectiveRankL++;
    }
    const nextL = createMatrix(n, n);
    for (let row = 0; row < n; row++) {
      for (let col = 0; col < n; col++) {
        let sum = 0;
        for (let k = 0; k < r; k++) {
          if (sigThr[k] > 0) {
            sum += U.data[row * r + k] * sigThr[k] * V.data[col * r + k];
          }
        }
        nextL.data[row * n + col] = sum;
      }
    }
    L = nextL;

    // 2. Update S via Soft Thresholding
    const tau = lam * invMu;
    const nextS = createMatrix(n, n);
    for (let i = 0; i < NUM_PIXELS; i++) {
      const v = A.data[i] - L.data[i] + invMu * Y.data[i];
      if (v > tau) nextS.data[i] = v - tau;
      else if (v < -tau) nextS.data[i] = v + tau;
      else nextS.data[i] = 0;
    }
    S = nextS;

    // 3. Dual update Y <- Y + mu * (A - L - S)
    let errSq = 0;
    for (let i = 0; i < NUM_PIXELS; i++) {
      const e = A.data[i] - L.data[i] - S.data[i];
      Y.data[i] += mu * e;
      errSq += e * e;
    }
    residualRatio = Math.sqrt(errSq) / normA;
    if (residualRatio < tol) break;
    mu = Math.min(mu * rho, 1e6);
  }

  const sparseAbs = new Float64Array(NUM_PIXELS);
  let nonZeroCount = 0;
  for (let i = 0; i < NUM_PIXELS; i++) {
    const a = Math.abs(S.data[i]);
    sparseAbs[i] = a;
    if (a > 0.015) nonZeroCount++;
  }

  return {
    lowRank: L.data,
    sparse: S.data,
    sparseAbs,
    iterations: iter,
    residualRatio,
    effectiveRankL,
    sparseRatio: nonZeroCount / NUM_PIXELS,
  };
}

export interface NmfResult {
  components: Float64Array[]; // length = rank, each 1024
  reconstruction: Float64Array;
  relativeError: number;
  minW: number;
  minH: number;
}

/**
 * Non-Negative Matrix Factorization A ≈ W H (W >= 0, H >= 0)
 * Lee–Seung Euclidean multiplicative updates (deterministic initialization).
 */
export function separateNMF(image: Float64Array, rank = 3, maxIter = 90): NmfResult {
  const n = IMG_SIZE;
  const r = Math.max(2, Math.min(rank, 5));
  const V = new Float64Array(NUM_PIXELS);
  for (let i = 0; i < NUM_PIXELS; i++) V[i] = Math.max(0, image[i]);

  // Deterministic initialization using smooth trigonometric positive seeds
  const W = new Float64Array(n * r);
  const H = new Float64Array(r * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < r; k++) {
      W[i * r + k] = 0.2 + 0.7 * Math.abs(Math.sin((i + 1) * (k + 1.37) * 0.43));
      H[k * n + i] = 0.2 + 0.7 * Math.abs(Math.cos((i + 2) * (k + 1.19) * 0.39));
    }
  }

  const eps = 1e-9;

  for (let iter = 0; iter < maxIter; iter++) {
    // Update H: H *= (W^T V) / (W^T W H + eps)
    const WtV = new Float64Array(r * n);
    const WtW = new Float64Array(r * r);
    for (let a = 0; a < r; a++) {
      for (let b = 0; b < r; b++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += W[i * r + a] * W[i * r + b];
        WtW[a * r + b] = s;
      }
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let i = 0; i < n; i++) s += W[i * r + a] * V[i * n + j];
        WtV[a * n + j] = s;
      }
    }
    for (let a = 0; a < r; a++) {
      for (let j = 0; j < n; j++) {
        let denom = eps;
        for (let b = 0; b < r; b++) denom += WtW[a * r + b] * H[b * n + j];
        H[a * n + j] *= WtV[a * n + j] / denom;
      }
    }

    // Update W: W *= (V H^T) / (W H H^T + eps)
    const VHt = new Float64Array(n * r);
    const HHt = new Float64Array(r * r);
    for (let a = 0; a < r; a++) {
      for (let b = 0; b < r; b++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += H[a * n + j] * H[b * n + j];
        HHt[a * r + b] = s;
      }
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += V[i * n + j] * H[a * n + j];
        VHt[i * r + a] = s;
      }
    }
    for (let i = 0; i < n; i++) {
      for (let a = 0; a < r; a++) {
        let denom = eps;
        for (let b = 0; b < r; b++) denom += W[i * r + b] * HHt[b * r + a];
        W[i * r + a] *= VHt[i * r + a] / denom;
      }
    }
  }

  const components: Float64Array[] = [];
  const reconstruction = new Float64Array(NUM_PIXELS);
  for (let k = 0; k < r; k++) {
    const comp = new Float64Array(NUM_PIXELS);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const val = W[i * r + k] * H[k * n + j];
        comp[i * n + j] = val;
        reconstruction[i * n + j] += val;
      }
    }
    components.push(comp);
  }

  let minW = Infinity;
  let minH = Infinity;
  for (let i = 0; i < W.length; i++) if (W[i] < minW) minW = W[i];
  for (let i = 0; i < H.length; i++) if (H[i] < minH) minH = H[i];

  return {
    components,
    reconstruction,
    relativeError: computeRelativeError(V, reconstruction),
    minW,
    minH,
  };
}

export interface HosvdResult {
  mode3SingularValues: Float64Array; // length 4
  mode3Evr: Float64Array;
  modalityWeights: Matrix; // 4 x 4 (U from mode-3 unfolding)
  modeMaps: Float64Array[]; // 4 spatial score maps (1024 each)
  sequenceOrder: MriSequence[];
}

/**
 * Mode-3 Tensor HOSVD over the 4-channel multiparametric MRI tensor X(H, W, 4):
 * Channels: [T2, DWI, ADC, DCE]
 */
export function separateTensorHOSVD(sequences: Record<MriSequence, Float64Array>): HosvdResult {
  const sequenceOrder: MriSequence[] = ['T2', 'DWI', 'ADC', 'DCE'];
  const unfolded = createMatrix(4, NUM_PIXELS);
  for (let c = 0; c < 4; c++) {
    const img = sequences[sequenceOrder[c]];
    for (let p = 0; p < NUM_PIXELS; p++) {
      unfolded.data[c * NUM_PIXELS + p] = img[p];
    }
  }

  const svd = thinSVD(unfolded);
  const { U, S, V } = svd;
  const energy = S.reduce((acc, s) => acc + s * s, 0) || 1;
  const mode3Evr = new Float64Array(4);
  const modeMaps: Float64Array[] = [];

  for (let m = 0; m < 4; m++) {
    mode3Evr[m] = (S[m] * S[m]) / energy;
    const map = new Float64Array(NUM_PIXELS);
    for (let p = 0; p < NUM_PIXELS; p++) {
      map[p] = V.data[p * 4 + m] * S[m];
    }
    modeMaps.push(map);
  }

  return {
    mode3SingularValues: S,
    mode3Evr,
    modalityWeights: U,
    modeMaps,
    sequenceOrder,
  };
}
