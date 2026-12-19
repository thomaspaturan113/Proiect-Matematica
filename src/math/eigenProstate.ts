/**
 * Eigenfaces (Turk & Pentland, 1991) adapted to Prostate mpMRI (Eigen-Lesions)
 * Implements Course 9 §9.3–§9.10:
 *  - Data matrix X, mean vector mu, centered matrix X_c
 *  - Thin SVD X_c = U * Sigma * V^T
 *  - EVR & cumulative variance thresholds (90%, 95%, 99%)
 *  - Moore–Penrose identity check: V_k^+ = V_k^T
 *  - Orthogonal subspace projector: P = V_k * V_k^T (P^2 = P, P^T = P)
 *  - Tripartite decision rule (Known Class, Unknown PIRADS 4, Non-Prostate Artifact)
 *  - Accuracy vs rank k curve & Confusion Matrix
 */

import {
  Matrix,
  computePSNR,
  createMatrix,
  frobeniusNorm,
  getColumn,
  matAdd,
  matMul,
  pinv,
  sliceColumns,
  thinSVD,
  transpose,
  vecDist,
} from './linalg';
import { MriSample, NUM_PIXELS, ProstateClass } from './syntheticMri';

export type DecisionLabel =
  | 'Benign (BPH)'
  | 'Inflamație (Prostatită)'
  | 'Malign (PCa)'
  | 'Ambiguu / Necunoscut (PIRADS 4)'
  | 'Non-Prostată / Artefact';

export interface EigenModel {
  mean: Float64Array;
  V: Matrix; // NUM_PIXELS x M
  S: Float64Array; // length M
  evr: Float64Array;
  cumEvr: Float64Array;
  k90: number;
  k95: number;
  k99: number;
  trainSamples: MriSample[];
  trainCentered: Float64Array[];
  eigenImages: Float64Array[]; // each length NUM_PIXELS
  maxRank: number;
  pinvIdentityError: number; // ||V_8^+ - V_8^T||_F
  projectorIdempotenceError: number; // ||P^2 - P||_F in subspace coordinates
}

export interface PredictionResult {
  sampleId: string;
  label: DecisionLabel;
  nearestClass: ProstateClass;
  nearestTrainTitle: string;
  nearestTrainIndex: number;
  dSubspace: number; // ||x - x_hat||_2
  epsMin: number; // min ||z - z_i||_2
  classDistances: Record<ProstateClass, number>;
  weights: Float64Array; // z in R^k
  reconstructed: Float64Array; // x_hat in R^n
  residual: Float64Array; // x - x_hat
  psnr: number;
  isCorrectLabeled: boolean | null;
}

export function fitEigenModel(trainSamples: MriSample[]): EigenModel {
  const M = trainSamples.length;
  const mean = new Float64Array(NUM_PIXELS);

  for (let i = 0; i < M; i++) {
    const img = trainSamples[i].image;
    for (let p = 0; p < NUM_PIXELS; p++) mean[p] += img[p];
  }
  for (let p = 0; p < NUM_PIXELS; p++) mean[p] /= M;

  const Xc = createMatrix(M, NUM_PIXELS);
  const trainCentered: Float64Array[] = [];
  for (let i = 0; i < M; i++) {
    const phi = new Float64Array(NUM_PIXELS);
    const img = trainSamples[i].image;
    for (let p = 0; p < NUM_PIXELS; p++) {
      const val = img[p] - mean[p];
      phi[p] = val;
      Xc.data[i * NUM_PIXELS + p] = val;
    }
    trainCentered.push(phi);
  }

  const svd = thinSVD(Xc);
  const totalEnergy = svd.S.reduce((acc, s) => acc + s * s, 0) || 1;
  const evr = new Float64Array(svd.S.length);
  const cumEvr = new Float64Array(svd.S.length);

  let running = 0;
  let k90 = svd.S.length;
  let k95 = svd.S.length;
  let k99 = svd.S.length;
  let got90 = false;
  let got95 = false;
  let got99 = false;

  for (let i = 0; i < svd.S.length; i++) {
    const e = (svd.S[i] * svd.S[i]) / totalEnergy;
    evr[i] = e;
    running += e;
    cumEvr[i] = running;
    if (!got90 && running >= 0.90) {
      k90 = i + 1;
      got90 = true;
    }
    if (!got95 && running >= 0.95) {
      k95 = i + 1;
      got95 = true;
    }
    if (!got99 && running >= 0.99) {
      k99 = i + 1;
      got99 = true;
    }
  }

  const eigenImages: Float64Array[] = [];
  for (let k = 0; k < svd.S.length; k++) {
    eigenImages.push(getColumn(svd.V, k));
  }

  // Verify Course 9 §9.7: V_k^+ = V_k^T for orthonormal columns (k = 6)
  const kCheck = Math.min(6, svd.V.cols);
  const VkCheck = sliceColumns(svd.V, kCheck);
  const { Aplus: VkPlus } = pinv(VkCheck);
  const VkT = transpose(VkCheck);
  const pinvIdentityError = frobeniusNorm(matAdd(VkPlus, VkT, 1, -1));

  // Verify P = V_k V_k^T idempotence in dual form: (V_k^T V_k)^2 - (V_k^T V_k) = 0
  const G = matMul(VkT, VkCheck);
  const projectorIdempotenceError = frobeniusNorm(matAdd(matMul(G, G), G, 1, -1));

  return {
    mean,
    V: svd.V,
    S: svd.S,
    evr,
    cumEvr,
    k90,
    k95,
    k99,
    trainSamples,
    trainCentered,
    eigenImages,
    maxRank: Math.max(1, svd.rank),
    pinvIdentityError,
    projectorIdempotenceError,
  };
}

export function projectOntoSubspace(model: EigenModel, image: Float64Array, k: number): Float64Array {
  const rank = Math.max(1, Math.min(k, model.eigenImages.length));
  const weights = new Float64Array(rank);
  for (let j = 0; j < rank; j++) {
    const vj = model.eigenImages[j];
    let dot = 0;
    for (let p = 0; p < NUM_PIXELS; p++) {
      dot += vj[p] * (image[p] - model.mean[p]);
    }
    weights[j] = dot;
  }
  return weights;
}

export function reconstructFromWeights(model: EigenModel, weights: Float64Array): Float64Array {
  const out = new Float64Array(model.mean);
  for (let j = 0; j < weights.length; j++) {
    const w = weights[j];
    const vj = model.eigenImages[j];
    for (let p = 0; p < NUM_PIXELS; p++) {
      out[p] += w * vj[p];
    }
  }
  return out;
}

export function classifyImage(
  model: EigenModel,
  sampleId: string,
  image: Float64Array,
  k: number,
  thetaSubspace: number,
  thetaId: number,
  groundTruthClass?: ProstateClass
): PredictionResult {
  const rank = Math.max(1, Math.min(k, model.eigenImages.length));
  const weights = projectOntoSubspace(model, image, rank);
  const reconstructed = reconstructFromWeights(model, weights);

  const residual = new Float64Array(NUM_PIXELS);
  let resSq = 0;
  for (let p = 0; p < NUM_PIXELS; p++) {
    const d = image[p] - reconstructed[p];
    residual[p] = d;
    resSq += d * d;
  }
  const dSubspace = Math.sqrt(resSq);

  // Nearest neighbor against all training images projected into R^k
  let bestIdx = 0;
  let bestDist = Infinity;
  const classDistances: Record<ProstateClass, number> = {
    benign: Infinity,
    inflammation: Infinity,
    malignant: Infinity,
  };

  for (let i = 0; i < model.trainSamples.length; i++) {
    const ti = model.trainSamples[i];
    const zi = projectOntoSubspace(model, ti.image, rank);
    const dist = vecDist(weights, zi);
    const cls = ti.groundTruthClass ?? 'benign';
    if (dist < classDistances[cls]) classDistances[cls] = dist;
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }

  const nearestSample = model.trainSamples[bestIdx];
  const nearestClass: ProstateClass = nearestSample.groundTruthClass ?? 'benign';

  let label: DecisionLabel;
  if (dSubspace >= thetaSubspace) {
    label = 'Non-Prostată / Artefact';
  } else if (bestDist >= thetaId) {
    label = 'Ambiguu / Necunoscut (PIRADS 4)';
  } else if (nearestClass === 'benign') {
    label = 'Benign (BPH)';
  } else if (nearestClass === 'inflammation') {
    label = 'Inflamație (Prostatită)';
  } else {
    label = 'Malign (PCa)';
  }

  let isCorrectLabeled: boolean | null = null;
  if (groundTruthClass) {
    const expected: DecisionLabel =
      groundTruthClass === 'benign'
        ? 'Benign (BPH)'
        : groundTruthClass === 'inflammation'
        ? 'Inflamație (Prostatită)'
        : 'Malign (PCa)';
    isCorrectLabeled = label === expected;
  }

  return {
    sampleId,
    label,
    nearestClass,
    nearestTrainTitle: nearestSample.title,
    nearestTrainIndex: bestIdx,
    dSubspace,
    epsMin: bestDist,
    classDistances,
    weights,
    reconstructed,
    residual,
    psnr: computePSNR(image, reconstructed, 1.0),
    isCorrectLabeled,
  };
}

export interface EvalSummary {
  accuracyVsK: { k: number; accuracy: number }[];
  confusionMatrix: number[][]; // 3x3 for [benign, inflammation, malignant]
  labeledAccuracy: number;
  labeledCorrect: number;
  labeledTotal: number;
}

export function evaluateModel(
  model: EigenModel,
  testSamples: MriSample[],
  kCurrent: number,
  thetaSubspace: number,
  thetaId: number
): EvalSummary {
  const labeled = testSamples.filter((s) => s.groundTruthClass !== undefined);
  const classOrder: ProstateClass[] = ['benign', 'inflammation', 'malignant'];

  const accuracyVsK: { k: number; accuracy: number }[] = [];
  const maxK = Math.min(20, model.eigenImages.length);
  for (let k = 1; k <= maxK; k++) {
    let ok = 0;
    for (const s of labeled) {
      const pred = classifyImage(model, s.id, s.image, k, 999, 999, s.groundTruthClass);
      if (pred.nearestClass === s.groundTruthClass) ok++;
    }
    accuracyVsK.push({ k, accuracy: (ok / Math.max(1, labeled.length)) * 100 });
  }

  const confusionMatrix = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  let labeledCorrect = 0;

  for (const s of labeled) {
    const pred = classifyImage(model, s.id, s.image, kCurrent, thetaSubspace, thetaId, s.groundTruthClass);
    const trueIdx = classOrder.indexOf(s.groundTruthClass!);
    const predIdx = classOrder.indexOf(pred.nearestClass);
    if (trueIdx >= 0 && predIdx >= 0) {
      confusionMatrix[trueIdx][predIdx] += 1;
      if (trueIdx === predIdx) labeledCorrect++;
    }
  }

  return {
    accuracyVsK,
    confusionMatrix,
    labeledAccuracy: (labeledCorrect / Math.max(1, labeled.length)) * 100,
    labeledCorrect,
    labeledTotal: labeled.length,
  };
}
