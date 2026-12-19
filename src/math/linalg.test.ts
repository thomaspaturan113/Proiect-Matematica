import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createMatrix,
  frobeniusNorm,
  matAdd,
  matMul,
  matVecMul,
  pinv,
  thinSVD,
  transpose,
  verifyPenroseConditions,
} from './linalg';
import { buildDefaultDataset, generateMriSample } from './syntheticMri';
import { classifyImage, evaluateModel, fitEigenModel } from './eigenProstate';
import { separateNMF, separateRobustPCA, separateSVD, separateTensorHOSVD } from './separations';

test('Course 9 didactic Examples 1, 2, 3 match exact Moore–Penrose solutions', () => {
  // Example 1: A1 = [[1, 0], [1, 1]], b1 = [1, 0] -> x+ = [1, -1]
  const A1 = createMatrix(2, 2, [1, 0, 1, 1]);
  const { Aplus: A1p } = pinv(A1);
  const x1 = matVecMul(A1p, [1, 0]);
  assert.ok(Math.abs(x1[0] - 1) < 1e-8);
  assert.ok(Math.abs(x1[1] - -1) < 1e-8);

  // Example 2: b2 = [1, 1] -> x+ = [1, 0]
  const x2 = matVecMul(A1p, [1, 1]);
  assert.ok(Math.abs(x2[0] - 1) < 1e-8);
  assert.ok(Math.abs(x2[1] - 0) < 1e-8);

  // Example 3 (underdetermined 2x3): A3 = [[1, 1, 0], [0, 1, 1]], b3 = [2, 4] -> x+ = [0, 2, 2]
  const A3 = createMatrix(2, 3, [1, 1, 0, 0, 1, 1]);
  const { Aplus: A3p } = pinv(A3);
  const x3 = matVecMul(A3p, [2, 4]);
  assert.ok(Math.abs(x3[0] - 0) < 1e-8);
  assert.ok(Math.abs(x3[1] - 2) < 1e-8);
  assert.ok(Math.abs(x3[2] - 2) < 1e-8);

  const penrose3 = verifyPenroseConditions(A3, A3p);
  assert.ok(penrose3.maxResidual < 1e-9, `Penrose residual too high: ${penrose3.maxResidual}`);
});

test('Moore–Penrose satisfies all 4 Penrose axioms on rank-deficient rectangular matrix', () => {
  const A = createMatrix(4, 3, [
    1, 2, 3,
    2, 4, 6,
    0, 1, 1,
    1, 3, 4,
  ]);
  const { Aplus } = pinv(A);
  const res = verifyPenroseConditions(A, Aplus);
  assert.ok(res.maxResidual < 1e-8, `Expected <1e-8, got ${res.maxResidual}`);
});

test('Course 9 didactic PCA 4x2 example matches EVR1 ≈ 99.56%', () => {
  const X = createMatrix(4, 2, [1, 2, 2, 3, 3, 5, 4, 6]);
  // Means: [2.5, 4.0]
  const Xc = createMatrix(4, 2, [-1.5, -2.0, -0.5, -1.0, 0.5, 1.0, 1.5, 2.0]);
  const svd = thinSVD(Xc);
  const s2Sum = svd.S[0] ** 2 + svd.S[1] ** 2;
  const evr1 = (svd.S[0] ** 2) / s2Sum;
  assert.ok(Math.abs(evr1 - 0.9956) < 1e-3, `Expected EVR1≈0.9956, got ${evr1}`);
  // Verify exact reconstruction
  const diag = createMatrix(2, 2, [svd.S[0], 0, 0, svd.S[1]]);
  const rec = matMul(matMul(svd.U, diag), transpose(svd.V));
  assert.ok(frobeniusNorm(matAdd(rec, Xc, 1, -1)) < 1e-8);
  assert.equal(X.rows, 4);
});

test('Eigen-Prostate model verifies V_k^+ = V_k^T, classifies held-out cases, and rejects artifacts', () => {
  const ds = buildDefaultDataset();
  const model = fitEigenModel(ds.train);

  assert.ok(model.pinvIdentityError < 1e-8, `V_k^+ != V_k^T error: ${model.pinvIdentityError}`);
  assert.ok(model.projectorIdempotenceError < 1e-8, `P^2 != P error: ${model.projectorIdempotenceError}`);
  assert.ok(model.cumEvr[model.cumEvr.length - 1] > 0.999);

  const summary = evaluateModel(model, ds.test, 8, 99, 99);
  assert.ok(summary.labeledAccuracy >= 85, `Expected >=85% labeled accuracy, got ${summary.labeledAccuracy}%`);

  const artifact = ds.test.find((s) => s.category === 'non_prostate')!;
  const benign = ds.test.find((s) => s.category === 'benign')!;
  const predArt = classifyImage(model, artifact.id, artifact.image, 8, 5.0, 10.0);
  const predBen = classifyImage(model, benign.id, benign.image, 8, 5.0, 10.0);

  assert.ok(
    predArt.dSubspace > predBen.dSubspace * 2,
    `Artifact subspace distance (${predArt.dSubspace}) should far exceed benign (${predBen.dSubspace})`
  );
  assert.equal(predArt.label, 'Non-Prostată / Artefact');
});

test('SVD, Robust PCA (IALM), NMF, and Tensor HOSVD produce valid decompositions', () => {
  const pirads = generateMriSample({
    id: 'test-pirads',
    title: 'PIRADS 4',
    category: 'malignant',
    seed: 2026,
    overlap: true,
    noiseSigma: 0.02,
  });

  const svdSep = separateSVD(pirads.image, 4);
  assert.ok(svdSep.energyRetained > 0.9, `SVD energy retained should be >90%, got ${svdSep.energyRetained}`);

  const rpca = separateRobustPCA(pirads.image, 1.0, 40, 1e-3);
  assert.ok(rpca.residualRatio < 1e-2, `RPCA residual should converge <1e-2, got ${rpca.residualRatio}`);

  const nmf = separateNMF(pirads.image, 3, 60);
  assert.ok(nmf.minW >= 0 && nmf.minH >= 0, 'NMF factors must be non-negative');
  assert.ok(nmf.relativeError < 0.25, `NMF relative error too large: ${nmf.relativeError}`);

  const hosvd = separateTensorHOSVD(pirads.sequences);
  assert.equal(hosvd.mode3SingularValues.length, 4);
  const evrSum = Array.from(hosvd.mode3Evr).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(evrSum - 1) < 1e-6);
});
