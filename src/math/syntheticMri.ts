/**
 * Deterministic Synthetic Multiparametric Prostate MRI (mpMRI) Generator
 * Sequences: T2, DWI, ADC, DCE (32 x 32 pixels per slice = 1024 features)
 * Ground-truth additive model matching Course 9 slide 35: A = I + H + E
 *   - I: inflammatory process (prostatitis)
 *   - H: benign hyperplasia (BPH) or malignant tumor (PCa PIRADS 4)
 *   - E: acquisition noise
 */

import { clamp01 } from './linalg';

export const IMG_SIZE = 32;
export const NUM_PIXELS = IMG_SIZE * IMG_SIZE;

export type ProstateClass = 'benign' | 'inflammation' | 'malignant';
export type SampleCategory = ProstateClass | 'unknown_pirads4' | 'non_prostate';
export type MriSequence = 'T2' | 'DWI' | 'ADC' | 'DCE';

export const CLASS_META: Record<ProstateClass, { label: string; shortLabel: string; color: string }> = {
  benign: { label: 'Benign (BPH)', shortLabel: 'BPH', color: '#059669' },
  inflammation: { label: 'Inflamație (Prostatită)', shortLabel: 'Inflamație', color: '#d97706' },
  malignant: { label: 'Malign (PCa)', shortLabel: 'Malign', color: '#dc2626' },
};

export const SEQUENCE_INFO: Record<MriSequence, { label: string; clinicalNote: string }> = {
  T2: {
    label: 'T2W',
    clinicalNote: 'Anatomie zonală: PZ hiperintensă, tumoră focală hipointensă.',
  },
  DWI: {
    label: 'DWI',
    clinicalNote: 'Difuzie: hipersemnal accentuat în leziuni maligne dense.',
  },
  ADC: {
    label: 'ADC',
    clinicalNote: 'Harta coeficientului de difuzie: restricție severă (întunecat) în PCa.',
  },
  DCE: {
    label: 'DCE',
    clinicalNote: 'Contrast dinamic: captare rapidă focală (wash-in) în tumoră/inflamație.',
  },
};

export interface MriSample {
  id: string;
  title: string;
  category: SampleCategory;
  groundTruthClass?: ProstateClass;
  image: Float64Array; // Primary T2W flattened (1024)
  sequences: Record<MriSequence, Float64Array>;
  components: {
    base: Float64Array;
    inflammation: Float64Array; // I
    hyperplasiaOrTumor: Float64Array; // H
    noise: Float64Array; // E
  };
  note: string;
}

// Deterministic Mulberry32 PRNG + Box-Muller Gaussian
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function nextGaussian(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export interface PhantomOptions {
  id: string;
  title: string;
  category: SampleCategory;
  seed: number;
  noiseSigma?: number;
  inflStrength?: number;
  tumorStrength?: number;
  bphStrength?: number;
  overlap?: boolean;
  note?: string;
}

/**
 * Generates one anatomically grounded mpMRI prostate slice with exact A = base + I + H + E.
 */
export function generateMriSample(opts: PhantomOptions): MriSample {
  const {
    id,
    title,
    category,
    seed,
    noiseSigma = 0.028,
    inflStrength = 1.0,
    tumorStrength = 1.0,
    bphStrength = 1.0,
    overlap = false,
    note = '',
  } = opts;

  const rng = createRng(seed);
  const base = new Float64Array(NUM_PIXELS);
  const I = new Float64Array(NUM_PIXELS);
  const H = new Float64Array(NUM_PIXELS);
  const E = new Float64Array(NUM_PIXELS);
  const t2 = new Float64Array(NUM_PIXELS);
  const dwi = new Float64Array(NUM_PIXELS);
  const adc = new Float64Array(NUM_PIXELS);
  const dce = new Float64Array(NUM_PIXELS);

  if (category === 'non_prostate') {
    // Non-prostate out-of-distribution patterns (checkerboard / random noise / ring)
    const variant = seed % 3;
    for (let y = 0; y < IMG_SIZE; y++) {
      for (let x = 0; x < IMG_SIZE; x++) {
        const idx = y * IMG_SIZE + x;
        let v = 0;
        if (variant === 0) {
          v = ((Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 0) ? 0.85 : 0.12;
        } else if (variant === 1) {
          v = clamp01(0.5 + 0.35 * nextGaussian(rng));
        } else {
          const xn = (x / (IMG_SIZE - 1)) * 2 - 1;
          const yn = (y / (IMG_SIZE - 1)) * 2 - 1;
          const r = Math.hypot(xn, yn);
          v = 0.15 + 0.72 * Math.abs(Math.sin(r * 10));
        }
        base[idx] = v;
        t2[idx] = v;
        dwi[idx] = 1 - v * 0.7;
        adc[idx] = v * 0.8;
        dce[idx] = clamp01(v * 0.9 + 0.08 * nextGaussian(rng));
      }
    }
    return {
      id,
      title,
      category,
      image: t2,
      sequences: { T2: t2, DWI: dwi, ADC: adc, DCE: dce },
      components: { base, inflammation: I, hyperplasiaOrTumor: H, noise: E },
      note: note || 'Imagine non-prostatică / artefact pentru testarea pragului θ_subspace.',
    };
  }

  // Controlled intra-class variation
  const dx = (rng() - 0.5) * 0.2;
  const dy = (rng() - 0.5) * 0.14;
  const glandScaleX = 0.70 + (rng() - 0.5) * 0.08;
  const glandScaleY = 0.58 + (rng() - 0.5) * 0.06;
  const side = seed % 2 === 0 ? -1 : 1;

  for (let y = 0; y < IMG_SIZE; y++) {
    const yn = (y / (IMG_SIZE - 1)) * 2 - 1;
    for (let x = 0; x < IMG_SIZE; x++) {
      const xn = (x / (IMG_SIZE - 1)) * 2 - 1;
      const idx = y * IMG_SIZE + x;

      // Prostate capsule geometry (elliptical posterior-flattened cross-section)
      const capDist = (xn / glandScaleX) ** 2 + ((yn + 0.02) / glandScaleY) ** 2;
      const maskGland = clamp01(1 / (1 + Math.exp(16 * (capDist - 1))));

      // Transition zone (central/anterior) & Peripheral zone (posterior crescent)
      const tzDist = (xn / 0.42) ** 2 + ((yn + 0.10) / 0.34) ** 2;
      const maskTz = Math.exp(-(tzDist ** 2));
      const maskPz = clamp01(maskGland - 0.84 * maskTz);

      // Urethra and subtle pelvic/rectal background anatomy
      const urethra = Math.exp(-((xn / 0.085) ** 2 + ((yn + 0.04) / 0.085) ** 2));
      const rectum = Math.exp(-((xn / 0.36) ** 2 + ((yn - 0.86) / 0.20) ** 2));
      const pelvicFat = 0.06 + 0.10 * Math.exp(-((xn / 0.95) ** 2 + (yn / 0.85) ** 2));

      // Benign BPH nodule in transition zone (smooth low-rank hyperintense/mixed nodule)
      const bphLobe =
        Math.exp(-(((xn - dx * 0.4 - 0.12) / 0.22) ** 2 + ((yn + 0.12 - dy * 0.3) / 0.19) ** 2)) +
        0.8 * Math.exp(-(((xn + dx * 0.3 + 0.14) / 0.20) ** 2 + ((yn + 0.10 + dy * 0.25) / 0.18) ** 2));

      // Diffuse wedge-shaped inflammatory process (prostatitis) in PZ
      const inflRaw =
        Math.exp(-(((xn - side * 0.28 - dx * 0.35) / 0.32) ** 2 + ((yn - 0.26 - dy * 0.3) / 0.19) ** 2)) *
        (0.85 + 0.15 * Math.sin(xn * 12 + yn * 8));
      const inflField = inflRaw * maskPz;

      // Focal compact malignant tumor (PIRADS 4) in PZ
      const tumorRaw = Math.exp(
        -(((xn - side * 0.26 + dx * 0.3) / 0.155) ** 2 + ((yn - 0.24 + dy * 0.22) / 0.135) ** 2)
      );
      const tumorField = tumorRaw * maskPz;

      // Base T2 anatomy
      const bVal = 0.08 + pelvicFat + 0.66 * maskPz + 0.38 * maskTz - 0.20 * urethra - 0.05 * rectum;
      base[idx] = bVal;

      let iVal = 0;
      let hVal = 0;

      if (overlap) {
        // Explicit composite PIRADS 4: inflammation + malignant focus + mild BPH
        iVal = -0.24 * inflStrength * inflField;
        hVal = -0.45 * tumorStrength * tumorField + 0.11 * bphStrength * bphLobe * maskTz;
      } else if (category === 'benign') {
        hVal = 0.19 * bphStrength * bphLobe * maskTz;
        iVal = -0.02 * inflField;
      } else if (category === 'inflammation') {
        iVal = -0.34 * inflStrength * inflField;
        hVal = 0.04 * bphLobe * maskTz;
      } else if (category === 'malignant') {
        hVal = -0.50 * tumorStrength * tumorField;
        iVal = -0.04 * inflField;
      } else if (category === 'unknown_pirads4') {
        // Ambiguous borderline PIRADS 4 case combining moderate inflammation + shifted focal lesion
        const shiftedTumor =
          Math.exp(-(((xn + side * 0.18) / 0.17) ** 2 + ((yn - 0.18) / 0.15) ** 2)) * maskPz;
        iVal = -0.26 * inflStrength * inflField;
        hVal = -0.32 * tumorStrength * shiftedTumor + 0.12 * bphLobe * maskTz;
      }

      const noiseT2 = nextGaussian(rng) * noiseSigma;
      I[idx] = iVal;
      H[idx] = hVal;
      E[idx] = noiseT2;
      t2[idx] = clamp01(bVal + iVal + hVal + noiseT2);

      // Multiparametric complementary contrast physics
      const iAbs = Math.abs(iVal);
      const hTumorAbs = overlap || category === 'malignant' || category === 'unknown_pirads4'
        ? Math.max(0, -hVal)
        : 0;
      const bphPos = Math.max(0, hVal);

      dwi[idx] = clamp01(
        0.09 +
          0.16 * maskGland +
          0.42 * iAbs +
          1.05 * hTumorAbs +
          0.14 * bphPos +
          nextGaussian(rng) * noiseSigma * 0.9
      );
      adc[idx] = clamp01(
        0.12 +
          0.69 * maskPz +
          0.44 * maskTz -
          0.38 * iAbs -
          0.95 * hTumorAbs -
          0.08 * bphPos -
          0.14 * urethra +
          nextGaussian(rng) * noiseSigma * 0.85
      );
      dce[idx] = clamp01(
        0.07 +
          0.20 * maskGland +
          0.65 * iAbs +
          0.82 * hTumorAbs +
          0.18 * bphPos +
          nextGaussian(rng) * noiseSigma * 0.9
      );
    }
  }

  return {
    id,
    title,
    category,
    groundTruthClass:
      category === 'benign' || category === 'inflammation' || category === 'malignant'
        ? category
        : undefined,
    image: t2,
    sequences: { T2: t2, DWI: dwi, ADC: adc, DCE: dce },
    components: { base, inflammation: I, hyperplasiaOrTumor: H, noise: E },
    note,
  };
}

export interface ProstateDataset {
  train: MriSample[];
  test: MriSample[];
}

export function buildDefaultDataset(): ProstateDataset {
  const train: MriSample[] = [];
  const test: MriSample[] = [];

  const classes: ProstateClass[] = ['benign', 'inflammation', 'malignant'];

  // 24 training cases (8 per class)
  classes.forEach((cls, cIdx) => {
    for (let i = 0; i < 8; i++) {
      train.push(
        generateMriSample({
          id: `train-${cls}-${i + 1}`,
          title: `${CLASS_META[cls].shortLabel} #${i + 1}`,
          category: cls,
          seed: 1000 + cIdx * 100 + i * 7,
          noiseSigma: 0.025,
          note: `Caz de antrenare ${CLASS_META[cls].label}.`,
        })
      );
    }
  });

  // 9 held-out labeled test cases (3 per class)
  classes.forEach((cls, cIdx) => {
    for (let i = 0; i < 3; i++) {
      test.push(
        generateMriSample({
          id: `test-${cls}-${i + 1}`,
          title: `Test ${CLASS_META[cls].shortLabel} #${i + 1}`,
          category: cls,
          seed: 5000 + cIdx * 100 + i * 13,
          noiseSigma: 0.032,
          note: `Caz de validare nevăzut din clasa ${CLASS_META[cls].label}.`,
        })
      );
    }
  });

  // 3 ambiguous overlapping PIRADS 4 cases
  for (let i = 0; i < 3; i++) {
    test.push(
      generateMriSample({
        id: `unknown-${i + 1}`,
        title: `PIRADS 4 Ambiguu #${i + 1}`,
        category: 'unknown_pirads4',
        seed: 8100 + i * 19,
        noiseSigma: 0.035,
        overlap: true,
        inflStrength: 1.05 + i * 0.15,
        tumorStrength: 0.85 + i * 0.1,
        note: 'Suprapunere severă inflamație + leziune focală (model A = I + H + E).',
      })
    );
  }

  // 3 non-prostate out-of-distribution artifacts
  const artifactNames = ['Artefact Șah', 'Zgomot Gaussian', 'Tipar Inelar'];
  for (let i = 0; i < 3; i++) {
    test.push(
      generateMriSample({
        id: `artifact-${i + 1}`,
        title: artifactNames[i],
        category: 'non_prostate',
        seed: 9000 + i,
        note: 'Imagine non-prostatică menită să declanșeze respingerea d_subspace ≥ θ_sub.',
      })
    );
  }

  return { train, test };
}

/**
 * Applies either heavy Gaussian noise or an occlusion bar (mirrors Course 9 slide 21).
 */
export function corruptImage(
  img: Float64Array,
  mode: 'clean' | 'occlusion' | 'noise',
  seed = 777
): Float64Array {
  const out = new Float64Array(img);
  if (mode === 'clean') return out;
  const rng = createRng(seed);

  if (mode === 'occlusion') {
    for (let y = 13; y < 20; y++) {
      for (let x = 7; x < 25; x++) {
        out[y * IMG_SIZE + x] = 0.03;
      }
    }
    return out;
  }

  // Gaussian noise sigma = 0.16
  for (let i = 0; i < out.length; i++) {
    out[i] = clamp01(out[i] + nextGaussian(rng) * 0.16);
  }
  return out;
}
