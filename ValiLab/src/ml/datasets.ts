import { DataSample, DatasetConfig, DatasetId, FeatureStat, SplitDataset } from './types';

export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussianRandom(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export const DATASET_CATALOG: Record<
  Exclude<DatasetId, 'custom_csv'>,
  {
    name: string;
    subtitle: string;
    description: string;
    featureNames: string[];
    is2D: boolean;
    defaultNoise: number;
    defaultLabelNoise: number;
    defaultSamples: number;
  }
> = {
  moons: {
    name: 'Two-Moons Nonlinear Manifold',
    subtitle: '2D interleaved crescents with Gaussian jitter & label noise',
    description:
      'Classic non-linearly separable binary classification manifold. High-capacity networks memorize isolated outlier samples near the crescent cusp unless constrained by regularization.',
    featureNames: ['x1 (Manifold Axis)', 'x2 (Manifold Axis)'],
    is2D: true,
    defaultNoise: 0.25,
    defaultLabelNoise: 0.06,
    defaultSamples: 400,
  },
  circles: {
    name: 'Concentric Radial Rings',
    subtitle: '2D nested radial boundaries with radial variance',
    description:
      'Inner and outer concentric rings requiring closed curved decision boundaries. Unregularized networks over-carve pocketed islands around noisy ring intersections.',
    featureNames: ['r1 (Horizontal)', 'r2 (Vertical)'],
    is2D: true,
    defaultNoise: 0.19,
    defaultLabelNoise: 0.05,
    defaultSamples: 420,
  },
  spiral: {
    name: 'Dual-Arm Archimedean Spiral',
    subtitle: '2D tightly wound spiral arms with high curvature',
    description:
      'Challenging high-curvature boundary testbed where overfitting rapidly manifests as jagged boundary artifacts between sparse training samples.',
    featureNames: ['u1 (Spatial X)', 'u2 (Spatial Y)'],
    is2D: true,
    defaultNoise: 0.18,
    defaultLabelNoise: 0.04,
    defaultSamples: 450,
  },
  tabular_credit: {
    name: 'Tabular Risk 10D (Collinear + Noise)',
    subtitle: '10-dimensional tabular dataset with 4 signal + 6 nuisance features',
    description:
      'Simulates high-dimensional production tabular data where 6 of 10 features are pure collinear or Gaussian nuisance variables. Ideal for observing L2 shrinkage and Dropout.',
    featureNames: [
      'Debt_Ratio',
      'Utilization',
      'Income_Norm',
      'Tenure_Idx',
      'Collinear_A',
      'Collinear_B',
      'Nuisance_1',
      'Nuisance_2',
      'Nuisance_3',
      'Nuisance_4',
    ],
    is2D: false,
    defaultNoise: 0.35,
    defaultLabelNoise: 0.07,
    defaultSamples: 480,
  },
};

function generateRawSamples(config: DatasetConfig): {
  samples: DataSample[];
  featureNames: string[];
  is2D: boolean;
} {
  const rng = createRng(config.seed);
  const n = config.sampleCount;
  const samples: DataSample[] = [];

  if (config.id === 'moons') {
    const nHalf = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isSecond = i >= nHalf;
      const t = (isSecond ? (i - nHalf) / (n - nHalf) : i / nHalf) * Math.PI + (rng() - 0.5) * 0.14;
      let x1 = isSecond ? 1 - Math.cos(t) : Math.cos(t);
      let x2 = isSecond ? 1 - Math.sin(t) - 0.5 : Math.sin(t);
      x1 += gaussianRandom(rng) * config.noiseLevel;
      x2 += gaussianRandom(rng) * config.noiseLevel;
      let label: 0 | 1 = isSecond ? 1 : 0;
      if (rng() < config.labelNoise) {
        label = label === 1 ? 0 : 1;
      }
      samples.push({ features: [x1, x2], label });
    }
    return {
      samples,
      featureNames: DATASET_CATALOG.moons.featureNames,
      is2D: true,
    };
  }

  if (config.id === 'circles') {
    const nHalf = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isInner = i >= nHalf;
      const angle = rng() * 2 * Math.PI;
      const radius = isInner ? 0.52 : 1.05;
      const x1 = radius * Math.cos(angle) + gaussianRandom(rng) * config.noiseLevel;
      const x2 = radius * Math.sin(angle) + gaussianRandom(rng) * config.noiseLevel;
      let label: 0 | 1 = isInner ? 1 : 0;
      if (rng() < config.labelNoise) {
        label = label === 1 ? 0 : 1;
      }
      samples.push({ features: [x1, x2], label });
    }
    return {
      samples,
      featureNames: DATASET_CATALOG.circles.featureNames,
      is2D: true,
    };
  }

  if (config.id === 'spiral') {
    const nHalf = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const isSecond = i >= nHalf;
      const idx = isSecond ? i - nHalf : i;
      const denom = isSecond ? n - nHalf : nHalf;
      const r = (idx / denom) * 1.4 + 0.15;
      const theta = (idx / denom) * 2.5 * Math.PI + (isSecond ? Math.PI : 0);
      const x1 = r * Math.cos(theta) + gaussianRandom(rng) * (config.noiseLevel * 0.7);
      const x2 = r * Math.sin(theta) + gaussianRandom(rng) * (config.noiseLevel * 0.7);
      let label: 0 | 1 = isSecond ? 1 : 0;
      if (rng() < config.labelNoise) {
        label = label === 1 ? 0 : 1;
      }
      samples.push({ features: [x1, x2], label });
    }
    return {
      samples,
      featureNames: DATASET_CATALOG.spiral.featureNames,
      is2D: true,
    };
  }

  // 10D Tabular Risk dataset with nonlinear signal + collinear & nuisance features
  for (let i = 0; i < n; i++) {
    const f0 = gaussianRandom(rng);
    const f1 = gaussianRandom(rng);
    const f2 = gaussianRandom(rng);
    const f3 = gaussianRandom(rng);
    const score =
      0.85 * Math.sin(f0 * 1.4) +
      0.75 * (f1 * f1 - 0.8) +
      0.65 * f2 * f3 -
      0.4 * f0 +
      gaussianRandom(rng) * config.noiseLevel;
    let label: 0 | 1 = score > 0.15 ? 1 : 0;
    if (rng() < config.labelNoise) {
      label = label === 1 ? 0 : 1;
    }
    const f4 = f0 * 0.85 + gaussianRandom(rng) * 0.3;
    const f5 = f1 * 0.7 - f2 * 0.4 + gaussianRandom(rng) * 0.35;
    const f6 = gaussianRandom(rng);
    const f7 = gaussianRandom(rng);
    const f8 = gaussianRandom(rng);
    const f9 = gaussianRandom(rng);

    samples.push({
      features: [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9],
      label,
    });
  }

  return {
    samples,
    featureNames: DATASET_CATALOG.tabular_credit.featureNames,
    is2D: false,
  };
}

function shuffleWithRng<T>(arr: T[], rng: () => number): T[] {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = copy[i];
    copy[i] = copy[j];
    copy[j] = tmp;
  }
  return copy;
}

export function buildSplitDataset(
  config: DatasetConfig,
  customData?: { samples: DataSample[]; featureNames: string[] }
): SplitDataset {
  const rng = createRng(config.seed + 997);

  let rawSamples: DataSample[];
  let featureNames: string[];
  let is2D: boolean;

  if (config.id === 'custom_csv' && customData) {
    rawSamples = customData.samples;
    featureNames = customData.featureNames;
    is2D = featureNames.length === 2;
  } else {
    const generated = generateRawSamples(config);
    rawSamples = generated.samples;
    featureNames = generated.featureNames;
    is2D = generated.is2D;
  }

  // Stratified split to maintain class balance across Train / Val / Test
  const class0 = shuffleWithRng(
    rawSamples.filter((s) => s.label === 0),
    rng
  );
  const class1 = shuffleWithRng(
    rawSamples.filter((s) => s.label === 1),
    rng
  );

  const splitClass = (items: DataSample[]) => {
    const total = items.length;
    const nTrain = Math.max(1, Math.round(total * config.trainRatio));
    const nVal = Math.max(1, Math.round(total * config.valRatio));
    const trainPart = items.slice(0, nTrain);
    const valPart = items.slice(nTrain, nTrain + nVal);
    const testPart = items.slice(nTrain + nVal);
    return { trainPart, valPart, testPart };
  };

  const s0 = splitClass(class0);
  const s1 = splitClass(class1);

  const rawTrain = shuffleWithRng([...s0.trainPart, ...s1.trainPart], rng);
  const rawVal = shuffleWithRng([...s0.valPart, ...s1.valPart], rng);
  const rawTest = shuffleWithRng([...s0.testPart, ...s1.testPart], rng);

  // Leakage-free Z-score standardization: fit mean & std strictly on Training split
  const numFeatures = featureNames.length;
  const featureStats: FeatureStat[] = [];

  for (let j = 0; j < numFeatures; j++) {
    let sum = 0;
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < rawTrain.length; i++) {
      const val = rawTrain[i].features[j];
      sum += val;
      if (val < min) min = val;
      if (val > max) max = val;
    }
    const mean = sum / Math.max(1, rawTrain.length);
    let sqSum = 0;
    for (let i = 0; i < rawTrain.length; i++) {
      const diff = rawTrain[i].features[j] - mean;
      sqSum += diff * diff;
    }
    const std = Math.max(1e-6, Math.sqrt(sqSum / Math.max(1, rawTrain.length)));
    featureStats.push({
      name: featureNames[j],
      trainMean: mean,
      trainStd: std,
      min,
      max,
    });
  }

  const normalize = (list: DataSample[]): DataSample[] =>
    list.map((sample) => ({
      features: sample.features.map((v, j) => (v - featureStats[j].trainMean) / featureStats[j].trainStd),
      label: sample.label,
    }));

  const train = normalize(rawTrain);
  const val = normalize(rawVal);
  const test = normalize(rawTest);

  const countClasses = (list: DataSample[]): [number, number] => {
    let c0 = 0;
    let c1 = 0;
    for (const item of list) {
      if (item.label === 0) c0++;
      else c1++;
    }
    return [c0, c1];
  };

  return {
    config: {
      ...config,
      sampleCount: rawSamples.length,
    },
    featureNames,
    is2D,
    rawSamples,
    train,
    val,
    test,
    featureStats,
    classBalance: {
      train: countClasses(train),
      val: countClasses(val),
      test: countClasses(test),
    },
  };
}

export function parseCsvDataset(csvText: string): {
  samples: DataSample[];
  featureNames: string[];
  error?: string;
} {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 25) {
    return {
      samples: [],
      featureNames: [],
      error: 'CSV must contain a header row and at least 24 numeric rows for Train/Val/Test splitting.',
    };
  }

  const headers = lines[0].split(',').map((h) => h.trim());
  if (headers.length < 3) {
    return {
      samples: [],
      featureNames: [],
      error: 'CSV must include at least 2 numeric feature columns and 1 binary target column (last column).',
    };
  }

  const featureNames = headers.slice(0, headers.length - 1);
  const samples: DataSample[] = [];

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(',').map((p) => p.trim());
    if (parts.length !== headers.length) continue;
    const nums = parts.map((p) => Number(p));
    if (nums.some((n) => !Number.isFinite(n))) continue;

    const rawLabel = nums[nums.length - 1];
    const label: 0 | 1 = rawLabel > 0.5 ? 1 : 0;
    samples.push({
      features: nums.slice(0, nums.length - 1),
      label,
    });
  }

  if (samples.length < 24) {
    return {
      samples: [],
      featureNames: [],
      error: 'Could not parse at least 24 valid numeric rows. Ensure the last column is binary (0/1).',
    };
  }

  return { samples, featureNames };
}
