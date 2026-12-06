export type DatasetId = 'moons' | 'circles' | 'spiral' | 'tabular_credit' | 'custom_csv';

export type ActivationType = 'relu' | 'tanh';

export interface DataSample {
  features: number[];
  label: 0 | 1;
}

export interface FeatureStat {
  name: string;
  trainMean: number;
  trainStd: number;
  min: number;
  max: number;
}

export interface DatasetConfig {
  id: DatasetId;
  name: string;
  description: string;
  sampleCount: number;
  noiseLevel: number;
  labelNoise: number;
  trainRatio: number;
  valRatio: number;
  testRatio: number;
  seed: number;
}

export interface SplitDataset {
  config: DatasetConfig;
  featureNames: string[];
  is2D: boolean;
  rawSamples: DataSample[];
  train: DataSample[];
  val: DataSample[];
  test: DataSample[];
  featureStats: FeatureStat[];
  classBalance: {
    train: [number, number];
    val: [number, number];
    test: [number, number];
  };
}

export interface ModelConfig {
  id: string;
  name: string;
  shortName: string;
  color: string;
  description: string;
  hiddenLayers: number[];
  activation: ActivationType;
  learningRate: number;
  epochs: number;
  batchSize: number;
  dropoutRate: number;
  l2Lambda: number;
  earlyStopping: boolean;
  patience: number;
  minDelta: number;
  seed: number;
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
  weightNorm: number;
  generalizationGap: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface DecisionGrid {
  resolution: number;
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  probabilities: number[];
}

export interface TestMetrics {
  testLoss: number;
  testAcc: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: RocPoint[];
  finalTrainLoss: number;
  finalValLoss: number;
  bestValLoss: number;
  bestEpoch: number;
  stoppedEpoch: number;
  finalWeightNorm: number;
  generalizationGap: number;
  parameterCount: number;
  trainingTimeMs: number;
}

export interface ExperimentResult {
  config: ModelConfig;
  status: 'idle' | 'running' | 'completed';
  history: EpochRecord[];
  testMetrics: TestMetrics | null;
  decisionGrid: DecisionGrid | null;
}
