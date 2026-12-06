import { DatasetConfig, ModelConfig } from './types';

export const DEFAULT_DATASET_CONFIG: DatasetConfig = {
  id: 'moons',
  name: 'Two-Moons Nonlinear Manifold',
  description:
    'Classic non-linearly separable binary classification manifold with Gaussian noise and label outliers.',
  sampleCount: 400,
  noiseLevel: 0.25,
  labelNoise: 0.06,
  trainRatio: 0.55,
  valRatio: 0.2,
  testRatio: 0.25,
  seed: 2026,
};

export interface SharedArchitecture {
  hiddenLayers: number[];
  activation: 'relu' | 'tanh';
  learningRate: number;
  epochs: number;
  batchSize: number;
}

export const DEFAULT_ARCHITECTURE: SharedArchitecture = {
  hiddenLayers: [48, 48],
  activation: 'relu',
  learningRate: 0.025,
  epochs: 150,
  batchSize: 32,
};

export interface RegularizationHyperparams {
  dropoutRate: number;
  l2Lambda: number;
  patience: number;
  minDelta: number;
}

export const DEFAULT_REG_PARAMS: RegularizationHyperparams = {
  dropoutRate: 0.35,
  l2Lambda: 0.014,
  patience: 12,
  minDelta: 0.002,
};

export function buildSuiteConfigs(
  arch: SharedArchitecture,
  reg: RegularizationHyperparams,
  seed = 2026
): ModelConfig[] {
  return [
    {
      id: 'baseline',
      name: 'Baseline (Unregularized)',
      shortName: 'Baseline',
      color: '#ff2e63', // Variation 9 Rose alert
      description:
        'Unconstrained high-capacity MLP without dropout, weight decay, or early stopping. Serves as the overfitting reference.',
      hiddenLayers: arch.hiddenLayers,
      activation: arch.activation,
      learningRate: arch.learningRate,
      epochs: arch.epochs,
      batchSize: arch.batchSize,
      dropoutRate: 0,
      l2Lambda: 0,
      earlyStopping: false,
      patience: reg.patience,
      minDelta: reg.minDelta,
      seed,
    },
    {
      id: 'dropout',
      name: `Dropout (p = ${reg.dropoutRate.toFixed(2)})`,
      shortName: 'Dropout',
      color: '#38bdf8', // Sky-400 luminous cyan-blue
      description:
        'Inverted dropout randomly zeroes hidden activations during training to prevent feature co-adaptation.',
      hiddenLayers: arch.hiddenLayers,
      activation: arch.activation,
      learningRate: arch.learningRate,
      epochs: arch.epochs,
      batchSize: arch.batchSize,
      dropoutRate: reg.dropoutRate,
      l2Lambda: 0,
      earlyStopping: false,
      patience: reg.patience,
      minDelta: reg.minDelta,
      seed,
    },
    {
      id: 'l2_decay',
      name: `L2 Weight Decay (λ = ${reg.l2Lambda.toFixed(3)})`,
      shortName: 'L2 Decay',
      color: '#d9ff00', // Variation 9 Neon Volt
      description:
        'Adds squared Frobenius norm penalty to the loss objective, shrinking weight magnitudes and smoothing boundaries.',
      hiddenLayers: arch.hiddenLayers,
      activation: arch.activation,
      learningRate: arch.learningRate,
      epochs: arch.epochs,
      batchSize: arch.batchSize,
      dropoutRate: 0,
      l2Lambda: reg.l2Lambda,
      earlyStopping: false,
      patience: reg.patience,
      minDelta: reg.minDelta,
      seed,
    },
    {
      id: 'early_stopping',
      name: `Early Stopping (k = ${reg.patience})`,
      shortName: 'Early Stop',
      color: '#a78bfa', // Violet-400
      description:
        'Monitors validation loss and restores the best checkpoint weights before overfitting escalates.',
      hiddenLayers: arch.hiddenLayers,
      activation: arch.activation,
      learningRate: arch.learningRate,
      epochs: arch.epochs,
      batchSize: arch.batchSize,
      dropoutRate: 0,
      l2Lambda: 0,
      earlyStopping: true,
      patience: reg.patience,
      minDelta: reg.minDelta,
      seed,
    },
    {
      id: 'combined',
      name: 'Combined Suite (Dropout + L2 + Early Stop)',
      shortName: 'Combined',
      color: '#00f5d4', // Variation 9 Emerald-Cyan
      description:
        'Combines stochastic activation masking, weight shrinkage, and validation checkpointing for maximum generalization.',
      hiddenLayers: arch.hiddenLayers,
      activation: arch.activation,
      learningRate: arch.learningRate,
      epochs: arch.epochs,
      batchSize: arch.batchSize,
      dropoutRate: Math.max(0.15, Number((reg.dropoutRate * 0.7).toFixed(2))),
      l2Lambda: Number((reg.l2Lambda * 0.65).toFixed(4)),
      earlyStopping: true,
      patience: reg.patience + 4,
      minDelta: reg.minDelta,
      seed,
    },
  ];
}
