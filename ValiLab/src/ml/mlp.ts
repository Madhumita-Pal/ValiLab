import { createRng, gaussianRandom } from './datasets';
import {
  ActivationType,
  ConfusionMatrix,
  DataSample,
  DecisionGrid,
  EpochRecord,
  ModelConfig,
  RocPoint,
  SplitDataset,
  TestMetrics,
} from './types';

interface LayerWeights {
  inDim: number;
  outDim: number;
  w: Float64Array; // [inDim * outDim]
  b: Float64Array; // [outDim]
  // Adam moments
  mW: Float64Array;
  vW: Float64Array;
  mB: Float64Array;
  vB: Float64Array;
}

interface NetworkState {
  layers: LayerWeights[];
  activation: ActivationType;
  step: number;
}

function initNetwork(
  inputDim: number,
  hiddenLayers: number[],
  activation: ActivationType,
  seed: number
): NetworkState {
  const rng = createRng(seed);
  const dims = [inputDim, ...hiddenLayers, 1];
  const layers: LayerWeights[] = [];

  for (let l = 0; l < dims.length - 1; l++) {
    const inDim = dims[l];
    const outDim = dims[l + 1];
    const isOutput = l === dims.length - 2;
    const scale =
      !isOutput && activation === 'relu'
        ? Math.sqrt(2.0 / inDim)
        : Math.sqrt(1.0 / inDim);

    const w = new Float64Array(inDim * outDim);
    for (let i = 0; i < w.length; i++) {
      w[i] = gaussianRandom(rng) * scale;
    }

    layers.push({
      inDim,
      outDim,
      w,
      b: new Float64Array(outDim),
      mW: new Float64Array(inDim * outDim),
      vW: new Float64Array(inDim * outDim),
      mB: new Float64Array(outDim),
      vB: new Float64Array(outDim),
    });
  }

  return { layers, activation, step: 0 };
}

function cloneWeights(layers: LayerWeights[]): { w: Float64Array; b: Float64Array }[] {
  return layers.map((layer) => ({
    w: new Float64Array(layer.w),
    b: new Float64Array(layer.b),
  }));
}

function restoreWeights(layers: LayerWeights[], snapshot: { w: Float64Array; b: Float64Array }[]): void {
  for (let l = 0; l < layers.length; l++) {
    layers[l].w.set(snapshot[l].w);
    layers[l].b.set(snapshot[l].b);
  }
}

function countParameters(layers: LayerWeights[]): number {
  let total = 0;
  for (const l of layers) {
    total += l.w.length + l.b.length;
  }
  return total;
}

function computeWeightL2Norm(layers: LayerWeights[]): number {
  let sumSq = 0;
  for (const layer of layers) {
    for (let i = 0; i < layer.w.length; i++) {
      sumSq += layer.w[i] * layer.w[i];
    }
  }
  return Math.sqrt(sumSq);
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1.0 / (1.0 + ez);
  } else {
    const ez = Math.exp(z);
    return ez / (1.0 + ez);
  }
}

function forwardSample(
  net: NetworkState,
  x: number[],
  training: boolean,
  dropoutRate: number,
  rng: () => number
): {
  prob: number;
  activations: Float64Array[];
  preActivations: Float64Array[];
  dropoutMasks: (Float64Array | null)[];
} {
  const activations: Float64Array[] = [Float64Array.from(x)];
  const preActivations: Float64Array[] = [];
  const dropoutMasks: (Float64Array | null)[] = [];

  let current = activations[0];

  for (let l = 0; l < net.layers.length; l++) {
    const layer = net.layers[l];
    const isOutput = l === net.layers.length - 1;
    const z = new Float64Array(layer.outDim);
    const a = new Float64Array(layer.outDim);

    for (let j = 0; j < layer.outDim; j++) {
      let sum = layer.b[j];
      for (let i = 0; i < layer.inDim; i++) {
        sum += current[i] * layer.w[i * layer.outDim + j];
      }
      z[j] = sum;
      if (isOutput) {
        a[j] = sigmoid(sum);
      } else if (net.activation === 'relu') {
        a[j] = sum > 0 ? sum : 0;
      } else {
        a[j] = Math.tanh(sum);
      }
    }

    preActivations.push(z);

    if (!isOutput && training && dropoutRate > 0) {
      const keepProb = 1.0 - dropoutRate;
      const scale = 1.0 / keepProb;
      const mask = new Float64Array(layer.outDim);
      for (let j = 0; j < layer.outDim; j++) {
        if (rng() < keepProb) {
          mask[j] = scale;
          a[j] *= scale;
        } else {
          mask[j] = 0;
          a[j] = 0;
        }
      }
      dropoutMasks.push(mask);
    } else {
      dropoutMasks.push(null);
    }

    activations.push(a);
    current = a;
  }

  return {
    prob: current[0],
    activations,
    preActivations,
    dropoutMasks,
  };
}

function predictProbability(net: NetworkState, x: number[], rng: () => number): number {
  return forwardSample(net, x, false, 0, rng).prob;
}

function evaluateSplit(
  net: NetworkState,
  samples: DataSample[],
  l2Lambda: number,
  rng: () => number
): { loss: number; acc: number; probs: number[] } {
  const eps = 1e-7;
  let totalBce = 0;
  let correct = 0;
  const probs: number[] = new Array(samples.length);

  for (let i = 0; i < samples.length; i++) {
    const p = Math.min(1 - eps, Math.max(eps, predictProbability(net, samples[i].features, rng)));
    probs[i] = p;
    const y = samples[i].label;
    totalBce += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    if ((p >= 0.5 ? 1 : 0) === y) {
      correct++;
    }
  }

  let l2Penalty = 0;
  if (l2Lambda > 0) {
    let wSq = 0;
    for (const layer of net.layers) {
      for (let k = 0; k < layer.w.length; k++) {
        wSq += layer.w[k] * layer.w[k];
      }
    }
    l2Penalty = 0.5 * l2Lambda * wSq;
  }

  const avgLoss = totalBce / Math.max(1, samples.length) + l2Penalty;
  const acc = correct / Math.max(1, samples.length);
  return { loss: avgLoss, acc, probs };
}

function trainOneEpoch(
  net: NetworkState,
  trainSamples: DataSample[],
  config: ModelConfig,
  rng: () => number
): void {
  // Shuffle indices
  const indices = Array.from({ length: trainSamples.length }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }

  const batchSize = Math.max(1, Math.min(config.batchSize, trainSamples.length));
  const beta1 = 0.9;
  const beta2 = 0.999;
  const epsAdam = 1e-8;

  const numLayers = net.layers.length;
  const gradW = net.layers.map((l) => new Float64Array(l.w.length));
  const gradB = net.layers.map((l) => new Float64Array(l.b.length));

  for (let start = 0; start < indices.length; start += batchSize) {
    const end = Math.min(indices.length, start + batchSize);
    const actualBatch = end - start;

    for (let l = 0; l < numLayers; l++) {
      gradW[l].fill(0);
      gradB[l].fill(0);
    }

    for (let bIdx = start; bIdx < end; bIdx++) {
      const sample = trainSamples[indices[bIdx]];
      const { prob, activations, preActivations, dropoutMasks } = forwardSample(
        net,
        sample.features,
        true,
        config.dropoutRate,
        rng
      );

      // Output gradient dL/dz_L = (prob - y) for BCE + sigmoid
      let delta = new Float64Array(1);
      delta[0] = prob - sample.label;

      for (let l = numLayers - 1; l >= 0; l--) {
        const layer = net.layers[l];
        const aPrev = activations[l];

        for (let i = 0; i < layer.inDim; i++) {
          const ai = aPrev[i];
          const rowOffset = i * layer.outDim;
          for (let j = 0; j < layer.outDim; j++) {
            gradW[l][rowOffset + j] += ai * delta[j];
          }
        }
        for (let j = 0; j < layer.outDim; j++) {
          gradB[l][j] += delta[j];
        }

        if (l > 0) {
          const prevLayer = net.layers[l - 1];
          const prevZ = preActivations[l - 1];
          const prevMask = dropoutMasks[l - 1];
          const nextDelta = new Float64Array(layer.inDim);

          for (let i = 0; i < layer.inDim; i++) {
            let err = 0;
            const rowOffset = i * layer.outDim;
            for (let j = 0; j < layer.outDim; j++) {
              err += layer.w[rowOffset + j] * delta[j];
            }
            if (prevMask) {
              err *= prevMask[i];
            }
            if (net.activation === 'relu') {
              nextDelta[i] = prevZ[i] > 0 ? err : 0;
            } else {
              const t = Math.tanh(prevZ[i]);
              nextDelta[i] = err * (1 - t * t);
            }
          }
          delta = nextDelta;
          void prevLayer;
        }
      }
    }

    // Adam update with L2 weight decay
    net.step += 1;
    const biasCorr1 = 1 - Math.pow(beta1, net.step);
    const biasCorr2 = 1 - Math.pow(beta2, net.step);

    for (let l = 0; l < numLayers; l++) {
      const layer = net.layers[l];
      for (let k = 0; k < layer.w.length; k++) {
        const g = gradW[l][k] / actualBatch + config.l2Lambda * layer.w[k];
        layer.mW[k] = beta1 * layer.mW[k] + (1 - beta1) * g;
        layer.vW[k] = beta2 * layer.vW[k] + (1 - beta2) * g * g;
        const mHat = layer.mW[k] / biasCorr1;
        const vHat = layer.vW[k] / biasCorr2;
        layer.w[k] -= (config.learningRate * mHat) / (Math.sqrt(vHat) + epsAdam);
      }

      for (let k = 0; k < layer.b.length; k++) {
        const g = gradB[l][k] / actualBatch;
        layer.mB[k] = beta1 * layer.mB[k] + (1 - beta1) * g;
        layer.vB[k] = beta2 * layer.vB[k] + (1 - beta2) * g * g;
        const mHat = layer.mB[k] / biasCorr1;
        const vHat = layer.vB[k] / biasCorr2;
        layer.b[k] -= (config.learningRate * mHat) / (Math.sqrt(vHat) + epsAdam);
      }
    }
  }
}

function computeRocAndAuc(
  samples: DataSample[],
  probs: number[]
): { rocCurve: RocPoint[]; rocAuc: number; cm: ConfusionMatrix } {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  const pairs = samples.map((s, i) => {
    const pred = probs[i] >= 0.5 ? 1 : 0;
    if (pred === 1 && s.label === 1) tp++;
    else if (pred === 1 && s.label === 0) fp++;
    else if (pred === 0 && s.label === 0) tn++;
    else fn++;
    return { prob: probs[i], label: s.label };
  });

  const totalPos = tp + fn;
  const totalNeg = tn + fp;

  pairs.sort((a, b) => b.prob - a.prob);

  const rocCurve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let curTp = 0;
  let curFp = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) curTp++;
    else curFp++;

    if (i === pairs.length - 1 || pairs[i].prob !== pairs[i + 1].prob) {
      rocCurve.push({
        fpr: totalNeg > 0 ? curFp / totalNeg : 0,
        tpr: totalPos > 0 ? curTp / totalPos : 0,
        threshold: pairs[i].prob,
      });
    }
  }

  let auc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
    const avgY = (rocCurve[i].tpr + rocCurve[i - 1].tpr) / 2;
    auc += dx * avgY;
  }

  return {
    rocCurve,
    rocAuc: auc,
    cm: { tp, fp, tn, fn },
  };
}

function computeDecisionGrid(
  net: NetworkState,
  dataset: SplitDataset,
  rng: () => number,
  resolution = 44
): DecisionGrid | null {
  if (!dataset.is2D) return null;

  const all = [...dataset.train, ...dataset.val, ...dataset.test];
  let xMin = Infinity;
  let xMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;

  for (const s of all) {
    if (s.features[0] < xMin) xMin = s.features[0];
    if (s.features[0] > xMax) xMax = s.features[0];
    if (s.features[1] < yMin) yMin = s.features[1];
    if (s.features[1] > yMax) yMax = s.features[1];
  }

  const padX = (xMax - xMin) * 0.14;
  const padY = (yMax - yMin) * 0.14;
  xMin -= padX;
  xMax += padX;
  yMin -= padY;
  yMax += padY;

  const probabilities: number[] = new Array(resolution * resolution);
  for (let r = 0; r < resolution; r++) {
    const y = yMax - (r / (resolution - 1)) * (yMax - yMin);
    for (let c = 0; c < resolution; c++) {
      const x = xMin + (c / (resolution - 1)) * (xMax - xMin);
      probabilities[r * resolution + c] = predictProbability(net, [x, y], rng);
    }
  }

  return {
    resolution,
    xMin,
    xMax,
    yMin,
    yMax,
    probabilities,
  };
}

export async function runModelTrainingAsync(
  config: ModelConfig,
  dataset: SplitDataset,
  onProgress: (history: EpochRecord[]) => void,
  signal?: AbortSignal,
  chunkSize = 5
): Promise<{
  history: EpochRecord[];
  testMetrics: TestMetrics;
  decisionGrid: DecisionGrid | null;
}> {
  const startTime = performance.now();
  const inputDim = dataset.featureNames.length;
  const net = initNetwork(inputDim, config.hiddenLayers, config.activation, config.seed);
  const rng = createRng(config.seed + 4242);

  const history: EpochRecord[] = [];
  let bestValLoss = Infinity;
  let bestEpoch = 0;
  let bestWeights = cloneWeights(net.layers);
  let waitCount = 0;
  let stoppedEpoch = config.epochs;

  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    if (signal?.aborted) {
      throw new DOMException('Training aborted', 'AbortError');
    }

    trainOneEpoch(net, dataset.train, config, rng);

    const trainEval = evaluateSplit(net, dataset.train, config.l2Lambda, rng);
    const valEval = evaluateSplit(net, dataset.val, config.l2Lambda, rng);
    const weightNorm = computeWeightL2Norm(net.layers);

    history.push({
      epoch,
      trainLoss: trainEval.loss,
      valLoss: valEval.loss,
      trainAcc: trainEval.acc,
      valAcc: valEval.acc,
      weightNorm,
      generalizationGap: valEval.loss - trainEval.loss,
    });

    if (valEval.loss < bestValLoss - config.minDelta) {
      bestValLoss = valEval.loss;
      bestEpoch = epoch;
      bestWeights = cloneWeights(net.layers);
      waitCount = 0;
    } else {
      waitCount += 1;
    }

    if (config.earlyStopping && waitCount >= config.patience && epoch >= 12) {
      stoppedEpoch = epoch;
      restoreWeights(net.layers, bestWeights);
      onProgress([...history]);
      break;
    }

    if (epoch % chunkSize === 0 || epoch === config.epochs) {
      onProgress([...history]);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  // Note: If early stopping wasn't enabled, keep final epoch weights to demonstrate overfitting.
  // If early stopping was enabled and didn't trigger early, restore best checkpoint weights anyway.
  if (config.earlyStopping && stoppedEpoch === config.epochs) {
    restoreWeights(net.layers, bestWeights);
  }

  // Held-out Test Set evaluation (touched strictly once at completion)
  const testEval = evaluateSplit(net, dataset.test, config.l2Lambda, rng);
  // Compute unpenalized BCE on test set alongside accuracy & ROC-AUC for fair cross-model comparison
  const testBceOnly = evaluateSplit(net, dataset.test, 0, rng);
  const { rocCurve, rocAuc, cm } = computeRocAndAuc(dataset.test, testBceOnly.probs);

  const precision = cm.tp + cm.fp > 0 ? cm.tp / (cm.tp + cm.fp) : 0;
  const recall = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  const lastEpoch = history[history.length - 1];
  const decisionGrid = computeDecisionGrid(net, dataset, rng);
  const trainingTimeMs = Math.round(performance.now() - startTime);

  const testMetrics: TestMetrics = {
    testLoss: testBceOnly.loss,
    testAcc: testEval.acc,
    precision,
    recall,
    f1,
    rocAuc,
    confusionMatrix: cm,
    rocCurve,
    finalTrainLoss: lastEpoch.trainLoss,
    finalValLoss: lastEpoch.valLoss,
    bestValLoss,
    bestEpoch,
    stoppedEpoch,
    finalWeightNorm: computeWeightL2Norm(net.layers),
    generalizationGap: testBceOnly.loss - lastEpoch.trainLoss,
    parameterCount: countParameters(net.layers),
    trainingTimeMs,
  };

  return {
    history,
    testMetrics,
    decisionGrid,
  };
}
