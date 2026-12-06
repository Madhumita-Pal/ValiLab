import React from 'react';
import { ExperimentResult, SplitDataset } from '../ml/types';

interface DecisionBoundaryGridProps {
  experiments: ExperimentResult[];
  dataset: SplitDataset;
}

function probToColor(p: number): string {
  // Smooth Rose-tinted dark (#ff2e63 / class 0) -> Obsidian (#141418) -> Emerald-Cyan (#00f5d4 / class 1)
  if (p >= 0.5) {
    const t = Math.min(1, (p - 0.5) * 2);
    const r = Math.round(20 - t * 10);
    const g = Math.round(20 + t * 72);
    const b = Math.round(24 + t * 66);
    return `rgb(${r}, ${g}, ${b})`;
  } else {
    const t = Math.min(1, (0.5 - p) * 2);
    const r = Math.round(20 + t * 76);
    const g = Math.round(20 - t * 4);
    const b = Math.round(24 + t * 16);
    return `rgb(${r}, ${g}, ${b})`;
  }
}

export const DecisionBoundaryGrid: React.FC<DecisionBoundaryGridProps> = ({
  experiments,
  dataset,
}) => {
  if (!dataset.is2D) {
    return (
      <section className="bento-card p-6 space-y-5">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
            High-Dimensional Capacity Profile
          </span>
          <h2 className="text-lg font-extrabold uppercase tracking-tight text-white">
            Weight Norm &amp; Generalization Shrinkage ({dataset.featureNames.length}D)
          </h2>
          <p className="text-xs text-white/60 mt-1">
            2D spatial contours apply to 2-feature manifolds. Below are the exact parameter norms and test metrics for the {dataset.featureNames.length}-dimensional tabular feature space.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          {experiments.map((exp) => {
            const tm = exp.testMetrics;
            const last = exp.history[exp.history.length - 1];
            return (
              <div key={exp.config.id} className="border border-white/10 p-4 bg-[#09090b]">
                <div className="flex items-center gap-2 text-xs font-bold uppercase text-white">
                  <span
                    className="w-2.5 h-2.5 shrink-0"
                    style={{ backgroundColor: exp.config.color }}
                  />
                  <span className="truncate">{exp.config.shortName}</span>
                </div>
                <div className="mt-4 space-y-2 text-xs font-mono tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-white/50">||W||₂ Norm</span>
                    <span className="text-white font-bold">
                      {tm ? tm.finalWeightNorm.toFixed(2) : last ? last.weightNorm.toFixed(2) : '—'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-white/50">Gen. Gap</span>
                    <span className="text-white font-bold">
                      {tm ? tm.generalizationGap.toFixed(3) : last ? last.generalizationGap.toFixed(3) : '—'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-white/50">Test Acc</span>
                    <span className="text-[#00f5d4] font-bold">
                      {tm ? `${(tm.testAcc * 100).toFixed(1)}%` : '—'}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    );
  }

  return (
    <section className="bento-card p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
            Spatial Generalization Surfaces
          </span>
          <h2 className="text-lg font-extrabold uppercase tracking-tight text-white">
            Learned Decision Boundaries on Held-Out Test Points
          </h2>
          <p className="text-xs text-white/60 mt-1">
            Inspect how Baseline carves jagged pockets around outlier points versus smooth manifolds recovered by regularization.
          </p>
        </div>
        <div className="text-xs font-mono text-white/55">
          Test Split: {dataset.test.length} samples · Rose = Class 0 / Emerald = Class 1
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {experiments.map((exp) => {
          const grid = exp.decisionGrid;
          const tm = exp.testMetrics;
          const res = grid?.resolution ?? 44;
          const cellSize = 180 / res;

          return (
            <div
              key={exp.config.id}
              className="border border-white/10 p-3.5 bg-[#09090b] flex flex-col"
            >
              <div className="flex items-center justify-between gap-2 mb-2.5">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="w-2.5 h-2.5 shrink-0"
                    style={{ backgroundColor: exp.config.color }}
                  />
                  <span className="text-xs font-bold uppercase text-white truncate">
                    {exp.config.shortName}
                  </span>
                </div>
                {tm && (
                  <span className="text-xs font-mono tabular-nums font-bold text-[#00f5d4] shrink-0">
                    {(tm.testAcc * 100).toFixed(1)}%
                  </span>
                )}
              </div>

              <div className="aspect-square w-full bg-[#121214] border border-white/10 overflow-hidden flex items-center justify-center">
                {grid ? (
                  <svg
                    viewBox="0 0 180 180"
                    className="w-full h-full block"
                    role="img"
                    aria-label={`${exp.config.name} decision boundary`}
                  >
                    {grid.probabilities.map((p, idx) => {
                      const r = Math.floor(idx / res);
                      const c = idx % res;
                      return (
                        <rect
                          key={idx}
                          x={c * cellSize}
                          y={r * cellSize}
                          width={cellSize + 0.4}
                          height={cellSize + 0.4}
                          fill={probToColor(p)}
                        />
                      );
                    })}

                    {dataset.test.map((sample, sIdx) => {
                      const cx =
                        ((sample.features[0] - grid.xMin) /
                          Math.max(1e-6, grid.xMax - grid.xMin)) *
                        180;
                      const cy =
                        180 -
                        ((sample.features[1] - grid.yMin) /
                          Math.max(1e-6, grid.yMax - grid.yMin)) *
                          180;
                      return (
                        <circle
                          key={sIdx}
                          cx={cx}
                          cy={cy}
                          r={2.5}
                          fill={sample.label === 1 ? '#00f5d4' : '#ff2e63'}
                          stroke="#09090b"
                          strokeWidth={0.9}
                        />
                      );
                    })}
                  </svg>
                ) : (
                  <div className="text-xs font-mono text-white/40 uppercase">
                    {exp.status === 'running' ? 'Computing...' : 'Pending'}
                  </div>
                )}
              </div>

              <div className="mt-2.5 flex items-center justify-between text-[11px] font-mono tabular-nums text-white/60">
                <span>Loss: {tm ? tm.testLoss.toFixed(3) : '—'}</span>
                <span>||W||₂: {tm ? tm.finalWeightNorm.toFixed(1) : '—'}</span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
};
