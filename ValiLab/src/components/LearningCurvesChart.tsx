import React, { useMemo, useRef, useState } from 'react';
import { ExperimentResult } from '../ml/types';

type ChartMetricMode = 'loss' | 'accuracy' | 'gap' | 'norm';

interface LearningCurvesChartProps {
  experiments: ExperimentResult[];
  maxEpochs: number;
}

export const LearningCurvesChart: React.FC<LearningCurvesChartProps> = ({
  experiments,
  maxEpochs,
}) => {
  const [mode, setMode] = useState<ChartMetricMode>('loss');
  const [showTrainCurves, setShowTrainCurves] = useState<boolean>(true);
  const [logScale, setLogScale] = useState<boolean>(false);
  const [hiddenIds, setHiddenIds] = useState<Record<string, boolean>>({});
  const [hoverEpoch, setHoverEpoch] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const toggleModel = (id: string) => {
    setHiddenIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const visibleExperiments = useMemo(
    () => experiments.filter((exp) => !hiddenIds[exp.config.id] && exp.history.length > 0),
    [experiments, hiddenIds]
  );

  const baselineOverfitInfo = useMemo(() => {
    const base = experiments.find((e) => e.config.id === 'baseline');
    if (!base || base.history.length < 10) return null;
    let minLoss = Infinity;
    let minEpoch = 1;
    for (const pt of base.history) {
      if (pt.valLoss < minLoss) {
        minLoss = pt.valLoss;
        minEpoch = pt.epoch;
      }
    }
    const last = base.history[base.history.length - 1];
    if (last.valLoss > minLoss + 0.025 && minEpoch < last.epoch - 4) {
      return { minEpoch, minLoss, finalValLoss: last.valLoss, endEpoch: last.epoch };
    }
    return null;
  }, [experiments]);

  const width = 820;
  const height = 350;
  const padLeft = 56;
  const padRight = 22;
  const padTop = 22;
  const padBottom = 40;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const xMax = Math.max(
    maxEpochs,
    ...experiments.map((e) => (e.history.length > 0 ? e.history[e.history.length - 1].epoch : 0))
  );

  const { yMin, yMax, yTicks } = useMemo(() => {
    if (mode === 'accuracy') {
      return {
        yMin: 0.4,
        yMax: 1.02,
        yTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
      };
    }

    let minV = Infinity;
    let maxV = -Infinity;
    for (const exp of visibleExperiments) {
      for (const h of exp.history) {
        if (mode === 'loss') {
          minV = Math.min(minV, h.valLoss, showTrainCurves ? h.trainLoss : h.valLoss);
          maxV = Math.max(maxV, h.valLoss, showTrainCurves ? h.trainLoss : h.valLoss);
        } else if (mode === 'gap') {
          minV = Math.min(minV, h.generalizationGap);
          maxV = Math.max(maxV, h.generalizationGap);
        } else {
          minV = Math.min(minV, h.weightNorm);
          maxV = Math.max(maxV, h.weightNorm);
        }
      }
    }

    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
      return { yMin: 0, yMax: 1, yTicks: [0, 0.25, 0.5, 0.75, 1.0] };
    }

    if (mode === 'loss' && logScale) {
      const safeMin = Math.max(0.01, minV * 0.85);
      const safeMax = Math.max(safeMin * 2, maxV * 1.12);
      const ticks = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6].filter(
        (t) => t >= safeMin * 0.8 && t <= safeMax * 1.1
      );
      return {
        yMin: safeMin,
        yMax: safeMax,
        yTicks: ticks.length >= 2 ? ticks : [safeMin, safeMax],
      };
    }

    const low = mode === 'gap' ? Math.min(-0.05, minV * 1.1) : 0;
    const high = Math.max(low + 0.1, maxV * 1.1);
    const step = (high - low) / 5;
    const ticks = Array.from({ length: 6 }, (_, i) => low + i * step);
    return { yMin: low, yMax: high, yTicks: ticks };
  }, [visibleExperiments, mode, showTrainCurves, logScale]);

  const toX = (epoch: number) => padLeft + ((epoch - 1) / Math.max(1, xMax - 1)) * plotW;

  const toY = (val: number) => {
    if (mode === 'loss' && logScale) {
      const lMin = Math.log10(Math.max(1e-4, yMin));
      const lMax = Math.log10(Math.max(1e-3, yMax));
      const lv = Math.log10(Math.max(1e-4, val));
      const norm = (lv - lMin) / Math.max(1e-6, lMax - lMin);
      return padTop + plotH - Math.min(1, Math.max(0, norm)) * plotH;
    }
    const norm = (val - yMin) / Math.max(1e-6, yMax - yMin);
    return padTop + plotH - Math.min(1.02, Math.max(-0.02, norm)) * plotH;
  };

  const buildPolyline = (points: { epoch: number; value: number }[]) =>
    points.map((p) => `${toX(p.epoch).toFixed(1)},${toY(p.value).toFixed(1)}`).join(' ');

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    if (relX < padLeft || relX > width - padRight) {
      setHoverEpoch(null);
      return;
    }
    const frac = (relX - padLeft) / plotW;
    const ep = Math.round(1 + frac * (xMax - 1));
    setHoverEpoch(Math.max(1, Math.min(xMax, ep)));
  };

  const formatYLabel = (val: number) => {
    if (mode === 'accuracy') return `${Math.round(val * 100)}%`;
    return val.toFixed(2);
  };

  const xTicks = useMemo(() => {
    const count = 6;
    const step = Math.max(1, Math.round(xMax / count));
    const arr: number[] = [1];
    for (let v = step; v < xMax; v += step) arr.push(v);
    if (arr[arr.length - 1] !== xMax) arr.push(xMax);
    return arr;
  }, [xMax]);

  return (
    <div className="bento-card p-6 space-y-4">
      {/* Toolbar Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
            Telemetry Visual
          </span>
          <h3 className="text-base font-extrabold uppercase tracking-tight text-white">
            Learning Curves &amp; Regularization Dynamics
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center border border-white/10 bg-[#09090b]">
            {(
              [
                { id: 'loss', label: 'Loss Curves' },
                { id: 'accuracy', label: 'Accuracy' },
                { id: 'gap', label: 'Gen. Gap' },
                { id: 'norm', label: 'Weight ||W||₂' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setMode(tab.id)}
                className={`px-3 py-1.5 font-mono text-[11px] uppercase transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  mode === tab.id
                    ? 'bg-[#d9ff00] text-black font-bold'
                    : 'text-white/60 hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {(mode === 'loss' || mode === 'accuracy') && (
            <button
              type="button"
              onClick={() => setShowTrainCurves((s) => !s)}
              className={`px-2.5 py-1.5 font-mono text-[11px] uppercase border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                showTrainCurves
                  ? 'bg-white text-black border-white font-bold'
                  : 'bg-[#09090b] text-white/60 border-white/15 hover:text-white'
              }`}
            >
              {showTrainCurves ? 'Hide Train' : 'Show Train'}
            </button>
          )}

          {mode === 'loss' && (
            <button
              type="button"
              onClick={() => setLogScale((s) => !s)}
              className={`px-2.5 py-1.5 font-mono text-[11px] uppercase border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                logScale
                  ? 'bg-[#00f5d4] text-black border-[#00f5d4] font-bold'
                  : 'bg-[#09090b] text-white/60 border-white/15 hover:text-white'
              }`}
            >
              {logScale ? 'Log Y' : 'Linear Y'}
            </button>
          )}
        </div>
      </div>

      {/* Model Series Toggle Strip */}
      <div className="flex flex-wrap items-center gap-2 pb-3 border-b border-white/10">
        {experiments.map((exp) => {
          const isHidden = !!hiddenIds[exp.config.id];
          const last = exp.history[exp.history.length - 1];
          return (
            <button
              key={exp.config.id}
              type="button"
              onClick={() => toggleModel(exp.config.id)}
              className={`inline-flex items-center gap-2 px-3 py-1.5 text-xs border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                isHidden
                  ? 'bg-[#09090b] border-white/10 text-white/35'
                  : 'bg-[#09090b] border-white/20 text-white hover:border-white/40'
              }`}
            >
              <span
                className="w-3 h-0.5 inline-block"
                style={{ backgroundColor: isHidden ? 'rgba(255,255,255,0.2)' : exp.config.color }}
              />
              <span className="font-semibold">{exp.config.shortName}</span>
              {last && (
                <span className="font-mono tabular-nums text-[11px] text-white/60">
                  {mode === 'loss' && `val ${last.valLoss.toFixed(3)}`}
                  {mode === 'accuracy' && `${(last.valAcc * 100).toFixed(1)}%`}
                  {mode === 'gap' && `Δ ${last.generalizationGap.toFixed(3)}`}
                  {mode === 'norm' && `${last.weightNorm.toFixed(1)}`}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Main SVG Plot */}
      <div className="relative">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverEpoch(null)}
          className="w-full h-auto cursor-crosshair select-none bg-[#09090b] border border-white/10"
          role="img"
          aria-label="Comparative learning curves chart"
        >
          {/* Baseline overfitting divergence region */}
          {mode === 'loss' && baselineOverfitInfo && !hiddenIds['baseline'] && (
            <g>
              <rect
                x={toX(baselineOverfitInfo.minEpoch)}
                y={padTop}
                width={Math.max(
                  0,
                  toX(baselineOverfitInfo.endEpoch) - toX(baselineOverfitInfo.minEpoch)
                )}
                height={plotH}
                fill="#ff2e63"
                opacity={0.11}
              />
              <line
                x1={toX(baselineOverfitInfo.minEpoch)}
                y1={padTop}
                x2={toX(baselineOverfitInfo.minEpoch)}
                y2={padTop + plotH}
                stroke="#ff2e63"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              <text
                x={toX(baselineOverfitInfo.minEpoch) + 6}
                y={padTop + 14}
                fontSize={10}
                fontFamily="Geist Mono, monospace"
                fill="#ff2e63"
              >
                OVERFIT ZONE (EP {baselineOverfitInfo.minEpoch}+)
              </text>
            </g>
          )}

          {/* Horizontal grid lines & Y-axis ticks */}
          {yTicks.map((t, i) => {
            const y = toY(t);
            return (
              <g key={i}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="rgba(255,255,255,0.07)"
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize={10}
                  fontFamily="Geist Mono, monospace"
                  fill="rgba(255,255,255,0.55)"
                >
                  {formatYLabel(t)}
                </text>
              </g>
            );
          })}

          {/* Zero line for Generalization Gap */}
          {mode === 'gap' && (
            <line
              x1={padLeft}
              y1={toY(0)}
              x2={width - padRight}
              y2={toY(0)}
              stroke="rgba(255,255,255,0.35)"
              strokeWidth={1}
              strokeDasharray="4 4"
            />
          )}

          {/* X-axis ticks */}
          {xTicks.map((ep) => {
            const x = toX(ep);
            return (
              <g key={ep}>
                <line
                  x1={x}
                  y1={padTop}
                  x2={x}
                  y2={padTop + plotH}
                  stroke="rgba(255,255,255,0.04)"
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={height - 14}
                  textAnchor="middle"
                  fontSize={10}
                  fontFamily="Geist Mono, monospace"
                  fill="rgba(255,255,255,0.55)"
                >
                  EP {ep}
                </text>
              </g>
            );
          })}

          {/* Plot Border Axes */}
          <line
            x1={padLeft}
            y1={padTop}
            x2={padLeft}
            y2={padTop + plotH}
            stroke="rgba(255,255,255,0.22)"
            strokeWidth={1}
          />
          <line
            x1={padLeft}
            y1={padTop + plotH}
            x2={width - padRight}
            y2={padTop + plotH}
            stroke="rgba(255,255,255,0.22)"
            strokeWidth={1}
          />

          {/* Curves */}
          {visibleExperiments.map((exp) => {
            const { id, color } = exp.config;
            const hist = exp.history;
            if (hist.length < 2) return null;

            if (mode === 'loss') {
              const valPts = hist.map((h) => ({ epoch: h.epoch, value: h.valLoss }));
              const trainPts = hist.map((h) => ({ epoch: h.epoch, value: h.trainLoss }));
              const bestEp = exp.testMetrics?.bestEpoch;
              const bestPt = bestEp ? hist.find((h) => h.epoch === bestEp) : null;

              return (
                <g key={id}>
                  {showTrainCurves && (
                    <polyline
                      fill="none"
                      stroke={color}
                      strokeWidth={1.3}
                      strokeDasharray="4 3"
                      opacity={0.45}
                      points={buildPolyline(trainPts)}
                    />
                  )}
                  <polyline
                    fill="none"
                    stroke={color}
                    strokeWidth={2.3}
                    strokeLinejoin="round"
                    points={buildPolyline(valPts)}
                  />
                  {exp.config.earlyStopping && bestPt && (
                    <rect
                      x={toX(bestPt.epoch) - 3.5}
                      y={toY(bestPt.valLoss) - 3.5}
                      width={7}
                      height={7}
                      fill="#09090b"
                      stroke={color}
                      strokeWidth={2}
                    />
                  )}
                </g>
              );
            }

            if (mode === 'accuracy') {
              const valPts = hist.map((h) => ({ epoch: h.epoch, value: h.valAcc }));
              const trainPts = hist.map((h) => ({ epoch: h.epoch, value: h.trainAcc }));
              return (
                <g key={id}>
                  {showTrainCurves && (
                    <polyline
                      fill="none"
                      stroke={color}
                      strokeWidth={1.3}
                      strokeDasharray="4 3"
                      opacity={0.45}
                      points={buildPolyline(trainPts)}
                    />
                  )}
                  <polyline
                    fill="none"
                    stroke={color}
                    strokeWidth={2.3}
                    strokeLinejoin="round"
                    points={buildPolyline(valPts)}
                  />
                </g>
              );
            }

            if (mode === 'gap') {
              const gapPts = hist.map((h) => ({
                epoch: h.epoch,
                value: h.generalizationGap,
              }));
              return (
                <polyline
                  key={id}
                  fill="none"
                  stroke={color}
                  strokeWidth={2.3}
                  strokeLinejoin="round"
                  points={buildPolyline(gapPts)}
                />
              );
            }

            const normPts = hist.map((h) => ({ epoch: h.epoch, value: h.weightNorm }));
            return (
              <polyline
                key={id}
                fill="none"
                stroke={color}
                strokeWidth={2.3}
                strokeLinejoin="round"
                points={buildPolyline(normPts)}
              />
            );
          })}

          {/* Interactive Crosshair Probe */}
          {hoverEpoch !== null && (
            <g>
              <line
                x1={toX(hoverEpoch)}
                y1={padTop}
                x2={toX(hoverEpoch)}
                y2={padTop + plotH}
                stroke="#d9ff00"
                strokeWidth={1}
                strokeDasharray="2 2"
              />
              {visibleExperiments.map((exp) => {
                const pt = exp.history.find((h) => h.epoch === hoverEpoch);
                if (!pt) return null;
                const val =
                  mode === 'loss'
                    ? pt.valLoss
                    : mode === 'accuracy'
                      ? pt.valAcc
                      : mode === 'gap'
                        ? pt.generalizationGap
                        : pt.weightNorm;
                return (
                  <circle
                    key={exp.config.id}
                    cx={toX(pt.epoch)}
                    cy={toY(val)}
                    r={3.8}
                    fill={exp.config.color}
                    stroke="#09090b"
                    strokeWidth={1.5}
                  />
                );
              })}
            </g>
          )}
        </svg>

        {/* Crosshair Readout Bar */}
        <div className="mt-2 px-3.5 py-2.5 bg-[#09090b] border border-white/10 flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums">
          <span className="text-[#d9ff00] font-bold uppercase">
            {hoverEpoch !== null ? `Epoch ${hoverEpoch}` : 'Probe: Hover Chart'}
          </span>
          <div className="flex flex-wrap items-center gap-4">
            {visibleExperiments.map((exp) => {
              const target =
                hoverEpoch !== null
                  ? exp.history.find((h) => h.epoch === hoverEpoch) ??
                    exp.history[exp.history.length - 1]
                  : exp.history[exp.history.length - 1];
              if (!target) return null;
              return (
                <div key={exp.config.id} className="flex items-center gap-1.5">
                  <span
                    className="w-2 h-2 inline-block"
                    style={{ backgroundColor: exp.config.color }}
                  />
                  <span className="text-white/70">{exp.config.shortName}:</span>
                  {mode === 'loss' && (
                    <span className="text-white">
                      {target.valLoss.toFixed(3)} / {target.trainLoss.toFixed(3)}
                    </span>
                  )}
                  {mode === 'accuracy' && (
                    <span className="text-white">
                      {(target.valAcc * 100).toFixed(1)}% / {(target.trainAcc * 100).toFixed(1)}%
                    </span>
                  )}
                  {mode === 'gap' && (
                    <span className="text-white">{target.generalizationGap.toFixed(3)}</span>
                  )}
                  {mode === 'norm' && (
                    <span className="text-white">{target.weightNorm.toFixed(2)}</span>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
