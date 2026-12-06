import React, { useMemo, useState } from 'react';
import { ExperimentResult } from '../ml/types';

interface TestEvaluationSectionProps {
  experiments: ExperimentResult[];
}

export const TestEvaluationSection: React.FC<TestEvaluationSectionProps> = ({ experiments }) => {
  const completed = useMemo(
    () => experiments.filter((e) => e.testMetrics !== null),
    [experiments]
  );

  const [selectedCmId, setSelectedCmId] = useState<string>('combined');

  const baselineMetrics = useMemo(
    () => experiments.find((e) => e.config.id === 'baseline')?.testMetrics ?? null,
    [experiments]
  );

  const bestTestLoss = useMemo(() => {
    if (completed.length === 0) return Infinity;
    return Math.min(...completed.map((e) => e.testMetrics!.testLoss));
  }, [completed]);

  const bestTestAcc = useMemo(() => {
    if (completed.length === 0) return -Infinity;
    return Math.max(...completed.map((e) => e.testMetrics!.testAcc));
  }, [completed]);

  const bestRocAuc = useMemo(() => {
    if (completed.length === 0) return -Infinity;
    return Math.max(...completed.map((e) => e.testMetrics!.rocAuc));
  }, [completed]);

  const selectedModel =
    completed.find((e) => e.config.id === selectedCmId) ?? completed[0] ?? null;

  return (
    <section className="bento-card p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-white/10">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
            Held-Out Benchmark
          </span>
          <h2 className="text-lg font-extrabold uppercase tracking-tight text-white">
            Test Set Evaluation, ROC-AUC &amp; Confusion Matrix
          </h2>
        </div>
        {baselineMetrics && (
          <div className="text-xs font-mono tabular-nums text-white/65">
            Baseline Ref: Loss {baselineMetrics.testLoss.toFixed(3)} · Acc{' '}
            {(baselineMetrics.testAcc * 100).toFixed(1)}%
          </div>
        )}
      </div>

      {/* Tabular Comparison Table */}
      <div className="overflow-x-auto border border-white/10 bg-[#09090b]">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="bg-[#121214] border-b border-white/10 text-[10px] font-mono uppercase tracking-wider text-white/55">
              <th className="py-3 px-4">Model Variant</th>
              <th className="py-3 px-3 text-right">Test Loss</th>
              <th className="py-3 px-3 text-right">Test Acc</th>
              <th className="py-3 px-3 text-right">ROC-AUC</th>
              <th className="py-3 px-3 text-right">F1 Score</th>
              <th className="py-3 px-3 text-right">Gen. Gap</th>
              <th className="py-3 px-3 text-right">||W||₂</th>
              <th className="py-3 px-3 text-right">Best Ep</th>
              <th className="py-3 px-4 text-right">Δ vs Base</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/10 text-xs">
            {experiments.map((exp) => {
              const tm = exp.testMetrics;
              const isBestLoss = tm !== null && Math.abs(tm.testLoss - bestTestLoss) < 1e-6;
              const isBestAcc = tm !== null && Math.abs(tm.testAcc - bestTestAcc) < 1e-6;
              const isBestAuc = tm !== null && Math.abs(tm.rocAuc - bestRocAuc) < 1e-6;
              const deltaLoss =
                tm && baselineMetrics ? tm.testLoss - baselineMetrics.testLoss : null;

              return (
                <tr key={exp.config.id} className="hover:bg-white/[0.03] transition-colors">
                  <td className="py-3 px-4">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="w-2.5 h-2.5 shrink-0"
                        style={{ backgroundColor: exp.config.color }}
                      />
                      <span className="font-bold text-white whitespace-nowrap">
                        {exp.config.name}
                      </span>
                    </div>
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {tm ? (
                      <span className={isBestLoss ? 'font-bold text-[#00f5d4]' : 'text-white/85'}>
                        {tm.testLoss.toFixed(3)}
                        {isBestLoss ? ' (Best)' : ''}
                      </span>
                    ) : (
                      <span className="text-white/30">—</span>
                    )}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {tm ? (
                      <span className={isBestAcc ? 'font-bold text-[#00f5d4]' : 'text-white/85'}>
                        {(tm.testAcc * 100).toFixed(1)}%
                      </span>
                    ) : (
                      <span className="text-white/30">—</span>
                    )}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {tm ? (
                      <span className={isBestAuc ? 'font-bold text-[#00f5d4]' : 'text-white/85'}>
                        {tm.rocAuc.toFixed(3)}
                      </span>
                    ) : (
                      <span className="text-white/30">—</span>
                    )}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-white/75">
                    {tm ? tm.f1.toFixed(3) : '—'}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">
                    {tm ? (
                      <span
                        className={
                          tm.generalizationGap > 0.25
                            ? 'text-[#ff2e63] font-bold'
                            : 'text-white/80'
                        }
                      >
                        {tm.generalizationGap >= 0 ? '+' : ''}
                        {tm.generalizationGap.toFixed(3)}
                      </span>
                    ) : (
                      '—'
                    )}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-white/75">
                    {tm ? tm.finalWeightNorm.toFixed(2) : '—'}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-white/75">
                    {tm ? `${tm.bestEpoch}/${tm.stoppedEpoch}` : '—'}
                  </td>
                  <td className="py-3 px-4 text-right font-mono tabular-nums">
                    {deltaLoss !== null ? (
                      exp.config.id === 'baseline' ? (
                        <span className="text-white/40">REF</span>
                      ) : (
                        <span
                          className={
                            deltaLoss < -0.005
                              ? 'text-[#00f5d4] font-bold'
                              : deltaLoss > 0.005
                                ? 'text-[#ff2e63] font-bold'
                                : 'text-white/70'
                          }
                        >
                          {deltaLoss > 0 ? '+' : ''}
                          {deltaLoss.toFixed(3)}
                        </span>
                      )
                    ) : (
                      '—'
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* ROC Curve Comparison & Confusion Matrix Inspector */}
      {completed.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-2">
          <div className="lg:col-span-7 border border-white/10 p-4 bg-[#09090b]">
            <div className="flex items-center justify-between mb-3">
              <h3 className="font-mono text-xs font-bold uppercase text-[#d9ff00]">
                Held-Out Test ROC Curves
              </h3>
              <span className="text-[11px] font-mono text-white/50">
                TPR vs FPR across decision thresholds
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
              <div className="md:col-span-7">
                <svg
                  viewBox="0 0 280 240"
                  className="w-full h-auto bg-[#121214] border border-white/10"
                  role="img"
                  aria-label="ROC curve comparison on held-out test set"
                >
                  {[0.25, 0.5, 0.75].map((f) => (
                    <g key={f}>
                      <line
                        x1={38 + f * 224}
                        y1={14}
                        x2={38 + f * 224}
                        y2={208}
                        stroke="rgba(255,255,255,0.06)"
                      />
                      <line
                        x1={38}
                        y1={14 + f * 194}
                        x2={262}
                        y2={14 + f * 194}
                        stroke="rgba(255,255,255,0.06)"
                      />
                    </g>
                  ))}
                  <line
                    x1={38}
                    y1={208}
                    x2={262}
                    y2={14}
                    stroke="rgba(255,255,255,0.25)"
                    strokeWidth={1}
                    strokeDasharray="4 4"
                  />
                  <line x1={38} y1={14} x2={38} y2={208} stroke="rgba(255,255,255,0.3)" strokeWidth={1} />
                  <line x1={38} y1={208} x2={262} y2={208} stroke="rgba(255,255,255,0.3)" strokeWidth={1} />

                  <text
                    x={150}
                    y={230}
                    textAnchor="middle"
                    fontSize={10}
                    fontFamily="Geist Mono, monospace"
                    fill="rgba(255,255,255,0.55)"
                  >
                    False Positive Rate (FPR)
                  </text>
                  <text
                    x={14}
                    y={112}
                    textAnchor="middle"
                    fontSize={10}
                    fontFamily="Geist Mono, monospace"
                    fill="rgba(255,255,255,0.55)"
                    transform="rotate(-90 14 112)"
                  >
                    True Positive Rate
                  </text>

                  {completed.map((exp) => {
                    const pts = exp.testMetrics!.rocCurve
                      .map((p) => {
                        const x = 38 + p.fpr * 224;
                        const y = 208 - p.tpr * 194;
                        return `${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(' ');
                    return (
                      <polyline
                        key={exp.config.id}
                        fill="none"
                        stroke={exp.config.color}
                        strokeWidth={2.2}
                        points={pts}
                      />
                    );
                  })}
                </svg>
              </div>

              <div className="md:col-span-5 space-y-2">
                {completed.map((exp) => (
                  <div
                    key={exp.config.id}
                    className="flex items-center justify-between text-xs py-2 border-b border-white/10 last:border-b-0"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-0.5 shrink-0"
                        style={{ backgroundColor: exp.config.color }}
                      />
                      <span className="text-white/80 truncate">{exp.config.shortName}</span>
                    </div>
                    <span className="font-mono tabular-nums font-bold text-white">
                      AUC {exp.testMetrics!.rocAuc.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Confusion Matrix Inspector */}
          <div className="lg:col-span-5 border border-white/10 p-4 bg-[#09090b] flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between gap-2 mb-4">
                <h3 className="font-mono text-xs font-bold uppercase text-[#d9ff00]">
                  Confusion Matrix
                </h3>
                <select
                  aria-label="Select model for confusion matrix"
                  value={selectedModel?.config.id ?? ''}
                  onChange={(e) => setSelectedCmId(e.target.value)}
                  className="text-xs font-mono bg-[#121214] border border-white/20 px-2.5 py-1.5 text-white focus:outline-2 focus:outline-[#d9ff00]"
                >
                  {completed.map((exp) => (
                    <option key={exp.config.id} value={exp.config.id}>
                      {exp.config.shortName}
                    </option>
                  ))}
                </select>
              </div>

              {selectedModel?.testMetrics && (
                <div className="space-y-4">
                  <div className="grid grid-cols-3 gap-2 text-center text-xs">
                    <div />
                    <div className="font-mono text-[10px] uppercase text-white/50 py-1">Pred 0</div>
                    <div className="font-mono text-[10px] uppercase text-white/50 py-1">Pred 1</div>

                    <div className="font-mono text-[10px] uppercase text-white/50 flex items-center justify-end pr-2">
                      Actual 0
                    </div>
                    <div className="bg-[#00f5d4]/10 border border-[#00f5d4]/40 py-3">
                      <div className="font-display text-2xl tabular-nums font-bold text-[#00f5d4]">
                        {selectedModel.testMetrics.confusionMatrix.tn}
                      </div>
                      <div className="text-[10px] font-mono text-[#00f5d4]/80 uppercase">True Neg</div>
                    </div>
                    <div className="bg-[#ff2e63]/10 border border-[#ff2e63]/40 py-3">
                      <div className="font-display text-2xl tabular-nums font-bold text-[#ff2e63]">
                        {selectedModel.testMetrics.confusionMatrix.fp}
                      </div>
                      <div className="text-[10px] font-mono text-[#ff2e63]/80 uppercase">False Pos</div>
                    </div>

                    <div className="font-mono text-[10px] uppercase text-white/50 flex items-center justify-end pr-2">
                      Actual 1
                    </div>
                    <div className="bg-[#ff2e63]/10 border border-[#ff2e63]/40 py-3">
                      <div className="font-display text-2xl tabular-nums font-bold text-[#ff2e63]">
                        {selectedModel.testMetrics.confusionMatrix.fn}
                      </div>
                      <div className="text-[10px] font-mono text-[#ff2e63]/80 uppercase">False Neg</div>
                    </div>
                    <div className="bg-[#00f5d4]/10 border border-[#00f5d4]/40 py-3">
                      <div className="font-display text-2xl tabular-nums font-bold text-[#00f5d4]">
                        {selectedModel.testMetrics.confusionMatrix.tp}
                      </div>
                      <div className="text-[10px] font-mono text-[#00f5d4]/80 uppercase">True Pos</div>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-2 pt-3 border-t border-white/10 text-xs font-mono tabular-nums">
                    <div>
                      <span className="text-white/50 block text-[10px] uppercase">Precision</span>
                      <span className="font-bold text-white text-sm">
                        {(selectedModel.testMetrics.precision * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-white/50 block text-[10px] uppercase">Recall</span>
                      <span className="font-bold text-white text-sm">
                        {(selectedModel.testMetrics.recall * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-white/50 block text-[10px] uppercase">F1 Score</span>
                      <span className="font-bold text-white text-sm">
                        {selectedModel.testMetrics.f1.toFixed(3)}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
