import React, { useMemo } from 'react';
import { Download, FileText } from 'lucide-react';
import { ExperimentResult, SplitDataset } from '../ml/types';

interface FindingsReportProps {
  experiments: ExperimentResult[];
  dataset: SplitDataset;
  compact?: boolean;
}

function triggerDownload(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const FindingsReport: React.FC<FindingsReportProps> = ({
  experiments,
  dataset,
  compact = false,
}) => {
  const completed = useMemo(
    () => experiments.filter((e) => e.testMetrics !== null),
    [experiments]
  );

  const report = useMemo(() => {
    if (completed.length === 0) return null;

    const baseline = completed.find((e) => e.config.id === 'baseline') ?? completed[0];
    const baseTm = baseline.testMetrics!;

    const sortedByLoss = [...completed].sort(
      (a, b) => a.testMetrics!.testLoss - b.testMetrics!.testLoss
    );
    const winner = sortedByLoss[0];
    const winTm = winner.testMetrics!;

    const dropout = completed.find((e) => e.config.id === 'dropout');
    const l2 = completed.find((e) => e.config.id === 'l2_decay');
    const early = completed.find((e) => e.config.id === 'early_stopping');

    const valRebound = baseTm.finalValLoss - baseTm.bestValLoss;
    const lossImprovementPct =
      baseTm.testLoss > 0
        ? ((baseTm.testLoss - winTm.testLoss) / baseTm.testLoss) * 100
        : 0;
    const normReductionPct =
      l2?.testMetrics && baseTm.finalWeightNorm > 0
        ? ((baseTm.finalWeightNorm - l2.testMetrics.finalWeightNorm) /
            baseTm.finalWeightNorm) *
          100
        : 0;

    return {
      baseline,
      baseTm,
      winner,
      winTm,
      dropout,
      l2,
      early,
      valRebound,
      lossImprovementPct,
      normReductionPct,
    };
  }, [completed]);

  const handleExportMarkdown = () => {
    if (!report) return;
    const lines = [
      `# Model Validation & Regularization Findings Report`,
      ``,
      `## 1. Dataset & Leakage-Free Preprocessing`,
      `- **Dataset**: ${dataset.config.name} (${dataset.rawSamples.length} total samples, ${dataset.featureNames.length} features)`,
      `- **Stratified Splits**: Train = ${dataset.train.length}, Validation = ${dataset.val.length}, Held-Out Test = ${dataset.test.length}`,
      `- **Normalization**: Z-score standardization fit strictly on training split.`,
      ``,
      `## 2. Overfitting Diagnosis (Baseline)`,
      `- **Baseline Best Validation Loss**: ${report.baseTm.bestValLoss.toFixed(4)} at Epoch ${report.baseTm.bestEpoch}`,
      `- **Baseline Final Validation Loss**: ${report.baseTm.finalValLoss.toFixed(4)} (rebound of +${report.valRebound.toFixed(4)})`,
      `- **Baseline Generalization Gap (Test Loss - Train Loss)**: ${report.baseTm.generalizationGap.toFixed(4)}`,
      ``,
      `## 3. Held-Out Test Evaluation Summary`,
      `| Model | Test Loss | Test Acc | ROC-AUC | F1 | ||W||_2 |`,
      `| --- | ---: | ---: | ---: | ---: | ---: |`,
      ...completed.map((e) => {
        const t = e.testMetrics!;
        return `| ${e.config.name} | ${t.testLoss.toFixed(4)} | ${(t.testAcc * 100).toFixed(1)}% | ${t.rocAuc.toFixed(4)} | ${t.f1.toFixed(4)} | ${t.finalWeightNorm.toFixed(2)} |`;
      }),
      ``,
      `## 4. Production Deployment Recommendation`,
      `Deploy **${report.winner.config.name}**, achieving Test Loss ${report.winTm.testLoss.toFixed(4)} (${report.lossImprovementPct.toFixed(1)}% lower than Baseline), Test Accuracy ${(report.winTm.testAcc * 100).toFixed(1)}%, and ROC-AUC ${report.winTm.rocAuc.toFixed(4)}.`,
    ];
    triggerDownload('validation-regularization-report.md', lines.join('\n'), 'text/markdown');
  };

  const handleExportCsv = () => {
    const header =
      'model_id,model_name,epoch,train_loss,val_loss,train_acc,val_acc,weight_norm,generalization_gap';
    const rows: string[] = [header];
    for (const exp of completed) {
      for (const h of exp.history) {
        rows.push(
          [
            exp.config.id,
            `"${exp.config.name}"`,
            h.epoch,
            h.trainLoss.toFixed(6),
            h.valLoss.toFixed(6),
            h.trainAcc.toFixed(6),
            h.valAcc.toFixed(6),
            h.weightNorm.toFixed(6),
            h.generalizationGap.toFixed(6),
          ].join(',')
        );
      }
    }
    triggerDownload('learning-curves-telemetry.csv', rows.join('\n'), 'text/csv');
  };

  return (
    <section className="space-y-4">
      {!compact && (
        <div className="bento-card p-6 flex flex-wrap items-center justify-between gap-4">
          <div>
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
              Empirical Synthesis
            </span>
            <h2 className="text-lg font-extrabold uppercase tracking-tight text-white">
              Validation Report &amp; Deployment Summary
            </h2>
          </div>

          <div className="flex items-center gap-3">
            <button
              type="button"
              disabled={!report}
              onClick={handleExportCsv}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 font-mono text-[11px] uppercase font-bold text-white bg-[#09090b] border border-white/20 hover:border-[#d9ff00] disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 text-[#d9ff00]" />
              Export Curves CSV
            </button>
            <button
              type="button"
              disabled={!report}
              onClick={handleExportMarkdown}
              className="inline-flex items-center gap-1.5 px-4 py-2 font-mono text-[11px] uppercase font-bold text-black bg-[#d9ff00] hover:bg-[#ebff66] disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5" />
              Export Report (.md)
            </button>
          </div>
        </div>
      )}

      {!report ? (
        <div className="bento-card p-8 text-center font-mono text-xs uppercase text-white/50">
          Run the validation suite to synthesize empirical findings.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
          <article className="bento-card p-6 space-y-2.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#ff2e63] block">
              Diagnostic
            </span>
            <h3 className="font-mono text-xs font-bold uppercase text-white">
              Memorization Profile (Ep {report.baseTm.bestEpoch})
            </h3>
            <p className="text-xs leading-relaxed text-white/65">
              Baseline reached minimum validation loss{' '}
              <span className="font-mono font-bold text-white">{report.baseTm.bestValLoss.toFixed(3)}</span>{' '}
              at epoch <span className="font-mono font-bold text-white">{report.baseTm.bestEpoch}</span>, then rebounded by{' '}
              <span className="font-mono font-bold text-[#ff2e63]">+{report.valRebound.toFixed(3)}</span> to{' '}
              <span className="font-mono font-bold text-white">{report.baseTm.finalValLoss.toFixed(3)}</span> while train loss collapsed to{' '}
              <span className="font-mono">{report.baseTm.finalTrainLoss.toFixed(3)}</span>.
            </p>
          </article>

          <article className="bento-card p-6 space-y-2.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block">
              Mechanism
            </span>
            <h3 className="font-mono text-xs font-bold uppercase text-white">
              Gap &amp; Norm Mitigation
            </h3>
            <p className="text-xs leading-relaxed text-white/65">
              {report.l2?.testMetrics && (
                <>
                  L2 decay reduced weight norm ||W||₂ by{' '}
                  <span className="font-mono font-bold text-[#d9ff00]">{report.normReductionPct.toFixed(1)}%</span>{' '}
                  (<span className="font-mono">{report.baseTm.finalWeightNorm.toFixed(1)}</span> →{' '}
                  <span className="font-mono">{report.l2.testMetrics.finalWeightNorm.toFixed(1)}</span>).{' '}
                </>
              )}
              {report.dropout?.testMetrics && (
                <>
                  Dropout achieved{' '}
                  <span className="font-mono font-bold text-[#38bdf8]">
                    {(report.dropout.testMetrics.testAcc * 100).toFixed(1)}%
                  </span>{' '}
                  test accuracy with gap{' '}
                  <span className="font-mono">{report.dropout.testMetrics.generalizationGap.toFixed(3)}</span>.{' '}
                </>
              )}
              {report.early?.testMetrics && (
                <>
                  Early stopping halted at epoch{' '}
                  <span className="font-mono font-bold text-white">{report.early.testMetrics.stoppedEpoch}</span>.
                </>
              )}
            </p>
          </article>

          <article className="bento-card p-6 space-y-2.5">
            <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#00f5d4] block">
              Result
            </span>
            <h3 className="font-mono text-xs font-bold uppercase text-white">
              Deploy {report.winner.config.shortName}
            </h3>
            <p className="text-xs leading-relaxed text-white/65">
              Recommended variant:{' '}
              <span className="font-bold text-white">{report.winner.config.name}</span>. Delivered{' '}
              <span className="font-mono font-bold text-[#00f5d4]">
                {report.lossImprovementPct >= 0
                  ? `${report.lossImprovementPct.toFixed(1)}% BCE loss reduction`
                  : `${Math.abs(report.lossImprovementPct).toFixed(1)}% loss delta`}
              </span>{' '}
              vs Baseline with{' '}
              <span className="font-mono font-bold text-white">{(report.winTm.testAcc * 100).toFixed(1)}%</span> test accuracy and{' '}
              <span className="font-mono font-bold text-white">{report.winTm.rocAuc.toFixed(3)}</span> ROC-AUC.
            </p>
          </article>
        </div>
      )}
    </section>
  );
};
