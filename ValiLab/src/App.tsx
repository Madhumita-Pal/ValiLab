import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { DatasetPanel } from './components/DatasetPanel';
import { DecisionBoundaryGrid } from './components/DecisionBoundaryGrid';
import { ExperimentControls } from './components/ExperimentControls';
import { FindingsReport } from './components/FindingsReport';
import { LearningCurvesChart } from './components/LearningCurvesChart';
import { TestEvaluationSection } from './components/TestEvaluationSection';
import { buildSplitDataset, DATASET_CATALOG } from './ml/datasets';
import { runModelTrainingAsync } from './ml/mlp';
import {
  buildSuiteConfigs,
  DEFAULT_ARCHITECTURE,
  DEFAULT_DATASET_CONFIG,
  DEFAULT_REG_PARAMS,
  RegularizationHyperparams,
  SharedArchitecture,
} from './ml/presets';
import { DataSample, DatasetConfig, ExperimentResult, SplitDataset } from './ml/types';

type WorkspaceTab = 'curves' | 'dataset' | 'boundaries' | 'evaluation' | 'report';

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('curves');
  const [datasetConfig, setDatasetConfig] = useState<DatasetConfig>(DEFAULT_DATASET_CONFIG);
  const [customData, setCustomData] = useState<{
    samples: DataSample[];
    featureNames: string[];
  } | null>(null);

  const [arch, setArch] = useState<SharedArchitecture>(DEFAULT_ARCHITECTURE);
  const [reg, setReg] = useState<RegularizationHyperparams>(DEFAULT_REG_PARAMS);

  const splitDataset: SplitDataset = useMemo(
    () => buildSplitDataset(datasetConfig, customData ?? undefined),
    [datasetConfig, customData]
  );

  const suiteConfigs = useMemo(() => buildSuiteConfigs(arch, reg, datasetConfig.seed), [
    arch,
    reg,
    datasetConfig.seed,
  ]);

  const [experiments, setExperiments] = useState<ExperimentResult[]>(() =>
    suiteConfigs.map((config) => ({
      config,
      status: 'idle',
      history: [],
      testMetrics: null,
      decisionGrid: null,
    }))
  );

  const [isRunning, setIsRunning] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  const syncIdleConfigs = useCallback((nextConfigs: typeof suiteConfigs) => {
    setExperiments((prev) =>
      nextConfigs.map((cfg) => {
        const existing = prev.find((p) => p.config.id === cfg.id);
        if (existing) {
          return { ...existing, config: cfg };
        }
        return {
          config: cfg,
          status: 'idle',
          history: [],
          testMetrics: null,
          decisionGrid: null,
        };
      })
    );
  }, []);

  useEffect(() => {
    if (!isRunning) {
      syncIdleConfigs(suiteConfigs);
    }
  }, [suiteConfigs, isRunning, syncIdleConfigs]);

  const stopTraining = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsRunning(false);
    setExperiments((prev) =>
      prev.map((e) => (e.status === 'running' ? { ...e, status: 'idle' } : e))
    );
  }, []);

  const runFullSuite = useCallback(
    async (targetDataset: SplitDataset, targetConfigs: typeof suiteConfigs) => {
      abortControllerRef.current?.abort();
      const controller = new AbortController();
      abortControllerRef.current = controller;

      setIsRunning(true);
      setExperiments(
        targetConfigs.map((config) => ({
          config,
          status: 'idle',
          history: [],
          testMetrics: null,
          decisionGrid: null,
        }))
      );

      try {
        for (let i = 0; i < targetConfigs.length; i++) {
          const cfg = targetConfigs[i];
          if (controller.signal.aborted) break;

          setExperiments((prev) =>
            prev.map((item) =>
              item.config.id === cfg.id
                ? {
                    ...item,
                    config: cfg,
                    status: 'running',
                    history: [],
                    testMetrics: null,
                    decisionGrid: null,
                  }
                : item
            )
          );

          const result = await runModelTrainingAsync(
            cfg,
            targetDataset,
            (history) => {
              setExperiments((prev) =>
                prev.map((item) =>
                  item.config.id === cfg.id ? { ...item, history } : item
                )
              );
            },
            controller.signal,
            6
          );

          setExperiments((prev) =>
            prev.map((item) =>
              item.config.id === cfg.id
                ? {
                    ...item,
                    status: 'completed',
                    history: result.history,
                    testMetrics: result.testMetrics,
                    decisionGrid: result.decisionGrid,
                  }
                : item
            )
          );
        }
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          console.error('Suite training error:', err);
        }
      } finally {
        if (abortControllerRef.current === controller) {
          setIsRunning(false);
          abortControllerRef.current = null;
        }
      }
    },
    []
  );

  const runSingleVariant = useCallback(
    async (variantId: string) => {
      if (isRunning) return;
      const cfg = suiteConfigs.find((c) => c.id === variantId);
      if (!cfg) return;

      const controller = new AbortController();
      abortControllerRef.current = controller;
      setIsRunning(true);

      setExperiments((prev) =>
        prev.map((item) =>
          item.config.id === cfg.id
            ? {
                ...item,
                config: cfg,
                status: 'running',
                history: [],
                testMetrics: null,
                decisionGrid: null,
              }
            : item
        )
      );

      try {
        const result = await runModelTrainingAsync(
          cfg,
          splitDataset,
          (history) => {
            setExperiments((prev) =>
              prev.map((item) =>
                item.config.id === cfg.id ? { ...item, history } : item
              )
            );
          },
          controller.signal,
          6
        );

        setExperiments((prev) =>
          prev.map((item) =>
            item.config.id === cfg.id
              ? {
                  ...item,
                  status: 'completed',
                  history: result.history,
                  testMetrics: result.testMetrics,
                  decisionGrid: result.decisionGrid,
                }
              : item
          )
        );
      } catch (err) {
        if ((err as Error).name !== 'AbortError') {
          console.error('Single variant training error:', err);
        }
      } finally {
        setIsRunning(false);
        abortControllerRef.current = null;
      }
    },
    [isRunning, suiteConfigs, splitDataset]
  );

  useEffect(() => {
    void runFullSuite(splitDataset, suiteConfigs);
    return () => {
      abortControllerRef.current?.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleLoadCustomCsv = (samples: DataSample[], featureNames: string[], fileName: string) => {
    setCustomData({ samples, featureNames });
    setDatasetConfig((prev) => ({
      ...prev,
      id: 'custom_csv',
      name: `Custom CSV (${fileName})`,
      description: 'User-uploaded numeric classification dataset.',
      sampleCount: samples.length,
    }));
  };

  const handleResetDefaults = () => {
    setCustomData(null);
    const meta = DATASET_CATALOG.moons;
    setDatasetConfig({
      ...DEFAULT_DATASET_CONFIG,
      name: meta.name,
      description: meta.description,
    });
    setArch(DEFAULT_ARCHITECTURE);
    setReg(DEFAULT_REG_PARAMS);
  };

  const baselineExp = experiments.find((e) => e.config.id === 'baseline');
  const completedExps = experiments.filter((e) => e.testMetrics !== null);
  const bestExp =
    completedExps.length > 0
      ? [...completedExps].sort((a, b) => a.testMetrics!.testLoss - b.testMetrics!.testLoss)[0]
      : null;

  const baselineOverfitDelta =
    baselineExp?.testMetrics
      ? baselineExp.testMetrics.finalValLoss - baselineExp.testMetrics.bestValLoss
      : null;

  const minBestValLoss =
    completedExps.length > 0
      ? Math.min(...completedExps.map((e) => e.testMetrics!.bestValLoss))
      : null;

  const bestTestAcc =
    completedExps.length > 0
      ? Math.max(...completedExps.map((e) => e.testMetrics!.testAcc))
      : null;

  return (
    <div className="min-h-screen bg-[#09090b] text-white flex flex-col lg:flex-row">
      {/* Left Fixed Control Sidebar */}
      <ExperimentControls
        dataset={splitDataset}
        arch={arch}
        reg={reg}
        isRunning={isRunning}
        onChangeArch={setArch}
        onChangeReg={setReg}
        onRunSuite={() => void runFullSuite(splitDataset, suiteConfigs)}
        onStopSuite={stopTraining}
      />

      {/* Main Neon Workbench Area */}
      <div className="flex-1 min-w-0 flex flex-col p-6 lg:p-10 gap-7">
        {/* Workspace Header */}
        <header className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b-2 border-[#d9ff00]">
          <nav aria-label="Workbench Views" className="flex flex-wrap items-center gap-6 lg:gap-8">
            {(
              [
                { id: 'curves', label: 'Learning Curves' },
                { id: 'dataset', label: 'Dataset & Splits' },
                { id: 'boundaries', label: 'Decision Surfaces' },
                { id: 'evaluation', label: 'ROC-AUC & Matrix' },
                { id: 'report', label: 'Validation Report' },
              ] as const
            ).map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`text-xs font-extrabold uppercase tracking-wider transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    active
                      ? 'text-white underline underline-offset-8 decoration-2 decoration-[#d9ff00]'
                      : 'text-white/45 hover:text-white/80'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div
            className={`px-3 py-1 font-mono text-[11px] font-bold uppercase whitespace-nowrap shrink-0 ${
              isRunning
                ? 'bg-[#d9ff00] text-black'
                : completedExps.length === experiments.length
                  ? 'bg-[#00f5d4] text-black'
                  : 'bg-white/15 text-white'
            }`}
          >
            {isRunning
              ? '● TRAINING ACTIVE'
              : completedExps.length === experiments.length
                ? '● SUITE COMPLETE'
                : '○ READY'}
          </div>
        </header>

        {/* Tab Views */}
        {activeTab === 'curves' && (
          <div className="space-y-6">
            {/* 3-Column Bento Grid: Overfit Signal Card + Live Learning Curves */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
              {/* Left Signal Card */}
              <div className="xl:col-span-4 bento-card p-6 flex flex-col justify-between">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
                    Validation Alert
                  </span>
                  <h2 className="text-xl font-extrabold uppercase tracking-tight text-white">
                    Overfit Signal
                  </h2>

                  <div className="font-display text-6xl font-bold leading-none text-[#ff2e63] my-5 tabular-nums">
                    {baselineOverfitDelta !== null
                      ? `+${baselineOverfitDelta.toFixed(3)}`
                      : baselineExp?.status === 'running'
                        ? 'RUN'
                        : '—'}
                  </div>

                  <p className="font-mono text-[11px] text-white/55 uppercase tracking-wider leading-relaxed">
                    {baselineExp?.testMetrics
                      ? baselineOverfitDelta !== null && baselineOverfitDelta > 0.025
                        ? `Baseline diverged after Epoch ${baselineExp.testMetrics.bestEpoch} on ${datasetConfig.name}.`
                        : `Baseline converged stably on ${datasetConfig.name}.`
                      : 'Monitoring baseline validation loss divergence.'}
                  </p>
                </div>

                {/* Variant Execution Strip */}
                <div className="mt-6 pt-4 border-t border-white/10 space-y-2">
                  <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-white/45 block mb-2">
                    Variant Status ({completedExps.length}/{experiments.length})
                  </span>
                  {experiments.map((exp) => {
                    const last = exp.history[exp.history.length - 1];
                    return (
                      <div
                        key={exp.config.id}
                        className="flex items-center justify-between gap-2 text-xs py-1"
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span
                            className="w-2.5 h-2.5 shrink-0"
                            style={{ backgroundColor: exp.config.color }}
                          />
                          <span className="font-semibold text-white/90 truncate">
                            {exp.config.shortName}
                          </span>
                        </div>
                        <div className="flex items-center gap-2.5 shrink-0">
                          <span className="font-mono text-[11px] tabular-nums text-white/65">
                            {exp.testMetrics
                              ? `${(exp.testMetrics.testAcc * 100).toFixed(1)}%`
                              : last
                                ? `ep ${last.epoch}`
                                : 'idle'}
                          </span>
                          <button
                            type="button"
                            disabled={isRunning}
                            onClick={() => void runSingleVariant(exp.config.id)}
                            title={`Re-run ${exp.config.shortName}`}
                            className="text-white/40 hover:text-[#d9ff00] disabled:opacity-30 cursor-pointer transition-colors"
                          >
                            <RefreshCw className="w-3 h-3" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Min Val Loss & Best Test Acc footer */}
                <div className="mt-5 pt-4 border-t border-white/10 flex justify-between items-end">
                  <div>
                    <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-white/45 block">
                      Min Val Loss
                    </span>
                    <div className="font-display text-2xl font-bold text-white tabular-nums">
                      {minBestValLoss !== null ? minBestValLoss.toFixed(3) : '—'}
                    </div>
                  </div>
                  <div className="text-right">
                    <span className="font-mono text-[10px] uppercase tracking-[0.18em] text-white/45 block">
                      Best Test Acc
                    </span>
                    <div className="font-display text-2xl font-bold text-[#00f5d4] tabular-nums">
                      {bestTestAcc !== null ? `${(bestTestAcc * 100).toFixed(1)}%` : '—'}
                    </div>
                  </div>
                </div>
              </div>

              {/* Right 8-col Chart */}
              <div className="xl:col-span-8 flex flex-col">
                <LearningCurvesChart experiments={experiments} maxEpochs={arch.epochs} />
              </div>
            </div>

            {/* 3-Column Empirical Findings Summary Strip */}
            <FindingsReport experiments={experiments} dataset={splitDataset} compact />
          </div>
        )}

        {activeTab === 'dataset' && (
          <DatasetPanel
            config={datasetConfig}
            dataset={splitDataset}
            isRunning={isRunning}
            onUpdateConfig={setDatasetConfig}
            onLoadCustomCsv={handleLoadCustomCsv}
            onResetDefaults={handleResetDefaults}
          />
        )}

        {activeTab === 'boundaries' && (
          <DecisionBoundaryGrid experiments={experiments} dataset={splitDataset} />
        )}

        {activeTab === 'evaluation' && <TestEvaluationSection experiments={experiments} />}

        {activeTab === 'report' && (
          <div className="space-y-6">
            <FindingsReport experiments={experiments} dataset={splitDataset} />
            <TestEvaluationSection experiments={experiments} />
          </div>
        )}

        <footer className="mt-auto pt-4 border-t border-white/10 flex flex-wrap items-center justify-between gap-4 font-mono text-[11px] text-white/45">
          <span>ValiLab · Neural Network Validation &amp; Regularization Suite</span>
          <span>
            {bestExp?.testMetrics
              ? `Best Variant: ${bestExp.config.shortName} (${(bestExp.testMetrics.testAcc * 100).toFixed(1)}% Test Acc)`
              : `Dataset: ${datasetConfig.name}`}
          </span>
        </footer>
      </div>
    </div>
  );
}
