import React, { useRef, useState } from 'react';
import { Upload, RotateCcw } from 'lucide-react';
import { DATASET_CATALOG, parseCsvDataset } from '../ml/datasets';
import { DataSample, DatasetConfig, DatasetId, SplitDataset } from '../ml/types';

interface DatasetPanelProps {
  config: DatasetConfig;
  dataset: SplitDataset;
  isRunning: boolean;
  onUpdateConfig: (updater: (prev: DatasetConfig) => DatasetConfig) => void;
  onLoadCustomCsv: (samples: DataSample[], featureNames: string[], fileName: string) => void;
  onResetDefaults: () => void;
}

export const DatasetPanel: React.FC<DatasetPanelProps> = ({
  config,
  dataset,
  isRunning,
  onUpdateConfig,
  onLoadCustomCsv,
  onResetDefaults,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvName, setCsvName] = useState<string | null>(null);
  const [activePreviewSplit, setActivePreviewSplit] = useState<'train' | 'val' | 'test'>('train');

  const handleSelectDataset = (id: Exclude<DatasetId, 'custom_csv'>) => {
    setCsvError(null);
    const meta = DATASET_CATALOG[id];
    onUpdateConfig((prev) => ({
      ...prev,
      id,
      name: meta.name,
      description: meta.description,
      sampleCount: meta.defaultSamples,
      noiseLevel: meta.defaultNoise,
      labelNoise: meta.defaultLabelNoise,
    }));
  };

  const handleSplitChange = (trainPct: number, valPct: number) => {
    const clampedTrain = Math.min(80, Math.max(30, trainPct));
    const maxVal = 90 - clampedTrain;
    const clampedVal = Math.min(maxVal, Math.max(10, valPct));
    const testPct = 100 - clampedTrain - clampedVal;
    onUpdateConfig((prev) => ({
      ...prev,
      trainRatio: clampedTrain / 100,
      valRatio: clampedVal / 100,
      testRatio: testPct / 100,
    }));
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const text = String(ev.target?.result ?? '');
      const parsed = parseCsvDataset(text);
      if (parsed.error) {
        setCsvError(parsed.error);
      } else {
        setCsvError(null);
        setCsvName(file.name);
        onLoadCustomCsv(parsed.samples, parsed.featureNames, file.name);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const trainPct = Math.round(config.trainRatio * 100);
  const valPct = Math.round(config.valRatio * 100);
  const testPct = Math.max(5, 100 - trainPct - valPct);

  const previewSamples =
    activePreviewSplit === 'train'
      ? dataset.train.slice(0, 6)
      : activePreviewSplit === 'val'
        ? dataset.val.slice(0, 6)
        : dataset.test.slice(0, 6);

  const allPts = [
    ...dataset.train.map((s) => ({ s, split: 'train' as const })),
    ...dataset.val.map((s) => ({ s, split: 'val' as const })),
    ...dataset.test.map((s) => ({ s, split: 'test' as const })),
  ];
  let xMin = -2.8;
  let xMax = 2.8;
  let yMin = -2.8;
  let yMax = 2.8;
  if (allPts.length > 0) {
    xMin = Math.min(...allPts.map((p) => p.s.features[0])) - 0.3;
    xMax = Math.max(...allPts.map((p) => p.s.features[0])) + 0.3;
    yMin = Math.min(...allPts.map((p) => p.s.features[1])) - 0.3;
    yMax = Math.max(...allPts.map((p) => p.s.features[1])) + 0.3;
  }

  return (
    <section className="bento-card p-6 space-y-6">
      <div className="pb-5 border-b border-white/10 flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
            Data Pipeline &amp; Standardization
          </span>
          <h2 className="text-lg font-extrabold uppercase tracking-tight text-white">
            Dataset Preprocessing &amp; Stratified Splitting
          </h2>
          <p className="text-xs text-white/60 mt-1">
            Z-score standardization is fit strictly on the training partition to prevent validation and test leakage.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileUpload}
            className="hidden"
          />
          <button
            type="button"
            disabled={isRunning}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-2 px-3.5 py-2 font-mono text-[11px] uppercase font-bold text-white bg-[#09090b] border border-white/20 hover:border-[#d9ff00] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 text-[#d9ff00]" />
            Upload CSV
          </button>
          <button
            type="button"
            disabled={isRunning}
            onClick={onResetDefaults}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 font-mono text-[11px] uppercase font-bold text-white/70 hover:text-white border border-white/10 hover:border-white/30 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
      </div>

      {csvError && (
        <div className="px-4 py-3 bg-[#ff2e63]/15 border border-[#ff2e63] text-xs font-mono text-[#ff2e63]">
          CSV Import Error: {csvError}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left column: Dataset choice + Split ratios + Noise controls */}
        <div className="lg:col-span-5 space-y-6">
          <div>
            <span className="block font-mono text-[10px] font-bold text-[#d9ff00] uppercase tracking-[0.2em] mb-2.5">
              Benchmark Dataset
            </span>
            <div className="grid grid-cols-2 gap-2">
              {(Object.keys(DATASET_CATALOG) as Exclude<DatasetId, 'custom_csv'>[]).map((id) => {
                const item = DATASET_CATALOG[id];
                const active = config.id === id;
                return (
                  <button
                    key={id}
                    type="button"
                    disabled={isRunning}
                    onClick={() => handleSelectDataset(id)}
                    className={`text-left px-3.5 py-3 border transition-colors cursor-pointer disabled:opacity-60 ${
                      active
                        ? 'bg-[#09090b] border-[#d9ff00] text-white'
                        : 'bg-[#09090b]/60 border-white/10 text-white/70 hover:border-white/30 hover:text-white'
                    }`}
                  >
                    <div className="text-xs font-bold truncate">{item.name}</div>
                    <div className="text-[11px] font-mono text-white/50 mt-1 truncate">
                      {item.is2D ? '2D Spatial' : '10D Tabular'} · {item.defaultSamples} rows
                    </div>
                  </button>
                );
              })}
            </div>
            {config.id === 'custom_csv' && csvName && (
              <div className="mt-2.5 text-xs text-[#00f5d4] font-mono">
                Active CSV: {csvName} ({dataset.rawSamples.length} rows, {dataset.featureNames.length} features)
              </div>
            )}
          </div>

          <div className="pt-4 border-t border-white/10 space-y-4">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] font-bold text-[#d9ff00] uppercase tracking-[0.2em]">
                Stratified Split Allocation
              </span>
              <span className="text-xs font-mono tabular-nums text-white">
                {trainPct}% / {valPct}% / {testPct}%
              </span>
            </div>

            <div className="h-2.5 w-full overflow-hidden flex bg-white/10">
              <div
                style={{ width: `${trainPct}%` }}
                className="bg-[#38bdf8] transition-all duration-150"
                title={`Train ${trainPct}%`}
              />
              <div
                style={{ width: `${valPct}%` }}
                className="bg-[#d9ff00] transition-all duration-150"
                title={`Validation ${valPct}%`}
              />
              <div
                style={{ width: `${testPct}%` }}
                className="bg-[#00f5d4] transition-all duration-150"
                title={`Test ${testPct}%`}
              />
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="bg-[#09090b] border border-white/10 p-2.5">
                <div className="text-[#38bdf8] font-mono text-[10px] uppercase">Train</div>
                <div className="font-display text-xl text-white tabular-nums mt-0.5">
                  {dataset.train.length}
                </div>
                <div className="text-[10px] font-mono tabular-nums text-white/50">
                  {dataset.classBalance.train[0]} / {dataset.classBalance.train[1]}
                </div>
              </div>
              <div className="bg-[#09090b] border border-white/10 p-2.5">
                <div className="text-[#d9ff00] font-mono text-[10px] uppercase">Validation</div>
                <div className="font-display text-xl text-white tabular-nums mt-0.5">
                  {dataset.val.length}
                </div>
                <div className="text-[10px] font-mono tabular-nums text-white/50">
                  {dataset.classBalance.val[0]} / {dataset.classBalance.val[1]}
                </div>
              </div>
              <div className="bg-[#09090b] border border-white/10 p-2.5">
                <div className="text-[#00f5d4] font-mono text-[10px] uppercase">Test</div>
                <div className="font-display text-xl text-white tabular-nums mt-0.5">
                  {dataset.test.length}
                </div>
                <div className="text-[10px] font-mono tabular-nums text-white/50">
                  {dataset.classBalance.test[0]} / {dataset.classBalance.test[1]}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 pt-1">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="train-ratio-slider" className="font-mono text-[11px] text-white/70">
                    Train %
                  </label>
                  <span className="font-mono tabular-nums text-white">{trainPct}%</span>
                </div>
                <input
                  id="train-ratio-slider"
                  type="range"
                  min={35}
                  max={75}
                  step={5}
                  disabled={isRunning}
                  value={trainPct}
                  onChange={(e) => handleSplitChange(Number(e.target.value), valPct)}
                  className="w-full precision-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="val-ratio-slider" className="font-mono text-[11px] text-white/70">
                    Validation %
                  </label>
                  <span className="font-mono tabular-nums text-white">{valPct}%</span>
                </div>
                <input
                  id="val-ratio-slider"
                  type="range"
                  min={10}
                  max={35}
                  step={5}
                  disabled={isRunning}
                  value={valPct}
                  onChange={(e) => handleSplitChange(trainPct, Number(e.target.value))}
                  className="w-full precision-slider"
                />
              </div>
            </div>
          </div>

          {config.id !== 'custom_csv' && (
            <div className="pt-4 border-t border-white/10 grid grid-cols-3 gap-4">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sample-count-slider" className="font-mono text-[11px] text-white/70">
                    Rows
                  </label>
                  <span className="font-mono tabular-nums text-white">{config.sampleCount}</span>
                </div>
                <input
                  id="sample-count-slider"
                  type="range"
                  min={180}
                  max={800}
                  step={20}
                  disabled={isRunning}
                  value={config.sampleCount}
                  onChange={(e) =>
                    onUpdateConfig((prev) => ({ ...prev, sampleCount: Number(e.target.value) }))
                  }
                  className="w-full precision-slider"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="feature-noise-slider" className="font-mono text-[11px] text-white/70">
                    Noise σ
                  </label>
                  <span className="font-mono tabular-nums text-white">
                    {config.noiseLevel.toFixed(2)}
                  </span>
                </div>
                <input
                  id="feature-noise-slider"
                  type="range"
                  min={0.05}
                  max={0.5}
                  step={0.01}
                  disabled={isRunning}
                  value={config.noiseLevel}
                  onChange={(e) =>
                    onUpdateConfig((prev) => ({ ...prev, noiseLevel: Number(e.target.value) }))
                  }
                  className="w-full precision-slider"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="label-noise-slider" className="font-mono text-[11px] text-white/70">
                    Label Flip
                  </label>
                  <span className="font-mono tabular-nums text-white">
                    {Math.round(config.labelNoise * 100)}%
                  </span>
                </div>
                <input
                  id="label-noise-slider"
                  type="range"
                  min={0}
                  max={0.18}
                  step={0.01}
                  disabled={isRunning}
                  value={config.labelNoise}
                  onChange={(e) =>
                    onUpdateConfig((prev) => ({ ...prev, labelNoise: Number(e.target.value) }))
                  }
                  className="w-full precision-slider"
                />
              </div>
            </div>
          )}
        </div>

        {/* Right column: Feature Scatter Plot + Standardized Sample Preview */}
        <div className="lg:col-span-7 grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="border border-white/10 p-4 bg-[#09090b]">
            <div className="flex items-center justify-between mb-3">
              <div className="font-mono text-xs font-bold uppercase text-white">
                Feature Projection
              </div>
              <div className="text-[11px] font-mono text-white/50 truncate max-w-[140px]">
                {dataset.featureNames[0]} × {dataset.featureNames[1]}
              </div>
            </div>

            <svg
              viewBox="0 0 320 230"
              className="w-full h-auto bg-[#09090b] border border-white/10"
              role="img"
              aria-label="Standardized dataset scatter plot across train, validation, and test splits"
            >
              {[0.25, 0.5, 0.75].map((frac) => (
                <g key={frac}>
                  <line
                    x1={frac * 320}
                    y1={0}
                    x2={frac * 320}
                    y2={230}
                    stroke="rgba(255,255,255,0.06)"
                    strokeWidth={1}
                  />
                  <line
                    x1={0}
                    y1={frac * 230}
                    x2={320}
                    y2={frac * 230}
                    stroke="rgba(255,255,255,0.06)"
                    strokeWidth={1}
                  />
                </g>
              ))}
              {allPts.map((pt, idx) => {
                const cx = ((pt.s.features[0] - xMin) / Math.max(1e-6, xMax - xMin)) * 296 + 12;
                const cy = 218 - ((pt.s.features[1] - yMin) / Math.max(1e-6, yMax - yMin)) * 206;
                const fill = pt.s.label === 1 ? '#00f5d4' : '#ff2e63';
                const opacity = pt.split === 'train' ? 0.9 : pt.split === 'val' ? 0.65 : 0.75;
                if (pt.split === 'test') {
                  return (
                    <rect
                      key={idx}
                      x={cx - 2.3}
                      y={cy - 2.3}
                      width={4.6}
                      height={4.6}
                      fill="none"
                      stroke={fill}
                      strokeWidth={1.3}
                      opacity={opacity}
                    />
                  );
                }
                return (
                  <circle
                    key={idx}
                    cx={cx}
                    cy={cy}
                    r={pt.split === 'train' ? 2.8 : 2.5}
                    fill={pt.split === 'val' ? 'none' : fill}
                    stroke={fill}
                    strokeWidth={pt.split === 'val' ? 1.3 : 0}
                    opacity={opacity}
                  />
                );
              })}
            </svg>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-white/60">
              <span>Class 0 (Rose) · Class 1 (Emerald)</span>
              <span>● Train · ○ Val · □ Test</span>
            </div>
          </div>

          <div className="border border-white/10 p-4 bg-[#09090b] flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between gap-2 mb-3">
                <span className="font-mono text-xs font-bold uppercase text-white">
                  Z-Score Fit Samples
                </span>
                <div className="flex items-center border border-white/10 bg-[#121214]">
                  {(['train', 'val', 'test'] as const).map((splitKey) => (
                    <button
                      key={splitKey}
                      type="button"
                      onClick={() => setActivePreviewSplit(splitKey)}
                      className={`px-2.5 py-1 font-mono text-[10px] uppercase transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        activePreviewSplit === splitKey
                          ? 'bg-[#d9ff00] text-black font-bold'
                          : 'text-white/60 hover:text-white'
                      }`}
                    >
                      {splitKey}
                    </button>
                  ))}
                </div>
              </div>

              <div className="text-[11px] text-white/55 mb-3 font-mono tabular-nums">
                μ₀={dataset.featureStats[0]?.trainMean.toFixed(3)} σ₀=
                {dataset.featureStats[0]?.trainStd.toFixed(3)} · μ₁=
                {dataset.featureStats[1]?.trainMean.toFixed(3)} σ₁=
                {dataset.featureStats[1]?.trainStd.toFixed(3)}
              </div>

              <div className="overflow-x-auto border border-white/10">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-[#121214] border-b border-white/10 text-[10px] font-mono uppercase text-white/55">
                      <th className="py-2 px-2.5">#</th>
                      <th className="py-2 px-2.5">z[0]</th>
                      <th className="py-2 px-2.5">z[1]</th>
                      {dataset.featureNames.length > 2 && <th className="py-2 px-2.5">dim</th>}
                      <th className="py-2 px-2.5 text-right">y</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/10 text-xs font-mono tabular-nums">
                    {previewSamples.map((row, i) => (
                      <tr key={i} className="text-white/85">
                        <td className="py-1.5 px-2.5 text-white/40">{i + 1}</td>
                        <td className="py-1.5 px-2.5">{row.features[0].toFixed(3)}</td>
                        <td className="py-1.5 px-2.5">{row.features[1].toFixed(3)}</td>
                        {dataset.featureNames.length > 2 && (
                          <td className="py-1.5 px-2.5 text-white/45">+{dataset.featureNames.length - 2}f</td>
                        )}
                        <td className="py-1.5 px-2.5 text-right font-bold text-[#d9ff00]">
                          {row.label}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="mt-3 pt-3 border-t border-white/10 text-[11px] font-mono text-white/50">
              Scaler parameters fit exclusively on {dataset.train.length} training rows.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
