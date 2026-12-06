import React from 'react';
import { Play, Square } from 'lucide-react';
import { RegularizationHyperparams, SharedArchitecture } from '../ml/presets';
import { SplitDataset } from '../ml/types';

interface ExperimentControlsProps {
  dataset: SplitDataset;
  arch: SharedArchitecture;
  reg: RegularizationHyperparams;
  isRunning: boolean;
  onChangeArch: (updater: (prev: SharedArchitecture) => SharedArchitecture) => void;
  onChangeReg: (updater: (prev: RegularizationHyperparams) => RegularizationHyperparams) => void;
  onRunSuite: () => void;
  onStopSuite: () => void;
}

const ARCH_PRESETS: { label: string; layers: number[] }[] = [
  { label: 'Compact [24, 24]', layers: [24, 24] },
  { label: 'Standard [48, 48]', layers: [48, 48] },
  { label: 'Deep [64, 48, 32]', layers: [64, 48, 32] },
  { label: 'Wide [96, 64]', layers: [96, 64] },
];

export const ExperimentControls: React.FC<ExperimentControlsProps> = ({
  dataset,
  arch,
  reg,
  isRunning,
  onChangeArch,
  onChangeReg,
  onRunSuite,
  onStopSuite,
}) => {
  const activeArchKey = JSON.stringify(arch.hiddenLayers);

  return (
    <aside className="w-full lg:w-[320px] shrink-0 bg-black border-b lg:border-b-0 lg:border-r border-white/10 p-6 lg:p-7 flex flex-col gap-6 lg:min-h-screen lg:sticky lg:top-0 lg:max-h-screen lg:overflow-y-auto">
      <div>
        <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-1">
          Regularization Workbench
        </span>
        <h1 className="font-display text-3xl font-bold uppercase tracking-tight text-white">
          ValiLab
        </h1>
      </div>

      {/* Training Partition Spec Card */}
      <div>
        <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-2">
          Active Partition
        </span>
        <div className="border border-white/10 bg-[#121214] p-3.5">
          <div className="text-lg font-extrabold text-white tabular-nums">
            {dataset.train.length} Train Samples
          </div>
          <div className="mt-1 font-mono text-[11px] text-white/55 tabular-nums">
            {dataset.val.length} Val · {dataset.test.length} Test · {dataset.featureNames.length}D
          </div>
        </div>
      </div>

      {/* Architecture Spec Selector */}
      <div>
        <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-2">
          MLP Architecture
        </span>
        <div className="space-y-1.5">
          {ARCH_PRESETS.map((preset) => {
            const isSelected = JSON.stringify(preset.layers) === activeArchKey;
            return (
              <button
                key={preset.label}
                type="button"
                disabled={isRunning}
                onClick={() =>
                  onChangeArch((prev) => ({ ...prev, hiddenLayers: preset.layers }))
                }
                className={`w-full text-left px-3.5 py-2.5 font-mono text-xs border transition-colors cursor-pointer disabled:opacity-50 ${
                  isSelected
                    ? 'bg-[#121214] border-[#d9ff00] text-white font-bold'
                    : 'bg-[#121214] border-white/10 text-white/65 hover:border-white/30 hover:text-white'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Activation + Optimization Controls */}
      <div className="space-y-4 pt-2 border-t border-white/10">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#d9ff00] block mb-2">
            Activation
          </span>
          <div className="grid grid-cols-2 border border-white/10 bg-[#121214]">
            {(['relu', 'tanh'] as const).map((act) => (
              <button
                key={act}
                type="button"
                disabled={isRunning}
                onClick={() => onChangeArch((prev) => ({ ...prev, activation: act }))}
                className={`py-2 font-mono text-xs uppercase transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  arch.activation === act
                    ? 'bg-[#d9ff00] text-black font-bold'
                    : 'text-white/60 hover:text-white'
                }`}
              >
                {act}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label
              htmlFor="lr-slider"
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#d9ff00]"
            >
              Learning Rate (η)
            </label>
            <span className="font-mono text-xs text-white tabular-nums">
              {arch.learningRate.toFixed(3)}
            </span>
          </div>
          <input
            id="lr-slider"
            type="range"
            min={0.005}
            max={0.05}
            step={0.005}
            disabled={isRunning}
            value={arch.learningRate}
            onChange={(e) =>
              onChangeArch((prev) => ({ ...prev, learningRate: Number(e.target.value) }))
            }
            className="w-full precision-slider"
          />
        </div>

        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label
              htmlFor="epochs-slider"
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#d9ff00]"
            >
              Max Epochs
            </label>
            <span className="font-mono text-xs text-white tabular-nums">{arch.epochs}</span>
          </div>
          <input
            id="epochs-slider"
            type="range"
            min={60}
            max={240}
            step={15}
            disabled={isRunning}
            value={arch.epochs}
            onChange={(e) =>
              onChangeArch((prev) => ({ ...prev, epochs: Number(e.target.value) }))
            }
            className="w-full precision-slider"
          />
        </div>
      </div>

      {/* Regularization Hyperparameters */}
      <div className="space-y-4 pt-2 border-t border-white/10">
        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label
              htmlFor="dropout-slider"
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#d9ff00]"
            >
              Dropout Rate (p)
            </label>
            <span className="font-mono text-xs text-[#38bdf8] font-bold tabular-nums">
              {reg.dropoutRate.toFixed(2)}
            </span>
          </div>
          <input
            id="dropout-slider"
            type="range"
            min={0.1}
            max={0.65}
            step={0.05}
            disabled={isRunning}
            value={reg.dropoutRate}
            onChange={(e) =>
              onChangeReg((prev) => ({ ...prev, dropoutRate: Number(e.target.value) }))
            }
            className="w-full precision-slider"
          />
        </div>

        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label
              htmlFor="l2-slider"
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#d9ff00]"
            >
              L2 Decay (λ)
            </label>
            <span className="font-mono text-xs text-[#d9ff00] font-bold tabular-nums">
              {reg.l2Lambda.toFixed(3)}
            </span>
          </div>
          <input
            id="l2-slider"
            type="range"
            min={0.002}
            max={0.05}
            step={0.002}
            disabled={isRunning}
            value={reg.l2Lambda}
            onChange={(e) =>
              onChangeReg((prev) => ({ ...prev, l2Lambda: Number(e.target.value) }))
            }
            className="w-full precision-slider"
          />
        </div>

        <div>
          <div className="flex justify-between items-center mb-1.5">
            <label
              htmlFor="patience-slider"
              className="font-mono text-[10px] uppercase tracking-[0.18em] text-[#d9ff00]"
            >
              Early Stop Patience
            </label>
            <span className="font-mono text-xs text-[#a78bfa] font-bold tabular-nums">
              {reg.patience} ep
            </span>
          </div>
          <input
            id="patience-slider"
            type="range"
            min={4}
            max={30}
            step={2}
            disabled={isRunning}
            value={reg.patience}
            onChange={(e) =>
              onChangeReg((prev) => ({ ...prev, patience: Number(e.target.value) }))
            }
            className="w-full precision-slider"
          />
        </div>
      </div>

      {/* Primary Action Button anchored at bottom */}
      <div className="mt-auto pt-4">
        {isRunning ? (
          <button
            type="button"
            onClick={onStopSuite}
            className="w-full inline-flex items-center justify-center gap-2 bg-[#ff2e63] hover:bg-[#e11d48] text-white py-3.5 px-4 font-mono text-xs font-bold uppercase tracking-wider transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            Stop Training
          </button>
        ) : (
          <button
            type="button"
            onClick={onRunSuite}
            className="w-full inline-flex items-center justify-center gap-2 bg-[#d9ff00] hover:bg-[#ebff66] text-black py-3.5 px-4 font-mono text-xs font-bold uppercase tracking-wider transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Run Validation Suite
          </button>
        )}
      </div>
    </aside>
  );
};
