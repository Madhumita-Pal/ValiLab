# ValiLab — Neural Network Validation & Regularization Suite

**ValiLab** is an interactive machine learning validation and regularization workbench built with React, TypeScript, and a pure TypeScript Multi-Layer Perceptron (MLP) training engine. It runs real neural network training directly in the browser so you can diagnose overfitting from live learning curves, tune regularization hyperparameters, inspect learned decision boundaries, and evaluate generalization on an isolated held-out test split.

---

## Key Capabilities

1. **Leakage-Free Data Pipeline & Stratified Splitting**
   - Stratified **Train / Validation / Held-Out Test** partitioning preserving class ratios across every split.
   - **Z-score standardization** (`(x - μ_train) / σ_train`) fit exclusively on the training partition and applied to validation and test splits to prevent data leakage.
   - Four built-in benchmark datasets plus custom **CSV upload** support.

2. **Real In-Browser Neural Network & Adam Optimizer**
   - Configurable MLP architecture with He/Xavier initialization, `ReLU` or `Tanh` hidden activations, sigmoid binary output, mini-batch shuffling, and Adam optimization (`β₁ = 0.9`, `β₂ = 0.999`).
   - Streams epoch-by-epoch **Training Loss**, **Validation Loss**, **Training/Validation Accuracy**, **Generalization Gap** (`Val Loss − Train Loss`), and **Frobenius Weight Norm** (`||W||₂`).

3. **Five-Variant Regularization Experiment Suite**
   Every suite run trains and compares five models sharing the same backbone and random seed:
   - **Baseline (Unregularized)**: Standard MLP with no regularization, demonstrating memorization and validation divergence.
   - **Dropout (`p`)**: Inverted dropout randomly zeroes hidden activations during training (`mask / (1 - p)`) and disables masking during validation/test evaluation.
   - **L2 Weight Decay (`λ`)**: Adds `0.5 * λ * Σ||W||²` to the objective and applies weight shrinkage during gradient updates.
   - **Early Stopping (`k`)**: Monitors validation loss with patience `k` and restores the exact checkpoint weights from the minimum validation loss epoch.
   - **Combined Suite**: Combines Dropout, L2 Weight Decay, and Early Stopping for maximum test generalization.

4. **Held-Out Test Evaluation & Reporting**
   - Evaluates finalized models once on the unseen test split, computing **Test BCE Loss**, **Test Accuracy**, **ROC-AUC** (trapezoidal integration across thresholds), **Precision**, **Recall**, **F1 Score**, and **Confusion Matrices**.
   - Auto-synthesizes an empirical findings report with one-click **Markdown (`.md`)** and **CSV (`.csv`)** exports.

---

## Complete Guide to UI Views, Controls & Buttons

### Left Control Sidebar

| Control / Button | Purpose |
| :--- | :--- |
| **Active Partition** | Displays current Train, Validation, Test row counts and feature dimensionality. |
| **MLP Architecture** buttons (`Compact [24, 24]`, `Standard [48, 48]`, `Deep [64, 48, 32]`, `Wide [96, 64]`) | Selects hidden layer widths shared across all five model variants. |
| **Activation** (`ReLU` / `Tanh`) | Switches the hidden-layer nonlinearity function. |
| **Learning Rate (η)** slider | Adjusts the Adam optimizer step size (`0.005` – `0.050`). |
| **Max Epochs** slider | Sets the maximum training epochs per model (`60` – `240`). |
| **Dropout Rate (p)** slider | Sets the probability of dropping hidden neurons during training (`0.10` – `0.65`). |
| **L2 Decay (λ)** slider | Sets the L2 regularization penalty strength (`0.002` – `0.050`). |
| **Early Stop Patience** slider | Sets consecutive non-improving epochs before halting and restoring best weights (`4` – `30`). |
| **`Run Validation Suite`** / **`Stop Training`** button | Starts sequential live training across all 5 variants, or aborts an active run immediately. |

---

### Main Workspace Navigation Tabs

#### 1. `Learning Curves` (Primary View)
- **Overfit Signal Card**:
  - Displays the baseline validation loss rebound (`Final Val Loss − Min Val Loss`), the exact epoch where overfitting began, and summary **Min Val Loss** / **Best Test Acc** readouts.
  - **Variant Status List & `Re-run` (`↻`) buttons**: Shows live progress and final accuracy for each of the 5 variants; clicking the refresh icon next to any model re-runs that single variant independently.
- **Learning Curves Chart Controls**:
  - **`Loss Curves` / `Accuracy` / `Gen. Gap` / `Weight ||W||₂`** mode tabs: Switch between BCE loss trajectories, classification accuracy, generalization gap, and weight norm dynamics.
  - **`Hide Train` / `Show Train`** button: Toggles dashed training curves alongside solid validation curves.
  - **`Linear Y` / `Log Y`** button: Switches the Loss Y-axis between linear and logarithmic scale.
  - **Model Legend Toggle buttons** (`Baseline`, `Dropout`, `L2 Decay`, `Early Stop`, `Combined`): Show or hide individual model curves on the plot.
  - **Interactive Crosshair Probe**: Hover anywhere over the chart to snap to an epoch and inspect exact tabular metrics across all visible models. Shaded red regions mark baseline overfitting zones; square markers denote early-stopping checkpoints.
- **3-Column Empirical Summary Strip**: Summarizes **Diagnostic** (baseline memorization), **Mechanism** (weight & gap reduction), and **Result** (deployment recommendation).

#### 2. `Dataset & Splits`
- **Benchmark Dataset buttons**: Choose between `Two-Moons Nonlinear Manifold` (2D), `Concentric Radial Rings` (2D), `Dual-Arm Archimedean Spiral` (2D), and `Tabular Risk 10D (Collinear + Noise)` (10D).
- **`Upload CSV`** button: Import your own numeric dataset (header row required, last column treated as binary `0`/`1` target, minimum 24 rows).
- **`Reset`** button: Restores default dataset, split ratios, architecture, and regularization hyperparameters.
- **Stratified Split Sliders** (`Train %`, `Validation %`): Dynamically adjusts Train / Validation / Test split ratios with a live stacked allocation bar.
- **Dataset Noise Sliders** (`Rows`, `Noise σ`, `Label Flip`): Adjusts sample count, Gaussian feature variance, and label flip noise to test overfitting severity.
- **Feature Projection Plot & Z-Score Fit Samples**: Visualizes standardized points across Train (`●`), Validation (`○`), and Test (`□`), alongside **`train` / `val` / `test`** preview buttons and training scaler statistics (`μ`, `σ`).

#### 3. `Decision Surfaces`
- Displays side-by-side **2D probability contour maps** (`P(y=1 | x)`) for all five trained models overlaid with the held-out test points, illustrating how regularization smooths jagged overfit pockets.
- For high-dimensional datasets (`Tabular Risk 10D` or custom `>2D` CSVs), displays per-model `||W||₂` norm, generalization gap, and test accuracy comparison cards.

#### 4. `ROC-AUC & Matrix`
- **Held-Out Test Evaluation Table**: Compares Test Loss, Test Accuracy, ROC-AUC, F1 Score, Generalization Gap, Weight Norm `||W||₂`, Best/Stopped Epoch, and `Δ Loss vs Baseline`.
- **ROC Curves Plot**: Plots True Positive Rate vs False Positive Rate across all decision thresholds with exact AUC values.
- **Confusion Matrix Inspector**: Use the model selector dropdown to inspect `True Neg`, `False Pos`, `False Neg`, `True Pos`, Precision, Recall, and F1 Score on the held-out test set.

#### 5. `Validation Report`
- Presents the full **Empirical Validation Report** (Overfitting Diagnosis, Regularization Mechanics, and Production Deployment Recommendation) together with the test evaluation matrix.
- **`Export Curves CSV`** button: Downloads `learning-curves-telemetry.csv` containing epoch-level metrics for every completed model.
- **`Export Report (.md)`** button: Downloads `validation-regularization-report.md` summarizing preprocessing, baseline diagnosis, test metrics table, and model recommendation.

---

## Project Structure

```text
├── index.html                        # Document metadata & typography (Oswald, Geist Mono, DM Sans)
├── src/
│   ├── index.css                     # Theme variables, bento-card styling, slider controls
│   ├── App.tsx                       # Main workbench layout, tab router & suite orchestration
│   ├── ml/
│   │   ├── types.ts                  # TypeScript interfaces for splits, models & metrics
│   │   ├── datasets.ts               # Deterministic generators, CSV parser & Z-score scaler
│   │   ├── mlp.ts                    # Pure TS MLP engine, Adam, Dropout, L2, Early Stopping, ROC
│   │   └── presets.ts                # Architecture & 5-variant regularization suite presets
│   └── components/
│       ├── ExperimentControls.tsx    # Left sidebar parameter & action controls
│       ├── DatasetPanel.tsx          # Dataset picker, CSV uploader, splitters & scatter plot
│       ├── LearningCurvesChart.tsx   # Multi-mode interactive SVG learning curve analyzer
│       ├── DecisionBoundaryGrid.tsx  # 2D probability surface comparison & 10D norm cards
│       ├── TestEvaluationSection.tsx # Held-out test table, ROC curves & confusion matrix
│       └── FindingsReport.tsx        # Empirical synthesis & CSV / Markdown exporters
```

---

## Local Development

```bash
# Install dependencies
npm install

# Start development server on port 3000
npm run dev

# Typecheck
npm run lint

# Build production bundle
npm run build
```
