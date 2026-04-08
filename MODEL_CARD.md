

# Model/Method Card: spotanomaly2-safe

## 1. System Details

- Name: spotanomaly2-safe
- Version: 0.1.0
- Type: Stateless anomaly scoring library for forecast-based anomaly detection.
- License: AGPL-3.0-or-later
- Developers: bartzbeielstein
- Repository: [https://github.com/sequential-parameter-optimization/spotanomaly2-safe](https://github.com/sequential-parameter-optimization/spotanomaly2-safe)
- Core Dependencies: numpy, pandas, scikit-learn, scipy (Minimal Dependency Footprint).
- Prohibited Dependencies: plotly, matplotlib, spotoptim, optuna, torch, tensorflow.

## 2. Intended Use

### Primary Use Cases

- **Safety-Critical Anomaly Detection**: Scoring forecast residuals for anomaly detection in environments requiring auditability (e.g., energy supply, finance, industrial monitoring).
- **Embedded Systems / Edge AI**: Use in resource-constrained environments where large ML frameworks cannot be installed.
- **Reproducible Research**: Ensuring exact mathematical reproducibility of anomaly scoring without hidden stochastics.

### Out-of-Scope

- **Interactive Visualization**: The package deliberately contains no plotting functions to minimize the attack surface.
- **Automated Hyperparameter Tuning**: Optimization (e.g., via spotoptim or Optuna) must take place outside the "Safe Environment".
- **Silent Data Cleaning**: The package does not perform "silent" data imputation. Missing values (NaNs) lead to explicit errors (Fail-Safe), not estimations.
- **Data Fetching / I/O**: The package is stateless and performs zero I/O operations. Data must be provided as DataFrames.

## 3. Algorithm & Logic

The library provides multiple anomaly scoring algorithms that operate on forecast residuals (y_true - y_pred):

### Available Scorers

| Scorer | Score Definition | Model Selection |
|--------|-----------------|-----------------|
| KMeansAnomalyScorer | Min Euclidean distance to nearest cluster centre (in StandardScaler space) | Elbow method (second derivative of inertia) via `auto_select_k` |
| IsolationForestAnomalyScorer | Negated `decision_function` from sklearn IsolationForest | `contamination` parameter |
| NormAnomalyScorer | L_p norm of raw residuals | -- |


### Pipeline (ForecastingAnomalyDetector)

The `ForecastingAnomalyDetector` pipeline composes residual computation, scoring, optional normalization, and quantile-based flagging into a single deterministic call:

1. Compute residuals: `residuals = y_true - y_pred`
2. Fit scorer on training residuals
3. Score test residuals
4. Optionally normalize scores via quantile normalization
5. Flag anomalies using a high-quantile threshold

### Design Objectives

- **Deterministic**: The implementation strives to ensure that the same input always generates the exact same bit-level output.
- **Stateless**: No internal state is persisted between calls. All data flows in and out via function arguments and return values.

## 4. Performance & Robustness (Design Goals)

The following software metrics are design goals intended to support compliance with standards like IEC 61508 / EU AI Act. **Users must verify these properties**:

### Fail-Safe Behavior

- **Input**: DataFrame with `NaN` or `Inf`.
- **Behavior**: Throws an explicit `ValueError`. No silent processing (Silent Failure).

### Input Validation

- **Strict Checks**: Type hinting and runtime checks for `pd.DataFrame` and `np.ndarray`.

### Cybersecurity Footprint

- **Minimal CVE Surface**: By avoiding complex dependencies (like PyTorch or web server components), the Common Vulnerabilities and Exposures (CVE) attack surface is minimized.

## 5. Compliance & EU AI Act Support

This package is designed to support the development of high-risk AI systems according to the EU AI Act. However, **this package itself is not certified**.

- **Transparency (Art. 13)**: We strive for a fully transparent ("White Box") code structure.
- **Accuracy & Robustness (Art. 15)**: The scoring algorithms are designed to be mathematically provable and reproducible, but formal verification is the user's responsibility.
- **Data Governance (Art. 10)**: The package aims to enforce clean data formats by rejecting "dirty" data, assisting in data governance efforts.

## 6. Caveats & Limitations

- **No Forecasting**: The package scores anomalies; it does not produce forecasts. Forecasts must be provided by an upstream model (e.g., `spotforecast2-safe`).
- **Memory Requirements**: Fitting cluster-based scorers on very large residual matrices ($n > 10^7$) can be memory-intensive.

## 7. How to Audit

For auditors who need to validate this package:

1. Check `pyproject.toml` to confirm the absence of unsafe libraries.
2. Run `pytest tests/` to verify the functional correctness of the scoring algorithms.
3. Verify statelessness: no file I/O, no environment variable reads, no network access in source code.

## 8. Disclaimer & Liability

**LIMITATION OF LIABILITY**: While this library is designed with safety principles and deterministic logic in mind, it is provided "AS IS" without any warranties. The developers and contributors assume **NO LIABILITY** for any direct or indirect damages, system failures, or financial losses resulting from the use of this software.

It is the sole responsibility of the system integrator to perform a full system-level safety validation (e.g., as per ISO 26262, IEC 61508, or the EU AI Act) before deploying this software in a production or safety-critical environment.