# AS-DINA v2
### Adaptive Shrinkage DINA with Hierarchical MAP-EM

## Overview

AS-DINA v2 is a research implementation of an enhanced Deterministic Input, Noisy "And" Gate (DINA) model using adaptive hierarchical shrinkage and generalized maximum a posteriori expectation-maximization (MAP-EM) estimation.

The implementation is designed to estimate item-level guessing and slipping parameters while incorporating hierarchical prior information. The approach is intended to support cognitive diagnosis research, particularly in settings where the available sample size may be limited.

The repository provides:

- The AS-DINA v2 model implementation.
- Supporting simulation and evaluation utilities.
- Model, prior, and simulation configurations.
- A Q-matrix and Monte Carlo experiment manifests.
- Scripts for running Monte Carlo experiments and analyzing simulation results.

**Research scope:** This repository is intended for methodological research and computational experimentation. It should not be interpreted as evidence that AS-DINA v2 is superior to other cognitive diagnosis estimators without direct comparative evaluation.

---

## Model Description

AS-DINA v2 extends the DINA framework through hierarchical modeling of item parameters and generalized MAP-EM estimation.

The item-level parameterization is:

\[
g_j = \operatorname{sigmoid}(a_j)
\]

\[
s_j = (1-g_j)\operatorname{sigmoid}(b_j)
\]

This parameterization ensures:

\[
0 < g_j,\quad 0 < s_j,\quad g_j+s_j<1
\]

Hierarchical priors are specified for the transformed item parameters:

\[
a_j \mid \mu_g,\tau_g^2 \sim
\mathcal{N}(\mu_g,\tau_g^2)
\]

\[
b_j \mid \mu_s,\tau_s^2 \sim
\mathcal{N}(\mu_s,\tau_s^2)
\]

The estimation procedure combines posterior profile estimation, item-parameter optimization, and conditional MAP updates of hierarchical hyperparameters.

The implementation uses L-BFGS-B optimization with analytic gradients, multiple initializations, and damping procedures.

The term *generalized MAP-EM* describes the implemented estimation procedure; it should not be interpreted as a conventional EM algorithm with closed-form updates for every parameter.

---

## Repository Structure

```text
as-dina-v2/
│
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── CITATION.cff
│
├── src/
│   ├── as_dina_v2.py
│   ├── simulator.py
│   ├── metrics.py
│   └── utils.py
│
├── config/
│   ├── model_config.json
│   ├── prior_config.json
│   └── simulation_config.json
│
├── data/
│   ├── README.md
│   ├── q_matrix.csv
│   ├── conditions.csv
│   └── replication_seeds.csv
│
└── experiments/
    ├── README.md
    ├── run_monte_carlo.py
    └── analyze_results.py
```

### Directory Description

| Directory/File | Description |
|---|---|
| `src/` | Core model implementation and supporting computational utilities. |
| `config/` | Model settings, hierarchical prior specifications, and simulation design. |
| `data/` | Study Q-matrix, experimental conditions, and replication seed manifest. |
| `experiments/` | Monte Carlo execution and result-analysis scripts. |
| `requirements.txt` | Python runtime dependencies. |
| `CITATION.cff` | Software citation metadata. |
| `LICENSE` | MIT License. |

---

## Requirements

The implementation was tested in a Python 3.13 development environment.

Required dependencies:

- Python 3.10 or later (Python 3.13 was used for development testing).
- NumPy
- SciPy
- Pandas

The required Python packages are listed in `requirements.txt`.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/as-dina-v2.git
cd as-dina-v2
```

Replace `USERNAME` with the actual GitHub account or organization name.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Data Description

The Monte Carlo experiment uses a study-specific Q-matrix with 24 items and four cognitive attributes.

### Q-matrix

The Q-matrix is stored in:

```text
data/q_matrix.csv
```

The four attributes are:

1. Decomposition
2. Abstraction
3. Pattern Recognition
4. Algorithm Design

The matrix contains 24 item rows and four binary attribute columns.

### Experimental Conditions

The experimental design is defined in:

```text
data/conditions.csv
```

The manifest contains 18 experimental conditions combining three factors:

| Factor | Levels |
|---|---|
| Sample size | 47, 70, 100 |
| Profile distribution | Balanced, Unbalanced-moderate |
| Item quality | Good, Medium, Low |

Item quality is represented by the following guessing and slipping settings:

| Quality | Guessing (g) | Slipping (s) |
|---|---:|---:|
| Good | 0.10 | 0.10 |
| Medium | 0.20 | 0.20 |
| Low | 0.30 | 0.30 |

Each condition is planned to contain 100 replications.

The total planned number of replications is:

\[
3 \times 2 \times 3 \times 100 = 1,800
\]

### Replication Seeds

The replication manifest is stored in:

```text
data/replication_seeds.csv
```

It contains the condition identifier, replication number, simulator seed, and model seed.

The recorded seed-generation scheme is:

\[
\text{simulator seed}
=20261220+(10000\times c)+r
\]

\[
\text{model seed}
=\text{simulator seed}+1000000
\]

where \(c\) is the numeric condition identifier and \(r\) is the replication number.

The seed manifest is the authoritative source for replication-level seeds. Do not modify or regenerate it when attempting to reproduce the recorded experiment.

---

## Running Monte Carlo Experiments

The experiment execution script is:

```text
experiments/run_monte_carlo.py
```

Run a small test first:

```bash
python experiments/run_monte_carlo.py \
  --condition-ids C01 \
  --max-replications 1
```

On Windows Command Prompt or PowerShell, the command can also be entered on one line:

```bash
python experiments/run_monte_carlo.py --condition-ids C01 --max-replications 1
```

Run selected conditions:

```bash
python experiments/run_monte_carlo.py --condition-ids C01,C02
```

Run all replications in the manifest:

```bash
python experiments/run_monte_carlo.py
```

The default raw output is:

```text
results/monte_carlo_raw.csv
```

The execution script records:

- Condition identifier.
- Replication number.
- Simulator and model seeds.
- Sample size and experimental factors.
- Model convergence status.
- Number of iterations.
- Runtime.
- Attribute accuracy.
- Exact profile accuracy.
- Brier score.
- Guessing parameter RMSE.
- Slipping parameter RMSE.
- Error information for failed replications.

Failed or non-converged replications are retained in the raw output rather than silently discarded.

To append results to an existing output file:

```bash
python experiments/run_monte_carlo.py --append
```

**Important:** Use `--append` carefully. Replications with the same condition identifier and replication number are replaced by the newly generated records.

---

## Analyzing Monte Carlo Results

The analysis script is:

```text
experiments/analyze_results.py
```

Run the analysis after generating the raw results:

```bash
python experiments/analyze_results.py
```

Specify a different input file:

```bash
python experiments/analyze_results.py \
  --input results/monte_carlo_raw.csv
```

Specify a different output directory:

```bash
python experiments/analyze_results.py \
  --input results/monte_carlo_raw.csv \
  --output-dir results/analysis
```

The script produces the following descriptive outputs:

| Output | Description |
|---|---|
| `summary_overall.csv` | Overall descriptive statistics for each evaluation metric. |
| `summary_by_condition.csv` | Metric summaries for each experimental condition. |
| `summary_by_sample_size.csv` | Results grouped by sample size. |
| `summary_by_profile_distribution.csv` | Results grouped by profile distribution. |
| `summary_by_item_quality.csv` | Results grouped by item quality. |
| `status_counts.csv` | Replication counts by condition and execution status. |
| `condition_counts.csv` | Attempted, converged, and unsuccessful replication counts. |
| `nonconverged_or_failed.csv` | Records of non-converged or failed replications. |
| `audit_summary.csv` | Basic replication and manifest completeness checks. |

The descriptive summaries include the mean, standard deviation, valid observation count, and an approximate 95% confidence interval based on the normal approximation.

**Statistical limitation:** The analysis script performs descriptive summaries and basic data audits. It does not perform inferential statistical tests, multiple-comparison corrections, or post-hoc procedures. Such analyses must be conducted separately using an explicitly specified statistical methodology.

---

## Evaluation Metrics

The Monte Carlo experiment uses five evaluation metrics.

### 1. Attribute Accuracy

Measures the proportion of correctly classified student-attribute pairs.

\[
AA =
\frac{\sum_{i=1}^{N}\sum_{k=1}^{K}
I(\hat{\alpha}_{ik}=\alpha_{ik})}{NK}
\]

Higher values indicate better attribute classification accuracy.

### 2. Exact Profile Accuracy

Measures the proportion of students whose entire estimated attribute profile matches the true profile.

\[
EPA =
\frac{1}{N}
\sum_{i=1}^{N}
I(\hat{\boldsymbol{\alpha}}_i=
\boldsymbol{\alpha}_i)
\]

Higher values indicate better exact profile classification.

### 3. Brier Score

Measures the mean squared difference between estimated mastery probabilities and true binary mastery states.

\[
BS =
\frac{1}{NK}
\sum_{i=1}^{N}\sum_{k=1}^{K}
(\hat{p}_{ik}-\alpha_{ik})^2
\]

Lower values indicate better probabilistic accuracy.

### 4. Guessing RMSE

Measures the root mean squared error of estimated guessing parameters.

\[
RMSE_g =
\sqrt{\frac{1}{J}
\sum_{j=1}^{J}(\hat g_j-g_j)^2}
\]

### 5. Slipping RMSE

Measures the root mean squared error of estimated slipping parameters.

\[
RMSE_s =
\sqrt{\frac{1}{J}
\sum_{j=1}^{J}(\hat s_j-s_j)^2}
\]

Lower RMSE values indicate more accurate item-parameter estimation.

---

## Reproducibility and Implementation Notes

Reproducibility requires more than recording random seeds. It also depends on the exact Q-matrix, simulator implementation, random-number generation sequence, model implementation, configuration, and software environment.

The repository includes the recorded experiment design and replication seed manifest. However, the presence of these files alone does not establish exact numerical reproduction of a previously reported simulation dataset.

In particular:

1. The Q-matrix in `data/q_matrix.csv` must remain unchanged.
2. The experimental conditions must match `data/conditions.csv`.
3. The seed values must match `data/replication_seeds.csv`.
4. The simulator and model implementations must be checked against the original experiment code.
5. The software environment and package versions should be recorded when conducting a new run.
6. Failed and non-converged replications must remain identifiable in the results.

The simulator includes a demonstration Q-matrix when no Q-matrix is supplied. The Monte Carlo runner explicitly loads the study Q-matrix and checks that its dimensions are 24 × 4.

**Exact reproduction warning:** The current execution scripts provide a documented workflow for running the checked-in implementation. They should not be assumed to reproduce an earlier dataset bit-for-bit until the original simulation logic and random-number generation sequence have been independently verified.

---

## Limitations

The following limitations should be considered when interpreting the implementation and simulation results:

- Simulation findings depend on the specified Q-matrix, sample sizes, profile distributions, and item-quality settings.
- The Monte Carlo design does not by itself establish generalizability to all cognitive diagnosis settings.
- Small-sample estimation performance should be interpreted within the tested conditions.
- Convergence does not necessarily imply adequate model fit or unbiased parameter recovery.
- Comparative superiority over conventional DINA estimators requires dedicated comparative experiments using identical simulated datasets and evaluation procedures.
- The current analysis script provides descriptive analysis and basic auditing, not a complete inferential analysis.

---

## Citation

If you use this software in academic research, please cite the repository and the associated research publication when available.

The repository includes a `CITATION.cff` file for software citation metadata.

Citation information should be updated when the author list, publication details, DOI, or permanent repository identifier have been formally established.

---

## License

This project is distributed under the MIT License. See the `LICENSE` file for details.

---

## Acknowledgment

AS-DINA v2 is developed as a research implementation for investigating hierarchical shrinkage and generalized MAP-EM estimation in cognitive diagnosis modeling.

Contributions, methodological discussions, and reproducibility assessments are welcome.
