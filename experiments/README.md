
# Experiments

This directory contains the experiment protocols and execution scripts for the AS-DINA v2 study.

## Monte Carlo experiment

The study design consists of 18 experimental conditions and 100 replications per condition, for a planned total of 1,800 replications.

### Experimental factors

- Sample size (`N`): 47, 70, and 100.
- Latent-profile distribution: balanced and unbalanced-moderate.
- Item quality: good (`g = s = 0.10`), medium (`g = s = 0.20`), and low (`g = s = 0.30`).
- Number of conditions: 3 × 2 × 3 = 18.
- Replications per condition: 100.

### Inputs

The experiment uses the study Q-matrix and condition manifest stored in the repository's `data/` directory:

- `data/q_matrix.csv`
- `data/conditions.csv`
- `data/replication_seeds.csv`

The model implementation and supporting utilities are stored in `src/`.

### Reproducibility

The base seed is `20261220`. For condition ID `c` and replication `r`:

```text
simulator_seed = 20261220 + 10000 * c + r
model_seed     = simulator_seed + 1000000
```

Use the seed values in `data/replication_seeds.csv` as the authoritative replication manifest. Do not silently regenerate or alter the manifest when reproducing the reported experiment.

### Execution and outputs

Execution scripts should:

1. Load the exact Q-matrix and condition definitions from `data/`.
2. Use the corresponding simulator and model seeds for every replication.
3. Record the condition ID, replication number, seeds, convergence status, and evaluation metrics.
4. Preserve failed or non-converged replications in the output with an explicit status; do not silently discard them.
5. Write raw replication-level results separately from aggregated summaries.

The execution scripts will be added after their interfaces have been checked against `src/as_dina_v2.py` and the actual CSV schemas. This README documents the experiment design; it is not itself an execution script.
