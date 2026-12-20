#!/usr/bin/env python3
"""Descriptive analysis and audit of AS-DINA v2 Monte Carlo raw results.

Default input : results/monte_carlo_raw.csv
Default output: results/analysis/

The script preserves the distinction between attempted, converged, and failed
replications. It produces descriptive summaries only; it does not perform
inferential tests or claim that the results reproduce a previous run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    "attribute_accuracy",
    "exact_profile_accuracy",
    "brier_score",
    "rmse_guessing",
    "rmse_slipping",
]
FACTOR_COLUMNS = ["sample_size", "profile_distribution", "item_quality"]
ID_COLUMNS = ["condition_id", "replication"]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"File hasil tidak ditemukan: {path}\n"
            "Jalankan experiments/run_monte_carlo.py terlebih dahulu atau gunakan --input."
        )
    df = pd.read_csv(path)
    required = set(ID_COLUMNS + ["status", "converged"] + METRICS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan dalam file hasil: {missing}")

    df["condition_id"] = df["condition_id"].astype(str)
    df["replication"] = pd.to_numeric(df["replication"], errors="coerce")
    if df["replication"].isna().any():
        raise ValueError("Kolom replication berisi nilai yang bukan angka.")
    df["replication"] = df["replication"].astype(int)
    df["converged"] = df["converged"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y"}
    )
    for col in METRICS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    duplicate_mask = df.duplicated(ID_COLUMNS, keep=False)
    if duplicate_mask.any():
        examples = df.loc[duplicate_mask, ID_COLUMNS].head(10).to_dict("records")
        raise ValueError(
            "Ditemukan pasangan condition_id-replication duplikat. "
            f"Contoh: {examples}. Bersihkan data sebelum analisis."
        )
    return df


def metric_summary(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Long-form mean, SD, sample count, and approximate 95% CI per metric."""
    rows: list[dict] = []
    grouped = data.groupby(group_columns, dropna=False, sort=True) if group_columns else [((), data)]
    for keys, subset in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        group_values = dict(zip(group_columns, keys))
        for metric in METRICS:
            values = subset[metric].dropna().astype(float)
            n = int(values.size)
            mean = float(values.mean()) if n else np.nan
            sd = float(values.std(ddof=1)) if n > 1 else np.nan
            # Normal approximation, explicitly descriptive (not a small-sample t interval).
            margin = 1.96 * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append({
                **group_values,
                "metric": metric,
                "n_valid": n,
                "mean": mean,
                "sd": sd,
                "ci95_lower_normal_approx": mean - margin if n > 1 else np.nan,
                "ci95_upper_normal_approx": mean + margin if n > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def build_audit(df: pd.DataFrame, expected_path: Path | None) -> pd.DataFrame:
    attempted = len(df)
    converged = int(df["converged"].sum())
    failed_or_not_converged = attempted - converged
    audit_rows = [
        ("replications_attempted", attempted),
        ("replications_converged", converged),
        ("replications_not_converged_or_failed", failed_or_not_converged),
        ("convergence_rate", converged / attempted if attempted else np.nan),
        ("unique_conditions_observed", int(df["condition_id"].nunique())),
        ("duplicate_condition_replication_pairs", int(df.duplicated(ID_COLUMNS).sum())),
    ]
    if expected_path is not None and expected_path.is_file():
        expected = pd.read_csv(expected_path)
        if set(ID_COLUMNS).issubset(expected.columns):
            expected["condition_id"] = expected["condition_id"].astype(str)
            expected["replication"] = pd.to_numeric(expected["replication"], errors="coerce")
            expected = expected.dropna(subset=["replication"])
            expected["replication"] = expected["replication"].astype(int)
            actual_keys = set(zip(df["condition_id"], df["replication"]))
            expected_keys = set(zip(expected["condition_id"], expected["replication"]))
            audit_rows.extend([
                ("manifest_replications_planned", len(expected_keys)),
                ("planned_replications_missing_from_results", len(expected_keys - actual_keys)),
                ("results_not_listed_in_manifest", len(actual_keys - expected_keys)),
            ])
    return pd.DataFrame(audit_rows, columns=["audit_check", "value"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze AS-DINA v2 Monte Carlo results")
    parser.add_argument("--input", default="results/monte_carlo_raw.csv",
                        help="CSV hasil mentah dari run_monte_carlo.py")
    parser.add_argument("--output-dir", default="results/analysis",
                        help="Direktori keluaran analisis")
    parser.add_argument("--manifest", default="data/replication_seeds.csv",
                        help="Manifest seed untuk audit kelengkapan; gunakan '' untuk menonaktifkan")
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_dir = resolve_path(args.output_dir)
    manifest_path = resolve_path(args.manifest) if args.manifest else None
    df = load_results(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep all attempts in status summaries; metric summaries use available metric values.
    overall = metric_summary(df, [])
    by_condition = metric_summary(df, ["condition_id"])
    available_factors = [c for c in FACTOR_COLUMNS if c in df.columns]
    factor_tables = {
        factor: metric_summary(df, [factor]) for factor in available_factors
    }

    status = (df.groupby(["condition_id", "status"], dropna=False)
                .size().rename("replications").reset_index())
    condition_counts = (df.groupby("condition_id", dropna=False)
                         .agg(replications_attempted=("replication", "size"),
                              replications_converged=("converged", "sum"))
                         .reset_index())
    condition_counts["replications_not_converged_or_failed"] = (
        condition_counts["replications_attempted"] - condition_counts["replications_converged"]
    )
    failures = df.loc[~df["converged"]].copy()
    audit = build_audit(df, manifest_path)

    overall.to_csv(output_dir / "summary_overall.csv", index=False)
    by_condition.to_csv(output_dir / "summary_by_condition.csv", index=False)
    for factor, table in factor_tables.items():
        table.to_csv(output_dir / f"summary_by_{factor}.csv", index=False)
    status.to_csv(output_dir / "status_counts.csv", index=False)
    condition_counts.to_csv(output_dir / "condition_counts.csv", index=False)
    failures.to_csv(output_dir / "nonconverged_or_failed.csv", index=False)
    audit.to_csv(output_dir / "audit_summary.csv", index=False)

    print(f"Analisis selesai. Input: {input_path}")
    print(f"Replikasi dianalisis: {len(df)} | Konvergen: {int(df['converged'].sum())} "
          f"| Tidak konvergen/gagal: {int((~df['converged']).sum())}")
    print(f"Keluaran: {output_dir}")
    print("File: summary_overall.csv, summary_by_condition.csv, summary_by_<faktor>.csv, "
          "status_counts.csv, condition_counts.csv, nonconverged_or_failed.csv, audit_summary.csv")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
