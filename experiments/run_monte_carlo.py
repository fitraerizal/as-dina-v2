#!/usr/bin/env python3
"""Run the AS-DINA v2 Monte Carlo experiment from repository manifests.

Expected repository layout:
  config/model_config.json
  config/prior_config.json
  data/q_matrix.csv
  data/conditions.csv
  data/replication_seeds.csv
  src/as_dina_v2.py
  src/simulator.py
  src/metrics.py

This runner preserves non-converged and failed replications in the raw output.
It is a reproducible runner for the checked-in implementation; exact numerical
reproduction of an earlier run additionally requires the original simulator
RNG sequence and software environment to match.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from as_dina_v2 import ASDINA, ASDINAConfig, ASDINAPrior  # noqa: E402
from simulator import simulate_dina, validate_q_matrix  # noqa: E402
from metrics import evaluate_synthetic_fit  # noqa: E402


def load_inputs():
    q_path = ROOT / "data" / "q_matrix.csv"
    conditions_path = ROOT / "data" / "conditions.csv"
    seeds_path = ROOT / "data" / "replication_seeds.csv"
    model_config_path = ROOT / "config" / "model_config.json"
    prior_config_path = ROOT / "config" / "prior_config.json"

    for path in (q_path, conditions_path, seeds_path, model_config_path, prior_config_path):
        if not path.is_file():
            raise FileNotFoundError(f"Berkas wajib tidak ditemukan: {path.relative_to(ROOT)}")

    q_df = pd.read_csv(q_path)
    if "item_id" not in q_df.columns:
        raise ValueError("q_matrix.csv harus memiliki kolom item_id.")
    Q = validate_q_matrix(q_df.drop(columns=["item_id"]).to_numpy())
    if Q.shape != (24, 4):
        raise ValueError(f"Q-matrix penelitian seharusnya berukuran 24x4, ditemukan {Q.shape}.")

    conditions = pd.read_csv(conditions_path)
    seeds = pd.read_csv(seeds_path)
    required_conditions = {
        "condition_id", "sample_size", "profile_distribution", "item_quality",
        "guessing_g", "slipping_s", "replications_planned"
    }
    required_seeds = {"condition_id", "replication", "simulator_seed", "model_seed"}
    if not required_conditions.issubset(conditions.columns):
        raise ValueError(f"Kolom conditions.csv kurang: {sorted(required_conditions - set(conditions.columns))}")
    if not required_seeds.issubset(seeds.columns):
        raise ValueError(f"Kolom replication_seeds.csv kurang: {sorted(required_seeds - set(seeds.columns))}")

    conditions["condition_id"] = conditions["condition_id"].astype(str)
    seeds["condition_id"] = seeds["condition_id"].astype(str)
    if conditions["condition_id"].duplicated().any():
        raise ValueError("condition_id duplikat pada conditions.csv.")
    if seeds.duplicated(["condition_id", "replication"]).any():
        raise ValueError("Pasangan condition_id-replication duplikat pada replication_seeds.csv.")
    manifest = seeds.merge(conditions, on="condition_id", how="left", validate="many_to_one")
    if manifest["sample_size"].isna().any():
        raise ValueError("Ada seed yang tidak memiliki kondisi yang cocok.")
    model_settings = json.loads(model_config_path.read_text(encoding="utf-8"))
    prior_document = json.loads(prior_config_path.read_text(encoding="utf-8"))
    prior_settings = prior_document.get("parameter_names_as_in_code")
    if not isinstance(prior_settings, dict):
        raise ValueError(
            "prior_config.json harus memiliki objek 'parameter_names_as_in_code'."
        )

    required_prior_fields = set(ASDINAPrior.__dataclass_fields__)
    missing_prior_fields = required_prior_fields - set(prior_settings)
    if missing_prior_fields:
        raise ValueError(
            "Parameter prior belum lengkap pada prior_config.json: "
            f"{sorted(missing_prior_fields)}"
        )

    prior_settings = {
        key: float(prior_settings[key]) for key in required_prior_fields
    }
    return Q, conditions, manifest, model_settings, prior_settings


def make_model(model_settings: dict, prior_settings: dict, seed: int) -> ASDINA:
    settings = dict(model_settings.get("config", {}))
    # The seed manifest is authoritative for each replication.
    settings["random_state"] = int(seed)
    allowed = set(ASDINAConfig.__dataclass_fields__)
    settings = {key: value for key, value in settings.items() if key in allowed}

    prior = ASDINAPrior(**prior_settings)
    return ASDINA(config=ASDINAConfig(**settings), prior=prior)


def run(args):
    Q, conditions, manifest, model_settings, prior_settings = load_inputs()
    if args.condition_ids:
        wanted = {item.strip() for item in args.condition_ids.split(",") if item.strip()}
        manifest = manifest[manifest["condition_id"].isin(wanted)]
        if manifest.empty:
            raise ValueError("Tidak ada replikasi untuk condition_id yang diminta.")
    if args.max_replications is not None:
        if args.max_replications < 1:
            raise ValueError("--max-replications harus minimal 1.")
        manifest = manifest.groupby("condition_id", sort=False).head(args.max_replications)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(manifest)
    for index, row in enumerate(manifest.itertuples(index=False), start=1):
        result = {
            "condition_id": row.condition_id,
            "replication": int(row.replication),
            "simulator_seed": int(row.simulator_seed),
            "model_seed": int(row.model_seed),
            "sample_size": int(row.sample_size),
            "profile_distribution": row.profile_distribution,
            "item_quality": row.item_quality,
            "guessing_g": float(row.guessing_g),
            "slipping_s": float(row.slipping_s),
            "status": "failed",
            "converged": False,
            "iterations": np.nan,
            "runtime_seconds": np.nan,
            "error": "",
        }
        start = time.perf_counter()
        try:
            J = Q.shape[0]
            g = np.full(J, float(row.guessing_g), dtype=float)
            s = np.full(J, float(row.slipping_s), dtype=float)
            sim = simulate_dina(
                N=int(row.sample_size), Q=Q, g=g, s=s,
                random_state=int(row.simulator_seed),
                profile_distribution=str(row.profile_distribution),
            )
            model = make_model(model_settings, prior_settings, int(row.model_seed))
            model.fit(sim["X"], Q)
            result["status"] = str(model.fit_status_)
            result["converged"] = bool(model.converged_)
            result["iterations"] = int(model.n_iter_)
            result.update(evaluate_synthetic_fit(model, sim))
        except Exception as exc:  # retain the failed replication in the output
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"
            if args.verbose_errors:
                result["traceback"] = traceback.format_exc()
        result["runtime_seconds"] = round(time.perf_counter() - start, 6)
        rows.append(result)
        if index % args.progress_every == 0 or index == total:
            print(f"Selesai {index}/{total}: {row.condition_id} replikasi {row.replication} ({result['status']})")

    new = pd.DataFrame(rows)
    if output_path.exists() and args.append:
        old = pd.read_csv(output_path)
        combined = pd.concat([old, new], ignore_index=True)
        combined = combined.drop_duplicates(["condition_id", "replication"], keep="last")
        combined.to_csv(output_path, index=False)
    else:
        new.to_csv(output_path, index=False)
    print(f"\nHasil disimpan: {output_path}")
    print(new["status"].value_counts(dropna=False).to_string())


def main():
    parser = argparse.ArgumentParser(description="AS-DINA v2 Monte Carlo runner")
    parser.add_argument("--condition-ids", help="ID kondisi dipisahkan koma, misalnya C01,C02")
    parser.add_argument("--max-replications", type=int, help="Batas replikasi per kondisi (untuk uji awal)")
    parser.add_argument("--output", default="results/monte_carlo_raw.csv", help="Lokasi CSV keluaran")
    parser.add_argument("--append", action="store_true", help="Gabungkan ke CSV yang sudah ada; replikasi sama diganti")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--verbose-errors", action="store_true")
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error("--progress-every harus minimal 1")
    run(args)


if __name__ == "__main__":
    main()
