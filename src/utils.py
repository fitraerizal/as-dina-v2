"""Seed, validation, and checksum utilities for reproducible AS-DINA runs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
import numpy as np

BASE_SEED = 20261220
CONDITION_SEED_STRIDE = 10000
MODEL_SEED_OFFSET = 1000000


def simulator_seed(condition_id: int, replication: int, base_seed: int = BASE_SEED) -> int:
    """Study formula: 20261220 + 10000*condition_id + replication."""
    if isinstance(condition_id, bool) or not isinstance(condition_id, (int, np.integer)) or condition_id < 1:
        raise ValueError("condition_id harus integer positif.")
    if isinstance(replication, bool) or not isinstance(replication, (int, np.integer)) or replication < 1:
        raise ValueError("replication harus integer positif.")
    return int(base_seed + CONDITION_SEED_STRIDE * condition_id + replication)


def model_seed(condition_id: int, replication: int, base_seed: int = BASE_SEED) -> int:
    return simulator_seed(condition_id, replication, base_seed) + MODEL_SEED_OFFSET


def make_replication_seeds(condition_ids: Iterable[int], replications: Iterable[int]) -> list[dict]:
    return [{"condition_id": int(c), "replication": int(r),
             "simulator_seed": simulator_seed(int(c), int(r)),
             "model_seed": model_seed(int(c), int(r))}
            for c in condition_ids for r in replications]


def validate_binary_matrix(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    arr = np.asarray(matrix)
    if arr.ndim != 2 or min(arr.shape) < 1:
        raise ValueError(f"{name} harus berupa matriks dua dimensi nonkosong.")
    try:
        numeric = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} harus numerik.") from exc
    if not np.isfinite(numeric).all() or not np.isin(numeric, [0,1]).all():
        raise ValueError(f"{name} harus berisi nilai biner 0/1 tanpa NaN/Inf.")
    return numeric.astype(int)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def verify_replication_manifest(rows: list[dict], expected_conditions: int = 18,
                                expected_replications: int = 100) -> tuple[bool, list[str]]:
    errors = []
    expected_total = expected_conditions * expected_replications
    if len(rows) != expected_total:
        errors.append(f"Jumlah baris {len(rows)}; seharusnya {expected_total}.")
    keys = [(int(r["condition_id"]), int(r["replication"])) for r in rows]
    if len(set(keys)) != len(keys):
        errors.append("Ditemukan pasangan condition_id-replication duplikat.")
    for row in rows:
        c, rep = int(row["condition_id"]), int(row["replication"])
        if int(row["simulator_seed"]) != simulator_seed(c, rep):
            errors.append(f"Simulator seed tidak cocok pada C{c:02d} rep {rep}.")
        if int(row["model_seed"]) != model_seed(c, rep):
            errors.append(f"Model seed tidak cocok pada C{c:02d} rep {rep}.")
    expected = set(range(1, expected_replications + 1))
    for c in range(1, expected_conditions + 1):
        actual = {rep for cid, rep in keys if cid == c}
        if actual != expected:
            errors.append(f"C{c:02d}: cakupan replikasi tidak lengkap.")
    return not errors, errors
