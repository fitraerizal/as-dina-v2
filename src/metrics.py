"""Evaluation metrics matching evaluate_synthetic_fit in AS-DINA v2."""
from __future__ import annotations
from typing import Dict, Mapping
import numpy as np


def calculate_metrics(alpha_true, alpha_pred, profile_pred, mastery_prob,
                      g_true, s_true, g_pred, s_pred) -> Dict[str, float]:
    alpha_true = np.asarray(alpha_true, dtype=float)
    alpha_pred = np.asarray(alpha_pred, dtype=float)
    profile_pred = np.asarray(profile_pred, dtype=float)
    mastery_prob = np.asarray(mastery_prob, dtype=float)
    g_true, s_true = np.asarray(g_true, dtype=float), np.asarray(s_true, dtype=float)
    g_pred, s_pred = np.asarray(g_pred, dtype=float), np.asarray(s_pred, dtype=float)
    if alpha_true.ndim != 2:
        raise ValueError("alpha_true harus berupa matriks (N, K).")
    n, k = alpha_true.shape
    if alpha_pred.shape != (n,k) or profile_pred.shape != (n,k) or mastery_prob.shape != (n,k):
        raise ValueError("Dimensi prediksi atribut/profil/probabilitas harus (N, K).")
    if not np.isin(alpha_true, [0,1]).all() or not np.isin(alpha_pred, [0,1]).all() or not np.isin(profile_pred, [0,1]).all():
        raise ValueError("Profil sebenarnya dan prediksi harus biner.")
    if not np.isfinite(mastery_prob).all() or np.any((mastery_prob < 0) | (mastery_prob > 1)):
        raise ValueError("mastery_prob harus finite dan berada pada [0,1].")
    for name, v in (("g_true",g_true),("s_true",s_true),("g_pred",g_pred),("s_pred",s_pred)):
        if v.ndim != 1 or not np.isfinite(v).all():
            raise ValueError(f"{name} harus berupa vektor finite.")
    if not (len(g_true) == len(s_true) == len(g_pred) == len(s_pred)):
        raise ValueError("Semua vektor parameter item harus memiliki panjang sama.")
    for gg, ss, label in ((g_true,s_true,"sebenarnya"),(g_pred,s_pred,"estimasi")):
        if np.any(gg <= 0) or np.any(ss <= 0) or np.any(gg + ss >= 1):
            raise ValueError(f"Parameter {label} harus memenuhi 0<g, 0<s, dan g+s<1.")
    return {
        "attribute_accuracy": float(np.mean(alpha_pred == alpha_true)),
        "exact_profile_accuracy": float(np.mean(np.all(profile_pred == alpha_true, axis=1))),
        "brier_score": float(np.mean((mastery_prob - alpha_true) ** 2)),
        "rmse_guessing": float(np.sqrt(np.mean((g_pred - g_true) ** 2))),
        "rmse_slipping": float(np.sqrt(np.mean((s_pred - s_true) ** 2))),
    }


def evaluate_synthetic_fit(model, sim: Mapping) -> Dict[str, float]:
    """Evaluate a fitted model exposing the AS-DINA prediction API and g_/s_."""
    required = ("alpha_true", "g_true", "s_true")
    for key in required:
        if key not in sim:
            raise ValueError(f"Data simulasi tidak memiliki komponen '{key}'.")
    try:
        return calculate_metrics(
            sim["alpha_true"], model.predict_attributes(), model.predict_profile_map(),
            model.predict_mastery_proba(), sim["g_true"], sim["s_true"], model.g_, model.s_
        )
    except AttributeError as exc:
        raise ValueError("Model belum fitted atau tidak memiliki API prediksi AS-DINA.") from exc
