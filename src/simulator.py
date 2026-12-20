"""DINA simulator compatible with the AS-DINA v2 simulation logic."""
from __future__ import annotations
from typing import Dict, Optional
import numpy as np


def validate_q_matrix(Q: np.ndarray) -> np.ndarray:
    try:
        q = np.asarray(Q, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Q harus berupa matriks numerik.") from exc
    if q.ndim != 2 or min(q.shape) < 1:
        raise ValueError("Q harus berupa matriks dua dimensi dan tidak kosong.")
    if not np.isfinite(q).all() or not np.isin(q, [0.0, 1.0]).all():
        raise ValueError("Q harus berisi nilai biner 0/1 tanpa NaN atau Inf.")
    if np.any(q.sum(axis=1) == 0):
        raise ValueError("Setiap item harus mengukur minimal satu atribut.")
    if np.any(q.sum(axis=0) == 0):
        raise ValueError("Setiap atribut harus diukur minimal oleh satu item.")
    return q.astype(int)


def generate_profiles(K: int) -> np.ndarray:
    if isinstance(K, (bool, np.bool_)) or not isinstance(K, (int, np.integer)) or K < 1:
        raise ValueError("K harus berupa bilangan bulat positif.")
    ids = np.arange(2**K, dtype=int)
    return ((ids[:, None] >> np.arange(K - 1, -1, -1)) & 1).astype(int)


def compute_eta(Q: np.ndarray, profiles: np.ndarray) -> np.ndarray:
    Q = validate_q_matrix(Q)
    profiles = np.asarray(profiles)
    if profiles.ndim != 2 or profiles.shape[1] != Q.shape[1]:
        raise ValueError("profiles harus berdimensi (jumlah profil, K).")
    if not np.isin(profiles, [0, 1]).all():
        raise ValueError("profiles harus berisi nilai biner 0/1.")
    return ((profiles.astype(int) @ Q.T) == Q.sum(axis=1)[None, :]).astype(int)


def get_profile_probabilities(K: int, distribution: str = "balanced") -> np.ndarray:
    profiles = generate_profiles(K)
    if distribution == "balanced":
        probs = np.full(len(profiles), 1.0 / len(profiles))
    elif distribution == "unbalanced_moderate":
        if K != 4:
            raise ValueError("unbalanced_moderate hanya didefinisikan untuk K=4.")
        group_prob = {0: 0.08, 1: 0.17, 2: 0.35, 3: 0.28, 4: 0.12}
        counts = np.bincount(profiles.sum(axis=1), minlength=K + 1)
        probs = np.array([group_prob[int(row.sum())] / counts[int(row.sum())] for row in profiles])
    else:
        raise ValueError("distribution harus 'balanced' atau 'unbalanced_moderate'.")
    if not np.isfinite(probs).all() or np.any(probs <= 0) or not np.isclose(probs.sum(), 1):
        raise ValueError("Probabilitas profil tidak valid.")
    return probs


def simulate_dina(
    N: int = 30,
    Q: Optional[np.ndarray] = None,
    g: Optional[np.ndarray] = None,
    s: Optional[np.ndarray] = None,
    mastery_prevalence: Optional[np.ndarray] = None,
    random_state: int = 2026,
    profile_distribution: str = "independent",
) -> Dict[str, np.ndarray]:
    """Generate DINA data; pass the exact study Q, g, and s for replication."""
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or N <= 0:
        raise ValueError("N harus berupa bilangan bulat positif.")
    if Q is None:
        # Demonstration matrix only; NOT the study's 24 x 4 Q-matrix.
        Q = np.array([[1,0,0],[0,1,0],[0,0,1],[1,0,0],[0,1,0],[0,0,1],
                      [1,1,0],[1,0,1],[0,1,1],[1,1,0],[1,0,1],[0,1,1]], dtype=int)
    Q = validate_q_matrix(Q)
    J, K = Q.shape
    if profile_distribution not in ("independent", "balanced", "unbalanced_moderate"):
        raise ValueError("profile_distribution tidak dikenal.")
    g = np.linspace(0.10, 0.25, J) if g is None else np.asarray(g, dtype=float)
    s = np.linspace(0.08, 0.22, J) if s is None else np.asarray(s, dtype=float)
    if g.ndim != 1 or s.ndim != 1 or len(g) != J or len(s) != J:
        raise ValueError("g dan s harus berupa vektor dengan panjang J.")
    if not np.isfinite(g).all() or not np.isfinite(s).all():
        raise ValueError("g dan s tidak boleh mengandung NaN atau Inf.")
    if np.any(g <= 0) or np.any(s <= 0) or np.any(g + s >= 1):
        raise ValueError("Parameter harus memenuhi 0<g, 0<s, dan g+s<1.")
    rng = np.random.default_rng(random_state)
    if profile_distribution == "independent":
        if mastery_prevalence is None:
            mastery_prevalence = np.repeat(0.5, K)
        mastery_prevalence = np.asarray(mastery_prevalence, dtype=float)
        if mastery_prevalence.ndim != 1 or len(mastery_prevalence) != K:
            raise ValueError("mastery_prevalence harus memiliki panjang K.")
        if not np.isfinite(mastery_prevalence).all() or np.any((mastery_prevalence <= 0) | (mastery_prevalence >= 1)):
            raise ValueError("mastery_prevalence harus berada pada interval (0,1).")
        alpha = rng.binomial(1, mastery_prevalence, size=(N, K))
    else:
        if mastery_prevalence is not None:
            raise ValueError("mastery_prevalence hanya berlaku untuk mode independent.")
        profiles = generate_profiles(K)
        probs = get_profile_probabilities(K, profile_distribution)
        alpha = profiles[rng.choice(len(profiles), size=N, replace=True, p=probs)]
    eta = compute_eta(Q, alpha)
    X = np.zeros((N, J), dtype=float)
    for i in range(N):
        p_correct = np.where(eta[i] == 1, 1.0 - s, g)
        X[i] = rng.binomial(1, p_correct)
    return {"X": X, "Q": Q, "alpha_true": alpha, "eta": eta, "g_true": g, "s_true": s}
