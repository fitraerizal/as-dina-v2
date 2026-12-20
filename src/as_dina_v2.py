"""
AS-DINA v2: Adaptive Shrinkage DINA with hierarchical MAP-EM
===========================================================

Reference implementation for research prototyping.

Models
------
1. global:
   a_j ~ Normal(mu_g, tau_g^2)
   b_j ~ Normal(mu_s, tau_s^2)

2. complexity_grouped:
   a_j ~ Normal(mu_g[group_j], tau_g^2)
   b_j ~ Normal(mu_s[group_j], tau_s^2)

DINA parameterization
---------------------
g_j = sigmoid(a_j)
s_j = (1 - g_j) * sigmoid(b_j)

This guarantees 0 < g_j < 1, 0 < s_j < 1 and g_j + s_j < 1.

Important
---------
- This is a generalized/conditional MAP-EM implementation.
- The M-step uses numerical optimization for item parameters and conditional
  MAP updates for group means, variances, and profile proportions.
- It is a research prototype, not a validated diagnostic instrument.
- Missing responses may be represented by numpy.nan and are ignored under
  an ignorable-missingness assumption.
- All 2**K latent profiles are retained, including profiles with very small
  estimated proportions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp


@dataclass
class ASDINAPrior:
    # Prior for group means
    m_g: float = -1.0986122886681098  # logit(0.25), e.g. four-option MCQ
    m_s: float = -1.55814461804655    # logit(0.15 / (1 - 0.25))
    v_g: float = 2.25
    v_s: float = 2.25

    # Inverse-Gamma prior for tau^2: IG(shape, scale)
    A_g: float = 2.5
    B_g: float = 3.5
    A_s: float = 2.5
    B_s: float = 3.5

    # Symmetric Dirichlet prior on latent-profile proportions
    delta: float = 1.05


@dataclass
class ASDINAConfig:
    model_type: str = "global"  # "global" or "complexity_grouped"
    n_starts: int = 10
    max_iter: int = 1000
    tol_posterior: float = 1e-6
    tol_parameter: float = 1e-5
    tol_gradient: float = 1e-5
    stable_required: int = 5
    max_item_iter: int = 500
    random_state: Optional[int] = 123
    min_tau2: float = 1e-5
    max_tau2: float = 25.0
    monotonicity_tolerance: float = 1e-7
    damping_attempts: int = 12
    verbose: bool = False
    # Numerical optimization bounds; not theoretical bounds on DINA parameters.
    # Kept at the end to preserve the positional order of earlier config fields.
    min_item_param: float = -15.0
    max_item_param: float = 15.0


def _validate_inputs(X: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    Q_raw = np.asarray(Q)

    # Validasi dimensi
    if X.ndim != 2:
        raise ValueError("X harus berupa matriks dua dimensi (N x J).")
    if Q_raw.ndim != 2:
        raise ValueError("Q harus berupa matriks dua dimensi (J x K).")

    # Validasi nilai Q sebelum konversi integer
    try:
        Q_numeric = np.asarray(Q_raw, dtype=float)
    except (ValueError, TypeError):
        raise ValueError("Q-matrix harus berisi nilai numerik biner 0/1.")

    if not np.isfinite(Q_numeric).all():
        raise ValueError("Q-matrix tidak boleh mengandung NaN atau nilai tak hingga.")

    if not np.isin(Q_numeric, [0.0, 1.0]).all():
        raise ValueError("Q-matrix harus berisi nilai biner 0/1.")

    # Konversi dilakukan setelah validasi berhasil
    Q = Q_numeric.astype(int)

    # Validasi kesesuaian dimensi
    if X.shape[1] != Q.shape[0]:
        raise ValueError("Jumlah kolom X harus sama dengan jumlah baris Q.")
    if Q.shape[1] < 1 or Q.shape[0] < 1:
        raise ValueError("Q harus memiliki setidaknya satu item dan satu atribut.")

    # Setiap item harus mengukur minimal satu atribut
    if np.any(Q.sum(axis=1) == 0):
        bad = np.where(Q.sum(axis=1) == 0)[0].tolist()
        raise ValueError(
            f"Q-matrix memiliki baris tanpa atribut pada indeks item {bad}."
        )

    # Validasi respons X
    if np.any(np.isinf(X)):
        raise ValueError("X tidak boleh mengandung nilai tak hingga.")

    observed = X[~np.isnan(X)]

    if observed.size == 0:
        raise ValueError("Tidak ada respons teramati.")

    if not np.isin(observed, [0.0, 1.0]).all():
        raise ValueError(
            "Respons X harus dikodekan 0/1; gunakan np.nan untuk missing."
        )

    return X, Q



def generate_profiles(K: int) -> np.ndarray:
    """Return all 2**K binary latent profiles in lexicographic order."""
    if K < 1:
        raise ValueError("K harus >= 1.")
    ids = np.arange(2**K, dtype=int)
    bits = ((ids[:, None] >> np.arange(K - 1, -1, -1)) & 1)
    return bits.astype(int)


def compute_eta(Q: np.ndarray, profiles: np.ndarray) -> np.ndarray:
    """
    Ideal response matrix, shape (L, J).
    eta[l,j] = 1 iff profile l masters every attribute required by item j.
    """
    # profiles: L x K; Q.T: K x J
    required = Q.sum(axis=1)
    mastered = profiles @ Q.T
    return (mastered == required[None, :]).astype(int)


def assign_complexity_groups(Q: np.ndarray, model_type: str) -> Tuple[np.ndarray, int]:
    d = Q.sum(axis=1)
    if model_type == "global":
        return np.zeros(Q.shape[0], dtype=int), 1
    if model_type == "complexity_grouped":
        # Group 0: exactly one required attribute; group 1: two or more.
        if not np.any(d == 1):
            raise ValueError(
                "Model complexity_grouped memerlukan setidaknya satu item "
                "dengan kompleksitas 1 (d_j=1)."
            )
        if not np.any(d >= 2):
            raise ValueError(
                "Model complexity_grouped memerlukan setidaknya satu item "
                "dengan kompleksitas >=2."
            )
        groups = np.where(d == 1, 0, 1).astype(int)
        return groups, 2
    raise ValueError("model_type harus 'global' atau 'complexity_grouped'.")


def check_q_identifiability(Q: np.ndarray, profiles: np.ndarray,
                            eta: np.ndarray) -> Dict[str, Any]:
    """Basic structural diagnostics; not a complete formal identifiability test."""
    K = Q.shape[1]
    uncovered = np.where(Q.sum(axis=0) == 0)[0].tolist()
    signatures = [tuple(row.tolist()) for row in eta]
    unique_signatures = len(set(signatures))
    duplicate_count = len(signatures) - unique_signatures
    return {
        "unmeasured_attributes_zero_based": uncovered,
        "n_profiles": int(2**K),
        "n_unique_ideal_response_patterns": int(unique_signatures),
        "n_profiles_with_duplicate_ideal_patterns": int(duplicate_count),
        "all_profiles_separable_by_ideal_patterns": duplicate_count == 0,
    }


def _safe_log_prob(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bernoulli log probabilities for x in {0,1}, p in (0,1)."""
    return x * np.log(p) + (1.0 - x) * np.log1p(-p)


def _safe_log_prob_dina(
    x: np.ndarray,
    eta: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """
    Stable DINA Bernoulli log probabilities.

    x   : shape (1, J) or broadcastable to (L, J)
    eta : shape (L, J)
    a,b : shape (J,)
    """
    log_g = log_expit(a)
    log_1mg = log_expit(-a)

    log_r = log_expit(b)
    log_1mr = log_expit(-b)

    # Stable log(1-s), where s = (1-g)*r
    log_1ms = np.logaddexp(
        log_g,
        log_1mg + log_1mr
    )

    # Log probability of correct response
    log_correct = np.where(
        eta == 1,
        log_1ms[None, :],
        log_g[None, :]
    )

    # Log probability of incorrect response
    log_incorrect = np.where(
        eta == 1,
        log_1mg[None, :] + log_r[None, :],
        log_1mg[None, :]
    )

    return np.where(
        x == 1,
        log_correct,
        log_incorrect
    )



class ASDINA:
    def __init__(
        self,
        config: Optional[ASDINAConfig] = None,
        prior: Optional[ASDINAPrior] = None,
    ):
        self.config = config or ASDINAConfig()
        self.prior = prior or ASDINAPrior()
        self.is_fitted_ = False

    def _validate_prior(self) -> None:
        p = self.prior
        cfg = self.config
        positive = [p.v_g, p.v_s, p.A_g, p.B_g, p.A_s, p.B_s, p.delta]
        if any((not np.isfinite(v)) or v <= 0 for v in positive):
            raise ValueError("Semua varians, parameter IG, dan delta harus positif.")

        if cfg.n_starts < 1 or cfg.max_iter < 1 or cfg.max_item_iter < 1:
            raise ValueError("n_starts, max_iter, dan max_item_iter harus >= 1.")
        if cfg.stable_required < 1 or cfg.damping_attempts < 0:
            raise ValueError("stable_required harus >= 1 dan damping_attempts harus >= 0.")

        if not np.isfinite(cfg.min_item_param) or not np.isfinite(cfg.max_item_param):
            raise ValueError("Batas parameter item harus finite.")
        if cfg.min_item_param >= cfg.max_item_param:
            raise ValueError("min_item_param harus lebih kecil dari max_item_param.")
        if cfg.min_tau2 <= 0 or cfg.max_tau2 < cfg.min_tau2:
            raise ValueError("Batas varians harus positif dan max_tau2 >= min_tau2.")

    
    def _item_loglik_and_grad(
        self, theta: np.ndarray, C0: np.ndarray, W0: np.ndarray,
        C1: np.ndarray, W1: np.ndarray, groups: np.ndarray,
        mu_g: np.ndarray, mu_s: np.ndarray, tau_g2: float, tau_s2: float,
    ) -> Tuple[float, np.ndarray]:
        """
        Negative penalized expected complete-data log-likelihood and gradient.
        theta = [a_1..a_J, b_1..b_J].
        """
        J = len(C0)
        a = theta[:J]
        b = theta[J:]

        # Stable log probabilities
        log_g = log_expit(a)
        log_1mg = log_expit(-a)
        log_r = log_expit(b)
        log_1mr = log_expit(-b)

        g = expit(a)
        r = expit(b)

        # Stable log(1-s), where s = (1-g)*r
        log_1ms = np.logaddexp(
            log_g,
            log_1mg + log_1mr
        )

        # Stable ratios for the gradient
        # g*s/(1-s)
        ratio_a = np.exp(
            log_g + log_1mg + log_r - log_1ms
        )

        # s*(1-r)/(1-s)
        ratio_b = np.exp(
            log_1mg + log_r + log_1mr - log_1ms
        )

        q = (
            C0 * log_g
            + (W0 + W1) * log_1mg
            + C1 * log_1ms
            + W1 * log_r
        )

        penalty_g = (
            0.5 * np.sum((a - mu_g[groups]) ** 2) / tau_g2
        )
        penalty_s = (
            0.5 * np.sum((b - mu_s[groups]) ** 2) / tau_s2
        )

        log_objective = np.sum(q) - penalty_g - penalty_s

        grad_a = (
            C0 * (1.0 - g)
            - (W0 + W1) * g
            + C1 * ratio_a
            - (a - mu_g[groups]) / tau_g2
        )

        grad_b = (
            -C1 * ratio_b
            + W1 * (1.0 - r)
            - (b - mu_s[groups]) / tau_s2
        )

        # scipy minimizes
        return -float(log_objective), -np.concatenate([grad_a, grad_b])


    
    def _log_likelihood(
        self,
        X: np.ndarray,
        eta: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        pi: np.ndarray,
    ) -> float:

        log_pi = np.log(np.maximum(pi, 1e-300))

        total = 0.0

        for i in range(X.shape[0]):
            mask = ~np.isnan(X[i])

            if not np.any(mask):
                continue

            xi = X[i, mask][None, :]

            logp = _safe_log_prob_dina(
                xi,
                eta[:, mask],
                a[mask],
                b[mask]
            )

            log_joint = log_pi + np.sum(logp, axis=1)

            total += float(logsumexp(log_joint))

        return total


    def _log_prior(
        self, a: np.ndarray, b: np.ndarray, mu_g: np.ndarray,
        mu_s: np.ndarray, tau_g2: float, tau_s2: float,
        pi: np.ndarray, groups: np.ndarray,
    ) -> float:
        p = self.prior
        J = len(a)
        C = len(mu_g)

        # Normal item-level hierarchical priors
        lp = -0.5 * J * np.log(2.0 * np.pi * tau_g2)
        lp -= 0.5 * np.sum((a - mu_g[groups]) ** 2) / tau_g2
        lp += -0.5 * J * np.log(2.0 * np.pi * tau_s2)
        lp -= 0.5 * np.sum((b - mu_s[groups]) ** 2) / tau_s2

        # Normal priors for group means
        lp += np.sum(
            -0.5 * np.log(2.0 * np.pi * p.v_g)
            -0.5 * (mu_g - p.m_g) ** 2 / p.v_g
        )
        lp += np.sum(
            -0.5 * np.log(2.0 * np.pi * p.v_s)
            -0.5 * (mu_s - p.m_s) ** 2 / p.v_s
        )

        # Inverse-Gamma density for variances
        # log p(x) = A log B - gammaln(A) - (A+1)log x - B/x
        from scipy.special import gammaln
        lp += (
            p.A_g * np.log(p.B_g) - gammaln(p.A_g)
            - (p.A_g + 1.0) * np.log(tau_g2) - p.B_g / tau_g2
        )
        lp += (
            p.A_s * np.log(p.B_s) - gammaln(p.A_s)
            - (p.A_s + 1.0) * np.log(tau_s2) - p.B_s / tau_s2
        )

        # Symmetric Dirichlet prior; constants included
        from scipy.special import gammaln
        delta = p.delta
        lp += gammaln(len(pi) * delta) - len(pi) * gammaln(delta)
        lp += (delta - 1.0) * np.sum(np.log(np.maximum(pi, 1e-300)))
        return float(lp)

    
    def _e_step(self, X, eta, a, b, pi):
        log_pi = np.log(np.maximum(pi, 1e-300))

        N, J = X.shape
        L = eta.shape[0]

        z = np.zeros((N, L))

        for i in range(N):
            mask = ~np.isnan(X[i])

            # Jika seluruh respons missing, posterior sama dengan prior profil
            if not np.any(mask):
                z[i] = pi
                continue

            xi = X[i, mask][None, :]

            logp = _safe_log_prob_dina(
                xi,
                eta[:, mask],
                a[mask],
                b[mask]
            )

            log_joint = log_pi + np.sum(logp, axis=1)
            log_norm = logsumexp(log_joint)

            z[i] = np.exp(log_joint - log_norm)

        return z

    
    def _expected_counts(
        self,
        X: np.ndarray,
        eta: np.ndarray,
        z: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N, J = X.shape
        C0 = np.zeros(J)
        W0 = np.zeros(J)
        C1 = np.zeros(J)
        W1 = np.zeros(J)

        for j in range(J):
            observed = ~np.isnan(X[:, j])
            if not np.any(observed):
                continue

            xj = X[observed, j]
            zj = z[observed, :]
            eta_j = eta[:, j]

            mastery_weight = zj @ eta_j
            nonmastery_weight = 1.0 - mastery_weight

            C1[j] = np.sum(mastery_weight * xj)
            W1[j] = np.sum(mastery_weight * (1.0 - xj))
            C0[j] = np.sum(nonmastery_weight * xj)
            W0[j] = np.sum(nonmastery_weight * (1.0 - xj))

        return C0, W0, C1, W1


    def _update_means(
        self, a: np.ndarray, b: np.ndarray, groups: np.ndarray,
        mu_g: np.ndarray, mu_s: np.ndarray, tau_g2: float, tau_s2: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        p = self.prior
        new_g = mu_g.copy()
        new_s = mu_s.copy()
        for c in range(len(mu_g)):
            idx = groups == c
            n_c = int(idx.sum())
            if n_c == 0:
                continue
            new_g[c] = (
                a[idx].sum() / tau_g2 + p.m_g / p.v_g
            ) / (n_c / tau_g2 + 1.0 / p.v_g)
            new_s[c] = (
                b[idx].sum() / tau_s2 + p.m_s / p.v_s
            ) / (n_c / tau_s2 + 1.0 / p.v_s)
        return new_g, new_s

    def _update_variances(
        self, a: np.ndarray, b: np.ndarray, groups: np.ndarray,
        mu_g: np.ndarray, mu_s: np.ndarray,
    ) -> Tuple[float, float]:
        p = self.prior
        J = len(a)
        ss_g = np.sum((a - mu_g[groups]) ** 2)
        ss_s = np.sum((b - mu_s[groups]) ** 2)

        tau_g2 = (p.B_g + 0.5 * ss_g) / (p.A_g + 1.0 + 0.5 * J)
        tau_s2 = (p.B_s + 0.5 * ss_s) / (p.A_s + 1.0 + 0.5 * J)

        tau_g2 = float(np.clip(tau_g2, self.config.min_tau2, self.config.max_tau2))
        tau_s2 = float(np.clip(tau_s2, self.config.min_tau2, self.config.max_tau2))
        return tau_g2, tau_s2

    def _update_pi(self, z: np.ndarray) -> np.ndarray:
        delta = self.prior.delta
        counts = z.sum(axis=0)
        numer = counts + delta - 1.0
        if np.any(numer <= 0):
            # For delta >= 1 this should not occur; guard against invalid config.
            numer = np.maximum(numer, 1e-12)
        return numer / numer.sum()

    def _observed_log_posterior(
        self, X: np.ndarray, eta: np.ndarray, a: np.ndarray, b: np.ndarray,
        mu_g: np.ndarray, mu_s: np.ndarray, tau_g2: float, tau_s2: float,
        pi: np.ndarray, groups: np.ndarray,
    ) -> float:
        return self._log_likelihood(X, eta, a, b, pi) + self._log_prior(
            a, b, mu_g, mu_s, tau_g2, tau_s2, pi, groups
        )

    def _one_start(
        self, X: np.ndarray, Q: np.ndarray, profiles: np.ndarray,
        eta: np.ndarray, groups: np.ndarray, C: int, rng: np.random.Generator,
        start_id: int,
    ) -> Dict[str, Any]:
        N, J = X.shape
        L = profiles.shape[0]
        p = self.prior
        cfg = self.config

        # Diverse but controlled initializations.
        if start_id == 0:
            a = np.full(J, p.m_g) + rng.normal(0, 0.10, J)
            b = np.full(J, p.m_s) + rng.normal(0, 0.10, J)
        elif start_id == 1:
            a = np.full(J, p.m_g - 0.5) + rng.normal(0, 0.20, J)
            b = np.full(J, p.m_s - 0.5) + rng.normal(0, 0.20, J)
        elif start_id == 2:
            a = np.full(J, p.m_g + 0.5) + rng.normal(0, 0.20, J)
            b = np.full(J, p.m_s + 0.5) + rng.normal(0, 0.20, J)
        else:
            a = rng.normal(p.m_g, 0.8, J)
            b = rng.normal(p.m_s, 0.8, J)

        mu_g = np.full(C, p.m_g) + rng.normal(0, 0.10, C)
        mu_s = np.full(C, p.m_s) + rng.normal(0, 0.10, C)
        tau_g2 = 1.0
        tau_s2 = 1.0
        pi = rng.dirichlet(np.ones(L))

        stable_count = 0
        converged = False
        optimizer_ok = True
        grad_norm = np.inf
        history: List[float] = []
        previous_posterior = self._observed_log_posterior(
            X, eta, a, b, mu_g, mu_s, tau_g2, tau_s2, pi, groups
        )

        for iteration in range(1, cfg.max_iter + 1):
            old = {
                "a": a.copy(), "b": b.copy(), "mu_g": mu_g.copy(),
                "mu_s": mu_s.copy(), "tau_g2": tau_g2, "tau_s2": tau_s2,
                "pi": pi.copy(),
            }

            # E-step
            z = self._e_step(X, eta, a, b, pi)
            C0, W0, C1, W1 = self._expected_counts(X, eta, z)

            # M-step 1: jointly optimize item parameters.
            # Finite numerical bounds reduce expit saturation; they are not
            # theoretical restrictions on the unconstrained logit parameters.
            theta0 = np.concatenate([a, b])
            theta0 = np.clip(
                theta0, cfg.min_item_param, cfg.max_item_param
            )
            bounds = (
                [(cfg.min_item_param, cfg.max_item_param)] * J
                + [(cfg.min_item_param, cfg.max_item_param)] * J
            )

            def objective(theta):
                return self._item_loglik_and_grad(
                    theta, C0, W0, C1, W1, groups,
                    mu_g, mu_s, tau_g2, tau_s2
                )

            opt = minimize(
                fun=lambda th: objective(th)[0],
                x0=theta0,
                jac=lambda th: objective(th)[1],
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": cfg.max_item_iter,
                    "ftol": 1e-12,
                    "gtol": cfg.tol_gradient,
                    "maxls": 50,
                },
            )
            # Convergence depends on the current M-step optimizer status;
            # a failure in an earlier iteration must not permanently block convergence.
            optimizer_ok = bool(opt.success)
            grad_norm = np.inf

            # scipy.optimize.minimize(method="L-BFGS-B") does not expose an
            # ``optimality`` field in OptimizeResult. Compute the projected
            # gradient explicitly. For minimization, a gradient component is
            # projected to zero when it points outside the feasible region at
            # an active lower or upper bound.
            if (
                opt.jac is not None
                and np.all(np.isfinite(opt.jac))
                and np.all(np.isfinite(opt.x))
            ):
                x_opt = np.asarray(opt.x, dtype=float)
                grad = np.asarray(opt.jac, dtype=float).copy()
                active_tol = 1e-8

                for k, (lower, upper) in enumerate(bounds):
                    if x_opt[k] <= lower + active_tol and grad[k] > 0.0:
                        grad[k] = 0.0
                    elif x_opt[k] >= upper - active_tol and grad[k] < 0.0:
                        grad[k] = 0.0

                # L-BFGS-B's projected-gradient stopping criterion uses
                # the infinity norm, not the Euclidean norm.
                grad_norm = float(np.max(np.abs(grad)))
            else:
                grad_norm = np.inf
                optimizer_ok = False

            if np.all(np.isfinite(opt.x)):
                a = opt.x[:J]
                b = opt.x[J:]
            else:
                optimizer_ok = False
                a, b = old["a"], old["b"]

            # M-step 2: group means conditional MAP
            mu_g, mu_s = self._update_means(
                a, b, groups, mu_g, mu_s, tau_g2, tau_s2
            )

            # M-step 3: variance conditional MAP
            tau_g2, tau_s2 = self._update_variances(
                a, b, groups, mu_g, mu_s
            )

            # M-step 4: latent-profile proportions
            pi = self._update_pi(z)

            # Evaluate observed log-posterior
            current = self._observed_log_posterior(
                X, eta, a, b, mu_g, mu_s, tau_g2, tau_s2, pi, groups
            )

            # If numerical optimization causes a meaningful decrease, backtrack.
            if current < previous_posterior - cfg.monotonicity_tolerance:
                accepted = False
                candidate = {
                    "a": a.copy(), "b": b.copy(), "mu_g": mu_g.copy(),
                    "mu_s": mu_s.copy(), "tau_g2": tau_g2, "tau_s2": tau_s2,
                    "pi": pi.copy(),
                }
                for h in range(1, cfg.damping_attempts + 1):
                    rho = 0.5 ** h
                    a_try = old["a"] + rho * (candidate["a"] - old["a"])
                    b_try = old["b"] + rho * (candidate["b"] - old["b"])
                    mug_try = old["mu_g"] + rho * (candidate["mu_g"] - old["mu_g"])
                    mus_try = old["mu_s"] + rho * (candidate["mu_s"] - old["mu_s"])
                    tg_try = np.exp(
                        np.log(old["tau_g2"]) + rho *
                        (np.log(candidate["tau_g2"]) - np.log(old["tau_g2"]))
                    )
                    ts_try = np.exp(
                        np.log(old["tau_s2"]) + rho *
                        (np.log(candidate["tau_s2"]) - np.log(old["tau_s2"]))
                    )
                    pi_try = old["pi"] + rho * (candidate["pi"] - old["pi"])
                    pi_try = np.maximum(pi_try, 1e-300)
                    pi_try /= pi_try.sum()

                    trial = self._observed_log_posterior(
                        X, eta, a_try, b_try, mug_try, mus_try,
                        tg_try, ts_try, pi_try, groups
                    )
                    if trial >= previous_posterior - cfg.monotonicity_tolerance:
                        a, b = a_try, b_try
                        mu_g, mu_s = mug_try, mus_try
                        tau_g2, tau_s2 = tg_try, ts_try
                        pi = pi_try
                        current = trial
                        accepted = True
                        break

                if not accepted:
                    # Retain old parameters and mark the iteration as numerically problematic.
                    a, b = old["a"], old["b"]
                    mu_g, mu_s = old["mu_g"], old["mu_s"]
                    tau_g2, tau_s2 = old["tau_g2"], old["tau_s2"]
                    pi = old["pi"]
                    current = previous_posterior
                    optimizer_ok = False

            # Recompute projected gradient at the final accepted parameters.
            # This applies whether backtracking was unnecessary, succeeded, or failed.
            theta_final = np.concatenate([a, b])
            try:
                _, grad_final = self._item_loglik_and_grad(
                    theta_final,
                    C0, W0, C1, W1, groups,
                    mu_g, mu_s, tau_g2, tau_s2
                )

                if (
                    np.all(np.isfinite(theta_final))
                    and np.all(np.isfinite(grad_final))
                ):
                    grad_final = np.asarray(grad_final, dtype=float).copy()
                    active_tol = 1e-8

                    for k, (lower, upper) in enumerate(bounds):
                        if (
                            theta_final[k] <= lower + active_tol
                            and grad_final[k] > 0.0
                        ):
                            grad_final[k] = 0.0
                        elif (
                            theta_final[k] >= upper - active_tol
                            and grad_final[k] < 0.0
                        ):
                            grad_final[k] = 0.0

                    # L-infinity norm of the projected gradient.
                    grad_norm = float(np.max(np.abs(grad_final)))
                else:
                    grad_norm = np.inf
                    optimizer_ok = False

            except (ValueError, FloatingPointError):
                grad_norm = np.inf
                optimizer_ok = False

            # Parameter change on a normalized composite vector
            new_vec = np.concatenate([
                a, b, mu_g, mu_s, [np.log(tau_g2), np.log(tau_s2)], pi
            ])
            old_vec = np.concatenate([
                old["a"], old["b"], old["mu_g"], old["mu_s"],
                [np.log(old["tau_g2"]), np.log(old["tau_s2"])], old["pi"]
            ])
            param_change = np.linalg.norm(new_vec - old_vec) / (1.0 + np.linalg.norm(old_vec))
            post_change = abs(current - previous_posterior) / (1.0 + abs(previous_posterior))

            history.append(float(current))

            if (
                post_change < cfg.tol_posterior
                and param_change < cfg.tol_parameter
                and grad_norm < cfg.tol_gradient
                and optimizer_ok
            ):
                stable_count += 1
            else:
                stable_count = 0

            previous_posterior = current

            if cfg.verbose and (iteration == 1 or iteration % 25 == 0):
                print(
                    f"start={start_id+1}, iter={iteration}, "
                    f"logpost={current:.6f}, dpost={post_change:.2e}, "
                    f"dparam={param_change:.2e}, grad={grad_norm:.2e}"
                )

            if stable_count >= cfg.stable_required:
                converged = True
                break

        # Recompute posterior under final parameters
        z = self._e_step(X, eta, a, b, pi)
        posterior = self._observed_log_posterior(
            X, eta, a, b, mu_g, mu_s, tau_g2, tau_s2, pi, groups
        )
        g = expit(a)
        s = (1.0 - g) * expit(b)

        return {
            "a": a, "b": b, "g": g, "s": s,
            "mu_g": mu_g, "mu_s": mu_s,
            "tau_g2": tau_g2, "tau_s2": tau_s2,
            "pi": pi, "z": z,
            "posterior": posterior,
            "converged": converged,
            "iterations": iteration,
            "optimizer_ok": optimizer_ok,
            "gradient_norm": grad_norm,
            "history": history,
            "start_id": start_id,
        }

    def fit(self, X: np.ndarray, Q: np.ndarray) -> "ASDINA":
        self._validate_prior()
        X, Q = _validate_inputs(X, Q)
        profiles = generate_profiles(Q.shape[1])
        eta = compute_eta(Q, profiles)
        groups, C = assign_complexity_groups(Q, self.config.model_type)

        rng = np.random.default_rng(self.config.random_state)
        runs = []
        for r in range(self.config.n_starts):
            result = self._one_start(X, Q, profiles, eta, groups, C, rng, r)
            runs.append(result)

        converged_runs = [r for r in runs if r["converged"]]
        if converged_runs:
            best = max(converged_runs, key=lambda r: r["posterior"])
            status = "converged"
        else:
            # Preserve the best numerical candidate for inspection, but explicitly
            # flag that it is not a successful fitted solution.
            best = max(runs, key=lambda r: r["posterior"])
            status = "no_start_converged"

        self.X_ = X
        self.Q_ = Q
        self.profiles_ = profiles
        self.eta_ = eta
        self.groups_ = groups
        self.n_groups_ = C
        self.runs_ = runs
        self.best_run_ = best
        self.fit_status_ = status
        self.is_fitted_ = True

        self.a_ = best["a"]
        self.b_ = best["b"]
        self.g_ = best["g"]
        self.s_ = best["s"]
        self.mu_g_ = best["mu_g"]
        self.mu_s_ = best["mu_s"]
        self.tau_g2_ = best["tau_g2"]
        self.tau_s2_ = best["tau_s2"]
        self.pi_ = best["pi"]
        self.posterior_profiles_ = best["z"]
        self.log_posterior_ = best["posterior"]
        self.n_iter_ = best["iterations"]
        self.converged_ = best["converged"]

        self.q_diagnostics_ = check_q_identifiability(Q, profiles, eta)
        self.profile_effective_n_ = best["z"].sum(axis=0)
        self.item_expected_counts_ = self._expected_counts(X, eta, best["z"])
        self.warnings_ = self._make_warnings(X, Q, groups, best)
        return self

    def _make_warnings(self, X, Q, groups, best) -> List[str]:
        out = []
        if not best["converged"]:
            out.append(
                "Tidak ada inisialisasi yang memenuhi seluruh kriteria konvergensi."
            )
        if self.q_diagnostics_["unmeasured_attributes_zero_based"]:
            out.append(
                "Ada atribut yang tidak diukur oleh Q-matrix: indeks "
                f"{self.q_diagnostics_['unmeasured_attributes_zero_based']}."
            )
        if not self.q_diagnostics_["all_profiles_separable_by_ideal_patterns"]:
            out.append(
                "Sebagian profil laten memiliki ideal-response pattern yang sama; "
                "klasifikasi profil individual tidak sepenuhnya teridentifikasi."
            )
        if self.config.model_type == "complexity_grouped":
            counts = np.bincount(groups, minlength=2)
            if np.any(counts < 3):
                out.append(
                    "Salah satu kelompok kompleksitas memiliki kurang dari 3 item; "
                    "estimasi rata-rata kelompok berpotensi tidak stabil."
                )
        C0, W0, C1, W1 = self.item_expected_counts_
        for j in range(X.shape[1]):
            if C0[j] + W0[j] < 1e-6 or C1[j] + W1[j] < 1e-6:
                out.append(
                    f"Item {j+1}: expected exposure salah satu status mastery "
                    "hampir nol; parameter item berpotensi lemah teridentifikasi."
                )
        return out

    def _check_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("Model belum di-fit. Jalankan fit(X, Q) terlebih dahulu.")

    def predict_proba_profiles(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        self._check_fitted()
        Xnew = self.X_ if X is None else np.asarray(X, dtype=float)
        if Xnew.ndim != 2 or Xnew.shape[1] != self.Q_.shape[0]:
            raise ValueError("X baru harus memiliki jumlah kolom item yang sama.")
        observed = Xnew[~np.isnan(Xnew)]
        if observed.size and not np.isin(observed, [0.0, 1.0]).all():
            raise ValueError("Respons harus 0/1 atau np.nan.")
        return self._e_step(Xnew, self.eta_, self.a_, self.b_, self.pi_)

    def predict_mastery_proba(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        z = self.predict_proba_profiles(X)
        # Sum posterior mass over profiles mastering each attribute.
        return z @ self.profiles_

    def predict_attributes(self, X: Optional[np.ndarray] = None,
                           threshold: float = 0.5) -> np.ndarray:
        if not (0.0 < threshold < 1.0):
            raise ValueError("threshold harus berada di antara 0 dan 1.")
        return (self.predict_mastery_proba(X) >= threshold).astype(int)

    def predict_profile_map(self, X: Optional[np.ndarray] = None) -> np.ndarray:
        z = self.predict_proba_profiles(X)
        return self.profiles_[np.argmax(z, axis=1)]

    def item_parameter_table(self):
        self._check_fitted()
        import pandas as pd
        C0, W0, C1, W1 = self.item_expected_counts_
        return pd.DataFrame({
            "item": np.arange(1, len(self.g_) + 1),
            "complexity": self.Q_.sum(axis=1),
            "group": self.groups_ + 1,
            "guessing_g": self.g_,
            "slipping_s": self.s_,
            "expected_nonmastery": C0 + W0,
            "expected_mastery": C1 + W1,
        })

    def student_diagnostic_table(self, student_ids: Optional[List[str]] = None):
        self._check_fitted()
        import pandas as pd
        probs = self.predict_mastery_proba()
        pred = (probs >= 0.5).astype(int)
        profile_map = self.predict_profile_map()
        if student_ids is None:
            student_ids = [f"S{i+1:03d}" for i in range(probs.shape[0])]
        if len(student_ids) != probs.shape[0]:
            raise ValueError("Panjang student_ids harus sama dengan jumlah siswa.")
        data = {"student_id": student_ids}
        for k in range(probs.shape[1]):
            data[f"P_A{k+1}_mastery"] = probs[:, k]
            data[f"A{k+1}_classification"] = pred[:, k]
        data["profile_MAP"] = [
            "".join(str(int(v)) for v in row) for row in profile_map
        ]
        data["max_profile_probability"] = self.posterior_profiles_.max(axis=1)
        return pd.DataFrame(data)

    def summary(self) -> Dict[str, Any]:
        self._check_fitted()
        return {
            "model_type": self.config.model_type,
            "fit_status": self.fit_status_,
            "converged": bool(self.converged_),
            "iterations": int(self.n_iter_),
            "log_posterior": float(self.log_posterior_),
            "n_converged_starts": int(sum(r["converged"] for r in self.runs_)),
            "n_starts": len(self.runs_),
            "mu_g": self.mu_g_.copy(),
            "mu_s": self.mu_s_.copy(),
            "tau_g2": float(self.tau_g2_),
            "tau_s2": float(self.tau_s2_),
            "profile_effective_n": self.profile_effective_n_.copy(),
            "q_diagnostics": self.q_diagnostics_,
            "warnings": list(self.warnings_),
        }




def _get_profile_probabilities(
    K: int,
    distribution: str = "balanced"
) -> np.ndarray:
    """Return predefined probabilities for all latent attribute profiles."""

    if (
        isinstance(K, (bool, np.bool_))
        or not isinstance(K, (int, np.integer))
        or K < 1
    ):
        raise ValueError("K harus berupa bilangan bulat positif.")

    profiles = generate_profiles(K)

    if distribution == "balanced":
        probabilities = np.full(
            len(profiles),
            1.0 / len(profiles)
        )

    elif distribution == "unbalanced_moderate":
        if K != 4:
            raise ValueError(
                "unbalanced_moderate saat ini hanya mendukung K=4."
            )

        group_probabilities = {
            0: 0.08,
            1: 0.17,
            2: 0.35,
            3: 0.28,
            4: 0.12,
        }

        counts = np.bincount(
            profiles.sum(axis=1),
            minlength=K + 1
        )

        probabilities = np.array([
            group_probabilities[int(profile.sum())]
            / counts[int(profile.sum())]
            for profile in profiles
        ])

    else:
        raise ValueError(
            "distribution harus 'balanced' atau 'unbalanced_moderate'."
        )

    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities <= 0)
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        raise ValueError("Probabilitas profil tidak valid.")

    return probabilities


def simulate_dina(
    N: int = 30,
    Q: Optional[np.ndarray] = None,
    g: Optional[np.ndarray] = None,
    s: Optional[np.ndarray] = None,
    mastery_prevalence: Optional[np.ndarray] = None,
    random_state: int = 2026,
    profile_distribution: str = "independent",
) -> Dict[str, np.ndarray]:
    """
    Generate synthetic DINA data.

    profile_distribution:
        independent          : independent Bernoulli sampling.
        balanced             : equal probability for all profiles.
        unbalanced_moderate  : predefined profile distribution for K=4.
    """

    rng = np.random.default_rng(random_state)

    if Q is None:
        Q = np.array([
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [1, 1, 0], [1, 0, 1], [0, 1, 1],
            [1, 1, 0], [1, 0, 1], [0, 1, 1],
        ], dtype=int)

    if isinstance(N, (bool, np.bool_)) or not isinstance(
        N, (int, np.integer)
    ):
        raise ValueError("N harus berupa bilangan bulat positif.")

    if N <= 0:
        raise ValueError("N harus lebih besar dari 0.")

    try:
        Q_raw = np.asarray(Q, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Q harus berupa matriks numerik.")

    if Q_raw.ndim != 2 or min(Q_raw.shape) < 1:
        raise ValueError("Q harus berupa matriks dua dimensi dan tidak kosong.")

    if not np.all(np.isfinite(Q_raw)):
        raise ValueError("Q mengandung NaN atau Inf.")

    if not np.isin(Q_raw, [0.0, 1.0]).all():
        raise ValueError("Q harus berupa matriks biner 0 dan 1.")

    if np.any(Q_raw.sum(axis=1) == 0):
        raise ValueError("Setiap item harus mengukur minimal satu atribut.")

    if np.any(Q_raw.sum(axis=0) == 0):
        raise ValueError("Setiap atribut harus diukur minimal oleh satu item.")

    Q = Q_raw.astype(int)
    J, K = Q.shape

    if profile_distribution not in (
        "independent",
        "balanced",
        "unbalanced_moderate",
    ):
        raise ValueError("profile_distribution tidak dikenal.")

    if g is None:
        g = np.linspace(0.10, 0.25, J)

    if s is None:
        s = np.linspace(0.08, 0.22, J)

    try:
        g = np.asarray(g, dtype=float)
        s = np.asarray(s, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("g dan s harus berupa array numerik.")

    if g.ndim != 1 or s.ndim != 1:
        raise ValueError("g dan s harus berupa array satu dimensi.")

    if len(g) != J or len(s) != J:
        raise ValueError("Panjang g dan s harus sama dengan jumlah item.")

    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(s)):
        raise ValueError("g dan s tidak boleh mengandung NaN atau Inf.")

    if np.any(g <= 0) or np.any(s <= 0) or np.any(g + s >= 1):
        raise ValueError("Harus memenuhi 0<g, 0<s, dan g+s<1.")

    if profile_distribution == "independent":

        if mastery_prevalence is None:
            mastery_prevalence = np.repeat(0.5, K)

        try:
            mastery_prevalence = np.asarray(
                mastery_prevalence,
                dtype=float
            )
        except (TypeError, ValueError):
            raise ValueError(
                "mastery_prevalence harus berupa array numerik."
            )

        if mastery_prevalence.ndim != 1:
            raise ValueError(
                "mastery_prevalence harus satu dimensi."
            )

        if len(mastery_prevalence) != K:
            raise ValueError(
                "Jumlah mastery_prevalence harus sama dengan K."
            )

        if not np.all(np.isfinite(mastery_prevalence)):
            raise ValueError(
                "mastery_prevalence mengandung NaN atau Inf."
            )

        if np.any(
            (mastery_prevalence <= 0)
            | (mastery_prevalence >= 1)
        ):
            raise ValueError(
                "mastery_prevalence harus berada dalam interval (0,1)."
            )

        alpha = rng.binomial(
            1,
            mastery_prevalence,
            size=(N, K)
        )

    else:
        if mastery_prevalence is not None:
            raise ValueError(
                "mastery_prevalence hanya digunakan pada mode independent."
            )

        profiles = generate_profiles(K)
        probabilities = _get_profile_probabilities(
            K,
            profile_distribution
        )

        profile_indices = rng.choice(
            len(profiles),
            size=N,
            replace=True,
            p=probabilities
        )

        alpha = profiles[profile_indices]

    eta = compute_eta(Q, alpha)

    X = np.zeros((N, J), dtype=float)

    for i in range(N):
        p = np.where(
            eta[i] == 1,
            1.0 - s,
            g
        )
        X[i] = rng.binomial(1, p)

    return {
        "X": X,
        "Q": Q,
        "alpha_true": alpha,
        "eta": eta,
        "g_true": g,
        "s_true": s,
    }

def evaluate_synthetic_fit(
    model: ASDINA,
    sim: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """
    Evaluate fitted AS-DINA against known synthetic parameters.

    True alpha, guessing, and slipping are used only for evaluation,
    never for model fitting.
    """

    # ==================================================
    # 1. VALIDASI STRUKTUR DATA SIMULASI
    # ==================================================
    required_keys = [
        "Q",
        "alpha_true",
        "g_true",
        "s_true"
    ]

    for key in required_keys:
        if key not in sim:
            raise ValueError(
                f"Data simulasi tidak memiliki komponen '{key}'."
            )

    try:
        Q = np.asarray(sim["Q"], dtype=float)
        alpha_true = np.asarray(sim["alpha_true"], dtype=float)
        g_true = np.asarray(sim["g_true"], dtype=float)
        s_true = np.asarray(sim["s_true"], dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "Komponen data simulasi harus berupa array numerik."
        )

    if Q.ndim != 2 or min(Q.shape) < 1:
        raise ValueError("Q harus berupa matriks dua dimensi dan tidak kosong.")

    if not np.all(np.isfinite(Q)):
        raise ValueError("Q mengandung NaN atau Inf.")

    if not np.isin(Q, [0.0, 1.0]).all():
        raise ValueError("Q harus berupa matriks biner.")

    J, K = Q.shape

    if alpha_true.ndim != 2:
        raise ValueError("alpha_true harus berupa matriks dua dimensi.")

    N = alpha_true.shape[0]

    if N < 1 or alpha_true.shape[1] != K:
        raise ValueError(
            "Dimensi alpha_true tidak sesuai dengan jumlah atribut pada Q."
        )

    if not np.all(np.isfinite(alpha_true)):
        raise ValueError("alpha_true mengandung NaN atau Inf.")

    if not np.isin(alpha_true, [0.0, 1.0]).all():
        raise ValueError("alpha_true harus berisi nilai biner 0 dan 1.")

    # ==================================================
    # 2. VALIDASI PARAMETER SEBENARNYA
    # ==================================================
    if g_true.ndim != 1 or s_true.ndim != 1:
        raise ValueError("g_true dan s_true harus berupa array satu dimensi.")

    if len(g_true) != J or len(s_true) != J:
        raise ValueError(
            "Panjang g_true dan s_true harus sama dengan jumlah item."
        )

    if not np.all(np.isfinite(g_true)) or not np.all(np.isfinite(s_true)):
        raise ValueError("g_true dan s_true mengandung NaN atau Inf.")

    if (
        np.any(g_true <= 0)
        or np.any(s_true <= 0)
        or np.any(g_true + s_true >= 1)
    ):
        raise ValueError(
            "Parameter sebenarnya harus memenuhi 0<g, 0<s, dan g+s<1."
        )

    # ==================================================
    # 3. AMBIL HASIL PREDIKSI MODEL
    # ==================================================
    try:
        alpha_pred = np.asarray(
            model.predict_attributes(), dtype=float
        )
        profile_pred = np.asarray(
            model.predict_profile_map(), dtype=float
        )
        mastery_prob = np.asarray(
            model.predict_mastery_proba(), dtype=float
        )
        g_pred = np.asarray(model.g_, dtype=float)
        s_pred = np.asarray(model.s_, dtype=float)

    except (TypeError, ValueError, AttributeError) as e:
        raise ValueError(
            f"Gagal mengambil hasil prediksi model: {e}"
        )

    # ==================================================
    # 4. VALIDASI DIMENSI HASIL PREDIKSI
    # ==================================================
    expected_profile_shape = (N, K)
    expected_parameter_shape = (J,)

    if alpha_pred.shape != expected_profile_shape:
        raise ValueError(
            f"Dimensi alpha_pred harus {expected_profile_shape}."
        )

    if profile_pred.shape != expected_profile_shape:
        raise ValueError(
            f"Dimensi profile_pred harus {expected_profile_shape}."
        )

    if mastery_prob.shape != expected_profile_shape:
        raise ValueError(
            f"Dimensi mastery_prob harus {expected_profile_shape}."
        )

    if g_pred.shape != expected_parameter_shape:
        raise ValueError(
            f"Dimensi g_pred harus {expected_parameter_shape}."
        )

    if s_pred.shape != expected_parameter_shape:
        raise ValueError(
            f"Dimensi s_pred harus {expected_parameter_shape}."
        )

    # ==================================================
    # 5. VALIDASI NILAI HASIL PREDIKSI
    # ==================================================
    if (
        not np.all(np.isfinite(alpha_pred))
        or not np.all(np.isfinite(profile_pred))
    ):
        raise ValueError("Prediksi atribut mengandung NaN atau Inf.")

    if (
        not np.isin(alpha_pred, [0.0, 1.0]).all()
        or not np.isin(profile_pred, [0.0, 1.0]).all()
    ):
        raise ValueError(
            "Prediksi profil atribut harus berupa nilai biner 0 dan 1."
        )

    if not np.all(np.isfinite(mastery_prob)):
        raise ValueError(
            "Probabilitas penguasaan mengandung NaN atau Inf."
        )

    if np.any((mastery_prob < 0) | (mastery_prob > 1)):
        raise ValueError(
            "Probabilitas penguasaan harus berada dalam interval [0,1]."
        )

    if (
        not np.all(np.isfinite(g_pred))
        or not np.all(np.isfinite(s_pred))
    ):
        raise ValueError(
            "Estimasi guessing atau slipping mengandung NaN atau Inf."
        )

    if (
        np.any(g_pred <= 0)
        or np.any(s_pred <= 0)
        or np.any(g_pred + s_pred >= 1)
    ):
        raise ValueError(
            "Estimasi parameter harus memenuhi 0<g, 0<s, dan g+s<1."
        )

    # ==================================================
    # 6. HITUNG METRIK EVALUASI
    # ==================================================
    attribute_accuracy = np.mean(
        alpha_pred == alpha_true
    )

    exact_profile_accuracy = np.mean(
        np.all(profile_pred == alpha_true, axis=1)
    )

    brier_score = np.mean(
        (mastery_prob - alpha_true) ** 2
    )

    rmse_guessing = np.sqrt(
        np.mean((g_pred - g_true) ** 2)
    )

    rmse_slipping = np.sqrt(
        np.mean((s_pred - s_true) ** 2)
    )

    return {
        "attribute_accuracy": float(attribute_accuracy),
        "exact_profile_accuracy": float(exact_profile_accuracy),
        "brier_score": float(brier_score),
        "rmse_guessing": float(rmse_guessing),
        "rmse_slipping": float(rmse_slipping),
    }



def run_smoke_test() -> None:
    """Small end-to-end run; not a Monte Carlo validation."""
    sim = simulate_dina(N=40, random_state=2026)
    config = ASDINAConfig(
        model_type="global",
        n_starts=3,
        max_iter=300,
        stable_required=3,
        random_state=42,
        verbose=False,
    )
    model = ASDINA(config=config).fit(sim["X"], sim["Q"])
    print("SUMMARY")
    for key, value in model.summary().items():
        print(f"{key}: {value}")
    print("\nITEM PARAMETERS")
    print(model.item_parameter_table().round(4).to_string(index=False))
    print("\nSTUDENT DIAGNOSTICS (first 5)")
    print(model.student_diagnostic_table().head().round(4).to_string(index=False))
    print("\nSYNTHETIC EVALUATION (one replicate only)")
    print(evaluate_synthetic_fit(model, sim))


if __name__ == "__main__":
    run_smoke_test()
