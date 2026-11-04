#!/usr/bin/env python3
"""Test scalar-only E/PV fixed-point compensation with broad, linear SOM.

Default: 121 E, 121 PV, 121 SOM; no VIP, PV->SOM, SOM recurrence, or
independent SOM input during the operating simulation. SOM *training* filters
remain broader than E/PV filters. Defaults and stimulus/kernel helpers are
read from ssn_core, without calling its full-matrix compensation routine.

Notation is POSTSYNAPTIC first; all lower-case population strengths are
nonnegative magnitudes. C, F, D are nonnegative, COLUMN-normalized profiles:

    W2 = [[a C, -b C], [c C, -d C]]
    W3 = [[(a+alpha*u*p) C, -b C, -u D_E],
          [(c+alpha*v*p) C, -d C, -v D_P],
          [p F,                 0,      0]]

At a fixed point, r_S = alpha*p*F*r_E. Therefore full E/PV operator
equivalence requires D_E F = D_P F = C, not merely matching budgets.
Only the SCALARS a and c are compensated; C is never matrix-corrected.
Fixed-point equations, trajectories, and stability are different claims.

Three deliberately separate tests:
  1. Original positive-covariance Hebbian profiles, including broad SOM RFs.
  2. Nonnegative, column-budgeted feasibility of D F = C. An optimizer is
     ONLY a diagnostic; its output is NEVER installed as a learned decoder.
  3. A MODIFIED local residual/coactivity decoder rule, with C and F frozen:
       H_ij = <e_i z_j>, e = C x - D z, z = F x,
       dD_ij/dt = eta D_ij (H_ij - sum_l D_lj H_lj).
     An exponentiated, column-normalized discrete step approximates this
     flow. The update uses synaptic coactivity plus an outgoing-resource
     normalization; it is NOT the original additive covariance-only rule,
     nor a proof of strictly pairwise biological locality. The residual
     requires a signed postsynaptic current/deviation and phase gating.

Replay uses balanced +/- basis probes with covariance I. Negative values
are activity DEVIATIONS, not negative firing rates. This tests averaged
learning dynamics, not a spiking implementation or noisy online replay.

An explicit same-RF control is diagnostic only: it never substitutes for
the requested broad-SOM primary experiment. Source files are not modified.

Dependencies: numpy, scipy; matplotlib only for optional figures.
Examples:
  python run_3d_hebbian_som.py --self-test
  python run_3d_hebbian_som.py --out-dir outputs/3d_hebbian_som
  python run_3d_hebbian_som.py --audit-only --som-sd 7
  python run_3d_hebbian_som.py --som-gain 0.08 --learning-steps 40000
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import sys
import types
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

# Avoid oversubscribing small dense matrix operations. Respect user overrides.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                         "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np
import scipy
from scipy.optimize import linprog, minimize


@dataclass
class Parameters:
    columns: int = 121
    sd_input: float = 0.525
    sd_e: float = 4.85
    sd_s: float = 6.75
    training_half_width: float = 30.0
    a: float = 3.51
    b: float = 1.84
    c: float = 3.35
    d: float = 1.44
    p: float = 1.1175
    u: float = 3.0
    v: float = 3.0
    alpha: float = 0.008
    gain_e: float = 0.04
    gain_p: float = 0.04
    tau_e: float = 20.0
    tau_p: float = 15.0
    tau_s: float = 12.0
    contrast: float = 0.7


def relative_error(actual, target):
    return float(np.linalg.norm(actual - target) /
                 max(float(np.linalg.norm(target)), np.finfo(float).tiny))


def column_normalize(matrix):
    matrix = np.asarray(matrix, dtype=float)
    sums = matrix.sum(axis=0, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("A profile has an empty outgoing column budget.")
    return matrix / sums


def positive_covariance(post, pre):
    post = post - post.mean(axis=1, keepdims=True)
    pre = pre - pre.mean(axis=1, keepdims=True)
    return column_normalize(np.maximum(post @ pre.T / (post.shape[1] - 1), 0))


def circulant(first_column):
    n = len(first_column)
    return first_column[(np.arange(n)[:, None] - np.arange(n)[None, :]) % n]


def load_source(core_root):
    """Read source defaults and just the three pure NumPy stimulus helpers.

    Avoid package __init__, plotting, Hydra, the Schur patch, and pyc writes.
    The helper bodies are reused from the user's actual model.py.
    """
    source_dir = core_root / "src" / "ssn_core"
    paths = {name: source_dir / (name + ".py")
             for name in ("config", "model", "run")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing ssn_core source: {path}")
    name = "_ssn_3d_source_config"
    module = types.ModuleType(name)
    module.__file__ = str(paths["config"])
    sys.modules[name] = module
    exec(compile(paths["config"].read_text(), str(paths["config"]), "exec"),
         module.__dict__)
    source_config = module.Config()
    tree = ast.parse(paths["model"].read_text())
    names = {"_circ_dist_matrix", "make_kernels", "classical_stimulus"}
    helpers = [node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(helpers) != len(names):
        raise ValueError("Source model stimulus helpers have changed; review adapter.")
    namespace = {"np": np}
    exec(compile(ast.Module(body=helpers, type_ignores=[]),
                 str(paths["model"]), "exec"), namespace)
    provenance = {
        name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in paths.items()
    }
    return source_config, namespace, provenance


def source_parameters(cfg):
    return Parameters(
        sd_input=cfg.sd_input_base, sd_e=cfg.sd_E_base, sd_s=cfg.sd_S_base,
        training_half_width=cfg.stim_train_sd,
        a=cfg.w_EE_eff, b=cfg.w_EP_eff, c=cfg.w_PE_eff, d=cfg.w_PP_eff,
        p=cfg.w_SE, u=cfg.w_ES, v=cfg.w_PS, alpha=cfg.pop["S"].k,
        gain_e=cfg.pop["E"].k, gain_p=cfg.pop["P"].k,
        tau_e=1 / cfg.pop["E"].eps, tau_p=1 / cfg.pop["P"].eps,
        tau_s=1 / cfg.pop["S"].eps, contrast=cfg.c_max,
    )


def build_profiles(par, helpers):
    n = par.columns
    make = helpers["make_kernels"]
    input_filter = make(n, n, par.sd_input, 1.0)
    e_filter = make(n, n, par.sd_e, 1.0)
    s_filter = make(n, n, par.sd_s, 1.0)
    stimulus = helpers["classical_stimulus"](
        par.training_half_width, n, 1.0, n)
    input_activity = input_filter @ stimulus.T
    e_activity = np.maximum(e_filter @ input_activity, 0)
    s_activity = s_filter @ input_activity
    C = positive_covariance(e_activity, e_activity)
    F = positive_covariance(s_activity, e_activity)
    D_hebb = positive_covariance(e_activity, s_activity)
    return {
        "C": C, "F": F, "D_hebb": D_hebb,
        "input_filter": input_filter, "e_filter": e_filter, "s_filter": s_filter,
        "training_E": e_activity, "training_S": s_activity,
    }


def feasibility_audit(C, F, tolerance=1e-8):
    """Exact-operator feasibility, plus a convex best-approximation bound.

    In this periodic, fully translated training ensemble C and F are
    circulant. Averaging ANY feasible D over simultaneous column shifts
    gives a circulant feasible D. Thus the n-variable LP below tests all
    n-by-n nonnegative, column-stochastic decoders, not just an arbitrary
    restricted ansatz. Verify the symmetry before making this reduction.
    A matching argument gives the global Frobenius approximation bound.
    """
    n = len(C)
    symmetry_error = max(relative_error(C, circulant(C[:, 0])),
                         relative_error(F, circulant(F[:, 0])))
    if symmetry_error > 1e-10:
        raise ValueError("Circulant feasibility reduction invalid for these profiles.")
    singular_values = np.linalg.svd(F, compute_uv=False)
    rank = int(np.sum(singular_values > 1e-12 * singular_values[0]))
    result = {"symmetry_relative_error": symmetry_error,
              "rank_F_at_relative_tolerance_1e-12": rank,
              "condition_F": float(singular_values[0] / singular_values[-1]),
              "encoder_vs_target_relative_error": relative_error(F, C)}
    # An optimizer-independent necessary condition: a nonnegative,
    # column-stochastic decoder contracts the complex l1 norm. For each
    # Fourier mode v, C v=c_k v, F v=f_k v, so DF=C requires |c_k|<=|f_k|.
    # Applying this bound in the orthonormal Fourier basis also bounds
    # the Frobenius reconstruction error, even for noncirculant D.
    target_gains = np.abs(np.fft.fft(C[:, 0]))
    encoder_gains = np.abs(np.fft.fft(F[:, 0]))
    gain_gaps = np.maximum(target_gains - encoder_gains, 0)
    result.update({
        "fourier_gain_obstruction": bool(gain_gaps.max() > tolerance),
        "fourier_max_gain_violation": float(gain_gaps.max()),
        "fourier_most_violated_mode": int(gain_gaps.argmax()),
        "fourier_relative_error_lower_bound": float(np.linalg.norm(gain_gaps) /
                                                    np.linalg.norm(C)),
        "fourier_first_mode_target_gain": float(target_gains[1]),
        "fourier_first_mode_encoder_gain": float(encoder_gains[1]),
        "fourier_criterion": "Nonnegative column-budgeted D requires abs(C_hat[k]) <= abs(F_hat[k]).",
    })
    if rank == n:
        decoder = np.linalg.solve(F.T, C.T).T
        result.update({
            "unique_unconstrained_decoder_min": float(decoder.min()),
            "unique_unconstrained_decoder_negative_entries": int(np.sum(decoder < -tolerance)),
            "unique_unconstrained_decoder_max_negative_mass_per_column": float(
                np.maximum(-decoder, 0).sum(axis=0).max()),
            "unique_unconstrained_decoder_relative_residual": relative_error(decoder @ F, C),
            "unique_unconstrained_decoder_budget_error": float(
                np.max(np.abs(decoder.sum(axis=0) - 1))),
        })
    lp = linprog(np.zeros(n), A_eq=np.vstack([F, np.ones((1, n))]),
                 b_eq=np.r_[C[:, 0], 1.0], bounds=(0.0, None), method="highs",
                 options={"primal_feasibility_tolerance": 1e-9,
                          "dual_feasibility_tolerance": 1e-9})
    feasible_decoder = None
    result.update({"lp_status": int(lp.status), "lp_message": str(lp.message),
                   "feasible_at_checked_tolerance": None,
                   "feasibility_relative_tolerance": tolerance})
    if lp.success:
        feasible_decoder = circulant(lp.x)
        residual = relative_error(feasible_decoder @ F, C)
        feasible = (residual <= tolerance and lp.x.min() >= -1e-10
                    and abs(lp.x.sum() - 1) <= 1e-9)
        result["feasible_at_checked_tolerance"] = bool(feasible)
        result["lp_validated_relative_residual"] = residual
        if not feasible:
            feasible_decoder = None
            # A loose solver solution does not prove infeasibility.
            result["feasible_at_checked_tolerance"] = None
    elif lp.status == 2:
        result["feasible_at_checked_tolerance"] = False

    target = C[:, 0]

    def objective(vector):
        residual = F @ vector - target
        return 0.5 * float(residual @ residual)

    def gradient(vector):
        return F.T @ (F @ vector - target)

    optimum = minimize(
        objective, np.eye(n)[0], jac=gradient, method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                     "jac": lambda x: np.ones_like(x)},
        options={"ftol": 1e-14, "maxiter": 3000},
    )
    # Validate simplex membership before using the convex first-order bound.
    q = np.maximum(optimum.x, 0)
    q /= q.sum()
    residual = F @ q - target
    grad = F.T @ residual
    gap = max(0.0, float(grad @ q - grad.min()))
    lower_objective = max(0.0, objective(q) - gap)
    margin = float(grad.min() - residual @ target)
    result.update({
        "approximation_optimizer_success": bool(optimum.success),
        "approximation_optimizer_message": str(optimum.message),
        "best_found_admissible_relative_error": float(np.linalg.norm(residual) /
                                                       np.linalg.norm(target)),
        "convex_lower_bound_on_relative_error": float(np.sqrt(2 * lower_objective) /
                                                       np.linalg.norm(target)),
        "convex_duality_gap": gap,
        "separating_hyperplane_margin": margin,
        "certificate_interpretation": (
            "Positive margin separates C[:,0] from the simplex image of F; "
            "circulant symmetrization makes this valid for all budgeted D. "
            "Floating-point diagnostic, not an exact-arithmetic proof."),
    })
    return result, {"feasible_decoder_diagnostic_only": feasible_decoder,
                    "best_approximation_diagnostic_only": circulant(q),
                    "separating_vector": residual}


def decoder_learning(C, F, steps, eta, seed, log_every=200):
    """Two independent E/PV decoders, no use of feasibility-solver weights.

    Replay +/- sqrt(n)*I has exactly zero mean and covariance I. Since
    the antithetic halves have identical outer products, calculate only
    one half, with the correct factor 1/n. This explicitly implements
    <postsynaptic residual x presynaptic activity>, not an offline fit.
    """
    n = len(C)
    rng = np.random.default_rng(seed)
    logs = rng.normal(0, 0.25, size=(2, n, n))
    replay = np.sqrt(n) * np.eye(n)
    teacher = C @ replay
    presynaptic = F @ replay
    history = []
    previous_loss = None
    loss_increases = 0
    D = None
    for step in range(steps + 1):
        logs -= logs.max(axis=1, keepdims=True)
        D = np.exp(logs)
        totals = D.sum(axis=1, keepdims=True)
        D /= totals
        logs -= np.log(totals)
        if step % log_every == 0 or step == steps:
            products = D @ F
            residual = products - C
            losses = 0.5 * np.sum(residual**2, axis=(1, 2))
            if previous_loss is not None and np.any(losses > previous_loss + 1e-12):
                loss_increases += 1
            previous_loss = losses
            history.append({
                "step": step,
                "relative_error_E": relative_error(products[0], C),
                "relative_error_PV": relative_error(products[1], C),
                "objective_E": float(losses[0]), "objective_PV": float(losses[1]),
                "minimum_decoder_entry": float(D.min()),
                "max_column_budget_error": float(np.abs(D.sum(axis=1) - 1).max()),
            })
        if step == steps:
            break
        post_residual = teacher - D @ presynaptic
        coactivity = (post_residual @ presynaptic.T) / n
        logs += eta * coactivity
    return D, history, {"logged_objective_increases": loss_increases,
                         "scheme": "fixed-step exponentiated column competition",
                         "eta": eta, "steps": steps,
                         "initialization": "independent full-support random E/PV decoders",
                         "frozen_profiles": ["C", "F"],
                         "not_original_covariance_only_rule": True,
                         "replay_covariance": "identity (balanced antithetic basis probes)"}


def build_networks(par, C, F, D_E, D_P):
    n = len(C)
    zeros = np.zeros_like(C)
    delta_e = par.alpha * par.u * par.p
    delta_p = par.alpha * par.v * par.p
    W2 = np.block([[par.a * C, -par.b * C], [par.c * C, -par.d * C]])
    W3 = np.block([
        [(par.a + delta_e) * C, -par.b * C, -par.u * D_E],
        [(par.c + delta_p) * C, -par.d * C, -par.v * D_P],
        [par.p * F, zeros, zeros],
    ])
    effective = W3[:2*n, :2*n] + par.alpha * W3[:2*n, 2*n:] @ W3[2*n:, :2*n]
    metrics = {
        "a_2D": par.a, "a_3D": par.a + delta_e,
        "c_2D": par.c, "c_3D": par.c + delta_p,
        "delta_EE": delta_e, "delta_PE": delta_p,
        "indirect_to_baseline_EE_strength_ratio": delta_e / par.a,
        "indirect_to_baseline_PE_strength_ratio": delta_p / par.c,
        "effective_operator_relative_error": relative_error(effective, W2),
        "product_relative_error_E": relative_error(D_E @ F, C),
        "product_relative_error_PV": relative_error(D_P @ F, C),
        "direct_EE_profile_unchanged_error": relative_error(
            W3[:n, :n] / (par.a + delta_e), C),
        "direct_PE_profile_unchanged_error": relative_error(
            W3[n:2*n, :n] / (par.c + delta_p), C),
        "Dale_sign_violations": int(np.sum(W3[:, :n] < -1e-12) +
                                    np.sum(W3[:, n:] > 1e-12)),
        "nonnegative_profile_magnitude_min": float(min(C.min(), F.min(),
                                                       D_E.min(), D_P.min())),
    }
    return W2, W3, metrics


def operating_inputs(par, profiles, sizes):
    n = par.columns
    x = np.linspace(-n // 2, n // 2, n)
    bars = (np.heaviside(x[:, None] + sizes, 1) *
            (1 - np.heaviside(x[:, None] - sizes, 1)) * par.contrast)
    e_input = np.maximum(profiles["e_filter"] @ profiles["input_filter"] @ bars, 0)
    return np.vstack([e_input, e_input])


def simulate_membrane(W, h, par, three_populations, max_steps=10000,
                      dt=1.0, tolerance=1e-9):
    """Match source dX/dt=(-X+W*r+h)/tau, not a substituted rate ODE."""
    n = par.columns
    gains = [par.gain_e, par.gain_p] + ([par.alpha] if three_populations else [])
    exponents = [2.0, 2.0] + ([1.0] if three_populations else [])
    taus = [par.tau_e, par.tau_p] + ([par.tau_s] if three_populations else [])
    tau = np.repeat(taus, n)[:, None]
    gain = np.repeat(gains, n)[:, None]
    exponent = np.repeat(exponents, n)[:, None]
    if dt > float(tau.min()):
        raise ValueError("dt must not exceed the smallest membrane time constant.")
    if three_populations:
        h = np.vstack([h, np.zeros((n, h.shape[1]))])
    X = np.zeros_like(h)
    settled = 0
    residuals = None
    for step in range(1, max_steps + 1):
        rates = gain * np.maximum(X, 0)**exponent
        residual = -X + W @ rates + h
        if not np.isfinite(residual).all() or np.max(np.abs(X)) > 1e8:
            return {"status": "diverged", "steps": step}, X, rates
        if step % 25 == 0 or step == max_steps:
            residuals = np.max(np.abs(residual), axis=0) / (
                1 + np.max(np.abs(X), axis=0))
            settled = settled + 1 if np.max(residuals) < tolerance else 0
            if settled >= 3:
                break
        X += dt * residual / tau
    # Recompute after the last update; never compare stale rates to X.
    rates = gain * np.maximum(X, 0)**exponent
    residual = -X + W @ rates + h
    residuals = np.max(np.abs(residual), axis=0) / (1 + np.max(np.abs(X), axis=0))
    return {"status": "converged" if np.max(residuals) < tolerance else "not_settled",
            "steps": step, "maximum_normalized_fixed_point_residual": float(residuals.max()),
            "minimum_SOM_current": float(X[2*n:].min()) if three_populations else None}, X, rates


def jacobian_stability(W, X, par, three_populations, indices):
    n = par.columns
    taus = np.repeat([par.tau_e, par.tau_p] +
                     ([par.tau_s] if three_populations else []), n)
    values = []
    for index in indices:
        slope = np.r_[2 * par.gain_e * np.maximum(X[:n, index], 0),
                      2 * par.gain_p * np.maximum(X[n:2*n, index], 0)]
        if three_populations:
            slope = np.r_[slope, par.alpha * (X[2*n:, index] > 0)]
        J = (W * slope[None, :] - np.eye(len(W))) / taus[:, None]
        values.append({"stimulus_index": int(index),
                       "max_real_eigenvalue": float(np.linalg.eigvals(J).real.max())})
    return values


def circular_rms_width(profile):
    n = len(profile)
    centre = int(np.argmax(profile))
    distance = np.abs(np.arange(n) - centre)
    distance = np.minimum(distance, n - distance)
    return float(np.sqrt((profile @ distance**2) / profile.sum()))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(out, par, profiles, D, history, sizes, rate_results):
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib unavailable; numeric reports were still saved"
    centre = par.columns // 2
    distance = np.arange(par.columns) - centre
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for key, label in (("e_filter", "E/PV training filter"),
                       ("s_filter", "SOM training filter (broader)")):
        row = profiles[key][centre]
        axes[0, 0].plot(distance, row / row.max(), label=label)
    axes[0, 0].set(xlabel="Column offset", ylabel="Normalized training RF",
                   title=f"121 per population" if par.columns == 121 else f"{par.columns} per population")
    axes[0, 0].legend(fontsize=8)
    for matrix, label in ((profiles["C"], "Target C"),
                           (profiles["D_hebb"] @ profiles["F"], "Original D_H F"),
                           (D[0] @ profiles["F"], "Residual-trained D_E F")):
        axes[0, 1].plot(distance, matrix[centre], label=label)
    axes[0, 1].set(xlabel="Column offset", ylabel="Pathway profile",
                   title="A product close to C is not necessarily equal to C")
    axes[0, 1].legend(fontsize=8)
    axes[1, 0].semilogy([r["step"] for r in history],
                         [r["relative_error_E"] for r in history], label="E decoder")
    axes[1, 0].semilogy([r["step"] for r in history],
                         [r["relative_error_PV"] for r in history], label="PV decoder")
    axes[1, 0].set(xlabel="Averaged learning step", ylabel="Relative product error",
                   title="Modified competitive learning; frozen broad encoder")
    axes[1, 0].legend(fontsize=8)
    for label, rates in rate_results.items():
        if np.isfinite(rates).all():
            axes[1, 1].plot(sizes, rates[centre], label=label)
    axes[1, 1].set(xlabel="Stimulus half-width (source convention)",
                   ylabel="Centre E firing rate", title="Operating fixed-point comparison")
    if rate_results:
        axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=180)
    plt.close(fig)
    return "summary.png"


def self_test():
    """Tests do not import ssn_core, use its outputs, or write project files."""
    rng = np.random.default_rng(7)
    n = 7
    C = circulant(np.r_[0.55, 0.15, 0.05, 0.025, 0.025, 0.05, 0.15])
    C = column_normalize(C)
    # Construct a genuinely nonlocal encoder with a known positive decoder.
    uniform = np.ones((n, n)) / n
    epsilon = 0.05
    F = (1 - epsilon) * np.eye(n) + epsilon * uniform
    D_star = (C - epsilon * uniform) / (1 - epsilon)
    assert D_star.min() > 0
    assert np.allclose(D_star @ F, C)
    audit, _ = feasibility_audit(C, F)
    assert audit["feasible_at_checked_tolerance"] is True
    D, history, _ = decoder_learning(C, F, 3500, 1.0, 7, 100)
    assert max(relative_error(d @ F, C) for d in D) < 1e-6
    assert np.min(D) >= 0
    assert np.max(np.abs(D.sum(axis=1) - 1)) < 1e-13
    assert history[-1]["objective_E"] < history[0]["objective_E"]
    # Broadening may make exact positive decoding impossible.
    bad_C = np.eye(n)
    bad_audit, _ = feasibility_audit(bad_C, F)
    assert bad_audit["feasible_at_checked_tolerance"] is False
    assert bad_audit["convex_lower_bound_on_relative_error"] > 0
    assert bad_audit["fourier_gain_obstruction"] is True
    assert bad_audit["fourier_relative_error_lower_bound"] > 0
    # Scalar compensation is exact if the product identities really hold.
    par = Parameters(columns=n)
    W2, W3, metric = build_networks(par, C, F, D_star, D_star)
    assert metric["effective_operator_relative_error"] < 1e-14
    r_e = rng.uniform(0, 1, size=(n, 3))
    r_p = rng.uniform(0, 1, size=(n, 3))
    r_s = par.alpha * par.p * F @ r_e
    assert np.allclose((W3 @ np.vstack([r_e, r_p, r_s]))[:2*n],
                       W2 @ np.vstack([r_e, r_p]))
    # Validate the membrane simulator and fixed-point embedding separately.
    weak = Parameters(columns=n, a=0.2, b=0.1, c=0.15, d=0.1,
                      p=0.2, u=0.2, v=0.3)
    W2, W3, _ = build_networks(weak, C, F, D_star, D_star)
    h = rng.uniform(0, 0.5, size=(2*n, 3))
    m2, _, y2 = simulate_membrane(W2, h, weak, False)
    m3, _, y3 = simulate_membrane(W3, h, weak, True)
    assert m2["status"] == m3["status"] == "converged"
    assert relative_error(y3[:2*n], y2) < 1e-7
    # Verify replay implementation equals the advertised continuous field.
    z = F * np.sqrt(n)
    e = (C - D[0] @ F) * np.sqrt(n)
    assert np.allclose(e @ z.T / n, (C - D[0] @ F) @ F.T)
    print("PASS: feasible and infeasible audits, local replay learning, nonnegativity,")
    print("      column budgets, scalar Schur identity, and membrane fixed-point embedding.")


def parse_args():
    local_root = Path(__file__).resolve().parents[1]
    default_root = (local_root if (local_root / "src/ssn_core/model.py").is_file()
                    else Path("/Users/rebecaianov/Documents/projects/ssn_core"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core-root", type=Path, default=default_root)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/3d_hebbian_som"))
    parser.add_argument("--columns", type=int, default=121)
    parser.add_argument("--som-sd", type=float)
    parser.add_argument("--e-sd", type=float)
    parser.add_argument("--som-gain", type=float)
    parser.add_argument("--training-half-width", type=float)
    parser.add_argument("--width-sweep", type=float, nargs="*", default=[5.25, 6.75, 9.0])
    parser.add_argument("--learning-steps", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--simulation-steps", type=int, default=10000)
    parser.add_argument("--stimulus-max", type=int, default=45)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    if (args.columns < 3 or args.columns % 2 != 1 or args.learning_steps < 0
            or args.learning_rate <= 0 or args.simulation_steps < 1
            or args.stimulus_max < 2 or args.stimulus_max > args.columns // 2
            or args.dt <= 0):
        raise ValueError("Invalid count, step, rate, or stimulus range (use odd columns >=3).")
    core_root = args.core_root.expanduser().resolve()
    cfg, helpers, provenance = load_source(core_root)
    par = source_parameters(cfg)
    par.columns = args.columns
    for argument, field in (("som_sd", "sd_s"), ("e_sd", "sd_e"),
                            ("som_gain", "alpha"),
                            ("training_half_width", "training_half_width")):
        if getattr(args, argument) is not None:
            setattr(par, field, getattr(args, argument))
    if (par.sd_s <= par.sd_e or min(par.sd_input, par.sd_e, par.alpha) <= 0
            or not 0 < par.training_half_width < par.columns / 2):
        raise ValueError("Primary experiment needs sd_S > sd_E > 0, positive SOM gain, "
                         "and a training half-width strictly between 0 and columns/2.")
    if cfg.pop["E"].n != 2 or cfg.pop["P"].n != 2:
        raise ValueError("Adapter assumes source E/PV exponents 2; review changed source.")
    if min(par.a, par.b, par.c, par.d, par.p, par.u, par.v) <= 0:
        raise ValueError("This test requires nonzero, positive E/PV and SOM pathway strengths.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.out_dir.expanduser().resolve() / timestamp
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    print(f"E/PV/SOM = {par.columns} each; training RF SD E/PV={par.sd_e}, SOM={par.sd_s}", flush=True)
    profiles = build_profiles(par, helpers)
    C, F, D_hebb = [profiles[key] for key in ("C", "F", "D_hebb")]
    audit, diagnostic = feasibility_audit(C, F)
    audit["original_hebbian_product_relative_error"] = relative_error(D_hebb @ F, C)
    report = {
        "parameters": asdict(par), "source_files_read_only": provenance,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "normalization": "column sums = 1 (ssn_core convention)",
        "source_config": "Config() defaults, not arbitrary Hydra run overrides",
        "architecture": "E/PV nonlinear; SOM linear on nonnegative-current invariant domain; no VIP",
        "training": "input-dominated clamped E/PV/SOM responses; SOM RF remains broader",
        "operating_SOM_input": "E->SOM only; no direct SOM stimulus, PV->SOM, or SOM recurrence",
        "primary_audit": audit,
        "original_profile_column_budget_errors": {
            key: float(np.abs(profiles[key].sum(axis=0) - 1).max())
            for key in ("C", "F", "D_hebb")},
        "cross_column_encoder_budget_fraction": float(1 - np.trace(F) / len(F)),
        "training_filter_rms_width_E": circular_rms_width(profiles["e_filter"][0]),
        "training_filter_rms_width_SOM": circular_rms_width(profiles["s_filter"][0]),
        "isolated_operating_SOM_input_RF_rms_width": circular_rms_width(
            (F @ profiles["e_filter"] @ profiles["input_filter"])[0]),
        "warnings": [
            "Normalized positive covariance C is not necessarily a PSD covariance matrix.",
            "Feasibility of DF=C, learning convergence, fixed-point equality, and stability are distinct.",
            "Residual-driven decoder plasticity is a modification of the original covariance-only rule.",
            "No feasibility-solver decoder is used as learned connectivity or in primary simulations.",
            "Small SOM loop strength can hide a significant profile mismatch in rate comparisons.",
            "Operating SOM RF is network-generated; training SOM RF is an independent broader filter.",
        ],
    }
    saved = {key: value for key, value in profiles.items()}
    saved.update({key: value for key, value in diagnostic.items() if value is not None})
    print(f"Original Hebbian product relative error: {audit['original_hebbian_product_relative_error']:.6g}", flush=True)
    print(f"Exact nonnegative/budgeted decoding feasible: {audit['feasible_at_checked_tolerance']}", flush=True)
    print(f"Certified numerical relative-error lower bound: {audit['convex_lower_bound_on_relative_error']:.6g}", flush=True)
    print(f"Independent Fourier gain obstruction: {audit['fourier_gain_obstruction']}", flush=True)

    sweep_rows = []
    for sd_s in sorted(set([par.sd_e, par.sd_s] + args.width_sweep)):
        if sd_s < par.sd_e:
            continue
        sweep_par = Parameters(**{**asdict(par), "sd_s": sd_s})
        prof = build_profiles(sweep_par, helpers)
        test, _ = feasibility_audit(prof["C"], prof["F"])
        sweep_rows.append({
            "som_training_sd": sd_s, "e_training_sd": par.sd_e,
            "role": "matched_RF_diagnostic_only" if sd_s == par.sd_e else "broad_SOM",
            "original_hebbian_product_error": relative_error(prof["D_hebb"] @ prof["F"], prof["C"]),
            "nonnegative_budgeted_feasible": test["feasible_at_checked_tolerance"],
            "best_found_error": test["best_found_admissible_relative_error"],
            "convex_error_lower_bound": test["convex_lower_bound_on_relative_error"],
            "unconstrained_decoder_min": test.get("unique_unconstrained_decoder_min"),
        })
    report["width_sweep"] = sweep_rows
    write_csv(out / "width_sweep.csv", sweep_rows)

    if not args.audit_only:
        print("Running modified local decoder learning from independent random profiles...", flush=True)
        D, history, learning = decoder_learning(C, F, args.learning_steps,
                                                args.learning_rate, args.seed)
        report["modified_learning"] = learning
        report["modified_learning_final"] = history[-1]
        saved.update({"D_E_learned": D[0], "D_PV_learned": D[1]})
        write_csv(out / "learning_history.csv", history)
        print(f"Learned product errors E/PV: {history[-1]['relative_error_E']:.6g} / "
              f"{history[-1]['relative_error_PV']:.6g}", flush=True)
        sizes = np.arange(args.stimulus_max)
        h = operating_inputs(par, profiles, sizes)
        W2, W3_hebb, hebb_metrics = build_networks(par, C, F, D_hebb, D_hebb)
        _, W3_learned, learned_metrics = build_networks(par, C, F, D[0], D[1])
        report["scalar_only_original_hebbian"] = hebb_metrics
        report["scalar_only_modified_learning"] = learned_metrics
        rate_results = {}
        operating = {}
        reference = None
        curve_rows = []
        print("Simulating 2D baseline and both 3D scalar-only networks...", flush=True)
        for label, W, is3d in (("2D reference", W2, False),
                               ("3D covariance Hebb", W3_hebb, True),
                               ("3D residual-trained", W3_learned, True)):
            metrics, X, rates = simulate_membrane(
                W, h, par, is3d, args.simulation_steps, args.dt)
            saved[label.replace(" ", "_") + "_membrane"] = X
            saved[label.replace(" ", "_") + "_rates"] = rates
            rate_results[label] = rates
            if label == "2D reference":
                reference = rates
                reference_settled = metrics["status"] == "converged"
            elif metrics["status"] == "converged" and reference_settled:
                metrics["E_PV_fixed_point_rate_relative_error"] = relative_error(
                    rates[:2*par.columns], reference)
                metrics["maximum_absolute_E_PV_rate_difference"] = float(
                    np.max(np.abs(rates[:2*par.columns] - reference)))
            else:
                metrics["E_PV_fixed_point_rate_relative_error"] = None
            if metrics["status"] == "converged":
                indices = sorted(set([1, len(sizes)//3, 2*len(sizes)//3, len(sizes)-1]))
                metrics["sampled_active_set_jacobian_stability"] = jacobian_stability(
                    W, X, par, is3d, indices)
            operating[label] = metrics
            print(f"  {label}: {metrics['status']}; E/PV rate error "
                  f"{metrics.get('E_PV_fixed_point_rate_relative_error', 'reference')}", flush=True)
            centre = par.columns // 2
            for j, size in enumerate(sizes):
                curve_rows.append({"network": label, "stimulus_half_width": int(size),
                                   "E": float(rates[centre, j]),
                                   "PV": float(rates[par.columns+centre, j]),
                                   "SOM": float(rates[2*par.columns+centre, j]) if is3d else None})
        report["operating_simulations"] = operating
        write_csv(out / "centre_size_tuning.csv", curve_rows)
        saved.update({"W2": W2, "W3_covariance_hebb": W3_hebb,
                      "W3_modified_learning": W3_learned, "stimulus_half_widths": sizes})
        if not args.no_plots:
            report["figure"] = make_plots(out, par, profiles, D, history, sizes, rate_results)
    report["conclusion"] = (
        "Broad-SOM fixed encoder is numerically infeasible for exact nonnegative, budgeted DF=C. "
        "Longer training cannot remove the certified operator mismatch."
        if audit["feasible_at_checked_tolerance"] is False
        else "Feasibility is not a learning result: inspect learning residuals and settled rates separately.")
    np.savez_compressed(out / "arrays.npz", **saved)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "run_summary.txt").write_text(
        f"E/PV/SOM: {par.columns} each\nTraining RF SD E/PV={par.sd_e}, SOM={par.sd_s}\n"
        f"Original Hebbian product error: {audit['original_hebbian_product_relative_error']:.8g}\n"
        f"Nonnegative/budgeted feasibility: {audit['feasible_at_checked_tolerance']}\n"
        f"Numerical error lower bound: {audit['convex_lower_bound_on_relative_error']:.8g}\n"
        + report["conclusion"] + "\n\n"
        "No full-matrix compensation, decoder optimizer initialization, or source edits were used.\n"
        "A small rate discrepancy alone does not establish exact equivalence or pure Hebbian learning.\n")
    print(report["conclusion"], flush=True)
    print(f"Saved report.json, arrays.npz and diagnostics in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
