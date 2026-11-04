#!/usr/bin/env python3
"""Validate a replay-current implementation of the broad-SOM decoder rule.

ADAPTATION of the teacher-student note, Eqs. 26-28; not a literal full
four-population implementation. Reuse the existing 3D experiment for profiles,
feasibility audits, operating membrane dynamics, and the earlier reference rule.
No original file is modified and no matrix-valued direct correction is added.

For A=E,PV define delta_A=alpha*p*w_AS and a_A3=a_A2+delta_A. During replay:

  * E rates are clamped to positive baselines plus balanced probes x.
  * PV rates stay at a positive baseline (no PV replay variation).
  * SOM membrane currents relax under the actual W_SE=pF input.
  * A fixed gain beta_A=delta_A/a_A3 gates the direct R->R currents.
  * Postsynaptic plasticity reads the centered NET recurrent current:
        u_R = Beta W_RR r_R + W_RS r_S,
    with fixed inhibitory SOM signs, not an externally supplied Cx-DFx error.

After SOM settling, centered u_A=delta_A*(C- D_A F)x and centered
r_S=alpha*p*F*x. Hence <u_A r_S^T> equals the earlier normalized field
times delta_A*alpha*p. Scalar learning-rate unit conversion permits a fair
paired comparison. It is explicitly reported; without it, convergence is
much slower in the earlier arbitrary learning-time units.

Default keeps the previous operating weights and uses one replay gain per
target population, not one per neuron. --shared-gain changes ONLY the SOM->PV
magnitude to w_PS=w_ES*c/a, making beta_E=beta_P as in the note's single-gain
form. E-only replay is necessary because the present SOM encoder has no PV
input. This does NOT train a full E/P opponent copy for arbitrary PV patterns.

Keep the earlier COLUMN-budgeted multiplicative competition for comparison.
The note instead specifies ROW-budgeted additive competition; that difference
is NOT erased by implementing its current-based learning signal.

Interpretation limits: clamped-rate replay, centered current sensing, fixed
population gains, and axonal budget competition are explicit assumptions.
This is not autonomous spike-based learning, and not proof of molecular
access to net input current. Operating E/PV firing remains nonlinear;
only the replay protocol uses imposed reference activity.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True

import numpy as np


def load_base(path):
    spec = importlib.util.spec_from_file_location("_ssn_current_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load original experiment: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class ReplayCurrent:
    """Positive replay rates, physical synaptic currents, local centering.

    C and F enter ONLY through the operating synaptic blocks used to build
    replay. The learning method does not evaluate a target reconstruction
    error. diagnostic_identity() does so ONLY as a falsifiable validation.
    """

    def __init__(self, base, par, C, F, hold_tau=30.0, replay_dt=1.0):
        self.base, self.par = base, par
        self.C, self.F = C, F
        n = len(C)
        self.n = n
        self.magnitudes = np.array([par.u, par.v])
        self.delta = par.alpha * par.p * self.magnitudes
        self.beta = self.delta / (np.array([par.a, par.c]) + self.delta)
        self.field_scales = self.delta * par.alpha * par.p
        # Antithetic probes have exactly mean zero and covariance I.
        probes = np.sqrt(n) * np.concatenate([np.eye(n), -np.eye(n)], axis=1)
        e_baseline = np.full((n, 1), 2 * np.sqrt(n))
        p_baseline = np.ones((n, 1))
        self.reference_rates = np.vstack([
            e_baseline + probes, np.repeat(p_baseline, 2*n, axis=1)])
        self.probes = probes
        _, W3, _ = base.build_networks(par, C, F, np.eye(n), np.eye(n))
        # Gate all direct R->R inputs to each target type. PV replay deviations
        # are zero, so its fixed inhibitory baseline drops out on centering.
        replay_RR = np.repeat(self.beta, n)[:, None] * W3[:2*n, :2*n]
        self.direct_current = (replay_RR @ self.reference_rates).reshape(2, n, 2*n)
        self.ungated_direct_current = (W3[:2*n, :2*n] @ self.reference_rates).reshape(2, n, 2*n)

        target_current = W3[2*n:, :2*n] @ self.reference_rates
        baseline_current = W3[2*n:, :2*n] @ self.reference_rates.mean(axis=1, keepdims=True)
        state = np.repeat(baseline_current, 2*n, axis=1)
        # Exact integration of the linear SOM membrane equation for held
        # presynaptic rates; do not replace it with the desired code F*x.
        self.replay_steps = int(np.ceil(hold_tau * par.tau_s / replay_dt))
        self.actual_hold_time = self.replay_steps * replay_dt
        decay = np.exp(-replay_dt / par.tau_s)
        for _ in range(self.replay_steps):
            state = decay * state + (1 - decay) * target_current
        self.som_rates = par.alpha * np.maximum(state, 0)
        self.som_centered = self.som_rates - self.som_rates.mean(axis=1, keepdims=True)
        self.som_settling_error = base.relative_error(state, target_current)
        if min(self.reference_rates.min(), self.som_rates.min()) < 0:
            raise ArithmeticError("Replay firing rates became negative.")

    def currents_and_coactivity(self, D, ungated=False):
        # Actual inhibitory currents, one sign-preserving synaptic class
        # per target population. No Cx-DFx expression occurs in this update.
        inhibitory = -self.magnitudes[:, None, None] * (D @ self.som_rates)
        direct = self.ungated_direct_current if ungated else self.direct_current
        net = direct + inhibitory
        centered = net - net.mean(axis=2, keepdims=True)
        raw = centered @ self.som_centered.T / self.som_centered.shape[1]
        return centered, raw

    def diagnostic_identity(self, D):
        """Oracle calculations are read-only checks, never learning inputs."""
        measured, raw = self.currents_and_coactivity(D)
        z = self.F @ self.probes
        desired_error = self.C @ self.probes - D @ z
        desired_current = self.delta[:, None, None] * desired_error
        normalized_field = desired_error @ z.T / z.shape[1]
        measured_field = raw / self.field_scales[:, None, None]
        _, ungated_raw = self.currents_and_coactivity(D, ungated=True)
        return {
            "centered_current_identity_relative_error": self.base.relative_error(measured, desired_current),
            "coactivity_field_identity_relative_error": self.base.relative_error(measured_field, normalized_field),
            "coactivity_field_max_absolute_difference": float(np.abs(measured_field-normalized_field).max()),
            "SOM_presynaptic_code_relative_error": self.base.relative_error(
                self.som_centered / (self.par.alpha*self.par.p), z),
            "ungated_control_field_relative_error": self.base.relative_error(
                ungated_raw / self.field_scales[:, None, None], normalized_field),
        }

    def metadata(self, eta):
        return {
            "beta_E": float(self.beta[0]), "beta_PV": float(self.beta[1]),
            "shared_gain_to_numerical_tolerance": bool(np.allclose(self.beta[0], self.beta[1], atol=1e-14, rtol=0)),
            "delta_E": float(self.delta[0]), "delta_PV": float(self.delta[1]),
            "raw_to_normalized_field_scales": self.field_scales.tolist(),
            "physical_current_learning_rates": (eta/self.field_scales).tolist(),
            "learning_rate_conversion": "eta_current[A]=eta_normalized/(delta_A*alpha*p); fixed population scalars only",
            "SOM_hold_time": self.actual_hold_time,
            "SOM_replay_integration_steps": self.replay_steps,
            "SOM_settling_relative_error": self.som_settling_error,
            "minimum_actual_reference_firing_rate": float(self.reference_rates.min()),
            "minimum_actual_SOM_firing_rate": float(self.som_rates.min()),
            "replay_covariance": "identity on E directions only; zero PV deviations",
        }


def learn_from_current(replay, steps, eta, seed, log_every=200):
    n = replay.n
    logs = np.random.default_rng(seed).normal(0, 0.25, size=(2, n, n))
    physical_eta = eta / replay.field_scales
    history = []
    previous_loss = None
    increases = 0
    for step in range(steps+1):
        logs -= logs.max(axis=1, keepdims=True)
        D = np.exp(logs)
        total = D.sum(axis=1, keepdims=True)
        D /= total
        logs -= np.log(total)
        if step % log_every == 0 or step == steps:
            # Target-based metrics only; neither C nor the product residual
            # below drives the plasticity step.
            product = D @ replay.F
            loss = 0.5*np.sum((product-replay.C)**2, axis=(1, 2))
            increases += int(previous_loss is not None and np.any(loss > previous_loss+1e-12))
            previous_loss = loss
            history.append({
                "step": step,
                "relative_error_E": replay.base.relative_error(product[0], replay.C),
                "relative_error_PV": replay.base.relative_error(product[1], replay.C),
                "objective_E": float(loss[0]), "objective_PV": float(loss[1]),
                "minimum_decoder_entry": float(D.min()),
                "max_column_budget_error": float(np.abs(D.sum(axis=1)-1).max()),
            })
        if step == steps:
            break
        _, raw_coactivity = replay.currents_and_coactivity(D)
        logs += physical_eta[:, None, None] * raw_coactivity
    return D, history, {"logged_objective_increases": increases}


def initialize_decoders(n, seed):
    logs = np.random.default_rng(seed).normal(0, 0.25, size=(2, n, n))
    D = np.exp(logs-logs.max(axis=1, keepdims=True))
    return D/D.sum(axis=1, keepdims=True)


def self_test(base):
    n = 7
    C = base.column_normalize(base.circulant(
        np.array([0.55, 0.15, 0.05, 0.025, 0.025, 0.05, 0.15])))
    F = 0.95*np.eye(n)+0.05*np.ones((n, n))/n
    par = base.Parameters(columns=n)
    replay = ReplayCurrent(base, par, C, F)
    initial = initialize_decoders(n, 17)
    check = replay.diagnostic_identity(initial)
    assert check["centered_current_identity_relative_error"] < 1e-10, check
    assert check["coactivity_field_identity_relative_error"] < 1e-10, check
    assert check["ungated_control_field_relative_error"] > 10, check
    assert replay.som_rates.min() > 0
    learned, history, _ = learn_from_current(replay, 1500, 1.0, 17)
    earlier, _, _ = base.decoder_learning(C, F, 1500, 1.0, 17)
    assert base.relative_error(learned, earlier) < 1e-9
    assert history[-1]["relative_error_E"] < history[0]["relative_error_E"]
    assert np.abs(learned.sum(axis=1)-1).max() < 1e-13
    assert learned.min() >= 0
    short = ReplayCurrent(base, par, C, F, hold_tau=2)
    assert short.diagnostic_identity(initial)["coactivity_field_identity_relative_error"] > 1e-3
    shared = base.Parameters(columns=n, v=par.u*par.c/par.a)
    common = ReplayCurrent(base, shared, C, F)
    assert abs(common.beta[0]-common.beta[1]) < 1e-14
    print("PASS: positive replay rates, current/coactivity identities, paired learning,")
    print("      signs/budgets, wrong-gain and short-replay controls, shared-gain scalar budget.")


def parse_args():
    sibling = Path(__file__).resolve().with_name("run_3d_hebbian_som.py")
    default_base = sibling if sibling.is_file() else Path(
        "/Users/rebecaianov/Documents/projects/ssn_core/scripts/run_3d_hebbian_som.py")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-script", type=Path, default=default_base)
    parser.add_argument("--core-root", type=Path, default=Path("/Users/rebecaianov/Documents/projects/ssn_core"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/3d_hebbian_replay_current"))
    parser.add_argument("--som-sds", type=float, nargs="+", default=[6.75, 6.25, 5.75, 5.25])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--som-gain", type=float)
    parser.add_argument("--hold-tau", type=float, default=30.0)
    parser.add_argument("--replay-dt", type=float, default=1.0)
    parser.add_argument("--shared-gain", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base_path = args.base_script.expanduser().resolve()
    base = load_base(base_path)
    if args.self_test:
        self_test(base)
        return 0
    if (args.steps < 0 or args.learning_rate <= 0 or args.hold_tau <= 0
            or args.replay_dt <= 0 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.som_sds)) != len(args.som_sds)):
        raise ValueError("Invalid learning/replay parameters or duplicate seeds/widths.")
    cfg, helpers, source_hashes = base.load_source(args.core_root.expanduser().resolve())
    source_par = base.source_parameters(cfg)
    if cfg.pop["E"].n != 2 or cfg.pop["P"].n != 2:
        raise ValueError("E/PV exponents must equal 2 for this adapter.")
    if args.som_gain is not None:
        source_par.alpha = args.som_gain
    if source_par.alpha <= 0 or not np.isfinite(source_par.alpha):
        raise ValueError("SOM gain must be finite and positive.")
    if any(not np.isfinite(sd) or sd <= source_par.sd_e for sd in args.som_sds):
        raise ValueError("All primary SOM SDs must remain broader than E/PV.")
    original_v = source_par.v
    if args.shared_gain:
        source_par.v = source_par.u*source_par.c/source_par.a
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.out_dir.expanduser().resolve()/timestamp
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    print(f"Replay gain mode: {'shared, scalar-adjusted w_PS' if args.shared_gain else 'fixed target-type gains; original weights'}", flush=True)
    assumptions = [
        "121 E/PV/SOM units each; no VIP, PV->SOM, SOM recurrence, or direct operating SOM stimulus.",
        "Reference replay firing is externally clamped; E varies, PV stays at baseline.",
        "Positive actual rates; antithetic probes are deviations, not negative firing.",
        "Plasticity can sense centered net recurrent current at E and PV targets.",
        "Direct recurrent currents have fixed replay-state gains; operating dynamics are not gated.",
        "Column-budgeted multiplicative competition retained; PDF row-additive competition is not implemented.",
        "C and F frozen during decoder learning; no learning rule for their simultaneous evolution tested.",
        "Fixed population learning-rate unit conversion; comparison is not equality of biological learning times.",
        "This validates a current-based implementation under assumptions, not autonomous or spike-level biology.",
        "E-driven teacher matching only; no claim of full E/P opponent matching for arbitrary PV replay.",
    ]
    report = {
        "script": digest(Path(__file__).resolve()), "base_script": digest(base_path),
        "source_files_read_only": source_hashes, "assumptions": assumptions,
        "source_parameters_before_shared_gain": {**asdict(source_par), "v": original_v},
        "shared_gain_mode": args.shared_gain,
        "changed_SOM_to_PV_scalar": {"before": original_v, "after": source_par.v},
        "learning_steps": args.steps, "normalized_learning_rate": args.learning_rate,
        "seeds": args.seeds, "numpy_version": np.__version__, "runs": [],
    }
    pdf = Path("/Users/rebecaianov/Downloads/sub (1).pdf")
    if pdf.is_file():
        report["teacher_student_note"] = digest(pdf)
    rows = []
    reference_X = reference_rates = reference_info = reference_W = None
    for sd in args.som_sds:
        par = base.Parameters(**{**asdict(source_par), "sd_s": sd})
        profiles = base.build_profiles(par, helpers)
        C, F = profiles["C"], profiles["F"]
        audit, _ = base.feasibility_audit(C, F)
        replay = ReplayCurrent(base, par, C, F, args.hold_tau, args.replay_dt)
        print(f"SD={sd}; beta E/PV={replay.beta}; SOM settling error={replay.som_settling_error:.3g}", flush=True)
        sizes = np.arange(45)
        h = base.operating_inputs(par, profiles, sizes)
        for seed in args.seeds:
            folder = out/f"sd_{str(sd).replace('.', 'p')}_seed_{seed}"
            folder.mkdir()
            initial = initialize_decoders(len(C), seed)
            initial_check = replay.diagnostic_identity(initial)
            D_ref, hist_ref, _ = base.decoder_learning(C, F, args.steps, args.learning_rate, seed)
            D_current, hist_current, learning = learn_from_current(replay, args.steps, args.learning_rate, seed)
            final_check = replay.diagnostic_identity(D_current)
            decoder_parity = base.relative_error(D_current, D_ref)
            W2, W3, network = base.build_networks(par, C, F, D_current[0], D_current[1])
            _, W3_ref, _ = base.build_networks(par, C, F, D_ref[0], D_ref[1])
            if reference_W is None:
                reference_W = W2
                reference_info, reference_X, reference_rates = base.simulate_membrane(W2, h, par, False)
            elif not np.array_equal(W2, reference_W):
                raise AssertionError("The 2D reference changed across widths.")
            info, X, rates = base.simulate_membrane(W3, h, par, True)
            info_ref, _, rates_ref = base.simulate_membrane(W3_ref, h, par, True)
            settled = (reference_info["status"] == info["status"] == info_ref["status"] == "converged")
            if settled:
                rate_error = base.relative_error(rates[:242], reference_rates)
                old_rate_error = base.relative_error(rates_ref[:242], reference_rates)
                paired_rate_error = base.relative_error(rates, rates_ref)
                stability = base.jacobian_stability(W3, X, par, True, [1, 15, 30, 44])
            else:
                rate_error = old_rate_error = paired_rate_error = None
                stability = []
            validation = bool(
                initial_check["coactivity_field_identity_relative_error"] < 1e-8
                and decoder_parity < 1e-8 and settled
                and network["Dale_sign_violations"] == 0
                and hist_current[-1]["max_column_budget_error"] < 1e-12)
            item = {
                "som_sd": sd, "seed": seed, "parameters": asdict(par),
                "replay": replay.metadata(args.learning_rate),
                "initial_current_identity": initial_check, "final_current_identity": final_check,
                "paired_decoder_relative_difference": decoder_parity,
                "current_learning_final": hist_current[-1], "reference_learning_final": hist_ref[-1],
                "learning": learning, "network": network, "feasibility": audit,
                "operating_current": info, "operating_reference_decoder": info_ref,
                "E_PV_rate_relative_error_current": rate_error,
                "E_PV_rate_relative_error_supplied_residual": old_rate_error,
                "paired_3D_rate_relative_difference": paired_rate_error,
                "sampled_current_network_stability": stability,
                "current_mapping_and_paired_validation_passed": validation,
            }
            (folder/"report.json").write_text(json.dumps(item, indent=2, allow_nan=False)+"\n")
            base.write_csv(folder/"current_learning_history.csv", hist_current)
            base.write_csv(folder/"supplied_residual_learning_history.csv", hist_ref)
            np.savez_compressed(
                folder/"arrays.npz", C=C, F=F, D_current=D_current, D_supplied_residual=D_ref,
                W2=W2, W3_current=W3, W3_supplied_residual=W3_ref,
                rates_2D=reference_rates, rates_current=rates, rates_supplied_residual=rates_ref,
                reference_replay_rates=replay.reference_rates, som_replay_rates=replay.som_rates,
                initial_centered_current=replay.currents_and_coactivity(initial)[0],
                final_centered_current=replay.currents_and_coactivity(D_current)[0],
            )
            report["runs"].append(item)
            rows.append({
                "som_sd": sd, "seed": seed,
                "product_error_percent": 50*(hist_current[-1]["relative_error_E"]+hist_current[-1]["relative_error_PV"]),
                "rate_error_current_percent": 100*rate_error if rate_error is not None else None,
                "rate_error_supplied_residual_percent": 100*old_rate_error if old_rate_error is not None else None,
                "paired_decoder_relative_difference": decoder_parity,
                "paired_rate_relative_difference": paired_rate_error,
                "validation_passed": validation,
            })
            print(f"  seed={seed}; decoder parity={decoder_parity:.3g}; rate error={100*rate_error:.8f}%; mapping valid={validation}"
                  if settled else f"  seed={seed}; operating simulations not settled", flush=True)
    base.write_csv(out/"per_run_comparison.csv", rows)
    summary = []
    for sd in args.som_sds:
        group = [r for r in rows if r["som_sd"] == sd]
        record = {"som_sd": sd, "n_seeds": len(group)}
        for key in ("product_error_percent", "rate_error_current_percent",
                    "rate_error_supplied_residual_percent", "paired_decoder_relative_difference",
                    "paired_rate_relative_difference"):
            values = [r[key] for r in group if r[key] is not None]
            record[key+"_mean"] = float(np.mean(values)) if values else None
            record[key+"_sample_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else 0.0
        summary.append(record)
    report["summary"] = summary
    report["operating_2D_reference"] = reference_info
    report["all_current_mapping_and_paired_checks_passed"] = all(r["validation_passed"] for r in rows)
    base.write_csv(out/"summary.csv", summary)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"All paired/current validation checks passed: {report['all_current_mapping_and_paired_checks_passed']}", flush=True)
    print("This validates a replay-current mechanism under stated assumptions, not exact operator equivalence or unqualified biological locality.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
