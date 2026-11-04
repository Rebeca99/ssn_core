"""
Orchestrator: runs simulations and generates figures.
Uses Hydra for config management and Weights & Biases for experiment tracking.
"""

import csv
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ssn_core.config import Config, PopParams
from ssn_core.model import (
    build_connectivity,
    compute_SI,
    make_linear_s_config,
    make_linear_sv_config,
    run_bias_experiment,
    run_config,
    run_dimensionality_experiment,
    run_2d_experiment,
    run_simulation,
    run_simulation_tangent,
    run_simulation_unrectified_sv,
    run_som_bias_comparison_experiment,
    run_som_comparison_experiment,
    run_suppression_experiment,
    sweep_nonlinearity,
)
from ssn_core.plotting import (
    plot_baseline,
    plot_dimensionality,
    plot_toy_spatial_profiles,
    plot_2d_model,
    plot_2d_model_normalised,
    plot_linearization_analysis,
    plot_som_bias_comparison,
    plot_som_comparison,
    plot_suppression_normalised,
    plot_suppression_raw,
    plot_SI_bar,
)

log = logging.getLogger(__name__)

# Config path: from src/ssn_core/run.py -> project_root/configs
CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")

FIGURE_BASENAMES = (
    "baseline_tuning.png",
    "suppression_raw.png",
    "suppression_normalised.png",
    "suppression_SI_bar.png",
    "suppression_raw_linear.png",
    "suppression_normalised_linear.png",
    "suppression_SI_bar_linear.png",
    "suppression_raw_bias.png",
    "suppression_normalised_bias.png",
    "suppression_SI_bar_bias.png",
    "suppression_raw_bias_linear.png",
    "suppression_normalised_bias_linear.png",
    "suppression_SI_bar_bias_linear.png",
    "dimensionality.png",
    "toy_spatial_profiles.png",
    "model_2d.png",
    "model_2d_normalised.png",
    "som_comparison_linear.png",
    "som_comparison_nonlinear.png",
    "som_bias_comparison.png",
    "linearization_analysis.png",
)


def _figure_name(cfg: DictConfig, basename: str) -> str:
    prefix = str(cfg.get("figure_prefix", "") or "")
    return f"{prefix}{basename}"


def _figure_path(cfg: DictConfig, out_dir: str, basename: str) -> str:
    return os.path.join(out_dir, _figure_name(cfg, basename))


def build_config(cfg: DictConfig) -> Config:
    """Create a Config dataclass from Hydra's DictConfig."""
    m = cfg.model
    pop_cfg = OmegaConf.to_container(m["pop"], resolve=True)
    pop = {
        name: PopParams(
            k=float(p["k"]),
            n=float(p.get("n_val", p.get("n", 2.0))),
            eps=float(p["eps"]),
        )
        for name, p in pop_cfg.items()
    }
    sizes_phys_max = int(m.get("sizes_phys_max", 45))
    sizes_phys_step = int(m.get("sizes_phys_step", 1))
    sizes_phys = np.arange(0, sizes_phys_max, sizes_phys_step)

    return Config(
        N_E_base=int(m.N_E_base),
        N_P_base=int(m.N_P_base),
        N_S_base=int(m.N_S_base),
        N_V_base=int(m.N_V_base),
        N_input_base=int(m.N_input_base),
        sd_input_base=float(m.sd_input_base),
        sd_E_base=float(m.sd_E_base),
        sd_S_base=float(m.sd_S_base),
        sd_V_base=float(m.sd_V_base),
        w_EE_eff=float(m.w_EE_eff),
        w_EP_eff=float(m.w_EP_eff),
        w_PE_eff=float(m.w_PE_eff),
        w_PP_eff=float(m.w_PP_eff),
        w_SE=float(m.w_SE),
        w_VE=float(m.w_VE),
        w_SV=float(m.w_SV),
        w_VS=float(m.w_VS),
        w_ES=float(m.w_ES),
        w_PS=float(m.w_PS),
        w_EV=float(m.w_EV),
        w_PV=float(m.w_PV),
        w_SP=float(m.w_SP),
        w_VP=float(m.w_VP),
        w_SS=float(m.w_SS),
        w_VV=float(m.w_VV),
        pop=pop,
        trial_length=int(m.trial_length),
        c_max=float(m.c_max),
        stim_train_sd=float(m.stim_train_sd),
        som_bias_transition=float(m.get("som_bias_transition", 17.0)),
        som_bias_steepness=float(m.get("som_bias_steepness", 0.3)),
        sizes_phys=sizes_phys,
    )


def _save_curves_csv(plot_dict: dict, path: str) -> None:
    """Write tuning-curve data to a CSV file."""
    x = plot_dict["x"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stimulus_size", "E", "P", "S", "V"])
        for i in range(len(x)):
            w.writerow([
                x[i],
                plot_dict["yE"][i],
                plot_dict["yP"][i],
                plot_dict["yS"][i],
                plot_dict["yV"][i],
            ])


def run(cfg: DictConfig, out_dir: Optional[str] = None) -> dict:
    """
    Run simulations.
    Always saves metrics.yaml + curves CSVs.
    Optionally saves figure PNGs (off by default).
    Returns (metrics dict, curves dict or None).
    """
    if cfg.get("seed") is not None:
        np.random.seed(cfg.seed)

    model_cfg = build_config(cfg)
    if out_dir is None:
        out_dir = HydraConfig.get().runtime.output_dir
    scale_E = float(cfg.model.get("scale_E", 1.0))
    scale_P = float(cfg.model.get("scale_P", 1.0))
    scale_S = float(cfg.model.get("scale_S", 1.0))
    scale_V = float(cfg.model.get("scale_V", 1.0))

    metrics = {}
    all_curves = {}

    if cfg.get("run_baseline", True):
        log.info("Running baseline simulation ...")
        result = run_config(
            cfg=model_cfg,
            scale_E=scale_E,
            scale_P=scale_P,
            scale_S=scale_S,
            scale_V=scale_V,
            label="Baseline",
        )
        SI_base = compute_SI(result.centre("E"))
        metrics["SI_baseline"] = SI_base
        log.info(f"  Baseline SI = {SI_base:.4f}")

        baseline_curves = result.to_plot_dict()
        all_curves["baseline"] = baseline_curves
        _save_curves_csv(baseline_curves, os.path.join(out_dir, "curves_baseline.csv"))

        if cfg.get("save_figures", False):
            plot_baseline(
                result.x_phys,
                result.centre("E"),
                result.centre("P"),
                result.centre("S"),
                result.centre("V"),
                model_cfg,
                save_path=_figure_path(cfg, out_dir, "baseline_tuning.png"),
                interactive=False,
            )

    if cfg.get("run_suppression", True):
        log.info("Running suppression experiment ...")
        res = run_suppression_experiment(model_cfg)

        SI_active = compute_SI(res["active"]["yE"])
        SI_som_off = compute_SI(res["SOM_off"]["yE"])
        SI_vip_off = compute_SI(res["VIP_off"]["yE"])

        metrics["SI_active"] = SI_active
        metrics["SI_som_off"] = SI_som_off
        metrics["SI_vip_off"] = SI_vip_off

        log.info("=" * 50)
        log.info("Suppression Index (PYR)")
        log.info("=" * 50)
        log.info(f"  Active (all ON):   SI = {SI_active:.4f}")
        log.info(
            f"  SOM suppressed:    SI = {SI_som_off:.4f}"
            f"   (Δ = {SI_som_off - SI_active:+.4f})"
        )
        log.info(
            f"  VIP suppressed:    SI = {SI_vip_off:.4f}"
            f"   (Δ = {SI_vip_off - SI_active:+.4f})"
        )

        for label in ("active", "SOM_off", "VIP_off"):
            all_curves[label] = res[label]
            _save_curves_csv(res[label], os.path.join(out_dir, f"curves_{label}.csv"))

        if cfg.get("save_figures", False):
            plot_suppression_raw(
                res,
                model_cfg,
                save_path=_figure_path(cfg, out_dir, "suppression_raw.png"),
                interactive=False,
            )
            plot_suppression_normalised(
                res,
                option="A",
                save_path=_figure_path(cfg, out_dir, "suppression_normalised.png"),
                interactive=False,
            )
            plot_SI_bar(
                SI_active,
                SI_som_off,
                SI_vip_off,
                save_path=_figure_path(cfg, out_dir, "suppression_SI_bar.png"),
                interactive=False,
            )

    if cfg.get("run_suppression", True):
        log.info("Running linear SOM/VIP suppression experiment (n_S=1, n_V=1) ...")
        linear_cfg = make_linear_sv_config(model_cfg)
        res_lin = run_suppression_experiment(linear_cfg)

        SI_active_lin = compute_SI(res_lin["active"]["yE"])
        SI_som_off_lin = compute_SI(res_lin["SOM_off"]["yE"])
        SI_vip_off_lin = compute_SI(res_lin["VIP_off"]["yE"])

        metrics["SI_active_linear"] = SI_active_lin
        metrics["SI_som_off_linear"] = SI_som_off_lin
        metrics["SI_vip_off_linear"] = SI_vip_off_lin

        log.info("=" * 50)
        log.info("Suppression Index – linear SOM/VIP (PYR)")
        log.info("=" * 50)
        log.info(f"  Active (all ON):   SI = {SI_active_lin:.4f}")
        log.info(
            f"  SOM suppressed:    SI = {SI_som_off_lin:.4f}"
            f"   (Δ = {SI_som_off_lin - SI_active_lin:+.4f})"
        )
        log.info(
            f"  VIP suppressed:    SI = {SI_vip_off_lin:.4f}"
            f"   (Δ = {SI_vip_off_lin - SI_active_lin:+.4f})"
        )

        for label in ("active", "SOM_off", "VIP_off"):
            all_curves[f"{label}_linear"] = res_lin[label]
            _save_curves_csv(
                res_lin[label],
                os.path.join(out_dir, f"curves_{label}_linear.csv"),
            )

        if cfg.get("save_figures", False):
            plot_suppression_raw(
                res_lin,
                linear_cfg,
                save_path=_figure_path(cfg, out_dir, "suppression_raw_linear.png"),
                interactive=False,
            )
            plot_suppression_normalised(
                res_lin,
                option="A",
                save_path=_figure_path(cfg, out_dir, "suppression_normalised_linear.png"),
                interactive=False,
            )
            plot_SI_bar(
                SI_active_lin,
                SI_som_off_lin,
                SI_vip_off_lin,
                save_path=_figure_path(cfg, out_dir, "suppression_SI_bar_linear.png"),
                interactive=False,
            )

    if cfg.get("run_bias", True):
        log.info("Running 3-pop bias experiment (nonlinear SOM) ...")
        res_bias = run_bias_experiment(model_cfg)

        SI_active_bias = compute_SI(res_bias["active"]["yE"])
        SI_som_off_bias = compute_SI(res_bias["SOM_off"]["yE"])
        SI_vip_off_bias = compute_SI(res_bias["VIP_off"]["yE"])

        metrics["SI_active_bias"] = SI_active_bias
        metrics["SI_som_off_bias"] = SI_som_off_bias
        metrics["SI_vip_off_bias"] = SI_vip_off_bias

        log.info("=" * 50)
        log.info("Suppression Index – 3-pop bias (PYR)")
        log.info("=" * 50)
        log.info(f"  Active (bias):     SI = {SI_active_bias:.4f}")
        log.info(
            f"  SOM suppressed:    SI = {SI_som_off_bias:.4f}"
            f"   (Δ = {SI_som_off_bias - SI_active_bias:+.4f})"
        )
        log.info(
            f"  VIP off (no bias): SI = {SI_vip_off_bias:.4f}"
            f"   (Δ = {SI_vip_off_bias - SI_active_bias:+.4f})"
        )

        for label in ("active", "SOM_off", "VIP_off"):
            all_curves[f"{label}_bias"] = res_bias[label]
            _save_curves_csv(
                res_bias[label],
                os.path.join(out_dir, f"curves_{label}_bias.csv"),
            )

        if cfg.get("save_figures", False):
            plot_suppression_raw(
                res_bias,
                model_cfg,
                save_path=_figure_path(cfg, out_dir, "suppression_raw_bias.png"),
                interactive=False,
                show_vip=False,
            )
            plot_suppression_normalised(
                res_bias,
                option="A",
                save_path=_figure_path(cfg, out_dir, "suppression_normalised_bias.png"),
                interactive=False,
                show_vip=False,
            )
            plot_SI_bar(
                SI_active_bias,
                SI_som_off_bias,
                SI_vip_off_bias,
                save_path=_figure_path(cfg, out_dir, "suppression_SI_bar_bias.png"),
                interactive=False,
            )

    if cfg.get("run_bias", True):
        log.info("Running 3-pop bias experiment (linear SOM, n_S=1) ...")
        linear_s_cfg = make_linear_s_config(model_cfg)
        res_bias_lin = run_bias_experiment(linear_s_cfg)

        SI_active_bias_lin = compute_SI(res_bias_lin["active"]["yE"])
        SI_som_off_bias_lin = compute_SI(res_bias_lin["SOM_off"]["yE"])
        SI_vip_off_bias_lin = compute_SI(res_bias_lin["VIP_off"]["yE"])

        metrics["SI_active_bias_linear"] = SI_active_bias_lin
        metrics["SI_som_off_bias_linear"] = SI_som_off_bias_lin
        metrics["SI_vip_off_bias_linear"] = SI_vip_off_bias_lin

        log.info("=" * 50)
        log.info("Suppression Index – 3-pop bias linear SOM (PYR)")
        log.info("=" * 50)
        log.info(f"  Active (bias):     SI = {SI_active_bias_lin:.4f}")
        log.info(
            f"  SOM suppressed:    SI = {SI_som_off_bias_lin:.4f}"
            f"   (Δ = {SI_som_off_bias_lin - SI_active_bias_lin:+.4f})"
        )
        log.info(
            f"  VIP off (no bias): SI = {SI_vip_off_bias_lin:.4f}"
            f"   (Δ = {SI_vip_off_bias_lin - SI_active_bias_lin:+.4f})"
        )

        for label in ("active", "SOM_off", "VIP_off"):
            all_curves[f"{label}_bias_linear"] = res_bias_lin[label]
            _save_curves_csv(
                res_bias_lin[label],
                os.path.join(out_dir, f"curves_{label}_bias_linear.csv"),
            )

        if cfg.get("save_figures", False):
            plot_suppression_raw(
                res_bias_lin,
                linear_s_cfg,
                save_path=_figure_path(cfg, out_dir, "suppression_raw_bias_linear.png"),
                interactive=False,
                show_vip=False,
            )
            plot_suppression_normalised(
                res_bias_lin,
                option="A",
                save_path=_figure_path(cfg, out_dir, "suppression_normalised_bias_linear.png"),
                interactive=False,
                show_vip=False,
            )
            plot_SI_bar(
                SI_active_bias_lin,
                SI_som_off_bias_lin,
                SI_vip_off_bias_lin,
                save_path=_figure_path(cfg, out_dir, "suppression_SI_bar_bias_linear.png"),
                interactive=False,
            )

        log.info("Running SOM bias comparison – linear vs nonlinear ...")
        bias_cmp_lin = run_som_bias_comparison_experiment(model_cfg, n_S=1.0)
        bias_cmp_nl = run_som_bias_comparison_experiment(model_cfg, n_S=2.0)
        if cfg.get("save_figures", False):
            plot_som_bias_comparison(
                {1.0: bias_cmp_lin, 2.0: bias_cmp_nl},
                save_path=_figure_path(cfg, out_dir, "som_bias_comparison.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'som_bias_comparison.png')}")

    if cfg.get("run_dimensionality", True):
        log.info("Running dimensionality comparison (2D vs 3D vs 4D, linear SOM/VIP) ...")
        dim_results = run_dimensionality_experiment(model_cfg)

        if cfg.get("save_figures", False):
            plot_dimensionality(
                dim_results,
                save_path=_figure_path(cfg, out_dir, "dimensionality.png"),
                interactive=False,
            )
            plot_toy_spatial_profiles(
                dim_results,
                model_cfg,
                save_path=_figure_path(cfg, out_dir, "toy_spatial_profiles.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'dimensionality.png')}")
            log.info(f"  Saved {_figure_name(cfg, 'toy_spatial_profiles.png')}")

        log.info("Running 2D model (E + PV) ...")
        sim_2d = run_2d_experiment(model_cfg)
        if cfg.get("save_figures", False):
            plot_2d_model(
                sim_2d,
                save_path=_figure_path(cfg, out_dir, "model_2d.png"),
                interactive=False,
            )
            plot_2d_model_normalised(
                sim_2d,
                save_path=_figure_path(cfg, out_dir, "model_2d_normalised.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'model_2d.png')}")
            log.info(f"  Saved {_figure_name(cfg, 'model_2d_normalised.png')}")

        log.info("Running SOM comparison – linear (n_S=1) ...")
        som_lin = run_som_comparison_experiment(model_cfg, n_S=1.0)

        if cfg.get("save_figures", False):
            plot_som_comparison(
                som_lin,
                save_path=_figure_path(cfg, out_dir, "som_comparison_linear.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'som_comparison_linear.png')}")

        log.info("Running SOM comparison – nonlinear (n_S=2) ...")
        som_nl = run_som_comparison_experiment(model_cfg, n_S=2.0)

        if cfg.get("save_figures", False):
            plot_som_comparison(
                som_nl,
                save_path=_figure_path(cfg, out_dir, "som_comparison_nonlinear.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'som_comparison_nonlinear.png')}")

    if cfg.get("run_linearization_analysis", False):
        log.info("Running linearization analysis (n_S sweep 1.0 → 2.0) ...")
        n_steps = int(cfg.get("linearization_n_steps", 11))
        n_values = np.linspace(1.0, 2.0, n_steps)

        sweep = sweep_nonlinearity(model_cfg, n_values)

        k_S = model_cfg.pop["S"].k
        conn = build_connectivity(model_cfg)

        som_off_pop = dict(model_cfg.pop)
        som_off_pop["S"] = replace(model_cfg.pop["S"], k=0.0)
        som_off_cfg = replace(model_cfg, pop=som_off_pop)

        sims = {}

        log.info("  Running nonlinear (n=2) active + SOM off ...")
        sims["nonlinear"] = {
            "active": run_simulation(model_cfg, conn, label="nl_active"),
            "som_off": run_simulation(som_off_cfg, conn, label="nl_SOM_off"),
        }

        log.info("  Running linear (n=1) active + SOM off ...")
        linear_cfg = make_linear_sv_config(model_cfg)
        conn_lin = build_connectivity(linear_cfg)
        lin_som_off_pop = dict(linear_cfg.pop)
        lin_som_off_pop["S"] = replace(linear_cfg.pop["S"], k=0.0)
        lin_som_off_cfg = replace(linear_cfg, pop=lin_som_off_pop)
        sims["linear"] = {
            "active": run_simulation(linear_cfg, conn_lin, label="lin_active"),
            "som_off": run_simulation(lin_som_off_cfg, conn_lin, label="lin_SOM_off"),
        }

        log.info("  Running pure linear (no rectification) active + SOM off ...")
        sims["pure_linear"] = {
            "active": run_simulation_unrectified_sv(
                linear_cfg, conn_lin, label="pure_active"
            ),
            "som_off": run_simulation(lin_som_off_cfg, conn_lin, label="pure_SOM_off"),
        }

        log.info("  Running tangent-line active + SOM off ...")
        sims["tangent"] = {
            "active": run_simulation_tangent(model_cfg, conn, label="tan_active"),
            "som_off": run_simulation(som_off_cfg, conn, label="tan_SOM_off"),
        }

        if cfg.get("save_figures", False):
            plot_linearization_analysis(
                k_S=k_S,
                sims=sims,
                sweep=sweep,
                save_path=_figure_path(cfg, out_dir, "linearization_analysis.png"),
                interactive=False,
            )
            log.info(f"  Saved {_figure_name(cfg, 'linearization_analysis.png')}")

    # Always save metrics as YAML (convert numpy scalars to plain floats)
    metrics_plain = {k: float(v) for k, v in metrics.items()}
    OmegaConf.save(
        OmegaConf.create({"metrics": metrics_plain}),
        os.path.join(out_dir, "metrics.yaml"),
    )
    log.info(f"Results saved to {out_dir}/")

    return metrics, all_curves


def _wandb_enabled(cfg: DictConfig) -> bool:
    logger_cfg = cfg.get("logger")
    return bool(logger_cfg and logger_cfg.get("enabled", True))


def _log_curves_to_wandb(wandb, all_curves: dict) -> None:
    """Log all conditions' tuning curves as native W&B line metrics."""
    wandb.define_metric("stimulus_size")
    wandb.define_metric("curves/*", step_metric="stimulus_size")

    n_points = len(next(iter(all_curves.values()))["x"])
    for i in range(n_points):
        row = {"stimulus_size": float(next(iter(all_curves.values()))["x"][i])}
        for label, plot_dict in all_curves.items():
            row[f"curves/{label}/E"] = float(plot_dict["yE"][i])
            row[f"curves/{label}/P"] = float(plot_dict["yP"][i])
            row[f"curves/{label}/S"] = float(plot_dict["yS"][i])
            row[f"curves/{label}/V"] = float(plot_dict["yV"][i])
        wandb.log(row)


@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> Optional[float]:
    """
    Main entry point.
    Returns the optimized metric value for Hydra/Optuna sweeps, else None.
    """
    log.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    use_wandb = _wandb_enabled(cfg)
    if use_wandb:
        import wandb

        logger_cfg = cfg.logger
        wandb.init(
            project=logger_cfg.get("project", "ssn_core"),
            entity=logger_cfg.get("entity"),
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=list(cfg.get("tags", [])),
            dir=os.getcwd(),
            mode="offline" if logger_cfg.get("offline", False) else "online",
        )

    out_dir = HydraConfig.get().runtime.output_dir
    metrics, all_curves = run(cfg, out_dir)

    if use_wandb:
        import wandb

        wandb.log(metrics)

        if all_curves:
            _log_curves_to_wandb(wandb, all_curves)

        if cfg.get("save_figures", False):
            for fname in FIGURE_BASENAMES:
                path = _figure_path(cfg, out_dir, fname)
                if os.path.exists(path):
                    key = os.path.splitext(fname)[0]
                    wandb.log({key: wandb.Image(path)})

        wandb.finish()

    # Return optimized metric for Optuna sweeps
    optimized = cfg.get("optimized_metric")
    if optimized and optimized in metrics:
        return float(metrics[optimized])
    return None


if __name__ == "__main__":
    main()
