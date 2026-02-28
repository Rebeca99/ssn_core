"""
Orchestrator: runs simulations and generates figures.
Uses Hydra for config management and Weights & Biases for experiment tracking.
"""

import csv
import logging
import os
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ssn_core.config import Config, PopParams
from ssn_core.model import compute_SI, run_config, run_suppression_experiment
from ssn_core.plotting import (
    plot_baseline,
    plot_suppression_normalised,
    plot_suppression_raw,
    plot_SI_bar,
)

log = logging.getLogger(__name__)

# Config path: from src/ssn_core/run.py -> project_root/configs
CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")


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
                save_path=os.path.join(out_dir, "baseline_tuning.png"),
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
                save_path=os.path.join(out_dir, "suppression_raw.png"),
                interactive=False,
            )
            plot_suppression_normalised(
                res,
                option="A",
                save_path=os.path.join(out_dir, "suppression_normalised.png"),
                interactive=False,
            )
            plot_SI_bar(
                SI_active,
                SI_som_off,
                SI_vip_off,
                save_path=os.path.join(out_dir, "suppression_SI_bar.png"),
                interactive=False,
            )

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
            for fname in [
                "baseline_tuning.png",
                "suppression_raw.png",
                "suppression_normalised.png",
                "suppression_SI_bar.png",
            ]:
                path = os.path.join(out_dir, fname)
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
