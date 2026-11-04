"""
Hydra entry point for the SCALEUP-parameter ssn_core run.

Identical orchestration to `run.py` (baseline, suppression, bias,
dimensionality, optional linearization analysis), but uses the
`default_scaleup` model preset which lifts parameters from the
ssn_scaleup `run_size_tuning_big_patch.py` script.

Both **linear** (n_S = n_V = 1) and **nonlinear** (n_S = n_V = 2)
regimes are covered automatically:
  - `run_suppression` runs once at default n=2 (nonlinear) and once via
    `make_linear_sv_config` (n=1).
  - `run_bias` does the same for the 3-pop bias variant.
  - `run_dimensionality` builds 2D/3D/4D models with linear SOM/VIP
    *and* runs `run_som_comparison_experiment` for both n_S=1 and n_S=2.

Usage:
    uv run python -m ssn_core.run_scaleup
    uv run python -m ssn_core.run_scaleup save_figures=true
    uv run python -m ssn_core.run_scaleup model.w_ES=8.0   # override on the fly

The original `run.py` and its `config.yaml` defaults are untouched so
you can switch back at any time. Figure PNGs are prefixed with `scaleup_`
via `figure_prefix` in `configs/config_scaleup.yaml`.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ssn_core.run import (
    FIGURE_BASENAMES,
    _figure_path,
    _log_curves_to_wandb,
    _wandb_enabled,
    run,
)

log = logging.getLogger(__name__)

# Config path: from src/ssn_core/run_scaleup.py -> project_root/configs
CONFIG_PATH = str(Path(__file__).resolve().parents[2] / "configs")


@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config_scaleup")
def main(cfg: DictConfig) -> Optional[float]:
    """
    Entry point. Reuses `run()` from run.py so all experiment logic stays
    in one place — this file only swaps in the scaleup-parameter config.
    """
    log.info(f"[SCALEUP] Config:\n{OmegaConf.to_yaml(cfg)}")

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

    optimized = cfg.get("optimized_metric")
    if optimized and optimized in metrics:
        return float(metrics[optimized])
    return None


if __name__ == "__main__":
    main()
