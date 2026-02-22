"""
Orchestrator: runs simulations and generates figures.
"""

import os

from ssn_core.config import Config, default_config
from ssn_core.model import compute_SI, run_config, run_suppression_experiment
from ssn_core.plotting import (
    plot_baseline,
    plot_suppression_normalised,
    plot_suppression_raw,
    plot_SI_bar,
)


def main() -> None:
    cfg = default_config()

    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "figures",
    )
    os.makedirs(out_dir, exist_ok=True)

    print("Running baseline simulation ...")
    result = run_config(cfg=cfg, label="Baseline")
    SI_base = compute_SI(result.centre("E"))
    print(f"  Baseline SI = {SI_base:.4f}")

    plot_baseline(
        result.x_phys,
        result.centre("E"),
        result.centre("P"),
        result.centre("S"),
        result.centre("V"),
        cfg,
        save_path=os.path.join(out_dir, "baseline_tuning.png"),
    )

    print("\nRunning suppression experiment ...")
    res = run_suppression_experiment(cfg)

    SI_active = compute_SI(res["active"]["yE"])
    SI_som_off = compute_SI(res["SOM_off"]["yE"])
    SI_vip_off = compute_SI(res["VIP_off"]["yE"])

    print("\n" + "=" * 50)
    print("Suppression Index (PYR)")
    print("=" * 50)
    print(f"  Active (all ON):   SI = {SI_active:.4f}")
    print(
        f"  SOM suppressed:    SI = {SI_som_off:.4f}"
        f"   (Δ = {SI_som_off - SI_active:+.4f})"
        f"   Reduction: {(SI_active - SI_som_off) / SI_active:.4f}"
    )
    print(
        f"  VIP suppressed:    SI = {SI_vip_off:.4f}"
        f"   (Δ = {SI_vip_off - SI_active:+.4f})"
        f"   Reduction: {(SI_active - SI_vip_off) / SI_active:.4f}"
    )

    plot_suppression_raw(
        res,
        cfg,
        save_path=os.path.join(out_dir, "suppression_raw.png"),
    )
    plot_suppression_normalised(
        res,
        option="A",
        save_path=os.path.join(out_dir, "suppression_normalised.png"),
    )
    plot_SI_bar(
        SI_active,
        SI_som_off,
        SI_vip_off,
        save_path=os.path.join(out_dir, "suppression_SI_bar.png"),
    )

    print(f"\nFigures saved to {out_dir}/")


if __name__ == "__main__":
    main()
