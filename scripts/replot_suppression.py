"""Re-plot suppression figures for an existing run folder from its CSVs.

Produces two figures next to the originals:

1. ``suppression_raw_normstyle.png`` — the RAW firing-rate curves, but drawn
   with the same curve styles as ``suppression_normalised.png``: the
   perturbation curve keeps the full population colour (not the faded/light
   colour) and uses a dashed line in BOTH columns.

2. ``suppression_normalised_bytype.png`` — a normalised version where, within
   each condition/column (SOM suppression vs VIP suppression), every curve is
   divided by the single highest firing rate found among the 4 neuron types
   (across both the active and suppressed traces).  The tallest curve in each
   column therefore reaches 1, and the other populations are shown at their
   true relative magnitude.

Usage:
    uv run python scripts/replot_suppression.py [RUN_DIR]

RUN_DIR defaults to the 2026-06-12/17-15-44 run.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ssn_core.plotting import (
    POP_COLORS,
    POP_KEYS,
    POP_LABELS,
    _CMP_ANNOT_FS,
    _CMP_LEGEND_FS,
    _CMP_PANEL_FS,
    _CMP_TITLE_FS,
    _CMP_TITLE_PAD,
    _CMP_XLABEL_FS,
    _CMP_YLABEL_FS,
    _cmp_grid_figsize,
    _layout_cmp_figure,
    _set_cmp_ylim,
    _style_cmp_ax,
)

DEFAULT_RUN_DIR = Path(
    "logs/ssn/runs/2026-06-12/17-15-44"
)

# (n_S, n_V) shown in the raw-figure annotation (both power-law exponents = 2).
N_S_VAL = 2.0
N_V_VAL = 2.0

# CSV column -> res key mapping.
_CSV_TO_KEY = {"E": "yE", "P": "yP", "S": "yS", "V": "yV"}


def _load_curves(path: Path) -> dict:
    """Load a curves_*.csv into a {'x', 'yE', 'yP', 'yS', 'yV'} dict."""
    x, cols = [], {"yE": [], "yP": [], "yS": [], "yV": []}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x.append(float(row["stimulus_size"]))
            for csv_col, key in _CSV_TO_KEY.items():
                cols[key].append(float(row[csv_col]))
    out = {"x": np.asarray(x)}
    out.update({k: np.asarray(v) for k, v in cols.items()})
    return out


def _load_res(run_dir: Path) -> dict:
    return {
        "active": _load_curves(run_dir / "curves_active.csv"),
        "SOM_off": _load_curves(run_dir / "curves_SOM_off.csv"),
        "VIP_off": _load_curves(run_dir / "curves_VIP_off.csv"),
    }


def plot_raw_normstyle(res: dict, save_path: Path) -> None:
    """Raw rates with normalised-figure curve styling.

    Baseline (4D): full colour, solid.  Perturbation (k=0): SAME full colour,
    dashed — matching ``plot_suppression_normalised`` (unlike the original raw
    plot, which used a lighter colour and a solid line in column a).
    """
    conditions = [
        ("SOM_off", "SOM suppressed", r"4D; $k_S = 0$"),
        ("VIP_off", "VIP suppressed", r"4D; $k_V = 0$"),
    ]
    keys, labels, colors = POP_KEYS, POP_LABELS, POP_COLORS
    n_rows = len(keys)

    fig, axs = plt.subplots(
        n_rows, 2, figsize=_cmp_grid_figsize(n_rows), sharex=True
    )
    for col, (cond_key, cond_title, sup_label) in enumerate(conditions):
        x = res[cond_key]["x"]
        for row, (pk, plbl, pcol) in enumerate(zip(keys, labels, colors)):
            ax = axs[row, col]
            ax.plot(x, res["active"][pk], color=pcol, linewidth=3,
                    label="4D", zorder=1)
            ax.plot(x, res[cond_key][pk], color=pcol, linewidth=2.5,
                    linestyle="--", label=sup_label, zorder=2)
            ax.legend(fontsize=_CMP_LEGEND_FS, frameon=False,
                      loc="lower right")
            _style_cmp_ax(ax)
            ax.set_ylabel(f"{plbl} firing rate", fontsize=_CMP_YLABEL_FS)
            if row < n_rows - 1:
                ax.tick_params(labelbottom=False)

        axs[0, col].set_title(cond_title, fontsize=_CMP_TITLE_FS,
                              pad=_CMP_TITLE_PAD)
        n_info = (f"$n_S$ = {int(N_S_VAL)}\n$n_V$ = {int(N_V_VAL)}")
        axs[0, col].annotate(
            n_info, xy=(0.95, 0.95), xycoords="axes fraction",
            fontsize=_CMP_ANNOT_FS, va="top", ha="right",
        )
        axs[n_rows - 1, col].set_xlabel(
            "Stimulus size (diameter)", fontsize=_CMP_XLABEL_FS)

    fig.text(0.01, 0.99, "a.", fontsize=_CMP_PANEL_FS, fontweight="bold",
             va="top")
    fig.text(0.51, 0.99, "b.", fontsize=_CMP_PANEL_FS, fontweight="bold",
             va="top")
    _layout_cmp_figure(fig, rect=(0.02, 0, 1, 0.98))
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


def plot_normalised_bytype(res: dict, save_path: Path) -> None:
    """Normalise each subplot to its own maximum.

    Within each subplot (one population × one condition), a single scalar
    ``M`` = max over BOTH the active and the suppressed trace of that
    population.  Both curves are divided by ``M``, so whichever trace is
    larger (baseline ``4D`` or the suppressed ``k=0``) peaks at 1 and the
    other is shown at its true relative magnitude.  Normalisation is
    independent per subplot (not shared across populations/columns).
    """
    conditions = [
        ("SOM_off", "SOM suppressed", r"4D; $k_S = 0$"),
        ("VIP_off", "VIP suppressed", r"4D; $k_V = 0$"),
    ]
    keys, labels, colors = POP_KEYS, POP_LABELS, POP_COLORS
    n_rows = len(keys)

    fig, axs = plt.subplots(
        n_rows, 2, figsize=_cmp_grid_figsize(n_rows), sharex=True
    )
    for col, (cond_key, cond_title, sup_label) in enumerate(conditions):
        x = res[cond_key]["x"]
        for row, (pk, plbl, pcol) in enumerate(zip(keys, labels, colors)):
            ax = axs[row, col]
            # Per-subplot normaliser: max over both traces of this population.
            sub_max = max(
                float(np.max(res["active"][pk])),
                float(np.max(res[cond_key][pk])),
            )
            sub_max = sub_max if sub_max > 0 else 1.0
            ax.plot(x, res["active"][pk] / sub_max, color=pcol,
                    linewidth=3, label="4D")
            ax.plot(x, res[cond_key][pk] / sub_max, color=pcol,
                    linewidth=2.5, linestyle="--", label=sup_label)
            ax.axhline(1.0, color="grey", linewidth=0.5, alpha=0.4)
            _style_cmp_ax(ax)
            if row == n_rows - 1 and col == 0:
                legend_loc = "center right"
            elif row == n_rows - 1:
                legend_loc = "upper right"
            else:
                legend_loc = "lower right"
            ax.legend(fontsize=_CMP_LEGEND_FS, frameon=False, loc=legend_loc)
            if col == 0:
                ax.set_ylabel(f"Norm. {plbl} rate", fontsize=_CMP_YLABEL_FS)
            if row < n_rows - 1:
                ax.tick_params(labelbottom=False)
            _set_cmp_ylim(ax)

        axs[0, col].set_title(cond_title, fontsize=_CMP_TITLE_FS,
                              pad=_CMP_TITLE_PAD)
        axs[n_rows - 1, col].set_xlabel(
            "Stimulus size (diameter)", fontsize=_CMP_XLABEL_FS)

    fig.text(0.01, 0.99, "a.", fontsize=_CMP_PANEL_FS, fontweight="bold",
             va="top")
    fig.text(0.51, 0.99, "b.", fontsize=_CMP_PANEL_FS, fontweight="bold",
             va="top")
    _layout_cmp_figure(fig, rect=(0.02, 0, 1, 0.98))
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {save_path}")


def main() -> None:
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUN_DIR
    if not run_dir.is_absolute():
        run_dir = Path.cwd() / run_dir
    print(f"Re-plotting suppression figures for {run_dir}")
    res = _load_res(run_dir)
    plot_raw_normstyle(res, run_dir / "suppression_raw_normstyle.png")
    plot_normalised_bytype(res, run_dir / "suppression_normalised_bytype.png")
    print("Done.")


if __name__ == "__main__":
    main()
