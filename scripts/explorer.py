"""
Interactive Multi-Run Explorer for SSN experiments.

Reads a Hydra multirun directory, loads CSV curves and metrics,
and presents interactive plots in the style of ssn_core.plotting.

Launch: streamlit run scripts/explorer.py -- <multirun_dir>
   or:  streamlit run scripts/explorer.py  (then enter path in UI)
"""

from pathlib import Path

import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

POP_LABELS = ["PYR", "PV", "SOM", "VIP"]
POP_COLORS = ["#0066cc", "#cc0000", "#006600", "orange"]
CURVE_FILES = ["curves_baseline", "curves_active", "curves_SOM_off", "curves_VIP_off"]


def load_multirun(base_path: Path):
    """Discover sub-runs and load CSV curves, metrics, and overrides."""
    runs = {}
    numeric_dirs = sorted(
        [d for d in base_path.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    for run_dir in numeric_dirs:
        run_id = run_dir.name
        run_data = {"curves": {}, "metrics": {}, "overrides": {}}

        for curve_name in CURVE_FILES:
            csv_path = run_dir / f"{curve_name}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                run_data["curves"][curve_name.replace("curves_", "")] = df

        metrics_path = run_dir / "metrics.yaml"
        if metrics_path.exists():
            with open(metrics_path) as f:
                data = yaml.safe_load(f)
                run_data["metrics"] = data.get("metrics", data)

        overrides_path = run_dir / ".hydra" / "overrides.yaml"
        if overrides_path.exists():
            with open(overrides_path) as f:
                raw = yaml.safe_load(f) or []
                overrides_list = raw if isinstance(raw, list) else [raw]
                run_data["overrides"] = {}
                for o in overrides_list:
                    s = str(o).strip()
                    if "=" in s:
                        k, v = s.split("=", 1)
                        run_data["overrides"][k.strip()] = v.strip()

        runs[run_id] = run_data
    return runs


def csv_to_plot_dict(df: pd.DataFrame) -> dict:
    """Convert CSV DataFrame to format expected by plotting (x, yE, yP, yS, yV)."""
    return {
        "x": df["stimulus_size"].values,
        "yE": df["E"].values,
        "yP": df["P"].values,
        "yS": df["S"].values,
        "yV": df["V"].values,
    }


def plot_baseline_interactive(runs_data: list, run_labels: list) -> go.Figure:
    """4-panel baseline tuning curves (Plotly)."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    ylabels = ["PYR firing rate", "PV firing rate", "SOM firing rate", "VIP firing rate"]

    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        x = res["x"]
        for ri, (key, ylbl, col) in enumerate(
            zip(["yE", "yP", "yS", "yV"], ylabels, POP_COLORS)
        ):
            fig.add_trace(
                go.Scatter(x=x, y=res[key], name=f"{lbl} {ylbl.split()[0]}", line=dict(color=col, width=3)),
                row=ri + 1,
                col=1,
            )

    for ri, ylbl in enumerate(ylabels):
        fig.update_yaxes(title_text=ylbl, row=ri + 1, col=1)
    fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=1)
    fig.update_layout(
        height=650,
        showlegend=True,
        margin=dict(t=40),
    )
    return fig


def plot_suppression_raw_interactive(runs_data: list, run_labels: list) -> go.Figure:
    """Raw firing rates: active vs suppressed, 4x2 grid."""
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[title for _ in range(4) for _, title in conditions],
        shared_xaxes="all",
        vertical_spacing=0.08,
        horizontal_spacing=0.1,
    )

    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        for col, (cond_key, cond_title) in enumerate(conditions):
            x = res[cond_key]["x"]
            for row, (pk, plbl, pcol) in enumerate(
                zip(["yE", "yP", "yS", "yV"], POP_LABELS, POP_COLORS)
            ):
                y_act = res["active"][pk]
                y_sup = res[cond_key][pk]
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_act,
                        name=f"{lbl} Active",
                        line=dict(color=pcol, width=3),
                        legendgroup=f"{lbl}_{plbl}",
                    ),
                    row=row + 1,
                    col=col + 1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_sup,
                        name=f"{lbl} {cond_title}",
                        line=dict(color=pcol, width=2.5, dash="dash"),
                        legendgroup=f"{lbl}_{plbl}",
                    ),
                    row=row + 1,
                    col=col + 1,
                )

    for row in range(4):
        fig.update_yaxes(title_text=f"{POP_LABELS[row]} firing rate", row=row + 1, col=1)
    for col in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=col + 1)
    fig.update_layout(height=900, showlegend=True, margin=dict(t=60))
    return fig


def plot_suppression_normalised_interactive(
    runs_data: list, run_labels: list, option: str = "A"
) -> go.Figure:
    """Normalised firing rates, 4x2 grid."""
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=[title for _ in range(4) for _, title in conditions],
        shared_xaxes="all",
        vertical_spacing=0.08,
        horizontal_spacing=0.1,
    )

    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        for col, (cond_key, cond_title) in enumerate(conditions):
            x = res[cond_key]["x"]
            for row, (pk, plbl, pcol) in enumerate(
                zip(["yE", "yP", "yS", "yV"], POP_LABELS, POP_COLORS)
            ):
                y_act = res["active"][pk]
                y_sup = res[cond_key][pk]
                peak_act = max(y_act) if max(y_act) > 0 else 1
                peak_sup = max(y_sup) if max(y_sup) > 0 else 1
                norm_act = y_act / peak_act
                norm_sup = y_sup / peak_sup if option == "A" else y_sup / peak_act
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=norm_act,
                        name=f"{lbl} Active",
                        line=dict(color=pcol, width=3),
                        legendgroup=f"{lbl}_{plbl}",
                    ),
                    row=row + 1,
                    col=col + 1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=norm_sup,
                        name=f"{lbl} {cond_title}",
                        line=dict(color=pcol, width=2.5, dash="dash"),
                        legendgroup=f"{lbl}_{plbl}",
                    ),
                    row=row + 1,
                    col=col + 1,
                )

    for row in range(4):
        fig.update_yaxes(title_text=f"Norm. {POP_LABELS[row]} rate", row=row + 1, col=1)
    for col in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=col + 1)
    fig.update_layout(height=900, showlegend=True, margin=dict(t=60))
    return fig


def plot_SI_bar_interactive(runs_data: list, run_labels: list) -> go.Figure:
    """Suppression Index bar chart across runs."""
    si_labels = ["Active", "SOM off", "VIP off"]
    si_keys = ["SI_active", "SI_som_off", "SI_vip_off"]

    fig = go.Figure()
    for run_idx, (res_metrics, lbl) in enumerate(zip(runs_data, run_labels)):
        vals = [res_metrics.get(k, 0) for k in si_keys]
        fig.add_trace(
            go.Bar(
                name=lbl,
                x=si_labels,
                y=vals,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        yaxis_title="Suppression Index (PYR)",
        xaxis_title="Condition",
        title="SI comparison",
        height=400,
    )
    return fig


def main():
    st.set_page_config(page_title="SSN Multi-Run Explorer", layout="wide")
    st.title("SSN Multi-Run Explorer")

    default_path = sys.argv[1] if len(sys.argv) > 1 else ""

    with st.sidebar:
        base_input = st.text_input(
            "Multirun directory path",
            value=default_path,
            placeholder="e.g. logs/ssn/multiruns/2026-02-22/17-57-44",
        )
        base_path = Path(base_input).expanduser().resolve()

    if not base_input:
        st.info("Enter a multirun directory path in the sidebar (e.g. logs/ssn/multiruns/2026-02-22/17-57-44)")
        return

    if not base_path.exists() or not base_path.is_dir():
        st.error(f"Directory not found: {base_path}")
        return

    runs = load_multirun(base_path)
    if not runs:
        st.warning(f"No sub-runs found in {base_path}. Expected numeric dirs (0, 1, 2, ...).")
        return

    run_ids = sorted(runs.keys(), key=int)
    all_overrides = set()
    for r in runs.values():
        all_overrides.update(r["overrides"].keys())

    with st.sidebar:
        st.subheader("Run selection")
        selected_ids = st.multiselect(
            "Select runs to display",
            options=run_ids,
            default=run_ids[: min(5, len(run_ids))],
            format_func=lambda x: f"Run {x}",
        )

        st.subheader("Parameter filters")
        filter_match = {}
        for param in sorted(all_overrides):
            vals = sorted(set(str(r["overrides"].get(param, "")) for r in runs.values()))
            chosen = st.selectbox(param, options=["(all)"] + vals, key=f"filter_{param}")
            if chosen != "(all)":
                filter_match[param] = chosen

    filtered_ids = [
        rid for rid in run_ids
        if rid in selected_ids and all(runs[rid]["overrides"].get(p) == v for p, v in filter_match.items())
    ]

    if not filtered_ids:
        st.warning("No runs match the current selection.")
        return

    runs_df = pd.DataFrame(
        [
            {
                "run": rid,
                **runs[rid]["metrics"],
                **{k.replace(".", "_"): v for k, v in runs[rid]["overrides"].items()},
            }
            for rid in filtered_ids
        ]
    )
    st.subheader("Metrics overview")
    st.dataframe(runs_df, use_container_width=True, hide_index=True)

    plot_tab = st.selectbox(
        "Plot type",
        ["Baseline Tuning", "Suppression Raw", "Suppression Normalised", "SI Comparison"],
    )

    runs_data = []
    run_labels = []
    metrics_for_si = []

    for rid in filtered_ids:
        r = runs[rid]
        curve_active = r["curves"].get("active")
        curve_som = r["curves"].get("SOM_off")
        curve_vip = r["curves"].get("VIP_off")
        curve_baseline = r["curves"].get("baseline")

        if curve_baseline is not None:
            res_baseline = csv_to_plot_dict(curve_baseline)
        else:
            res_baseline = None

        if curve_active is not None and curve_som is not None and curve_vip is not None:
            res = {
                "active": csv_to_plot_dict(curve_active),
                "SOM_off": csv_to_plot_dict(curve_som),
                "VIP_off": csv_to_plot_dict(curve_vip),
            }
        else:
            res = None

        overrides_str = ", ".join(f"{k}={v}" for k, v in r["overrides"].items()) or "default"
        lbl = f"Run {rid} ({overrides_str})"

        if plot_tab == "Baseline Tuning" and res_baseline is not None:
            runs_data.append(res_baseline)
            run_labels.append(lbl)
        elif plot_tab in ("Suppression Raw", "Suppression Normalised") and res is not None:
            runs_data.append(res)
            run_labels.append(lbl)
        elif plot_tab == "SI Comparison":
            metrics_for_si.append((r["metrics"], lbl))

    if plot_tab == "Baseline Tuning":
        if runs_data:
            fig = plot_baseline_interactive(runs_data, run_labels)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No baseline curves available for selected runs.")
    elif plot_tab == "Suppression Raw":
        if runs_data:
            fig = plot_suppression_raw_interactive(runs_data, run_labels)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No suppression curves available for selected runs.")
    elif plot_tab == "Suppression Normalised":
        norm_option = st.radio("Normalisation", ["A (shape only)", "B (gain + shape)"], horizontal=True)
        option = "A" if norm_option.startswith("A") else "B"
        if runs_data:
            fig = plot_suppression_normalised_interactive(runs_data, run_labels, option)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No suppression curves available for selected runs.")
    elif plot_tab == "SI Comparison":
        if metrics_for_si:
            fig = plot_SI_bar_interactive(
                [m for m, _ in metrics_for_si],
                [lbl for _, lbl in metrics_for_si],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No SI metrics available for selected runs.")


if __name__ == "__main__":
    main()
