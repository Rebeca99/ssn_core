"""
Interactive Multi-Run Explorer for SSN experiments.

Reads a Hydra multirun directory, loads CSV curves and metrics,
and presents interactive plots in the style of ssn_core.plotting.

Launch: streamlit run scripts/explorer.py -- <multirun_dir>
   or:  streamlit run scripts/explorer.py  (then enter path in UI)
"""

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

POP_LABELS = ["PYR", "PV", "SOM", "VIP"]
POP_COLORS = ["#0066cc", "#cc0000", "#006600", "orange"]
POP_KEYS = ["yE", "yP", "yS", "yV"]
CURVE_FILES = ["curves_baseline", "curves_active", "curves_SOM_off", "curves_VIP_off"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_multirun(base_path_str: str):
    """Discover sub-runs and load CSV curves, metrics, and overrides."""
    base_path = Path(base_path_str)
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
    """Convert CSV DataFrame to {x, yE, yP, yS, yV}."""
    return {
        "x": df["stimulus_size"].values,
        "yE": df["E"].values,
        "yP": df["P"].values,
        "yS": df["S"].values,
        "yV": df["V"].values,
    }


def _run_label(rid: str, overrides: dict) -> str:
    parts = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in overrides.items())
    return f"Run {rid}" + (f" ({parts})" if parts else "")


def _run_subtitle(overrides: dict) -> str:
    return "  ".join(f"{k.split('.')[-1]}={v}" for k, v in overrides.items()) or "default"


# ---------------------------------------------------------------------------
# Single-run plot helpers (one run, all 4 figure types stacked)
# ---------------------------------------------------------------------------

def _fig_baseline_single(baseline: dict, subtitle: str) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    x = baseline["x"]
    ylabels = ["PYR firing rate", "PV firing rate", "SOM firing rate", "VIP firing rate"]
    for ri, (key, ylbl, col) in enumerate(zip(POP_KEYS, ylabels, POP_COLORS)):
        fig.add_trace(
            go.Scatter(x=x, y=baseline[key], name=ylbl.split()[0], line=dict(color=col, width=3),
                       showlegend=False),
            row=ri + 1, col=1,
        )
        fig.update_yaxes(title_text=ylbl, row=ri + 1, col=1)
    fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=1)
    fig.update_layout(height=600, margin=dict(t=40), title_text=f"Baseline tuning — {subtitle}")
    return fig


def _fig_suppression_raw_single(res: dict, subtitle: str) -> go.Figure:
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=["SOM suppressed", "VIP suppressed"] + [""] * 6,
        shared_xaxes="all", vertical_spacing=0.07, horizontal_spacing=0.08,
    )
    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]["x"]
        for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
            show_leg = row == 0 and col == 0
            fig.add_trace(go.Scatter(
                x=x, y=res["active"][pk], name="Active", line=dict(color=pcol, width=3),
                legendgroup="active", showlegend=show_leg,
            ), row=row + 1, col=col + 1)
            fig.add_trace(go.Scatter(
                x=x, y=res[cond_key][pk], name=cond_title,
                line=dict(color=pcol, width=2.5, dash="dash"),
                legendgroup=cond_key, showlegend=show_leg,
            ), row=row + 1, col=col + 1)
            if col == 0:
                fig.update_yaxes(title_text=f"{plbl} firing rate", row=row + 1, col=1)
    for c in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=c + 1)
    fig.update_layout(height=750, margin=dict(t=60), title_text=f"Suppression (raw) — {subtitle}")
    return fig


def _fig_suppression_norm_single(res: dict, subtitle: str, option: str = "A") -> go.Figure:
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=["SOM suppressed", "VIP suppressed"] + [""] * 6,
        shared_xaxes="all", vertical_spacing=0.07, horizontal_spacing=0.08,
    )
    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]["x"]
        for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
            y_act = res["active"][pk]
            y_sup = res[cond_key][pk]
            peak_act = np.max(y_act) if np.max(y_act) > 0 else 1
            peak_sup = np.max(y_sup) if np.max(y_sup) > 0 else 1
            norm_act = y_act / peak_act
            norm_sup = y_sup / peak_sup if option == "A" else y_sup / peak_act
            show_leg = row == 0 and col == 0
            fig.add_trace(go.Scatter(
                x=x, y=norm_act, name="Active", line=dict(color=pcol, width=3),
                legendgroup="active", showlegend=show_leg,
            ), row=row + 1, col=col + 1)
            fig.add_trace(go.Scatter(
                x=x, y=norm_sup, name=cond_title,
                line=dict(color=pcol, width=2.5, dash="dash"),
                legendgroup=cond_key, showlegend=show_leg,
            ), row=row + 1, col=col + 1)
            if col == 0:
                fig.update_yaxes(title_text=f"Norm. {plbl} rate", row=row + 1, col=1)
    for c in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=c + 1)
    fig.update_layout(height=750, margin=dict(t=60), title_text=f"Suppression (normalised) — {subtitle}")
    return fig


def _fig_si_bar_single(metrics: dict, subtitle: str) -> go.Figure:
    si_keys = ["SI_active", "SI_som_off", "SI_vip_off"]
    si_labels = ["Active", "SOM off", "VIP off"]
    colors = ["#0066cc", "#006600", "orange"]
    vals = [metrics.get(k, 0) for k in si_keys]
    fig = go.Figure(go.Bar(
        x=si_labels, y=vals, marker_color=colors,
        text=[f"{v:.3f}" for v in vals], textposition="outside",
    ))
    fig.update_layout(
        yaxis_title="Suppression Index (PYR)",
        title_text=f"SI comparison — {subtitle}",
        height=350, margin=dict(t=60),
    )
    return fig


# ---------------------------------------------------------------------------
# Gallery thumbnail helper
# ---------------------------------------------------------------------------

def _thumbnail_baseline(run_id: str, baseline: dict, metrics: dict,
                        overrides: dict) -> go.Figure:
    """Small baseline PYR curve with SI annotation."""
    x = baseline["x"]
    fig = go.Figure()
    for key, col in zip(POP_KEYS, POP_COLORS):
        fig.add_trace(go.Scatter(
            x=x, y=baseline[key], mode="lines",
            line=dict(color=col, width=2), showlegend=False,
        ))
    si_act = metrics.get("SI_active")
    si_text = f"SI = {si_act:.3f}" if si_act is not None else ""
    subtitle = _run_subtitle(overrides)
    fig.update_layout(
        title=dict(text=f"<b>Run {run_id}</b><br><sup>{subtitle}  {si_text}</sup>",
                    font=dict(size=12)),
        height=200, margin=dict(l=30, r=10, t=55, b=30),
        xaxis=dict(showticklabels=False, title=None),
        yaxis=dict(showticklabels=True, title=None),
    )
    return fig


# ---------------------------------------------------------------------------
# Multi-run comparison plots (original)
# ---------------------------------------------------------------------------

def plot_baseline_interactive(runs_data: list, run_labels: list) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    ylabels = ["PYR firing rate", "PV firing rate", "SOM firing rate", "VIP firing rate"]
    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        x = res["x"]
        for ri, (key, ylbl, col) in enumerate(zip(POP_KEYS, ylabels, POP_COLORS)):
            fig.add_trace(
                go.Scatter(x=x, y=res[key], name=f"{lbl} {ylbl.split()[0]}",
                           line=dict(color=col, width=3)),
                row=ri + 1, col=1,
            )
    for ri, ylbl in enumerate(ylabels):
        fig.update_yaxes(title_text=ylbl, row=ri + 1, col=1)
    fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=1)
    fig.update_layout(height=650, showlegend=True, margin=dict(t=40))
    return fig


def plot_suppression_raw_interactive(runs_data: list, run_labels: list) -> go.Figure:
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=[title for _ in range(4) for _, title in conditions],
        shared_xaxes="all", vertical_spacing=0.08, horizontal_spacing=0.1,
    )
    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        for col, (cond_key, cond_title) in enumerate(conditions):
            x = res[cond_key]["x"]
            for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
                fig.add_trace(go.Scatter(
                    x=x, y=res["active"][pk], name=f"{lbl} Active",
                    line=dict(color=pcol, width=3), legendgroup=f"{lbl}_{plbl}",
                ), row=row + 1, col=col + 1)
                fig.add_trace(go.Scatter(
                    x=x, y=res[cond_key][pk], name=f"{lbl} {cond_title}",
                    line=dict(color=pcol, width=2.5, dash="dash"), legendgroup=f"{lbl}_{plbl}",
                ), row=row + 1, col=col + 1)
    for row in range(4):
        fig.update_yaxes(title_text=f"{POP_LABELS[row]} firing rate", row=row + 1, col=1)
    for col in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=col + 1)
    fig.update_layout(height=900, showlegend=True, margin=dict(t=60))
    return fig


def plot_suppression_normalised_interactive(
    runs_data: list, run_labels: list, option: str = "A",
) -> go.Figure:
    conditions = [("SOM_off", "SOM suppressed"), ("VIP_off", "VIP suppressed")]
    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=[title for _ in range(4) for _, title in conditions],
        shared_xaxes="all", vertical_spacing=0.08, horizontal_spacing=0.1,
    )
    for run_idx, (res, lbl) in enumerate(zip(runs_data, run_labels)):
        for col, (cond_key, cond_title) in enumerate(conditions):
            x = res[cond_key]["x"]
            for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
                y_act = res["active"][pk]
                y_sup = res[cond_key][pk]
                peak_act = max(y_act) if max(y_act) > 0 else 1
                peak_sup = max(y_sup) if max(y_sup) > 0 else 1
                norm_act = y_act / peak_act
                norm_sup = y_sup / peak_sup if option == "A" else y_sup / peak_act
                fig.add_trace(go.Scatter(
                    x=x, y=norm_act, name=f"{lbl} Active",
                    line=dict(color=pcol, width=3), legendgroup=f"{lbl}_{plbl}",
                ), row=row + 1, col=col + 1)
                fig.add_trace(go.Scatter(
                    x=x, y=norm_sup, name=f"{lbl} {cond_title}",
                    line=dict(color=pcol, width=2.5, dash="dash"), legendgroup=f"{lbl}_{plbl}",
                ), row=row + 1, col=col + 1)
    for row in range(4):
        fig.update_yaxes(title_text=f"Norm. {POP_LABELS[row]} rate", row=row + 1, col=1)
    for col in range(2):
        fig.update_xaxes(title_text="Stimulus size (diameter)", row=4, col=col + 1)
    fig.update_layout(height=900, showlegend=True, margin=dict(t=60))
    return fig


def plot_SI_bar_interactive(runs_data: list, run_labels: list) -> go.Figure:
    si_labels = ["Active", "SOM off", "VIP off"]
    si_keys = ["SI_active", "SI_som_off", "SI_vip_off"]
    fig = go.Figure()
    for run_idx, (res_metrics, lbl) in enumerate(zip(runs_data, run_labels)):
        vals = [res_metrics.get(k, 0) for k in si_keys]
        fig.add_trace(go.Bar(
            name=lbl, x=si_labels, y=vals,
            text=[f"{v:.3f}" for v in vals], textposition="outside",
        ))
    fig.update_layout(
        barmode="group", yaxis_title="Suppression Index (PYR)",
        xaxis_title="Condition", title="SI comparison", height=400,
    )
    return fig


# ---------------------------------------------------------------------------
# View renderers
# ---------------------------------------------------------------------------

def _view_single_run(runs: dict, filtered_ids: list):
    """All 4 plots for one run, with prev/next navigation."""
    if "single_run_idx" not in st.session_state:
        st.session_state.single_run_idx = 0
    idx = st.session_state.single_run_idx
    idx = max(0, min(idx, len(filtered_ids) - 1))

    col_prev, col_label, col_next, col_slider = st.columns([1, 3, 1, 6])
    with col_prev:
        if st.button("Prev", use_container_width=True, disabled=idx == 0):
            st.session_state.single_run_idx = idx - 1
            st.rerun()
    with col_next:
        if st.button("Next", use_container_width=True, disabled=idx >= len(filtered_ids) - 1):
            st.session_state.single_run_idx = idx + 1
            st.rerun()
    with col_slider:
        new_idx = st.slider(
            "Run index", 0, len(filtered_ids) - 1, idx,
            format=f"Run %d of {len(filtered_ids)}",
        )
        if new_idx != idx:
            st.session_state.single_run_idx = new_idx
            idx = new_idx

    rid = filtered_ids[idx]
    r = runs[rid]
    subtitle = _run_subtitle(r["overrides"])

    with col_label:
        st.markdown(f"**Run {rid}** — {subtitle}")

    si_cols = st.columns(4)
    for i, (k, label) in enumerate(zip(
        ["SI_baseline", "SI_active", "SI_som_off", "SI_vip_off"],
        ["SI baseline", "SI active", "SI SOM off", "SI VIP off"],
    )):
        val = r["metrics"].get(k)
        si_cols[i].metric(label, f"{val:.4f}" if val is not None else "N/A")

    baseline_df = r["curves"].get("baseline")
    if baseline_df is not None:
        st.plotly_chart(
            _fig_baseline_single(csv_to_plot_dict(baseline_df), subtitle),
            use_container_width=True,
        )

    active_df = r["curves"].get("active")
    som_df = r["curves"].get("SOM_off")
    vip_df = r["curves"].get("VIP_off")
    if active_df is not None and som_df is not None and vip_df is not None:
        res = {
            "active": csv_to_plot_dict(active_df),
            "SOM_off": csv_to_plot_dict(som_df),
            "VIP_off": csv_to_plot_dict(vip_df),
        }
        col_raw, col_norm = st.columns(2)
        with col_raw:
            st.plotly_chart(
                _fig_suppression_raw_single(res, subtitle),
                use_container_width=True,
            )
        with col_norm:
            norm_option = st.radio(
                "Normalisation", ["A (shape only)", "B (gain + shape)"],
                horizontal=True, key="single_norm",
            )
            option = "A" if norm_option.startswith("A") else "B"
            st.plotly_chart(
                _fig_suppression_norm_single(res, subtitle, option),
                use_container_width=True,
            )

    if r["metrics"]:
        st.plotly_chart(
            _fig_si_bar_single(r["metrics"], subtitle),
            use_container_width=True,
        )


def _view_gallery(runs: dict, filtered_ids: list):
    """Thumbnail grid of baseline curves with SI metrics; click to expand."""
    COLS = 4
    n = len(filtered_ids)
    rows_needed = math.ceil(n / COLS)

    st.caption(f"{n} runs — click a thumbnail to open in Single Run view")

    for row_i in range(rows_needed):
        cols = st.columns(COLS)
        for col_j in range(COLS):
            flat_idx = row_i * COLS + col_j
            if flat_idx >= n:
                break
            rid = filtered_ids[flat_idx]
            r = runs[rid]
            baseline_df = r["curves"].get("baseline")
            with cols[col_j]:
                if baseline_df is not None:
                    fig = _thumbnail_baseline(
                        rid, csv_to_plot_dict(baseline_df),
                        r["metrics"], r["overrides"],
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"thumb_{rid}")
                else:
                    st.info(f"Run {rid}: no baseline")

                if st.button(f"Open Run {rid}", key=f"open_{rid}", use_container_width=True):
                    st.session_state.single_run_idx = flat_idx
                    st.session_state.view_mode = "Single Run Overview"
                    st.rerun()

    st.divider()
    st.subheader("Metrics table")
    runs_df = pd.DataFrame([
        {
            "run": rid,
            **runs[rid]["metrics"],
            **{k.split(".")[-1]: v for k, v in runs[rid]["overrides"].items()},
        }
        for rid in filtered_ids
    ])
    st.dataframe(runs_df, use_container_width=True, hide_index=True)


def _view_compare(runs: dict, filtered_ids: list):
    """Multi-run overlay comparison (original view)."""
    runs_df = pd.DataFrame([
        {
            "run": rid,
            **runs[rid]["metrics"],
            **{k.replace(".", "_"): v for k, v in runs[rid]["overrides"].items()},
        }
        for rid in filtered_ids
    ])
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
        lbl = _run_label(rid, r["overrides"])

        baseline_df = r["curves"].get("baseline")
        active_df = r["curves"].get("active")
        som_df = r["curves"].get("SOM_off")
        vip_df = r["curves"].get("VIP_off")

        if plot_tab == "Baseline Tuning" and baseline_df is not None:
            runs_data.append(csv_to_plot_dict(baseline_df))
            run_labels.append(lbl)
        elif plot_tab in ("Suppression Raw", "Suppression Normalised"):
            if active_df is not None and som_df is not None and vip_df is not None:
                runs_data.append({
                    "active": csv_to_plot_dict(active_df),
                    "SOM_off": csv_to_plot_dict(som_df),
                    "VIP_off": csv_to_plot_dict(vip_df),
                })
                run_labels.append(lbl)
        elif plot_tab == "SI Comparison":
            metrics_for_si.append((r["metrics"], lbl))

    if plot_tab == "Baseline Tuning":
        if runs_data:
            st.plotly_chart(plot_baseline_interactive(runs_data, run_labels), use_container_width=True)
        else:
            st.warning("No baseline curves available for selected runs.")
    elif plot_tab == "Suppression Raw":
        if runs_data:
            st.plotly_chart(plot_suppression_raw_interactive(runs_data, run_labels), use_container_width=True)
        else:
            st.warning("No suppression curves available for selected runs.")
    elif plot_tab == "Suppression Normalised":
        norm_option = st.radio("Normalisation", ["A (shape only)", "B (gain + shape)"], horizontal=True)
        option = "A" if norm_option.startswith("A") else "B"
        if runs_data:
            st.plotly_chart(
                plot_suppression_normalised_interactive(runs_data, run_labels, option),
                use_container_width=True,
            )
        else:
            st.warning("No suppression curves available for selected runs.")
    elif plot_tab == "SI Comparison":
        if metrics_for_si:
            st.plotly_chart(
                plot_SI_bar_interactive(
                    [m for m, _ in metrics_for_si],
                    [lbl for _, lbl in metrics_for_si],
                ),
                use_container_width=True,
            )
        else:
            st.warning("No SI metrics available for selected runs.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    if not base_input:
        st.info("Enter a multirun directory path in the sidebar.")
        return

    base_path = Path(base_input).expanduser().resolve()
    if not base_path.exists() or not base_path.is_dir():
        st.error(f"Directory not found: {base_path}")
        return

    runs = load_multirun(str(base_path))
    if not runs:
        st.warning(f"No sub-runs found in {base_path}.")
        return

    run_ids = sorted(runs.keys(), key=int)
    all_overrides: set = set()
    for r in runs.values():
        all_overrides.update(r["overrides"].keys())

    with st.sidebar:
        st.subheader("Run selection")
        selected_ids = st.multiselect(
            "Select runs to display", options=run_ids,
            default=run_ids[:min(len(run_ids), 20)],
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
        if rid in selected_ids
        and all(runs[rid]["overrides"].get(p) == v for p, v in filter_match.items())
    ]
    if not filtered_ids:
        st.warning("No runs match the current selection.")
        return

    view_options = ["Gallery", "Single Run Overview", "Compare Runs"]
    default_view = st.session_state.get("view_mode", "Gallery")
    default_idx = view_options.index(default_view) if default_view in view_options else 0
    view_mode = st.radio("View", view_options, index=default_idx, horizontal=True)
    st.session_state.view_mode = view_mode

    if view_mode == "Gallery":
        _view_gallery(runs, filtered_ids)
    elif view_mode == "Single Run Overview":
        _view_single_run(runs, filtered_ids)
    elif view_mode == "Compare Runs":
        _view_compare(runs, filtered_ids)


if __name__ == "__main__":
    main()
