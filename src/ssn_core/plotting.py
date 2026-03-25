"""
Plotting utilities for the Stabilized Supralinear Network (SSN) model.
"""

import numpy as np
import matplotlib.pyplot as plt

POP_KEYS = ['yE', 'yP', 'yS', 'yV']
POP_LABELS = ['PYR', 'PV', 'SOM', 'VIP']
POP_COLORS = ['#0066cc', '#cc0000', '#006600', 'orange']


def plot_baseline(x_phys, yE, yP, yS, yV, cfg, save_path=None, interactive=True):
    """4-panel baseline tuning curves."""
    fig, axs = plt.subplots(4, 1, figsize=(6, 13))
    axs[0].set_title(f"$n_S$ = {cfg['n_S']};  $n_V$ = {cfg['n_V']}", fontsize=19, pad=10)

    for ri, (y, lbl, col) in enumerate(zip(
            [yE, yP, yS, yV],
            ['PYR firing rate', 'PV firing rate', 'SOM firing rate', 'VIP firing rate'],
            POP_COLORS)):
        axs[ri].plot(x_phys, y, color=col, linewidth=4)
        axs[ri].set_ylabel(lbl, fontsize=19)
        axs[ri].tick_params(axis='both', which='major', labelsize=16)
        axs[ri].spines['top'].set_visible(False)
        axs[ri].spines['right'].set_visible(False)
        if ri < 3:
            axs[ri].tick_params(labelbottom=False)

    axs[3].set_xlabel('Stimulus size (diameter)', fontsize=19)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_suppression_raw(res, cfg, save_path=None, interactive=True, show_vip=True):
    """Raw firing rates: active vs suppressed, Nx2 grid (N=4 or 3)."""
    conditions = [('SOM_off', 'SOM suppressed'), ('VIP_off', 'VIP suppressed')]
    panel_letters = ['a.', 'b.']
    n_S_val = cfg['n_S']

    keys = POP_KEYS if show_vip else POP_KEYS[:3]
    labels = POP_LABELS if show_vip else POP_LABELS[:3]
    colors = POP_COLORS if show_vip else POP_COLORS[:3]
    n_rows = len(keys)

    fig, axs = plt.subplots(n_rows, 2, figsize=(14, 3.5 * n_rows), sharex=True)

    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]['x']
        for row, (pk, plbl, pcol) in enumerate(zip(keys, labels, colors)):
            ax = axs[row, col]
            y_act = res['active'][pk]
            y_sup = res[cond_key][pk]

            ax.plot(x, y_act, color=pcol, linewidth=3, label='Active')
            ax.plot(x, y_sup, color=pcol, linewidth=2.5, linestyle='--', label=cond_title)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(axis='both', which='major', labelsize=12)

            if col == 0:
                ax.set_ylabel(f'{plbl} firing rate', fontsize=14)
            if row == 0:
                ax.set_title(cond_title, fontsize=16, pad=8)
                ax.text(-0.15, 1.15, panel_letters[col], transform=ax.transAxes,
                        fontsize=20, fontweight='bold', va='top')
                n_info = f'$n_S$ = {n_S_val}'
                if show_vip:
                    n_info += f'\n$n_V$ = {cfg["n_V"]}'
                ax.text(0.97, 0.97, n_info,
                        transform=ax.transAxes, fontsize=12, va='top', ha='right')
                ax.legend(fontsize=10, frameon=False, loc='lower right')

        axs[n_rows - 1, col].set_xlabel('Stimulus size (diameter)', fontsize=14)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_suppression_normalised(res, save_path=None, option='A', interactive=True, show_vip=True):
    """
    Normalised firing rates, Nx2 grid (N=4 or 3).
    option='A': each curve normalised to its own peak (shape change only).
    option='B': both normalised to the active peak (gain + shape change).
    """
    conditions = [('SOM_off', 'SOM suppressed'), ('VIP_off', 'VIP suppressed')]
    panel_letters = ['a.', 'b.']

    keys = POP_KEYS if show_vip else POP_KEYS[:3]
    labels = POP_LABELS if show_vip else POP_LABELS[:3]
    colors = POP_COLORS if show_vip else POP_COLORS[:3]
    n_rows = len(keys)

    fig, axs = plt.subplots(n_rows, 2, figsize=(14, 3.5 * n_rows), sharex=True)

    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]['x']
        for row, (pk, plbl, pcol) in enumerate(zip(keys, labels, colors)):
            ax = axs[row, col]
            y_act = res['active'][pk]
            y_sup = res[cond_key][pk]
            peak_act = np.max(y_act)
            peak_sup = np.max(y_sup)

            if option == 'A':
                norm_act = y_act / peak_act if peak_act > 0 else y_act
                norm_sup = y_sup / peak_sup if peak_sup > 0 else y_sup
            else:
                norm_act = y_act / peak_act if peak_act > 0 else y_act
                norm_sup = y_sup / peak_act if peak_act > 0 else y_sup

            ax.plot(x, norm_act, color=pcol, linewidth=3, label='Active')
            ax.plot(x, norm_sup, color=pcol, linewidth=2.5, linestyle='--', label=cond_title)
            ax.axhline(1.0, color='grey', linewidth=0.5, alpha=0.4)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(axis='both', which='major', labelsize=12)

            if col == 0:
                ax.set_ylabel(f'Norm. {plbl} rate', fontsize=14)
            if row == 0:
                ax.set_title(cond_title, fontsize=16, pad=8)
                ax.text(-0.15, 1.15, panel_letters[col], transform=ax.transAxes,
                        fontsize=20, fontweight='bold', va='top')
                ax.legend(fontsize=10, frameon=False)

        axs[n_rows - 1, col].set_xlabel('Stimulus size (diameter)', fontsize=14)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def _style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=11)


# Ordered styles: the order tells the story (pure linear → add rectification → add power-law)
_ACT_STYLES = [
    ('pure_linear', '#999999', r'Pure linear $k x$'),
    ('linear', '#cc0000', r'Linear rectified $k [x]_+$'),
    ('tangent', '#006600', r'Tangent $[2kx\!-\!k]_+$'),
    ('nonlinear', '#0066cc', r'Supralinear $k [x]_+^2$'),
]


def plot_linearization_analysis(
    k_S: float,
    sims: dict,
    sweep: dict,
    save_path=None,
    interactive=True,
):
    """
    8-panel figure decomposing the linear → nonlinear transition.

    sims: dict mapping activation name -> {'active': SimResult, 'som_off': SimResult}
           Expected keys: 'nonlinear', 'linear', 'pure_linear', 'tangent'

    Panel a: SOM activation functions (all four)
    Panel b: Centre SOM membrane potential vs stimulus size
    Panel c: Centre SOM firing rate vs stimulus size
    Panel d: Centre PYR membrane potential vs stimulus size
    Panel e: Centre PYR firing rate vs stimulus size
    Panel f: (unused / spacer — or could hold another metric)
    Panel g: SI vs n_S sweep
    Panel h: Effective W_EE norm vs n_S
    """
    fig, axs = plt.subplots(4, 2, figsize=(15, 18))

    # ── Panel A: activation functions ──
    ax = axs[0, 0]
    x_neg = np.linspace(-0.5, 0, 50)
    x_pos = np.linspace(0, 3, 200)
    x_full = np.linspace(-0.5, 3, 250)

    # pure linear (extends into negative)
    ax.plot(x_full, k_S * x_full, color='#999999', linewidth=2.5,
            label=r'$k_S\,x$ (pure linear)')
    # rectified linear
    ax.plot(x_full, k_S * np.maximum(x_full, 0), color='#cc0000', linewidth=2.5,
            label=r'$k_S\,[x]_+$ (linear rectified)')
    # tangent
    ax.plot(x_full, np.maximum(2 * k_S * x_full - k_S, 0), color='#006600',
            linewidth=2, linestyle='--', label=r'$[2k_S x - k_S]_+$ (tangent)')
    # supralinear
    ax.plot(x_full, k_S * np.maximum(x_full, 0) ** 2, color='#0066cc', linewidth=2.5,
            label=r'$k_S\,[x]_+^{2}$ (supralinear)')

    ax.plot(1, k_S, 'ko', markersize=8, zorder=5)
    ax.annotate('operating point', xy=(1, k_S), xytext=(1.7, k_S * 0.3),
                fontsize=10, arrowprops=dict(arrowstyle='->', color='black'))
    ax.axhline(0, color='grey', linewidth=0.5, alpha=0.4)
    ax.axvline(0, color='grey', linewidth=0.5, alpha=0.4)
    ax.set_xlabel(r'$x_S$ (membrane potential)', fontsize=13)
    ax.set_ylabel(r'$y_S$ (firing rate)', fontsize=13)
    ax.set_title('a.  SOM activation functions', fontsize=14, fontweight='bold', loc='left')
    ax.legend(fontsize=9, frameon=False, loc='upper left')
    _style_ax(ax)

    # ── Panel B: SOM membrane potential ──
    ax = axs[0, 1]
    for key, col, lbl in _ACT_STYLES:
        if key not in sims:
            continue
        s = sims[key]
        x_phys = s['active'].x_phys
        ax.plot(x_phys, s['active'].centre_membrane('S'), color=col, linewidth=2.5,
                label=f'{lbl}')
    ax.axhline(0, color='grey', linewidth=0.5, alpha=0.4)
    ax.set_xlabel('Stimulus size (diameter)', fontsize=13)
    ax.set_ylabel(r'$x_S$ (membrane potential)', fontsize=13)
    ax.set_title('b.  Centre SOM membrane potential', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=8, frameon=False)
    _style_ax(ax)

    # ── Panel C: SOM firing rate ──
    ax = axs[1, 0]
    for key, col, lbl in _ACT_STYLES:
        if key not in sims:
            continue
        s = sims[key]
        x_phys = s['active'].x_phys
        ax.plot(x_phys, s['active'].centre('S'), color=col, linewidth=2.5,
                label=f'{lbl}')
    ax.axhline(0, color='grey', linewidth=0.5, alpha=0.4)
    ax.set_xlabel('Stimulus size (diameter)', fontsize=13)
    ax.set_ylabel('SOM firing rate', fontsize=13)
    ax.set_title('c.  Centre SOM firing rate', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=9, frameon=False)
    _style_ax(ax)

    # ── Panel D: PYR membrane potential ──
    ax = axs[1, 1]
    for key, col, lbl in _ACT_STYLES:
        if key not in sims:
            continue
        s = sims[key]
        x_phys = s['active'].x_phys
        ax.plot(x_phys, s['active'].centre_membrane('E'), color=col, linewidth=2.5,
                label=f'{lbl}')
    for key, col, lbl in _ACT_STYLES:
        if key not in sims or 'som_off' not in sims[key]:
            continue
        so = sims[key]['som_off']
        ax.plot(so.x_phys, so.centre_membrane('E'),
                color=col, linewidth=1.3, linestyle=':', alpha=0.7,
                label=f'{lbl} SOM off')
    ax.axhline(0, color='grey', linewidth=0.5, alpha=0.4)
    ax.set_xlabel('Stimulus size (diameter)', fontsize=13)
    ax.set_ylabel(r'$x_E$ (membrane potential)', fontsize=13)
    ax.set_title('d.  Centre PYR membrane potential', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _style_ax(ax)

    # ── Panel E: PYR firing rate ──
    ax = axs[2, 0]
    for key, col, lbl in _ACT_STYLES:
        if key not in sims:
            continue
        s = sims[key]
        x_phys = s['active'].x_phys
        ax.plot(x_phys, s['active'].centre('E'), color=col, linewidth=2.5,
                label=f'{lbl}')
    for key, col, lbl in _ACT_STYLES:
        if key not in sims or 'som_off' not in sims[key]:
            continue
        so = sims[key]['som_off']
        ax.plot(so.x_phys, so.centre('E'),
                color=col, linewidth=1.3, linestyle=':', alpha=0.7,
                label=f'{lbl} SOM off')
    ax.set_xlabel('Stimulus size (diameter)', fontsize=13)
    ax.set_ylabel('PYR firing rate', fontsize=13)
    ax.set_title('e.  Centre PYR firing rate', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _style_ax(ax)

    # ── Panel F: PYR firing rate (normalised) ──
    ax = axs[2, 1]
    for key, col, lbl in _ACT_STYLES:
        if key not in sims:
            continue
        s = sims[key]
        x_phys = s['active'].x_phys
        yE = s['active'].centre('E')
        peak = np.max(yE)
        if peak > 0:
            ax.plot(x_phys, yE / peak, color=col, linewidth=2.5, label=f'{lbl}')
    for key, col, lbl in _ACT_STYLES:
        if key not in sims or 'som_off' not in sims[key]:
            continue
        so = sims[key]['som_off']
        yE_ref = so.centre('E')
        peak_ref = np.max(yE_ref)
        if peak_ref > 0:
            ax.plot(so.x_phys, yE_ref / peak_ref,
                    color=col, linewidth=1.3, linestyle=':', alpha=0.7,
                    label=f'{lbl} SOM off')
    ax.axhline(1.0, color='grey', linewidth=0.5, alpha=0.4)
    ax.set_xlabel('Stimulus size (diameter)', fontsize=13)
    ax.set_ylabel('Normalised PYR rate', fontsize=13)
    ax.set_title('f.  Centre PYR firing rate (normalised)', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _style_ax(ax)

    # ── Panel G: SI sweep ──
    ax = axs[3, 0]
    n_vals = sweep['n_values']
    ax.plot(n_vals, sweep['SI_active'], color='#0066cc', linewidth=2.5,
            marker='o', markersize=5, label='Active')
    ax.plot(n_vals, sweep['SI_som_off'], color='#006600', linewidth=2.5,
            marker='s', markersize=5, label='SOM off')
    ax.fill_between(n_vals, sweep['SI_som_off'], sweep['SI_active'],
                    alpha=0.15, color='#0066cc', label='SOM contribution')
    ax.axvline(1.0, color='grey', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.axvline(2.0, color='grey', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.text(1.0, ax.get_ylim()[1] if ax.get_ylim()[1] != 0 else 1, 'linear',
            ha='center', va='bottom', fontsize=9, color='grey')
    ax.text(2.0, ax.get_ylim()[1] if ax.get_ylim()[1] != 0 else 1, 'supralinear',
            ha='center', va='bottom', fontsize=9, color='grey')
    ax.set_xlabel(r'$n_S = n_V$', fontsize=13)
    ax.set_ylabel('Suppression Index (PYR)', fontsize=13)
    ax.set_title('g.  SI vs nonlinearity exponent', fontsize=14,
                 fontweight='bold', loc='left')
    ax.legend(fontsize=10, frameon=False)
    _style_ax(ax)

    # ── Panel H: effective W_EE norm ──
    ax = axs[3, 1]
    ax.plot(n_vals, sweep['W_EE_norm'], color='#333333', linewidth=2.5,
            marker='D', markersize=5)
    ax.axvline(1.0, color='grey', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.axvline(2.0, color='grey', linewidth=0.8, linestyle=':', alpha=0.6)
    ax.set_xlabel(r'$n_S = n_V$', fontsize=13)
    ax.set_ylabel(r'$\|W_{EE}^{\mathrm{bal}}\|_F$', fontsize=13)
    ax.set_title('h.  Post-balance E→E weight norm', fontsize=14,
                 fontweight='bold', loc='left')
    _style_ax(ax)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_dimensionality(results, save_path=None, interactive=True):
    """
    4-row figure (PYR, PV, SOM, VIP) comparing 2D vs 3D vs 4D models.
    Firing rates are normalised to the peak of each population's 4D curve.
    results: {"4D": SimResult, "3D": SimResult, "2D": SimResult}
    """
    fig, axs = plt.subplots(4, 1, figsize=(6, 14), sharex=True)

    pops = [("E", "PYR"), ("P", "PV"), ("S", "SOM"), ("V", "VIP")]

    # Per-population color palettes: (4D, 3D, 2D)
    pop_palettes = {
        "E": ("#2277cc", "#7bbcf0", "#0a1a5c"),
        "P": ("#cc2222", "#f0a0a0", "#5c0a0a"),
        "S": ("#228822", "#a0d8a0", "#0a3c0a"),
        "V": ("#ee9922", "#f5cc88", "#aa6600"),
    }

    dim_styles = [
        ("4D", dict(linewidth=3.5, linestyle='-', zorder=1)),
        ("2D", dict(linewidth=1.2, linestyle='-', zorder=2)),
        ("3D", dict(linewidth=2.0, linestyle='--', zorder=3)),
    ]

    for i, (pop_key, pop_name) in enumerate(pops):
        ax = axs[i]
        peaks = [np.max(results[d].centre(pop_key)) for d in ("4D", "3D", "2D")]
        ref_peak = max(peaks)
        if ref_peak < 1e-12:
            ref_peak = 1.0

        col_4d, col_3d, col_2d = pop_palettes[pop_key]
        dim_colors = {"4D": col_4d, "3D": col_3d, "2D": col_2d}

        for dim_key, style in dim_styles:
            sim = results[dim_key]
            yC = sim.centre(pop_key)
            peak = np.max(yC)
            if peak < 1e-12:
                continue
            ax.plot(sim.x_phys, yC / ref_peak, color=dim_colors[dim_key],
                    label=dim_key, **style)

        ax.set_ylabel(f'{pop_name} firing rate', fontsize=15)
        handles, labels = ax.get_legend_handles_labels()
        order = {l: h for h, l in zip(handles, labels)}
        sorted_handles = [order[k] for k in ("4D", "3D", "2D") if k in order]
        ax.legend(handles=sorted_handles, fontsize=11, frameon=False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', which='major', labelsize=12)
        if i < 3:
            ax.tick_params(labelbottom=False)

    axs[0].annotate(r'$n_S = 1$' + '\n' + r'$n_V = 1$',
                     xy=(0.95, 0.95), xycoords='axes fraction',
                     ha='right', va='top', fontsize=13)
    axs[-1].set_xlabel('Stimulus size (diameter)', fontsize=15)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_som_comparison(results, save_path=None, interactive=True):
    """
    3-row × 2-column figure: SOM active vs SOM suppressed.
    Column a: 3D vs 2D (SOM active)
    Column b: 3D; k_S=0 vs 2D (showing balance condition effect)
    results: {"3D": SimResult, "3D_off": SimResult, "2D": SimResult, "n_S": float}
    """
    fig, axs = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

    pops = [("E", "PYR"), ("P", "PV"), ("S", "SOM")]
    light_cols = ['#7bbcf0', '#f0a0a0', '#a0d8a0']
    dark_cols = ['#0a1a5c', '#5c0a0a', '#0a3c0a']

    n_S = results["n_S"]

    # Normalise to max across 3D, 3D_off, 2D for each population
    norm = {}
    for pop_key, _ in pops:
        peaks = [np.max(results[k].centre(pop_key))
                 for k in ("3D", "3D_off", "2D")]
        norm[pop_key] = max(peaks) if max(peaks) > 1e-12 else 1.0

    for i, (pop_key, pop_name) in enumerate(pops):
        nf = norm[pop_key]
        sim_3d = results["3D"]
        sim_2d = results["2D"]
        sim_off = results["3D_off"]

        # ── Column a: SOM active ──
        ax = axs[i, 0]

        ax.plot(sim_3d.x_phys, sim_3d.centre(pop_key) / nf,
                color=light_cols[i], linewidth=3, label='3D', zorder=1)
        peak_2d = np.max(sim_2d.centre(pop_key))
        if peak_2d > 1e-12:
            ax.plot(sim_2d.x_phys, sim_2d.centre(pop_key) / nf,
                    color=dark_cols[i], linewidth=1.5, linestyle='--',
                    label='2D', zorder=2)

        ax.set_ylabel(f'{pop_name} firing rate', fontsize=15)
        ax.legend(fontsize=11, frameon=False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', which='major', labelsize=12)
        if i < 2:
            ax.tick_params(labelbottom=False)

        # ── Column b: SOM suppressed ──
        ax = axs[i, 1]

        if n_S > 1:
            # Nonlinear: compare 3D active vs 3D; k_S=0
            ax.plot(sim_3d.x_phys, sim_3d.centre(pop_key) / nf,
                    color=light_cols[i], linewidth=3,
                    label='3D', zorder=1)
            ax.plot(sim_off.x_phys, sim_off.centre(pop_key) / nf,
                    color=light_cols[i], linewidth=2, linestyle='--',
                    alpha=0.7, label=r'3D; $k_S = 0$', zorder=2)
        else:
            # Linear: compare 3D; k_S=0 vs 2D
            ax.plot(sim_off.x_phys, sim_off.centre(pop_key) / nf,
                    color=light_cols[i], linewidth=3,
                    label=r'3D; $k_S = 0$', zorder=1)
            if peak_2d > 1e-12:
                ax.plot(sim_2d.x_phys, sim_2d.centre(pop_key) / nf,
                        color=dark_cols[i], linewidth=1.5, linestyle='--',
                        label='2D', zorder=2)

        ax.legend(fontsize=11, frameon=False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', which='major', labelsize=12)
        if i < 2:
            ax.tick_params(labelbottom=False)

    axs[0, 0].set_title('SOM active', fontsize=16, fontweight='bold')
    axs[0, 1].set_title('SOM suppressed', fontsize=16, fontweight='bold')
    axs[0, 0].annotate(rf'$n_S = {int(n_S) if n_S == int(n_S) else n_S}$',
                         xy=(0.95, 0.95), xycoords='axes fraction',
                         ha='right', va='top', fontsize=14)
    axs[0, 1].annotate(rf'$n_S = {int(n_S) if n_S == int(n_S) else n_S}$',
                         xy=(0.95, 0.95), xycoords='axes fraction',
                         ha='right', va='top', fontsize=14)

    fig.text(0.01, 0.97, 'a.', fontsize=18, fontweight='bold', va='top')
    fig.text(0.51, 0.97, 'b.', fontsize=18, fontweight='bold', va='top')

    axs[-1, 0].set_xlabel('Stimulus size (diameter)', fontsize=15)
    axs[-1, 1].set_xlabel('Stimulus size (diameter)', fontsize=15)

    plt.tight_layout(rect=[0.02, 0, 1, 0.96])
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_SI_bar(SI_active, SI_som_off, SI_vip_off, save_path=None, interactive=True):
    """Suppression Index bar chart."""
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = [SI_active, SI_som_off, SI_vip_off]
    labels = ['Active', 'SOM off', 'VIP off']
    colors = ['#0066cc', '#006600', 'orange']

    ax.bar(range(3), bars, color=colors, edgecolor='black', width=0.55)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel('Suppression Index (PYR)', fontsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', labelsize=12)
    for i, v in enumerate(bars):
        ax.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=12)
    ax.set_title('SI comparison', fontsize=15)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()
