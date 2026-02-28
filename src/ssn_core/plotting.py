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


def plot_suppression_raw(res, cfg, save_path=None, interactive=True):
    """Raw firing rates: active vs suppressed, 4x2 grid."""
    conditions = [('SOM_off', 'SOM suppressed'), ('VIP_off', 'VIP suppressed')]
    panel_letters = ['a.', 'b.']
    n_S_val, n_V_val = cfg['n_S'], cfg['n_V']

    fig, axs = plt.subplots(4, 2, figsize=(14, 14), sharex=True)

    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]['x']
        for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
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
                ax.text(0.97, 0.97, f'$n_S$ = {n_S_val}\n$n_V$ = {n_V_val}',
                        transform=ax.transAxes, fontsize=12, va='top', ha='right')
                ax.legend(fontsize=10, frameon=False, loc='lower right')

        axs[3, col].set_xlabel('Stimulus size (diameter)', fontsize=14)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    if interactive:
        plt.show()
    plt.close()


def plot_suppression_normalised(res, save_path=None, option='A', interactive=True):
    """
    Normalised firing rates, 4x2 grid.
    option='A': each curve normalised to its own peak (shape change only).
    option='B': both normalised to the active peak (gain + shape change).
    """
    conditions = [('SOM_off', 'SOM suppressed'), ('VIP_off', 'VIP suppressed')]
    panel_letters = ['a.', 'b.']

    fig, axs = plt.subplots(4, 2, figsize=(14, 14), sharex=True)

    for col, (cond_key, cond_title) in enumerate(conditions):
        x = res[cond_key]['x']
        for row, (pk, plbl, pcol) in enumerate(zip(POP_KEYS, POP_LABELS, POP_COLORS)):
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

        axs[3, col].set_xlabel('Stimulus size (diameter)', fontsize=14)

    plt.tight_layout()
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
