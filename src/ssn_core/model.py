"""
SSN_core_model.py
=================
Stabilized Supralinear Network (SSN) with four populations (E, PV, SOM, VIP).

Runs:
  1. Baseline size-tuning curves
  2. SOM suppression experiment  (k_S = 0, connectivity preserved)
  3. VIP suppression experiment  (k_V = 0, connectivity preserved)

Generates and saves:
  - baseline_tuning.png          4-panel tuning curves
  - suppression_raw.png          Raw firing rates: active vs suppressed
  - suppression_normalised.png   Normalised curves (Option A / Option B)
  - suppression_SI_bar.png       Suppression Index bar chart
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Stimulus helpers ──────────────────────────────────────────

def circular_distance(center, indices, grid_size):
    distances = np.minimum(
        np.abs(indices - center),
        grid_size - np.abs(indices - center),
    )
    return distances


def classical_stimulus(delta_d, grid_size, c_max, N_input):
    x_values = np.linspace(-grid_size // 2, grid_size // 2, grid_size)
    heav = np.heaviside(x_values + delta_d, 1) * (1 - np.heaviside(x_values - delta_d, 1)) * c_max
    stim_arr = np.zeros((grid_size, N_input))
    center = grid_size // 2
    for i in range(grid_size):
        stim_arr[i, :] = np.roll(heav, i - center)
    return stim_arr


def input_tuning_fn(center, indices, grid_size, sd_input):
    distances = circular_distance(center, indices, grid_size)
    return np.exp(-distances**2 / (2 * sd_input**2))


# ── Configuration ─────────────────────────────────────────────

def default_config():
    """All model parameters in one dict."""
    return dict(
        N_E_base=121, N_P_base=121, N_S_base=11, N_V_base=11,
        N_input_base=121,

        sd_input_base=0.525,
        sd_E_base=4.85,
        sd_S_base=7.0,
        sd_V_base=2.0,

        w_EE_eff=3.51,  w_EP_eff=1.84,
        w_PE_eff=3.35,  w_PP_eff=1.44,

        w_SE=0.4 * 1.25 * 2.235,
        w_VE=0.6 - 0.15 - 0.15 - 0.0535,
        w_SV=(0.6 + 0.4 + 0.9 + 0.2 + 0.03 + 0.075 + 0.02 * 2) * 9 / 4.35,
        w_VS=(0.4 * 2 + 0.5 + 0.25 + 0.15 + 0.7 + 0.75 - 0.55) / 3.2,
        w_ES=0.375 * 1.25 * 25 * 1.5 * 1.7 / 10 * 3.5,
        w_PS=0.375 * 1.25 * 25 * 1.5 * 1.7 / 10 * 3.5,
        w_EV=0, w_PV=0,
        w_SP=0.01 / 2,
        w_VP=0.035,
        w_SS=0, w_VV=0,

        k_E=0.04, k_P=0.04,
        k_S=0.006975,
        k_V=1.3185 * 1.09 / 1.005 / 9 * 1.15,
        n_E=2, n_P=2, n_S=2, n_V=2,

        e_x_E=1 / 20, e_x_P=1 / 15,
        e_x_S=1 / 12, e_x_V=1 / 10,

        trial_length=1000,
        c_max=0.7,
        sizes_phys=np.arange(0, 45, 1),
    )


# ── Kernel construction (vectorised) ─────────────────────────

def _circ_dist_matrix(positions, grid_indices, gl):
    d = np.abs(positions[:, None] - grid_indices[None, :])
    return np.minimum(d, gl - d)


def make_kernels(N_pop, gl, sd, scale_grid):
    idx = np.arange(gl, dtype=float)
    sp = gl / N_pop
    pos = (sp / 2 + np.arange(N_pop) * sp).astype(int).astype(float)
    D = _circ_dist_matrix(pos, idx, gl)
    return np.exp(-D**2 / (2 * sd**2)) / scale_grid


# ── Build connectivity ────────────────────────────────────────

def build_connectivity(cfg, scale_E=1, scale_P=1, scale_S=1, scale_V=1):
    """
    Tuning -> covariance -> normalised weights -> balance condition.
    Returns dict with all weight matrices and metadata.
    """
    scale_grid = max(scale_E, scale_P)

    N_E = cfg['N_E_base'] * scale_E
    N_P = cfg['N_P_base'] * scale_P
    N_S = cfg['N_S_base'] * scale_S
    N_V = cfg['N_V_base'] * scale_V
    N_input = cfg['N_input_base'] * scale_grid
    gl = N_input

    sdi = cfg['sd_input_base'] * scale_grid
    sdE = cfg['sd_E_base'] * scale_grid
    sdS = cfg['sd_S_base'] * scale_grid
    sdV = cfg['sd_V_base'] * scale_grid

    input_tuning = make_kernels(N_input, gl, sdi, scale_grid)
    ff_w_E = make_kernels(N_E, N_input, sdE, scale_grid)
    ff_w_P = make_kernels(N_P, N_input, sdE, scale_grid)
    SOM_tuning = make_kernels(N_S, gl, sdS, scale_grid)
    VIP_tuning = make_kernels(N_V, gl, sdV, scale_grid)

    dd0 = 30 * scale_grid
    stim0 = classical_stimulus(dd0, gl, 1.0, N_input)
    p_input = input_tuning @ stim0.T
    p_E = np.maximum(ff_w_E @ p_input, 0)
    p_P = np.maximum(ff_w_P @ p_input, 0)
    p_S = SOM_tuning @ p_input
    p_V = VIP_tuning @ p_input

    C = np.cov(np.concatenate((p_E, p_P, p_S, p_V), axis=0), rowvar=True)

    sizes = [N_E, N_P, N_S, N_V]
    cu = np.cumsum([0] + sizes)
    C_norm = np.zeros((sum(sizes), sum(sizes)))

    for i in range(4):
        for j in range(4):
            blk = np.maximum(C[cu[i]:cu[i + 1], cu[j]:cu[j + 1]], 0)
            cs = blk.sum(axis=0, keepdims=True)
            cs[cs == 0] = 1
            C_norm[cu[i]:cu[i + 1], cu[j]:cu[j + 1]] = blk / cs

    sm = [scale_E, scale_P, scale_S, scale_V]
    for i in range(4):
        for j in range(4):
            r = sm[i] / sm[j]
            if r != 1.0:
                C_norm[cu[i]:cu[i + 1], cu[j]:cu[j + 1]] *= r

    w = cfg
    EE_ss_eff = w['w_EE_eff'] * C_norm[:N_E, :N_E]
    EP_ss_eff = w['w_EP_eff'] * C_norm[:N_E, N_E:N_E + N_P]
    PE_ss_eff = w['w_PE_eff'] * C_norm[N_E:N_E + N_P, :N_E]
    PP_ss_eff = w['w_PP_eff'] * C_norm[N_E:N_E + N_P, N_E:N_E + N_P]

    ES_ss = w['w_ES'] * C_norm[:N_E, N_E + N_P:N_E + N_P + N_S]
    SE_ss = w['w_SE'] * C_norm[N_E + N_P:N_E + N_P + N_S, :N_E]
    EV_ss = w['w_EV'] * C_norm[:N_E, N_E + N_P + N_S:]
    VE_ss = w['w_VE'] * C_norm[N_E + N_P + N_S:, :N_E]
    PV_ss = w['w_PV'] * C_norm[N_E:N_E + N_P, N_E + N_P + N_S:]
    VP_ss = w['w_VP'] * C_norm[N_E + N_P + N_S:, N_E:N_E + N_P]
    VS_ss = w['w_VS'] * C_norm[N_E + N_P + N_S:, N_E + N_P:N_E + N_P + N_S]
    SV_ss = w['w_SV'] * C_norm[N_E + N_P:N_E + N_P + N_S, N_E + N_P + N_S:]
    SS_ss = w['w_SS'] * C_norm[N_E + N_P:N_E + N_P + N_S, N_E + N_P:N_E + N_P + N_S]
    VV_ss = w['w_VV'] * C_norm[N_E + N_P + N_S:, N_E + N_P + N_S:]
    SP_ss = w['w_SP'] * C_norm[N_E + N_P:N_E + N_P + N_S, N_E:N_E + N_P]
    PS_ss = w['w_PS'] * C_norm[N_E:N_E + N_P, N_E + N_P:N_E + N_P + N_S]

    # Balance condition
    fpS = w['n_S'] * w['k_S']
    fpV = w['n_V'] * w['k_V']
    f_prime_diag = np.block([
        [fpS * np.eye(N_S), np.zeros((N_S, N_V))],
        [np.zeros((N_V, N_S)), fpV * np.eye(N_V)],
    ])
    block_eye = np.block([
        [np.eye(N_S), np.zeros((N_S, N_V))],
        [np.zeros((N_V, N_S)), np.eye(N_V)],
    ])

    w_rr_eff = np.block([[EE_ss_eff, EP_ss_eff], [PE_ss_eff, PP_ss_eff]])
    w_zz = np.block([[-SS_ss, -SV_ss], [-VS_ss, -VV_ss]])
    w_rz = np.block([[-ES_ss, -EV_ss], [-PS_ss, -PV_ss]])
    w_zr = np.block([[SE_ss, -SP_ss], [VE_ss, -VP_ss]])

    w_rr = w_rr_eff - w_rz @ f_prime_diag @ np.linalg.inv(
        block_eye - w_zz @ f_prime_diag
    ) @ w_zr

    EE_ss = w_rr[:N_E, :N_E]
    EP_ss = w_rr[:N_E, N_E:]
    PE_ss = w_rr[N_E:, :N_E]
    PP_ss = w_rr[N_E:, N_E:]

    return dict(
        N_E=N_E, N_P=N_P, N_S=N_S, N_V=N_V,
        N_input=N_input, gl=gl, scale_grid=scale_grid,
        input_tuning=input_tuning, ff_w_E=ff_w_E, ff_w_P=ff_w_P,
        EE_ss=EE_ss, EP_ss=EP_ss, PE_ss=PE_ss, PP_ss=PP_ss,
        ES_ss=ES_ss, SE_ss=SE_ss, EV_ss=EV_ss, VE_ss=VE_ss,
        PV_ss=PV_ss, VP_ss=VP_ss, VS_ss=VS_ss, SV_ss=SV_ss,
        SS_ss=SS_ss, VV_ss=VV_ss, SP_ss=SP_ss, PS_ss=PS_ss,
    )


# ── Simulation ────────────────────────────────────────────────

def run_simulation(cfg, conn, label=''):
    """
    Run SSN dynamics across all stimulus sizes.
    Returns (x_phys, y_E_trial, y_P_trial, y_S_trial, y_V_trial)
    where each y_X_trial has shape (N_sizes, N_X).
    """
    N_E, N_P = conn['N_E'], conn['N_P']
    N_S, N_V = conn['N_S'], conn['N_V']
    gl = conn['gl']

    EE_ss, EP_ss = conn['EE_ss'], conn['EP_ss']
    PE_ss, PP_ss = conn['PE_ss'], conn['PP_ss']
    ES_ss, SE_ss = conn['ES_ss'], conn['SE_ss']
    EV_ss, VE_ss = conn['EV_ss'], conn['VE_ss']
    PV_ss, VP_ss = conn['PV_ss'], conn['VP_ss']
    VS_ss, SV_ss = conn['VS_ss'], conn['SV_ss']
    SS_ss, VV_ss = conn['SS_ss'], conn['VV_ss']
    SP_ss, PS_ss = conn['SP_ss'], conn['PS_ss']
    input_tuning = conn['input_tuning']
    ff_w_E, ff_w_P = conn['ff_w_E'], conn['ff_w_P']

    e_x_E, e_x_P = cfg['e_x_E'], cfg['e_x_P']
    e_x_S, e_x_V = cfg['e_x_S'], cfg['e_x_V']
    k_E, k_P = cfg['k_E'], cfg['k_P']
    k_S, k_V = cfg['k_S'], cfg['k_V']
    n_E, n_P = cfg['n_E'], cfg['n_P']
    n_S, n_V = cfg['n_S'], cfg['n_V']
    trial_length = cfg['trial_length']
    c_max = cfg['c_max']

    sizes_phys = cfg['sizes_phys']
    sizes_grid = (sizes_phys * conn['scale_grid']).astype(int)
    N_sizes = len(sizes_grid)
    count = N_sizes * trial_length

    y_E_trial = np.zeros((N_sizes, N_E))
    y_P_trial = np.zeros((N_sizes, N_P))
    y_S_trial = np.zeros((N_sizes, N_S))
    y_V_trial = np.zeros((N_sizes, N_V))

    x_E = np.zeros(N_E); x_P = np.zeros(N_P)
    x_S = np.zeros(N_S); x_V = np.zeros(N_V)
    y_E = np.zeros(N_E); y_P = np.zeros(N_P)
    y_S = np.zeros(N_S); y_V = np.zeros(N_V)
    trial_t = 0; trial_id = 0

    xv = np.linspace(-gl // 2, gl // 2, gl)

    for t in tqdm(range(count), desc=label, leave=False):
        if t == trial_t:
            delta_d = sizes_grid[trial_id]
            x_E[:] = 0; x_P[:] = 0; x_S[:] = 0; x_V[:] = 0
            y_E[:] = 0; y_P[:] = 0; y_S[:] = 0; y_V[:] = 0

            stim = (np.heaviside(xv + delta_d, 1)
                    * (1 - np.heaviside(xv - delta_d, 1)) * c_max)
            y_input = input_tuning @ stim
            x_in_E = (ff_w_E @ y_input).ravel()
            x_in_P = (ff_w_P @ y_input).ravel()
            x_in_S = np.zeros(N_S)
            x_in_V = np.zeros(N_V)

            trial_t += trial_length
            trial_id += 1

        x_E += e_x_E * (-x_E + EE_ss @ y_E - EP_ss @ y_P - ES_ss @ y_S - EV_ss @ y_V + x_in_E)
        y_E = k_E * np.maximum(x_E, 0) ** n_E

        x_P += e_x_P * (-x_P + PE_ss @ y_E - PP_ss @ y_P - PS_ss @ y_S - PV_ss @ y_V + x_in_P)
        y_P = k_P * np.maximum(x_P, 0) ** n_P

        x_S += e_x_S * (-x_S + SE_ss @ y_E - SP_ss @ y_P - SS_ss @ y_S - SV_ss @ y_V + x_in_S)
        y_S = k_S * np.maximum(x_S, 0) ** n_S

        x_V += e_x_V * (-x_V + VE_ss @ y_E - VP_ss @ y_P - VS_ss @ y_S - VV_ss @ y_V + x_in_V)
        y_V = k_V * np.maximum(x_V, 0) ** n_V

        if t == trial_t - 1:
            y_E_trial[trial_id - 1] = y_E
            y_P_trial[trial_id - 1] = y_P
            y_S_trial[trial_id - 1] = y_S
            y_V_trial[trial_id - 1] = y_V

    x_phys = sizes_phys * 2
    return x_phys, y_E_trial, y_P_trial, y_S_trial, y_V_trial


def run_config(scale_E=1, scale_P=1, scale_S=1, scale_V=1, cfg=None, label=''):
    """Build connectivity + simulate. Returns centre-neuron tuning curves."""
    if cfg is None:
        cfg = default_config()
    conn = build_connectivity(cfg, scale_E, scale_P, scale_S, scale_V)
    x_phys, yEt, yPt, ySt, yVt = run_simulation(cfg, conn, label=label)
    NE, NP, NS, NV = conn['N_E'], conn['N_P'], conn['N_S'], conn['N_V']
    return x_phys, yEt[:, NE // 2], yPt[:, NP // 2], ySt[:, NS // 2], yVt[:, NV // 2]


# ── Suppression Index ─────────────────────────────────────────

def compute_SI(yE):
    peak = np.max(yE)
    return 1 - yE[-1] / peak if peak > 0 else 0.0


# ── Suppression experiment ────────────────────────────────────

def run_suppression_experiment(cfg):
    """
    Build connectivity once (all populations active), then run dynamics
    three times: active, k_S=0, k_V=0.
    """
    conn = build_connectivity(cfg, 1, 1, 1, 1)
    NE, NP, NS, NV = conn['N_E'], conn['N_P'], conn['N_S'], conn['N_V']
    ctr = lambda N: N // 2

    results = {}
    for label, k_S_mult, k_V_mult in [('active', 1, 1),
                                       ('SOM_off', 0, 1),
                                       ('VIP_off', 1, 0)]:
        cfg_run = cfg.copy()
        cfg_run['k_S'] = cfg['k_S'] * k_S_mult
        cfg_run['k_V'] = cfg['k_V'] * k_V_mult
        xp, yEt, yPt, ySt, yVt = run_simulation(cfg_run, conn, label=label)
        results[label] = dict(
            x=xp,
            yE=yEt[:, ctr(NE)], yP=yPt[:, ctr(NP)],
            yS=ySt[:, ctr(NS)], yV=yVt[:, ctr(NV)],
        )
    return results


# ── Plotting ──────────────────────────────────────────────────

POP_KEYS = ['yE', 'yP', 'yS', 'yV']
POP_LABELS = ['PYR', 'PV', 'SOM', 'VIP']
POP_COLORS = ['#0066cc', '#cc0000', '#006600', 'orange']


def plot_baseline(x_phys, yE, yP, yS, yV, cfg, save_path=None):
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
    plt.show()


def plot_suppression_raw(res, cfg, save_path=None):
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
    plt.show()


def plot_suppression_normalised(res, save_path=None, option='A'):
    """
    Normalised firing rates, 4x2 grid.
    option='A': each curve normalised to its own peak (shape change only).
    option='B': both normalised to the active peak (gain + shape change).
    """
    conditions = [('SOM_off', 'SOM suppressed'), ('VIP_off', 'VIP suppressed')]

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
                ax.legend(fontsize=10, frameon=False)

        axs[3, col].set_xlabel('Stimulus size (diameter)', fontsize=14)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()


def plot_SI_bar(SI_active, SI_som_off, SI_vip_off, save_path=None):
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
    plt.show()


# ── Main ──────────────────────────────────────────────────────

def main():
    import os
    cfg = default_config()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
    os.makedirs(out_dir, exist_ok=True)

    # 1. Baseline
    print('Running baseline simulation ...')
    x_phys, yE, yP, yS, yV = run_config(cfg=cfg, label='Baseline')
    SI_base = compute_SI(yE)
    print(f'  Baseline SI = {SI_base:.4f}')
    plot_baseline(x_phys, yE, yP, yS, yV, cfg,
                  save_path=os.path.join(out_dir, 'baseline_tuning.png'))

    # 2. Suppression experiment
    print('\nRunning suppression experiment ...')
    res = run_suppression_experiment(cfg)

    SI_active = compute_SI(res['active']['yE'])
    SI_som_off = compute_SI(res['SOM_off']['yE'])
    SI_vip_off = compute_SI(res['VIP_off']['yE'])

    print('\n' + '=' * 50)
    print('Suppression Index (PYR)')
    print('=' * 50)
    print(f'  Active (all ON):   SI = {SI_active:.4f}')
    print(f'  SOM suppressed:    SI = {SI_som_off:.4f}'
          f'   (Δ = {SI_som_off - SI_active:+.4f})'
          f'   Reduction: {(SI_active - SI_som_off) / SI_active:.4f}')
    print(f'  VIP suppressed:    SI = {SI_vip_off:.4f}'
          f'   (Δ = {SI_vip_off - SI_active:+.4f})'
          f'   Reduction: {(SI_active - SI_vip_off) / SI_active:.4f}')

    # 3. Plots
    plot_suppression_raw(res, cfg,
                         save_path=os.path.join(out_dir, 'suppression_raw.png'))
    plot_suppression_normalised(res, option='A',
                                save_path=os.path.join(out_dir, 'suppression_normalised.png'))
    plot_SI_bar(SI_active, SI_som_off, SI_vip_off,
                save_path=os.path.join(out_dir, 'suppression_SI_bar.png'))

    print(f'\nFigures saved to {out_dir}/')


if __name__ == '__main__':
    main()
    