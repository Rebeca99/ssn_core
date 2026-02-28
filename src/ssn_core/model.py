"""
Stabilized Supralinear Network (SSN) with four populations (E, PV, SOM, VIP).
"""

from dataclasses import replace
from typing import Optional

import numpy as np
from tqdm import tqdm

from ssn_core.config import Config, default_config
from ssn_core.types import Conn, POPS, SimResult

# ── Stimulus helpers ──────────────────────────────────────────


def circular_distance(center, indices, grid_size):
    distances = np.minimum(
        np.abs(indices - center),
        grid_size - np.abs(indices - center),
    )
    return distances


def classical_stimulus(delta_d, grid_size, c_max, N_input):
    x_values = np.linspace(-grid_size // 2, grid_size // 2, grid_size)
    heav = (
        np.heaviside(x_values + delta_d, 1)
        * (1 - np.heaviside(x_values - delta_d, 1))
        * c_max
    )
    stim_arr = np.zeros((grid_size, N_input))
    center = grid_size // 2
    for i in range(grid_size):
        stim_arr[i, :] = np.roll(heav, i - center)
    return stim_arr


def input_tuning_fn(center, indices, grid_size, sd_input):
    distances = circular_distance(center, indices, grid_size)
    return np.exp(-distances**2 / (2 * sd_input**2))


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

# 4x4 weight scalar matrix: (source, target) -> scale. Signs for recurrent
# inhibitory connections (E,P excite; S,V inhibit) applied when building W.
W_SCALARS = {
    ("E", "E"): "w_EE_eff",
    ("E", "P"): "w_EP_eff",
    ("P", "E"): "w_PE_eff",
    ("P", "P"): "w_PP_eff",
    ("E", "S"): "w_ES",
    ("S", "E"): "w_SE",
    ("E", "V"): "w_EV",
    ("V", "E"): "w_VE",
    ("P", "S"): "w_PS",
    ("S", "P"): "w_SP",
    ("P", "V"): "w_PV",
    ("V", "P"): "w_VP",
    ("S", "S"): "w_SS",
    ("S", "V"): "w_SV",
    ("V", "S"): "w_VS",
    ("V", "V"): "w_VV",
}


def build_connectivity(
    cfg: Config,
    scale_E: float = 1,
    scale_P: float = 1,
    scale_S: float = 1,
    scale_V: float = 1,
) -> Conn:
    """
    Tuning -> covariance -> normalised weights -> balance condition.
    Returns Conn with stacked weight matrix W for batched simulation.
    """
    scale_grid = max(scale_E, scale_P)
    sizes = {
        "E": int(cfg.N_E_base * scale_E),
        "P": int(cfg.N_P_base * scale_P),
        "S": int(cfg.N_S_base * scale_S),
        "V": int(cfg.N_V_base * scale_V),
    }
    N_E, N_P, N_S, N_V = sizes["E"], sizes["P"], sizes["S"], sizes["V"]
    N_input = int(cfg.N_input_base * scale_grid)
    gl = N_input

    cu = np.cumsum([0, N_E, N_P, N_S, N_V])
    sl = {
        "E": slice(cu[0], cu[1]),
        "P": slice(cu[1], cu[2]),
        "S": slice(cu[2], cu[3]),
        "V": slice(cu[3], cu[4]),
    }

    sdi = cfg.sd_input_base * scale_grid
    sd = {
        "E": cfg.sd_E_base * scale_grid,
        "P": cfg.sd_E_base * scale_grid,
        "S": cfg.sd_S_base * scale_grid,
        "V": cfg.sd_V_base * scale_grid,
    }

    input_tuning = make_kernels(N_input, gl, sdi, scale_grid)
    ff_w_E = make_kernels(N_E, N_input, sd["E"], scale_grid)
    ff_w_P = make_kernels(N_P, N_input, sd["P"], scale_grid)
    SOM_tuning = make_kernels(N_S, gl, sd["S"], scale_grid)
    VIP_tuning = make_kernels(N_V, gl, sd["V"], scale_grid)

    dd0 = cfg.stim_train_sd * scale_grid
    stim0 = classical_stimulus(dd0, gl, 1.0, N_input)
    p_input = input_tuning @ stim0.T
    p_E = np.maximum(ff_w_E @ p_input, 0)
    p_P = np.maximum(ff_w_P @ p_input, 0)
    p_S = SOM_tuning @ p_input
    p_V = VIP_tuning @ p_input

    C = np.cov(np.concatenate((p_E, p_P, p_S, p_V), axis=0), rowvar=True)

    C_norm = np.zeros((sum(sizes.values()), sum(sizes.values())))
    for i, si in enumerate(POPS):
        for j, sj in enumerate(POPS):
            blk = np.maximum(C[sl[si], sl[sj]], 0)
            cs = blk.sum(axis=0, keepdims=True)
            cs[cs == 0] = 1
            C_norm[sl[si], sl[sj]] = blk / cs

    sm = [scale_E, scale_P, scale_S, scale_V]
    for i, si in enumerate(POPS):
        for j, sj in enumerate(POPS):
            r = sm[i] / sm[j]
            if r != 1.0:
                C_norm[sl[si], sl[sj]] *= r

    # Data-driven: build W_raw from C_norm and cfg scalars
    W_raw = np.zeros((sum(sizes.values()), sum(sizes.values())))
    for (src, tgt), key in W_SCALARS.items():
        scale = getattr(cfg, key)
        W_raw[sl[src], sl[tgt]] = scale * C_norm[sl[src], sl[tgt]]

    # Balance condition: E,P effective weights via S,V fixed-point
    EE_ss_eff = W_raw[sl["E"], sl["E"]]
    EP_ss_eff = W_raw[sl["E"], sl["P"]]
    PE_ss_eff = W_raw[sl["P"], sl["E"]]
    PP_ss_eff = W_raw[sl["P"], sl["P"]]

    ES_ss = W_raw[sl["E"], sl["S"]]
    SE_ss = W_raw[sl["S"], sl["E"]]
    EV_ss = W_raw[sl["E"], sl["V"]]
    VE_ss = W_raw[sl["V"], sl["E"]]
    PS_ss = W_raw[sl["P"], sl["S"]]
    SP_ss = W_raw[sl["S"], sl["P"]]
    PV_ss = W_raw[sl["P"], sl["V"]]
    VP_ss = W_raw[sl["V"], sl["P"]]
    SS_ss = W_raw[sl["S"], sl["S"]]
    SV_ss = W_raw[sl["S"], sl["V"]]
    VS_ss = W_raw[sl["V"], sl["S"]]
    VV_ss = W_raw[sl["V"], sl["V"]]

    fpS = cfg.pop["S"].n * cfg.pop["S"].k
    fpV = cfg.pop["V"].n * cfg.pop["V"].k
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

    W = np.block([
        [EE_ss, -EP_ss, -ES_ss, -EV_ss],
        [PE_ss, -PP_ss, -PS_ss, -PV_ss],
        [SE_ss, -SP_ss, -SS_ss, -SV_ss],
        [VE_ss, -VP_ss, -VS_ss, -VV_ss],
    ])

    return Conn(
        N_E=N_E,
        N_P=N_P,
        N_S=N_S,
        N_V=N_V,
        N_input=N_input,
        gl=gl,
        scale_grid=scale_grid,
        input_tuning=input_tuning,
        ff_w_E=ff_w_E,
        ff_w_P=ff_w_P,
        W=W,
    )


# ── Simulation ────────────────────────────────────────────────


def run_simulation(
    cfg: Config,
    conn: Conn,
    label: str = "",
) -> SimResult:
    """
    Run SSN dynamics across all stimulus sizes (batched).
    Returns SimResult with x_phys and rates dict.
    """
    sizes = conn.sizes
    N_E, N_P, N_S, N_V = sizes["E"], sizes["P"], sizes["S"], sizes["V"]
    N_total = conn.N_total
    gl = conn.gl
    trial_length = cfg.trial_length
    c_max = cfg.c_max

    sizes_phys = cfg.sizes_phys
    sizes_grid = (sizes_phys * conn.scale_grid).astype(int)
    N_sizes = len(sizes_grid)

    xv = np.linspace(-gl // 2, gl // 2, gl)

    xv_bc = xv[:, None]
    sz_bc = sizes_grid[None, :]
    all_stim = (
        np.heaviside(xv_bc + sz_bc, 1)
        * (1 - np.heaviside(xv_bc - sz_bc, 1))
        * c_max
    )

    y_input = conn.input_tuning @ all_stim
    X_in_E = np.maximum(conn.ff_w_E @ y_input, 0)
    X_in_P = np.maximum(conn.ff_w_P @ y_input, 0)
    X_in = np.vstack([
        X_in_E,
        X_in_P,
        np.zeros((N_S, N_sizes)),
        np.zeros((N_V, N_sizes)),
    ])

    eps = np.concatenate([np.full(sizes[p], cfg.pop[p].eps) for p in POPS])
    k_vec = np.concatenate([np.full(sizes[p], cfg.pop[p].k) for p in POPS])
    n_vec = np.concatenate([np.full(sizes[p], cfg.pop[p].n) for p in POPS])

    X = np.zeros((N_total, N_sizes))
    Y = np.zeros((N_total, N_sizes))

    eps_bc = eps[:, None]
    k_bc = k_vec[:, None]
    n_bc = n_vec[:, None]

    for t in tqdm(range(trial_length), desc=label, leave=False):
        dX = eps_bc * (-X + conn.W @ Y + X_in)
        X = X + dX
        Y = k_bc * np.maximum(X, 0) ** n_bc

    cu = np.cumsum([0, N_E, N_P, N_S, N_V])
    rates = {
        "E": Y[cu[0] : cu[1]].T,
        "P": Y[cu[1] : cu[2]].T,
        "S": Y[cu[2] : cu[3]].T,
        "V": Y[cu[3] : cu[4]].T,
    }

    return SimResult(x_phys=sizes_phys * 2, rates=rates)


def run_config(
    scale_E: float = 1,
    scale_P: float = 1,
    scale_S: float = 1,
    scale_V: float = 1,
    cfg: Optional[Config] = None,
    label: str = "",
) -> SimResult:
    """Build connectivity + simulate. Returns SimResult with centre-neuron curves."""
    if cfg is None:
        cfg = default_config()
    conn = build_connectivity(cfg, scale_E, scale_P, scale_S, scale_V)
    return run_simulation(cfg, conn, label=label)


# ── Suppression Index ─────────────────────────────────────────


def compute_SI(yE: np.ndarray) -> float:
    peak = np.max(yE)
    return 1 - yE[-1] / peak if peak > 0 else 0.0


# ── Suppression experiment ────────────────────────────────────


def run_suppression_experiment(cfg: Config) -> dict[str, dict]:
    """
    Build connectivity once (all populations active), then run dynamics
    three times: active, k_S=0, k_V=0.
    Returns dict[label -> plot_dict] for compatibility with plotting.
    """
    conn = build_connectivity(cfg, 1, 1, 1, 1)

    results = {}
    for label, k_S_mult, k_V_mult in [
        ("active", 1, 1),
        ("SOM_off", 0, 1),
        ("VIP_off", 1, 0),
    ]:
        new_pop = dict(cfg.pop)
        new_pop["S"] = replace(cfg.pop["S"], k=cfg.pop["S"].k * k_S_mult)
        new_pop["V"] = replace(cfg.pop["V"], k=cfg.pop["V"].k * k_V_mult)
        cfg_run = replace(cfg, pop=new_pop)
        sim = run_simulation(cfg_run, conn, label=label)
        results[label] = sim.to_plot_dict()
    return results
