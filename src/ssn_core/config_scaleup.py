"""
Model configuration with parameters lifted from the ssn_scaleup project.

Mirrors `configs/model/default_scaleup.yaml` and provides a Python factory
`default_scaleup_config()` for direct (non-Hydra) Python use (notebooks,
explorers, debugging).

Keep this file in sync with `configs/model/default_scaleup.yaml`.
"""

import numpy as np

from ssn_core.config import Config, PopParams


def _default_pop_scaleup() -> dict[str, PopParams]:
    """Population dynamics from scaleup POP_PARAMS (run_size_tuning_big_patch.py)."""
    return {
        "E": PopParams(k=0.04,   n=2.0, eps=1 / 20),
        "P": PopParams(k=0.04,   n=2.0, eps=1 / 15),
        "S": PopParams(k=0.1835, n=2.0, eps=1 / 12),
        "V": PopParams(k=0.2,    n=2.0, eps=1 / 10),
    }


def default_scaleup_config() -> Config:
    """
    Return a Config populated with the scaleup-tuned parameters.

    Differences vs `default_config()` from `config.py`:
      - sd_E/S/V_base lifted from scaleup Gabor sigmas (σ_E=2.1, σ_S=7.0, σ_V=2.1)
      - All connectivity weights set to scaleup resolved values
      - k_S, k_V increased (scaleup tuning); k_E, k_P unchanged
      - trial_length 500 (scaleup) instead of 1000
      - c_max 1.0 (scaleup STIM_CONTRAST) instead of 0.7
      - sizes_phys extended to 0..50 instead of 0..45
    """
    return Config(
        # Population sizes (kept at ssn_core defaults; no scaleup analogue)
        N_E_base=121,
        N_P_base=121,
        N_S_base=11,
        N_V_base=11,
        N_input_base=121,

        # Input filter + RF tuning widths (sd_E/S/V from scaleup Gabor sigmas)
        sd_input_base=0.525,
        sd_E_base=2.1,
        sd_S_base=7.0,
        sd_V_base=2.1,

        # Connectivity weights (resolved arithmetic from scaleup)
        w_EE_eff=3.51,
        w_EP_eff=1.84,
        w_PE_eff=3.35,
        w_PP_eff=1.44,
        w_SE=0.7975,
        w_VE=0.9426622103111049,
        w_SV=0.2905688671875001,
        w_VS=1.4615878378378377,
        w_ES=5.846666666666667,
        w_PS=4.694444444444444,
        w_EV=0.0,
        w_PV=0.0,
        w_SP=0.0,
        w_VP=0.0,
        w_SS=0.0,
        w_VV=0.0,

        pop=_default_pop_scaleup(),
        trial_length=500,
        c_max=1.0,
        stim_train_sd=30,
        som_bias_transition=17.0,
        som_bias_steepness=0.3,
        sizes_phys=np.arange(0, 50, 1),
    )
