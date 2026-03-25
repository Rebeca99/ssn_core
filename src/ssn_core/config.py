"""
Model configuration and parameters.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PopParams:
    """Per-population dynamics: gain k, exponent n, time constant eps."""

    k: float
    n: float
    eps: float


def _default_pop() -> dict[str, PopParams]:
    return {
        "E": PopParams(k=0.04, n=2.0, eps=1 / 20),
        "P": PopParams(k=0.04, n=2.0, eps=1 / 15),
        "S": PopParams(
            # k=0.006975,
            k=0.008,
            n=2.0,
            eps=1 / 12,
        ),
        "V": PopParams(
            # k=1.3185 * 1.09 / 1.005 / 9 * 1.15,
            k=0.183,
            n=2.0,
            eps=1 / 10,
        ),
    }


@dataclass(frozen=True)
class Config:
    """Model parameters. Call Config() for defaults."""

    N_E_base: int = 121
    N_P_base: int = 121
    N_S_base: int = 11
    N_V_base: int = 11
    N_input_base: int = 121
    sd_input_base: float = 0.525
    sd_E_base: float = 4.85
    # sd_S_base: float = 7.0
    sd_S_base: float = 6.75
    sd_V_base: float = 2.0
    w_EE_eff: float = 3.51
    w_EP_eff: float = 1.84
    w_PE_eff: float = 3.35
    w_PP_eff: float = 1.44
    w_SE: float = 1.1175
    # w_VE: float = 0.6 - 0.15 - 0.15 - 0.0535
    w_VE: float = 0.085
    # w_SV: float = (0.6 + 0.4 + 0.9 + 0.2 + 0.03 + 0.075 + 0.02 * 2) * 9 / 4.35
    w_SV: float = 14.0
    # w_VS: float = (0.4 * 2 + 0.5 + 0.25 + 0.15 + 0.7 + 0.75 - 0.55) / 3.2
    w_VS: float = 0.15
    # w_ES: float = 0.375 * 1.25 * 25 * 1.5 * 1.7 / 10 * 3.5
    w_ES: float = 3.0
    # w_PS: float = 0.375 * 1.25 * 25 * 1.5 * 1.7 / 10 * 3.5
    w_PS: float = 3.0
    w_EV: float = 0.0
    w_PV: float = 0.0
    # w_SP: float = 0.01 / 2
    w_SP: float = 0.0
    # w_VP: float = 0.035
    w_VP: float = 0.0
    w_SS: float = 0.0
    w_VV: float = 0.0
    pop: dict[str, PopParams] = field(default_factory=_default_pop)
    trial_length: int = 1000
    c_max: float = 0.7
    stim_train_sd: float = 30
    som_bias_transition: float = 17.0
    som_bias_steepness: float = 0.3
    sizes_phys: np.ndarray = None

    def __post_init__(self):
        if self.sizes_phys is None:
            object.__setattr__(self, "sizes_phys", np.arange(0, 45, 1))

    def __getitem__(self, key: str):
        if key.startswith("n_") and key[2:] in self.pop:
            return self.pop[key[2:]].n
        if key.startswith("k_") and key[2:] in self.pop:
            return self.pop[key[2:]].k
        if key.startswith("e_x_") and key[4:] in self.pop:
            return self.pop[key[4:]].eps
        return getattr(self, key)


def default_config() -> Config:
    """Default model parameters (alias for Config())."""
    return Config()
