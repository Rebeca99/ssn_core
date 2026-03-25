"""
Data types for the SSN model.
"""

from dataclasses import dataclass

import numpy as np

POPS = ("E", "P", "S", "V")


@dataclass
class Conn:
    """Connectivity and weight matrices."""

    N_E: int
    N_P: int
    N_S: int
    N_V: int
    N_input: int
    gl: int
    scale_grid: float
    input_tuning: np.ndarray
    ff_w_E: np.ndarray
    ff_w_P: np.ndarray
    W: np.ndarray

    def __getitem__(self, key: str):
        return getattr(self, key)

    @property
    def N_total(self) -> int:
        return self.N_E + self.N_P + self.N_S + self.N_V

    @property
    def sizes(self) -> dict[str, int]:
        return {"E": self.N_E, "P": self.N_P, "S": self.N_S, "V": self.N_V}


@dataclass
class SimResult:
    """Simulation output: x_phys, per-population firing rates, and membrane potentials."""

    x_phys: np.ndarray
    rates: dict[str, np.ndarray]  # pop -> (N_sizes, N_pop)
    membrane: dict[str, np.ndarray] = None  # pop -> (N_sizes, N_pop), optional

    def centre(self, pop: str) -> np.ndarray:
        """Centre-neuron tuning curve for population."""
        r = self.rates[pop]
        return r[:, r.shape[1] // 2]

    def centre_membrane(self, pop: str) -> np.ndarray:
        """Centre-neuron membrane potential for population."""
        if self.membrane is None:
            raise ValueError("Membrane potentials not recorded")
        m = self.membrane[pop]
        return m[:, m.shape[1] // 2]

    def to_plot_dict(self) -> dict[str, np.ndarray]:
        """Dict compatible with plot_suppression_raw / plot_suppression_normalised."""
        return {
            "x": self.x_phys,
            "yE": self.centre("E"),
            "yP": self.centre("P"),
            "yS": self.centre("S"),
            "yV": self.centre("V"),
        }
