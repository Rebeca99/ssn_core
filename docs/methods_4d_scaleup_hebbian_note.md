# 4D scaleup: departure from Hebbian connectivity (Methods / Results note)

This note clarifies, for the thesis, that the **4D scaleup** model departs from the
strictly Hebbian-constructed connectivity used in the **2D scaleup**, while still
satisfying Dale's law. It is written so the relevant points can be lifted directly
into the Methods and Results sections.

Notation: $C_{ab}$ is the response covariance between populations $a$ and $b$;
$g_{ab}$ is a scalar gain; $F'Z$ is the linearized gain of the SOM/VIP loop at the
chosen operating point.

---

## Methods

### M1 — 2D baseline is genuinely Hebbian

In the 2D scaleup, every recurrent block is a scaled response covariance,

$$
W_{ab} = g_{ab}\, C_{ab},
$$

with a single Dale sign per presynaptic population. Such a matrix is the fixed
point of a Hebbian learning rule, so the 2D connectivity is interpretable as
learned from the statistics of the inputs.

### M2 — 4D construction uses an equivalence (Schur) reduction

To include SOM and VIP while keeping the effective E/PV dynamics tractable, the
SOM–VIP loop is **linearized at a fixed operating point** ($x_S = x_V = 1$) and
folded into the excitatory recurrence via the equivalence (Schur-complement)
condition:

$$
W_{EE}^{\text{eff}} = \underbrace{g_{EE}\,C_{EE}}_{W_{EE}} + \underbrace{(\text{folded SOM/VIP feedback})}_{\propto\, F'Z},
\qquad
W_{PE}^{\text{eff}} = \underbrace{g_{PE}\,C_{PE}}_{W_{PE}} + \underbrace{(\text{folded SOM/VIP feedback})}_{\propto\, F'Z}.
$$

### M3 — This departs from Hebbian

The folded term is built from products and inverses of covariance blocks scaled by
the linearized gain $F'Z$. It is **not** a response covariance and cannot be written
in the Hebbian form $g_{ab}\,C_{ab}$ (a scalar gain times a covariance block).
Therefore the corrected weights

$$
W_{EE}^{\text{eff}},\; W_{PE}^{\text{eff}}
$$

are **effective (equivalence-derived) weights, not Hebbian-learned**. The terms
"learned" / "Hebbian" are reserved for the 2D model and for the feedforward and
off-diagonal blocks.

### M4 — Validity regime

The fold uses a single-point linearization, so the effective weights are accurate
only near $x_S = x_V = 1$. The simulation itself still runs the full supralinear
nonlinearity; only the *construction* of the effective weights is linearized.

---

## Results

### R1 — Dale's law is preserved

Across the parameter set used, the additive correction did not flip the sign of any
entry of $W_{EE}^{\text{eff}}$ or $W_{PE}^{\text{eff}}$ (verified numerically); each
block retains its presynaptic Dale sign. This is an empirical check for these
parameters, not a general guarantee.

### R2 — Function is retained

Despite the non-Hebbian recurrence, the 4D model reproduces the target response
properties (e.g. surround suppression / size tuning). The equivalence reduction
therefore preserves function while changing the *interpretation* of the recurrent
weights.

### R3 — Scope of claims

Connectivity-as-learned-from-statistics holds cleanly for the 2D model and for the
4D feedforward / off-diagonal blocks. The 4D corrected E–E and P–E recurrence is
presented as a **derived equivalent circuit**, not as learned connectivity.

### R4 — One-line summary

> Unlike the 2D scaleup, whose recurrent weights are scaled response covariances and
> hence Hebbian, the 4D scaleup obtains its effective excitatory recurrence by
> folding a linearized SOM–VIP loop into $W_{EE}$ and $W_{PE}$; this preserves
> Dale's law but makes the corrected weights an effective equivalent circuit rather
> than Hebbian-learned connectivity.
