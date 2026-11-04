# 4-Population SSN (`4d_hebbian`): exactly what the implementation does

This note states precisely, step by step, what the `4d_hebbian` code does — the
construction, the learning rule, and the simulation — so it can be checked and
discussed. Notation follows the technical note: Reference block
$R=\{E,P\}$, Latent block $Z=\{S,V\}$; $C_+$ is the (rectified, normalised)
$E$–$E$ stimulus covariance used as the structural target.

The pipeline has **three separate stages**, run in this order:

1. **Learn** the interneuron kernel $H$ (a non-negative factor of $C_+$).
2. **Build** the static weight matrix $W$ from $H$ and the covariance blocks.
3. **Simulate** the 4-population SSN with $W$ held fixed.

Learning happens only in stage 1. In stages 2–3 nothing is learned; $W$ is frozen.

---

## Stage 1 — Learn the interneuron kernel $H$

### Target

We want a single matrix $H$ that is

- **non-negative** ($H \ge 0$, so Dale's law holds), and
- a **square-root factor** of the structural covariance:
$$
H H^{\mathsf T} \;\approx\; C_+ .
$$

The square root is needed because each interneuron pathway is one *leg* of a
two-leg loop ($R\to Z\to R$); two legs multiply, so each must carry $\sqrt{C_+}$
for the loop to reproduce the direct Hebbian term $C_+$ (see Stage 2).

### The learning rule actually used (additive wake/sleep, network-plausible)

$H$ is the steady state of an additive competitive-Hebbian rule with a
stimulus-driven *wake* phase and a noise-driven *sleep* phase:

$$
\Delta H \;\propto\; \underbrace{C_+ H}_{\text{wake: Hebbian potentiation}}
\;-\; \underbrace{H H^{\mathsf T} H}_{\text{sleep: anti-Hebbian unlearning}},
\qquad H \leftarrow \max(H + \eta\,\Delta H,\; 0).
$$

This is $\Delta H \propto (C_+ - HH^{\mathsf T})H$, i.e. gradient descent on
$\tfrac12\lVert C_+ - HH^{\mathsf T}\rVert^2$. It contains **only matrix products
(activity propagation), no matrix division**, and its fixed point is
$C_+ H = HH^{\mathsf T}H \Rightarrow HH^{\mathsf T}=C_+$. The step size $\eta$ uses
backtracking (accept only residual-decreasing steps) for stability.

Measured convergence (N = 1620): $\lVert C_+ - HH^{\mathsf T}\rVert/\lVert C_+\rVert
= 3.9\times10^{-3}$, with $\min H = 0$ (Dale satisfied).

### Equivalent offline solver (for speed only)

The same fixed point can be reached faster by the multiplicative NMF update

$$
H \;\leftarrow\; H \,\odot\, \frac{C_+ H}{H H^{\mathsf T} H}
\quad(\text{entry-wise multiply / divide; NOT a matrix inverse}).
$$

This is purely a numerical shortcut (it preserves $H\ge0$ with no learning rate).
We verified it reaches the **same factorisation** as the additive rule:
both give $HH^{\mathsf T}\approx C_+$ and their reconstructions agree to ~1%.
The element-wise division is therefore a computational device, not a claim about
the network; the *network mechanism* is the additive wake/sleep rule above.

$H$ is computed once and cached to disk; weight-tuning runs reuse it.

---

## Stage 2 — Build the static weight matrix $W$

$W$ is assembled block-by-block, one $N\times N$ block per (target, source) pair.
Each block is

$$
W_{ab} \;=\; \mathrm{sign}_b \times g_{ab} \times K_{ab},
$$

with three independent factors:

- $\mathrm{sign}_b = +1$ if the source $b=E$ (excitatory), else $-1$ — Dale's law.
- $g_{ab}$ — a scalar gain (the only hand-tuned knobs).
- $K_{ab}$ — the connectivity pattern (an $N\times N$ matrix), chosen as follows:

| block type | direction | kernel $K_{ab}$ |
|---|---|---|
| direct (E/P recurrence) | $R\leftarrow R$ | covariance $C_{ab}$ (Hebbian) |
| feedback | $R\leftarrow Z$ (source is interneuron) | $H$ |
| feedforward | $Z\leftarrow R$ (target is interneuron) | $H^{\mathsf T}$ |
| latent | $Z\leftarrow Z$ ($S\leftrightarrow V$) | $H$ |

**Why feedforward uses $H^{\mathsf T}$ and feedback uses $H$.** The folded loop
$R\to Z\to R$ must reproduce the direct Hebbian term $C_+$. With the orientation
above, e.g. the $E\to S\to E$ loop gives

$$
W_{ES}\,W_{SE} \;=\; H \cdot H^{\mathsf T} \;\approx\; C_+ ,
$$

which is exactly eq. (14) of the technical note in the special case
$W_{ZZ}=0$ and symmetric feedforward/feedback ($W_{ZR}\propto W_{RZ}^{\mathsf T}$).
(If both legs used the *same* $H$, the loop would compute $H\,H \ne C_+$; we
checked this gives a 94% reconstruction error, i.e. it is wrong. Using
$H,\,H^{\mathsf T}$ gives 0.4%.)

### Non-zero connections (everything else is 0)

| target ← source | sign | kernel |
|---|---|---|
| E ← E | + | $C_{EE}=C_+$ |
| E ← P | − | $C_{EP}$ |
| E ← S | − | $H$ (feedback) |
| P ← E | + | $C_{PE}$ |
| P ← P | − | $C_{PP}$ |
| P ← S | − | $H$ (feedback) |
| S ← E | + | $H^{\mathsf T}$ (feedforward) |
| S ← V | − | $H$ (latent) |
| V ← E | + | $H^{\mathsf T}$ (feedforward) |
| V ← S | − | $H$ (latent) |

So SOM and VIP receive no direct stimulus input (feedforward gain 0 for $S,V$);
they are driven only recurrently — by $E$, and by each other through mutual
inhibition ($S\leftrightarrow V$). SOM provides feedback inhibition to $E$ and
$P$; VIP acts only via SOM (disinhibition).

---

## Stage 3 — Simulate the SSN

$W$ is held fixed and the network is integrated with the full supralinear
nonlinearity (forward Euler):

$$
\dot x = -x + W y + h, \qquad y = k\,[x]_+^{\,n}, \qquad n = 2 .
$$

$h$ is the feedforward input ($E,P$ only). SOM and VIP are **full dynamical
populations** with the same nonlinearity — there is no folding or linearisation
in the simulation. No learning occurs here.

---

## What is verified each run

- $\lVert C_+ - HH^{\mathsf T}\rVert/\lVert C_+\rVert$ (the loop now realises $C_+$).
- $\lVert C_+ - H\,H\rVert/\lVert C_+\rVert$ (reference: shows same-$H$ would be wrong).
- $H \ge 0$ (Dale).

---

## Current status (results)

- **E (PYR)** and **PV** show sensible size tuning with surround suppression
  (E peaks ~400 then suppresses).
- **SOM / VIP** are currently near-silent. This is a **tuning** issue, not a
  correctness issue: the scalar gains $g_{ab}$ were set for an earlier
  (row-normalised) kernel whose scale differed by ~100×, so they no longer drive
  $S,V$ above threshold with the corrected raw-$H$ kernel. Re-tuning the
  interneuron gains is the next step.

---

## Relation to the technical note, and open points

- We implement the note's construction in the special case $W_{ZZ}=0$ and
  symmetric feedforward/feedback, where eq. (14) reduces to
  $W_{RZ}W_{RZ}^{\mathsf T}\propto C_+$ (symmetric NMF) — exactly our $H$.
- We take $C_+$ from the existing Stage-B′ pipeline (covariance of rectified RF
  responses to whitened natural patches); we do **not** re-derive $C_+$ from the
  wake/sleep BCM rule. Only the interneuron factor $H$ is learned here.
- The note flags an open biological-plausibility question in the sleep-phase
  derivation (which presynaptic trace is paired with the dendritic echo). That is
  unresolved and independent of this implementation.
- The folded SOM loop contributes a $C_{EE}$-shaped term to the $P\leftarrow E$
  effective recurrence, whereas the direct $P\leftarrow E$ block uses $C_{PE}$;
  reconciling per-block covariances in the loop is a remaining modelling point.
