# Methods — scale-up extension to the SSN-core chapter

This document collects the methodological material to add to the chapter
already written for `ssn_core`. It assumes the reader is familiar with the
core 4-population stochastic supralinear network (SSN), the Gabor
receptive-field (RF) bank used at the single-column scale, and the
synthetic-input "Stage A / Stage B" pipeline. Everything below describes
what changes once the model is scaled up — first to a spatially extended
2-population (E / PV) version that replicates Samuel’s poster, and then
to the full 4-population (E / PV / SOM / VIP) version probed with
size-tuning and iso/cross surround contrast experiments. The final
section documents the ICA-based receptive-field reconstruction pipelines.

The numbers below are taken from the actual run scripts
(`gabor_poster_replication.py`, `run_size_tuning_big_patch.py`,
`analyse_som_tuning_and_ori_ss.py`, `position_specific_ica.py`,
`position_specific_ica_partial_rf_overlap.py`,
`ica_recon_local_rfs.py`) and reflect the parameters that produced the
results currently in the chapter. Where an older script variant
(`run_size_tuning_big_patch_3.py`, `_4.py`, `_4a.py`) differs, the
canonical 4-population pipeline is **`run_size_tuning_big_patch.py`**
(Stage B′ cache + Stage C size tuning); downstream D4 analyses load the
same cache and must keep `RF_TAG` fields in sync.

---

## 1. Overview: what changes from the single-column core model

The core chapter describes a 4-population SSN driven by Gabor RFs at a
single cortical location, with the recurrent weight matrix obtained from
natural-image (or synthetic Stage B) statistics. The scale-up extends
this in three independent directions:

1. **Spatial extent.** Nine cortical "columns" tile a small visual
  patch, so each cell type now has one RF *per* column.
2. **Naturalistic preprocessing.** The Stage-B' weight matrix is built
  from densely-sampled, whitened patches of the Asari natural-image
   dataset (rather than from synthetic sparse-Laplacian Gabor sums).
3. **Stimulus-level experiments.** The network is probed with
  spatially-localised sine-wave gratings — varying the aperture
   (size-tuning, Stage C in `run_size_tuning_big_patch.py`) and the
   surround contrast at iso- vs. cross-orientation (D4 in
   `analyse_som_tuning_and_ori_ss.py`).

**Pipeline summary (4-pop, reported runs).**

| Stage | Script | Input | Output |
|-------|--------|-------|--------|
| B′ | `run_size_tuning_big_patch.py` | Asari **whitened** natural patches | $C$ blocks → recurrent $W$ (+ Schur balance) |
| C | same (Stage C block) | **Raw** sine gratings, classical growing aperture | Size-tuning curves; baseline / SOM-off / VIP-off |
| D4 | `analyse_som_tuning_and_ori_ss.py` | Fixed centre grating + iso/cross surround | Surround suppression, CMI (Adesnik et al., Neuron 2025) |

The 2-population scale-up (Section 2) keeps the core ssn_core machinery
exactly as in the chapter and *only* enlarges the RF bank and dataset.
The 4-population scale-up (Section 3) adds SOM and VIP populations on
top, with population-specific Gabor envelopes and a Schur balance
correction. Sections 4–5 describe the two main behavioural experiments,
and Section 6 documents the ICA-based reconstruction pipeline.

---

## 2. Two-population spatial scale-up (E / PV)

This is the bridge between the single-column ssn_core model and the full
4-population scale-up: same dynamics, same weight-construction rule, but
the RF bank already spans the full 9-column geometry and the input
statistics already come from Samuel’s natural-image preprocessing.

### 2.1 Receptive-field bank (multi-column Gabor)

- **Patch size.** $s = 28 \times 28$ px.
- **Gabor parameters.** $\sigma = 1.25$, $\lambda = 6$ px, aspect ratio
$\alpha = 2$ (long axis $2\sigma$ along the orientation direction).
- **Orientation grid.** 60 orientations sampled every $3^{\circ}$ in
$[0^{\circ}, 180^{\circ})$.
- **Phase grid.** 7 phases, $0, 30, 60, \dots, 180^{\circ}$.
- **Cortical columns.** A single bank of $60 \times 7 = 420$ Gabors is
centred and then translated by integer pixel offsets to nine column
positions arranged as a centre + 8 nearest neighbours
$(s = 8,\ d = 6$ px$)$:
$(0, 0), (8, 0), (6, 6), (0, 8), (-6, 6), (-8, 0), (-6, -6), (0, -8), (6, -6)$.
- **Per-population count.** $9 \times 60 \times 7 = 3780$ RFs.
- **Total neurons.** Two populations $\Rightarrow$ $N_{\text{total}} = 7560$.

The Gabor formula is the standard one used throughout the thesis (see
`gabor_wavelet_samuel` in `gabor_poster_replication.py`); each RF is
zero-mean and unit-variance after construction.

### 2.2 Image preprocessing ("Samuel" pipeline)

**Source dataset.** Training images come from the Asari natural-image
collection (Abballe & Asari 2021), which contains photographs taken in
the natural environment of laboratory mice and explicitly split by
visual hemifield: an **Upper-VF** set (the predator-aware,
high-acuity hemifield) and a **Lower-VF** set (the ground-aware,
low-acuity hemifield). Each hemifield is loaded and processed
*independently*, yielding two parallel pipelines whose entire downstream
chain — patches, whitening, $C$ blocks, $W$, network simulations — is
visual-field-specific. Reported VF asymmetries can therefore be
attributed exclusively to differences in the input statistics, since
every other modelling choice is identical between the two pipelines.

**Upstream preparation.** The bundled pickle
(`Samuel code/natural images/imgs/imgs_cropped.p`) is the *output* of
Samuel's original preprocessing, which the scripts here do not re-run.
Three operations have already been applied at that upstream stage:
(i) photometric inversion ($I \leftarrow 1 - I$, so dark objects on a
bright sky map to positive intensities), (ii) centre-crop to
$501 \times 501$, and (iii) a size filter that discards images below
$501$ px on either side. The scripts simply read the resulting
hemifield-specific lists of cropped, inverted greyscale images and
treat them as the inputs $I$ to the patch-sampling stage below.

The scripts then apply the following operations, identically per
visual field:

1. **Dense patch extraction.** Stride-2 patches of size
   $28 \times 28$ are extracted from every image; up to
   $N_{\text{sample}} = 400{,}000$ patches are subsampled. The
   per-image allocation is *proportional* to its available patch
   budget: image $i$ contributes
   $n_i = \mathrm{round}(N_{\text{sample}} \cdot \mathrm{count}_i / \sum_j \mathrm{count}_j)$
   patches, with a final round-off correction on the last image so the
   total is exactly $N_{\text{sample}}$. Within each image, the $n_i$
   patches are drawn *without replacement* from the dense
   stride-2 patch grid by `np.random.RandomState(42).randint`. All
   reported runs use the same seed = 42, so the patch set is exactly
   reproducible.
2. **Per-pixel mean subtraction.** The mean image across the full
   patch set is subtracted from each patch.
3. **SVD-based ZCA whitening.** All $28^2 = 784$ components are
   retained; no regularisation is applied. With the SVD
   $X / \sqrt{N_{\text{patches}}} = E\, \mathrm{diag}(d)\, V^\top$ on
   the (pixels $\times$ patches) matrix, the whitened patches are
   $X_{\text{white}} = E\, \mathrm{diag}(d)^{-1} E^\top\, X$.

### 2.3 Recurrent weight construction

Let $\Phi \in \mathbb{R}^{N \times s^2}$ be the flattened RF bank
($N = 3780$) and $I \in \mathbb{R}^{M \times s^2}$ the whitened patches.
Following ssn_core, define the rectified RF responses
$P = \max(I \Phi^\top, 0) \in \mathbb{R}^{M \times N}$ and their
empirical covariance

$$
C = \frac{1}{M} P^\top P - \bar p \bar p^\top, \qquad
\bar p = \frac{1}{M} \sum_m P_m.
$$

Two quantities are derived from $C$:

- A true **Pearson correlation** matrix
$\rho_{ij} = C_{ij} / (\sigma_i \sigma_j)$ used for the diagnostic
correlation-vs-orientation analyses (Section 2.5).
- The **SSN connectivity kernel** $\hat C$, obtained from $C$ by
(i) dividing each row by its diagonal entry, (ii) clipping negative
entries to zero, and (iii) renormalising each row to sum to 1. The
weight matrix is then

$$
W = \begin{pmatrix} G_{EE} \hat C & -G_{EP} \hat C 
G_{PE} \hat C & -G_{PP} \hat C \end{pmatrix},
\qquad (G_{EE}, G_{EP}, G_{PE}, G_{PP}) = (3.51,\ 1.84,\ 3.35,\ 1.44).
$$

These connectivity gains match the ssn_core chapter and are not retuned
for the scale-up.

### 2.4 Network dynamics

The two-population SSN is integrated by forward Euler:

$$
\tau_e \dot x_E = -x_E + h + W_{EE} y_E + W_{EP} y_P,\qquad
y_E = k [x_E]*+^n,
$$
$$
\tau_p \dot x_P = -x_P + h + W*{PE} y_E + W_{PP} y_P,\qquad
y_P = k [x_P]_+^n,
$$

with $k = 0.04$, $n = 2$, $\Delta t = 1$ ms, $T = 100$ ms,
$\varepsilon_E \equiv 1/\tau_e = 0.1$ and
$\varepsilon_P \equiv 1/\tau_p = 0.2$. The feedforward input is
$h = \Phi \mathbf{s}$ for stimulus image $\mathbf{s}$.

Every stimulus is integrated from rest ($X_0 = Y_0 = 0$) — i.e. the
2-population sweeps (surround contrast in Section 2.5, plaid contrasts
in the normalisation experiment) are **cold-started** at every step.
Empirically this 2-population network is monostable in the regime
explored — tuning curves are smooth, and we observed no jumps between
fixed-point branches — so continuation (Section 3.7) is not required
here. Once the SOM/VIP machinery is added (Section 3) the dynamics
can become multistable; the reported Stage C and D4 sweeps use
cold-start per step (Section 3.7), with optional continuation available
in code when branch-tracking is desired.

### 2.5 Experiments at the 2-population level

Three experiments are run at this scale (per visual field):

- **Surround suppression (iso/cross).** A central Gabor stimulus
$c \cdot g_c$ at $0^{\circ}$ is combined with a surround
$s \cdot g_s$ at either $0^{\circ}$ (iso) or $90^{\circ}$ (cross).
Centre/surround masks are smooth sigmoidal envelopes
($r_0 = 5$, scale $= 0.5$). Centre contrasts $c \in 15, 20, 25$
and surround contrasts $s$ on a 20-step linear sweep
$s \in [0, c]$. The read-out is the mean firing rate of the
preferred E cells (centre column, $0^{\circ}$, all 7 phases). A
per-condition suppression index is reported,
$\text{SI} = 1 - r(s_{\max}) / r(0)$.
- **Region-specific normalisation.** Full-field gratings at $45^{\circ}$
(50 % of base contrast $c$) and $135^{\circ}$ (25 % of $c$) are
presented individually and overlayed, for $c \in 15, 20$.
Orientation profiles are obtained by binning the steady-state E
rates by preferred orientation and smoothing
($\sigma = 2$, Gaussian, periodic).
- **Correlation diagnostics.** Pairwise Pearson correlations of the
rectified RF responses, partitioned by orientation difference (centre
cell vs. centre cell, and centre vs. surround columns) and visual
field; plus the 9×9 phase-averaged, non-negative-rectified block
correlation matrix on the $(9 \times 60) \times (9 \times 60)$
grid (poster Figs.).

These experiments are run identically for upper and lower VFs to expose
the asymmetry between hemifields. The pipeline up to this point uses no
SOM/VIP machinery and no balance correction.

---

## 3. Four-population scale-up (E / PV / SOM / VIP)

The 4-population scale-up keeps the multi-column geometry of Section 2
but introduces population-specific Gabor envelopes, larger patches, and
the closed-loop SOM/VIP interactions. All numbers below correspond to
`run_size_tuning_big_patch.py` (Stage B′), which builds the cached weight
matrices consumed by Stage C and by `analyse_som_tuning_and_ori_ss.py`.

### 3.1 Patch and column geometry

- **Patch size.** $s = 120 \times 120$ px in the current reported
  configuration. The patch must be wide enough that (i) the SOM envelope
  is not clipped on peripheral columns and (ii) Stage C can sweep aperture
  radius up to $s/2$. With zero-padded column shifts (below),
  $\sigma_S = 7$ px, aspect $\alpha = 2$, and column-ring radius
  $r_{\text{col}} = 12$ px, a practical lower bound is
  $s \gtrsim 88\text{–}96$ px; $s = 120$ is comfortable. Larger patches
  (e.g. $156$, $183$) were used in development runs and remain valid if
  `RF_TAG` (which includes `_p{s}`) is updated accordingly.
- **Cortical columns.** Nine positions: one centre column plus eight
  neighbours on a ring. Integer pixel offsets $(\Delta h, \Delta v)$
  relative to the patch centre are
  $(0,0)$,
  $(12,0)$, $(9,9)$, $(0,12)$, $(-9,12)$,
  $(-12,0)$, $(-9,-9)$, $(0,-12)$, $(9,-9)$.
  This is a **1.5×** scaling of the legacy $(\pm 8, \pm 6)$ ring used in
  early scale-up scripts: less RF overlap than the legacy layout, more
  overlap than the doubled ring in `run_size_tuning_big_patch_4.py`
  ($r_{\text{col}} = 16$ px). The maximum axis shift is
  $r_{\text{col}} = 12$ px, recorded in cache tags as `_cr12`.
- **Column RF construction.** A single Gabor bank is built at the patch
  centre, then replicated at each column offset by **`shift_rfs_zero_pad`**:
  out-of-bounds pixels are set to zero. We do **not** use periodic
  `np.roll`, which wraps energy to the opposite edge on small patches and
  can mask envelope truncation.
- **Design rationale.** Column spacing trades off iso-oriented surround
  falling on neighbours’ RFs (more overlap → stronger cross-column
  correlations) versus treating surround columns as spatially distinct
  samples. Patch size and $r_{\text{col}}$ should be reported together.

### 3.2 Population-specific Gabor RFs

All RFs share the same orientation $\theta$, phase $\phi$,
wavelength $\lambda$, aspect $\alpha$, and column position; they differ
only in the envelope width $\sigma$ used per population.


| Pop. | Description | $\sigma$ (px) | $n = \sigma / \lambda$ | Source                                 |
| ---- | ----------- | ------------- | ---------------------- | -------------------------------------- |
| E    | Excitatory  | $2.1$         | $0.30$                 | Niell & Stryker 2008                   |
| P    | PV (FS)     | $2.1$         | $0.30$                 | Shares $\sigma$ with E                 |
| S    | SOM         | $7.0$         | $1.00$                 | Adesnik et al. 2012; Pakan et al. 2016 |
| V    | VIP         | $2.1$         | $0.30$                 | Karnani et al. 2016; Pakan et al. 2016 |


Common across all populations: $\lambda = 7$ px, $\alpha = 2$. The
ratio $n = \sigma / \lambda$ is the standard "RF size" used in the
mouse-V1 literature; $\sigma$ values are chosen so $n$ falls in published
mouse-V1 ranges, not only by hand-tuning.

For each population we tile

$$
N_{\text{ori}} = 60,\qquad N_{\text{phase}} = 8,\qquad N_{\text{col}} = 9,
$$

with phases $0^{\circ}, 45^{\circ}, \dots, 315^{\circ}$ (full $360^{\circ}$
cycle at $45^{\circ}$ spacing). This gives
$60 \times 8 \times 9 = 4320$ neurons per population. With four
populations $E, P, S, V$, the network has

$$
N_{\text{total}} = 4 \times 4320 = 17{,}280\ \text{neurons}.
$$

Each Gabor is generated with the same code as in Section 2, then
**zero-meaned and unit-variance** per RF after construction (affects drive
scale and empirical $C$ blocks). PV shares the E Gabor bank for
feedforward filtering; SOM and VIP use their own $\sigma$.

### 3.3 Image preprocessing (Stage B')

Identical philosophy and source dataset as Section 2.2 (same Asari
upper/lower pickle, same Upper-/Lower-VF split, same upstream
inversion + centre-crop + size filter), but with parameters retuned to
the $120 \times 120$ (or larger) patch and to the smaller sample budget
needed at this patch size:

- **Source.** Asari natural images, separated by visual field
  (`Upper` or `Lower`); the entire preprocessing-to-$W$ chain is run
  independently per VF, yielding two cached pipelines used by every
  downstream experiment.
- **Dense patch extraction.** Stride $\Delta = 2$ px. The per-image
  allocation rule differs slightly from the 2-pop version: each image
  contributes
  $n_i = \min(\lfloor N_{\text{sample}} / |\text{imgs}|\rfloor + 1,\ \min_j \mathrm{count}_j)$
  patches, capped at the *minimum* available count across the entire
  hemifield to prevent any single (large) image from dominating the
  sample. Up to $N_{\text{sample}} = 10{,}000$ patches per VF are
  drawn without replacement with `np.random.RandomState(42)`. Note
  that with large patches and stride 2 px, adjacent positions on
  the dense grid share most of their pixels; the stride
  only fixes the *resolution of the candidate position set*, not the
  effective sampling step. Because the $10{,}000$ retained patches
  are drawn uniformly at random across this fine grid, their
  effective inter-patch spacing within each image is tens of pixels,
  yielding a non-degenerate training set. The rationale for the much
  smaller budget than the 2-pop pipeline is given in Section 3.3.1.
- **Whitening.** Same Samuel-style SVD-ZCA pipeline as in Section 2.2,
  re-derived on the training patch set (no eigenvalue floor,
  all components retained).

### 3.3.1 Train on whitened patches, test on raw gratings

Two points worth flagging explicitly, because they apply equally to
both scale-ups:

- **Training vs. testing asymmetry.** Stage B / B' fits $W$ on
  *whitened* natural patches (Sections 2.2, 3.3), but the controlled
  stimuli used in the size-tuning and iso/cross experiments (Sections 4,
  5) are presented *raw* — sine gratings, plaids, and aperture-masked
  gratings are filtered directly through the E Gabor bank $\Phi_E$
  with no whitening step. The justification is the standard one in
  V1 modelling: whitening is part of the *retinal / LGN*
  preprocessing that shapes the input statistics used to learn cortical
  connectivity, while in-vivo gratings probe the resulting cortex from
  scratch — they are not themselves whitened by the experimenter.
- **2-pop vs 4-pop preprocessing differences.** The two scale-ups
  differ only in patch size and sample budget; the whitening procedure
  and seed are identical.

| Pipeline | Patch | $N_{\text{sample}}$ | Reason for the choice |
|----------|-------|--------------------|------------------------|
| 2-pop (§2)  | $28 \times 28$  | 400 k | Matches Samuel's poster; $\sigma_E = 1.25$ fits comfortably in a 28-px window |
| 4-pop (§3)  | $120 \times 120$ (current) | 10 k | Wide enough for $\sigma_S = 7$ and $r_{\text{col}} = 12$ with zero-pad shifts; $M / N \approx 2.3$ in RF-response space ($N = 4320$ per pop for $M = 10{,}000$ patches) |

### 3.3.2 Cache identity and reproducibility

Stage B′ caches are keyed by an **`RF_TAG`** string that includes
$\lambda$, all three $\sigma$ values, patch size `_p{s}`, column radius
`_cr{r_{\text{col}}}`, and phase count `_nph{8}`. Changing patch size,
column layout, $\sigma$, or phase grid **invalidates** existing caches and
requires rebuilding $W$. Dynamic-lesion tags (`DYN_TAG`, contrast suffixes)
apply at simulation time only. The chapter should state the exact `RF_TAG`
used for each figure alongside the parameter table.

### 3.4 Connectivity blocks and the weight matrix

For each pair of populations $(a, b) \in E, P, S, V^2$ define the
rectified RF responses
$R^{(a)} = \max(I \Phi_a^\top, 0) \in \mathbb{R}^{M \times N}$,
where $\Phi_a$ is the population-specific Gabor bank (PV shares E
responses). The empirical covariance block is

$$
\widetilde C^{(a,b)} = \frac{1}{M} (R^{(a)})^\top R^{(b)} - \bar R^{(a)} \bar R^{(b)\top}.
$$

Two derived quantities are stored per block:

- **Pearson block**
$P^{(a,b)} = \widetilde C^{(a,b)} / (\sigma^{(a)} \sigma^{(b)\top})$,
used for diagnostic plots.
- **SSN connectivity block** $C^{(a,b)}$, obtained by dividing each
row of $\widetilde C^{(a,b)}$ by the post-synaptic variance
($\mathrm{diag}\widetilde C^{(a,a)}$), clipping negatives to zero,
and row-normalising to sum to 1. This is the natural-image
generalisation of the ssn_core construction.

The full weight matrix is built block by block, with the sign
determined by the presynaptic population (excitatory if $b = E$,
otherwise inhibitory):

$$
W^{(a,b)} = \mathrm{sgn}(b) \cdot g_{ab} \cdot C^{(a,b)}.
$$

The pop-pair gains $g_{ab}$ are the standard scale-up values
(unchanged from prior runs):


|         | $b = E$  | $b = P$ | $b = S$  | $b = V$  |
| ------- | -------- | ------- | -------- | -------- |
| $a = E$ | $3.51$   | $1.84$  | $W_{ES}$ | $0$      |
| $a = P$ | $3.35$   | $1.44$  | $W_{PS}$ | $0$      |
| $a = S$ | $W_{SE}$ | $0$     | $0$      | $W_{SV}$ |
| $a = V$ | $W_{VE}$ | $0$     | $W_{VS}$ | $0$      |


with the SOM/VIP-coupled values currently set to
$W_{ES} = 5.84$, $W_{PS} = 4.69$, $W_{SE} \approx 0.80$,
$W_{SV} \approx 0.34$, $W_{VS} \approx 0.59$, $W_{VE} \approx 0.94$
(reported to 2 d.p.; the exact values from the run are recorded in the
pickle).

Feed-forward gains
$g^{\text{ff}}_{a} = (1, 1, 0, 0)$ for $(E, P, S, V)$ enforce that only
E and PV receive direct stimulus drive; SOM and VIP are driven solely
through the recurrent loop. PV is modelled as receiving the same drive
as E (no separate PV input pathway).

### 3.5 Schur balance correction

The naive $W$ assembled above ignores the closed SOM–VIP loop and
overestimates net inhibition onto E and PV. We linearise the SSN
nonlinearity around an operating point $X^{\text{OP}}$ to obtain
loop gains
$f_S = n_S k_S (X^{\text{OP}}_S)^{n_S - 1}$ and
$f_V = n_V k_V (X^{\text{OP}}_V)^{n_V - 1}$, and apply the Schur
correction

$$
Z = C^{(S,E)} - f_V C^{(S,V)} C^{(V,E)},
\qquad
\tilde Z = (I - f_V f_S C^{(S,V)} C^{(V,S)})^{-1} Z,
$$
$$
W^{(E,E)} \leftarrow W^{(E,E)} + f_S  C^{(E,S)} \tilde Z,
\qquad
W^{(P,E)} \leftarrow W^{(P,E)} + f_S  C^{(P,S)} \tilde Z.
$$

This makes the linearised feedback through the SOM/VIP loop part of
$W^{(E,E)}$ and $W^{(P,E)}$, restoring excitatory–inhibitory balance at
the operating point. Two important properties for the experiments:

- The correction is baked into $W$ at *build time*. Therefore, even
when SOM is silenced at *run time* (Section 4), the loop-mediated
E/PV reweighting remains in place — this is the
*"phantom SOM"* baseline we report against.
- When rate-rescaling identities are applied
($s_a \neq 1$ for one or more pops), the operating points
$X^{\text{OP}}_a$ are shifted by $s_a^{-1/n_a}$ so the correction
composes consistently with the rescaling. In the runs used here,
all $s_a = 1$ (no rescaling).

### 3.6 Network dynamics

The 4-population SSN is integrated by forward Euler:

$$
\dot x_a = \varepsilon_a \left( -x_a + h_a + \sum_b W^{(a,b)} y_b \right),
\qquad y_a = k_a  [x_a]_+^{n_a},
$$

with population-specific parameters:


| Pop. | $k$     | $n$ | $\varepsilon = 1/\tau$ |
| ---- | ------- | --- | ---------------------- |
| E    | $0.04$  | 2   | $1/20$                 |
| P    | $0.04$  | 2   | $1/15$                 |
| S    | $0.184$ | 2   | $1/12$                 |
| V    | $0.20$  | 2   | $1/10$                 |


Each stimulus is integrated for $T = 500$ steps with $\Delta t = 1$.
The feedforward drive on population $a$ is
$h_a = g^{\text{ff}}_a \cdot \Phi_E \mathbf{s}$ (note: all four
populations receive the *same* "image $\to$ E-RF" filtered signal,
gated by $g^{\text{ff}}_a$).

### 3.7 Initial conditions across parameter sweeps (cold-start vs continuation)

The 4-population integrator (`run_ssn_batched`) supports both modes via
optional `X_init` / `Y_init` and `return_state`.

**Reported Stage C (size tuning).** Each aperture diameter is integrated
from rest ($X_0 = Y_0 = 0$): `STAGE_C_WARM_START = False`. Sizes are
still visited in monotonically increasing order, but the state is **not**
carried from the previous diameter. This treats each aperture as an
independent steady-state measurement and avoids locking onto a branch
deformed from a smaller aperture when the dynamics are multistable.

**Reported D4 (iso/cross surround).** Each surround-contrast step is
likewise **cold-started** (`D4_COLD_START = True` in
`analyse_som_tuning_and_ori_ss.py`), for the same reason.

**Optional continuation (warm-starting).** In parts of parameter space
the 4-population SSN with strong recurrent inhibition and the closed
SOM–PV–VIP loop is **multistable**: adjacent parameter values can land on
different fixed-point branches if every step is cold-started from rest,
producing artefactual jumps in tuning curves (especially SOM-off). The
code therefore also supports **continuation**: at step $i$,

$$
\big(X^{(i)}_0,\ Y^{(i)}_0\big) = \big(X^{(i-1)}_T,\ Y^{(i-1)}_T\big),
$$

integrated for $T = 500$ steps under the new stimulus. This
quasi-static / branch-tracking scheme is appropriate when the
experiment is interpreted as a continuous change in retinal input. It
is **not** the default for the Stage C and D4 results reported in the
current chapter; mention explicitly if a figure uses warm-starting
instead.

When continuation *is* used, the forward branch ($d$ or $\beta$
increasing) is reported; the first step is still cold-started at a
near-trivial stimulus (zero surround / negligible aperture) where the
fixed point is unique. Convergence uses $T = 500$, $\Delta t = 1$.

The 2-population scale-up (Section 2.4) is always cold-started; the
E/PV-only network is monostable in the regimes probed there.

---

## 4. Experiment 1 — Size-tuning sweep (Stage C)

Script: `run_size_tuning_big_patch.py` (Stage C block). The Stage B′
cache is probed with **classical** size tuning: a sine grating inside a
growing circular aperture and a **blank surround** (not inverse/hole
tuning). The aim is classical size-tuning curves per population and
dissociation of inhibitory contributions by run-time silencing.

### 4.1 Stimulus

- **Mode.** Classical: $\mathbf{s} = c \cdot g_{o,p} \cdot m_d$, where
  $g_{o,p}$ is a full-field sine grating and $m_d$ is the aperture mask;
  outside the disk the stimulus is zero.
- **Carrier.** Unit-scale sine grating built with the same wavelength
  as the RF bank ($\lambda = 7$ px); the test carrier envelope ($\sigma = 1$
  in the stimulus builder) is **not** the same as the RF $\sigma$ values.
- **Aperture mask.** Disk defined on **pixel-centre** radial coordinates
  $(i+0.5, j+0.5)$ relative to patch centre. Rim softening uses a
  **Hermite smoothstep** over width $w = 1.5$ px (not a cosine band).
  Set $w = 0$ for a hard disk.
- **Diameter sampling.** $N_{\text{sizes}} = 30$ outer radii linearly
  spaced from $1$ px to $s/2$ (maximum testable diameter set by patch
  size). Plot axes may be clipped (e.g. to $50$ px) without changing
  stored simulation data.
- **Contrast.** $c = 1.0$ (`STIM_CONTRAST`; lower values reduce
  saturation / branch jumps at high recurrent drive).
- **Orientations.** 4 test orientations: $0, 45, 90, 135^{\circ}$.
- **Phases.** 8 phases: $0, 45, \dots, 315^{\circ}$ (strict match at
  read-out; phase is not pooled).
- **Conditions per diameter.** $30 \times 4 \times 8 = 960$ stimulus
  instances per run-time condition (baseline / SOM-off / VIP-off).

A diameter-$0$ blank is prepended during plotting/analysis.

### 4.2 Protocol

For each aperture size, $\mathbf{h} = \Phi_E \mathbf{s}$ is shared across
populations via $g^{\text{ff}}$. Diameters are visited in increasing
order, but each size is **cold-started from rest** (Section 3.7). The SSN
is integrated for $T = 500$ steps, $\Delta t = 1$. Three conditions on
the **same cached** $W$:

- **Baseline** — no overrides.
- **SOM-off** — $k_S \leftarrow 0$ at run time only; **$W$ unchanged**
  (Schur balance correction remains in $W^{(E,E)}$, $W^{(P,E)}$ — the
  *phantom SOM* baseline). This is **functional silencing**, not a
  structural lesion of surround weights in $W$.
- **VIP-off** — $k_V \leftarrow 0$ at run time (same caveat).

**Interpretation note.** Because SOM-off silences dynamics but not the
learned connectivity, Stage C suppression indices and D4 iso/cross
measures need not change in the same way; weak iso/cross merging on PYR
under SOM-off can be consistent with the protocol rather than a bug.

### 4.3 Read-out

For each stimulus $(o, p)$:

- **Column.** Centre column only ($\text{colidx} = 0$); by default **no**
  pooling across the nine columns (optional in code, off in reported runs).
- **Orientation.** Preferred orientation within $\tau_o = 5^{\circ}$ of
  $o$ (circular distance on $180^{\circ}$).
- **Phase.** Exact match to $p$.

Curves: mean firing rate $\pm$ SEM over pooled (cell, stim) examples.
Scalar **suppression index** per population and condition:

$$
\text{SI} = \frac{r_{\max} - r_{\text{end}}}{r_{\max}}.
$$

Post-hoc **Gaussian-process** smoothing of curves (for figures) uses the
saved raw samples; smoothing does not replace stored simulation output.

---

## 5. Experiment 2 — Iso / cross surround contrast sweep (D4)

Script: `analyse_som_tuning_and_ori_ss.py` (Deliverable 4). Uses the
**same Stage B′ cache** as Section 4; `PATCH_SIZE`, $\sigma$ values,
`RF_TAG`, and `COL_RADIUS` in the analysis script must match
`run_size_tuning_big_patch.py` or the wrong $W$ is loaded silently.

Fixed **classical centre** grating plus iso- or cross-oriented surround
whose contrast is swept from 0 to full surround contrast.

### 5.1 Stimulus

- **Centre.** Sine grating at orientation $\theta_c = 0^{\circ}$,
  contrast scale $c = 1.0$ (matched to Stage C), inside a circular
  aperture of **classical diameter** $d_c = 20$ px ($r_c = 10$ px).
  Rim: same **smoothstep** edge ($w = 1.5$ px) on pixel-centre $R$ as
  Stage C. This centre size is chosen to align with Adesnik-style
  surround protocols and is **not** the same protocol as the growing
  aperture in Section 4.
- **Surround.** Complementary annulus $(1 - m_c)$ carries a grating at
  iso ($\theta_s = \theta_c$) or cross ($\theta_s = \theta_c + 90^{\circ}$).
- **Surround contrast sweep.** $N_{\text{surr}} = 15$ steps, linear
  factors $0 \to 1$ times centre contrast.
- **Phases.** 8 phases ($0, 45, \dots, 315^{\circ}$), identical on
  centre and surround; phase-averaged at analysis.

For surround factor $\beta$,  
$\mathbf{s} = c\, g(\theta_c)\, m_c + \beta\, c\, g(\theta_s)\, (1 - m_c)$.

### 5.2 Protocol

Iso and cross surrounds are run within the same contrast steps. Each
contrast level is **cold-started from rest** (Section 3.7;
`D4_COLD_START = True`). Integration: $T = 500$, $\Delta t = 1$.
Conditions on the same $W$:

- **Full** (baseline).
- **SOM-off** ($k_S \leftarrow 0$ at run time; phantom Schur in $W$ as
  in Section 4.2).

VIP-off is supported but not required for the main D4 comparison.

### 5.3 Read-outs

Two diagnostic measurements share the same cached $W$:

- **Deliverable 3 — Full-field SOM orientation tuning.** Full-field
($m \equiv 1$) sine gratings at 12 orientations and 7 phases are
presented (no aperture). Firing rates are phase-averaged per cell;
per-cell circular orientation-selectivity index
$\text{OSI}*i = \big|\sum_o r*{i,o} e^{2 i \theta_o}\big| / \sum_o r_{i,o}$
is computed for the SOM population. A feedforward-only baseline
$y_S^{\text{ff}} = k_S [W^{(S,E)} k_E [\Phi_E \mathbf{s}]*+^{n_E}]*+^{n_S}$
is also computed to isolate how much SOM tuning is inherited via
$W^{(S,E)}$ versus emerging from the recurrent loop.
- **Deliverable 4 — Surround-contrast curves.** For each surround
contrast and surround orientation, rates are phase-averaged per cell
and aggregated over centre-column cells with preferred orientation
within $\tau_o = 5^{\circ}$ of $\theta_c$. The output is stored per VF
and condition; **contextual modulation index (CMI)** follows Adesnik
et al. (Neuron 2025) from normalised iso vs cross responses at full
surround contrast. Bootstrap confidence intervals are computed in the
analysis script.

Both deliverables are run for upper and lower VFs when both caches exist.

---

## 6. ICA-based receptive-field reconstruction

In parallel with the hand-crafted Gabor pipeline above, three ICA
pipelines are run to ask whether the same connectivity and suppression
phenomena emerge when the RFs themselves are learnt from natural
images. All three share the same Asari preprocessing
(`extract_dense_patches` + Samuel-style ZCA whitening) and the same
2-population (E/PV) downstream dynamics.

### 6.1 Position-specific ICA — non-overlapping 3×3 grid

`scripts/position_specific_ica.py`

- **Region.** $84 \times 84$ patches densely extracted from natural
images (region stride 6 px, up to $1.5 \times 10^5$ regions per VF).
- **Grid.** Within each region, $28 \times 28$ sub-patches are taken
at a 3 × 3 grid of positions with stride $20$ px — *non-overlapping*
$(\text{stride} = \text{RF size} = 28)$.
- **ICA per position.** FastICA with $N_{\text{ICA}} = 420$ components
is run *independently* at each of the 9 positions, fit on 40 000
whitened sub-patches. After fit, each component is zero-meaned and
unit-normalised. Across positions, this yields $9 \times 420 = 3780$
ICA-derived "neurons" (matching the hand-crafted Gabor count).
- **Centre vs. surround tag.** Position $(1, 1)$ of the grid is
labelled "centre" (420 cells); the eight others are "surround" (3360
cells).
- **Orientation tuning.** Each component is probed with $0\text{to}180^{\circ}$
gratings at $3^{\circ}$ spacing to obtain a preferred orientation.
- **Connectivity.** All 3780 components are embedded back in the
$84 \times 84$ region, and the same natural-image covariance
construction as in Section 2.3 is applied to the rectified responses,
with the same two-population sign pattern and gains
$(G_{EE}, G_{EI}, G_{IE}, G_{II}) = (3.51, 1.84, 3.35, 1.44)$.
- **Experiments.** Iso/cross surround suppression with masked centre /
surround regions (centre mask = sub-patch at position $(1, 1)$;
surround = $1 - m_c$), driven by full-region gratings.

### 6.2 Position-specific ICA — partial RF overlap

`scripts/position_specific_ica_partial_rf_overlap.py`

Identical to Section 6.1 except for the grid:

- **Stride.** $20$ px (was 28), giving 8 px of overlap between
adjacent $28 \times 28$ RFs ($\approx 29 $ overlap).
- **Grid size.** Still $3 \times 3$ within the $84 \times 84$ region,
so the neuron count is unchanged ($9 \times 420 = 3780$).

This variant introduces controlled spatial overlap between the
position-specific filter banks, which strengthens off-diagonal
correlations in the learnt connectivity matrix. It is reported
alongside the non-overlap version to disentangle the role of position
discreteness vs. RF overlap in the iso/cross asymmetry.

### 6.3 Local ICA RFs with image reconstruction

`scripts/ica_recon_local_rfs.py`

The third pipeline drops the position grid entirely and lets the ICA
itself decide where each RF lives in the patch:

- **Patches.** $28 \times 28$ patches, $400{,}000$ in total per VF,
with covariance-based ZCA whitening (an alternative to the SVD-ZCA
used elsewhere — equivalent when the eigenvalue spectrum is
well-conditioned).
- **ICA.** FastICA with $N_{\text{ICA}} = 784$ components (= the full
pixel dimensionality), fit on $50{,}000$ patches with `tol = 1e-3`
and `max_iter = 800`. The components are zero-meaned and
unit-normalised. Because ICA on natural images returns
*spatially-localised* Gabor-like filters, each component already
occupies a sub-region of the patch — this is the
"localised reconstruction" used downstream.
- **Locality score.** Per-RF energy fraction inside the central
$50 $ of the patch area, used to keep only the most localised
components; the centre-of-mass of each RF is stored alongside the
filter.
- **Centre / surround overlap.** A super-Gaussian centre envelope
$g(x) = \exp(-[(x^2 + y^2) / (2 \sigma_c^2)]^p)$ on the
$28 \times 28$ canvas
($\sigma_c = 3.5$, $p = 1$; $p > 1$ for a flatter top) is used to
measure each RF's centre-energy fraction
$\sum (\text{RF}^2 \cdot g) / \sum \text{RF}^2$. This score is what
is referred to in the chapter as the
*position-specific (centre/surround) overlap* of an ICA RF.
- **Connectivity.** The same row-normalised, non-negative covariance
pipeline (Section 2.3) is applied to the rectified RF responses; the
resulting $W$ is used to drive a 2-population SSN with plaid
stimuli.
- **Image reconstruction.** Beyond the firing-rate analyses, the
mixing matrix from FastICA, $A = \text{ica.mixing}^\top \in
\mathbb{R}^{N \times s^2}$, provides a *linear decoder* of the
patch:
$$
\hat{\mathbf{s}} = \mathbf{r} A,
$$
where $\mathbf{r}$ is the vector of firing rates (or any
signal upstream of the readout — linear ICA response, rectified
response, or SSN steady-state response). This decoder is used to
visualise:
  - the linear ICA reconstruction (sanity baseline, no nonlinearity);
  - the rectified ICA reconstruction (effect of the threshold-linear
  front-end);
  - the SSN-output reconstruction (effect of the full recurrent
  network), in particular under SOM-off / VIP-off ablations.

These reconstructions are computed independently for upper- and
lower-VF networks, with the same input patches, and used to expose
which scene structures are preserved (or distorted) by the recurrent
dynamics in each visual field.

---

## 7. Summary table of cell counts


| Block                       | Patch size | $N_{\text{ori}}$ | $N_{\text{phase}}$ | $N_{\text{col}}$ | Per-pop | Pops           | Total      |
| --------------------------- | ---------- | ---------------- | ------------------ | ---------------- | ------- | -------------- | ---------- |
| 2-pop scale-up (§2)         | $28^2$     | 60               | 7                  | 9                | $3780$  | 2 (E, P)       | $7560$     |
| 4-pop scale-up (§3)         | $120^2$    | 60               | 8                  | 9                | $4320$  | 4 (E, P, S, V) | $17{,}280$ |
| Position-ICA (§6.1)         | $84^2$     | learnt           | learnt             | 9                | $420$   | 2 (E, P)       | $7560$     |
| Position-ICA overlap (§6.2) | $84^2$     | learnt           | learnt             | 9                | $420$   | 2 (E, P)       | $7560$     |
| Local ICA (§6.3)            | $28^2$     | learnt           | learnt             | –                | $784$   | 2 (E, P)       | $1568$     |


All five pipelines are run twice per visual field (upper / lower) on
the Asari dataset, with the same preprocessing chain and the same
seed = 42 for patch subsampling and ICA initialisation.

---

## 8. Suggested ordering in the chapter

A natural way to slot this into the existing ssn_core chapter is:

1. **Recap** of the single-column 4-population SSN already described
  (existing section, no changes).
2. **Section 2** above ("2-population spatial scale-up") as an
  intermediate stop — it changes only the RF bank and dataset, so it
   lets the reader see how natural-image statistics + multi-column
   geometry already account for centre/surround correlations and
   iso/cross asymmetry, without any new biological machinery.
3. **Section 3** ("4-population scale-up") layers SOM and VIP on top;
   include patch size, column ring, zero-pad shifts, train-whitened /
   test-raw, Schur balance, and cache tags.
4. **Section 4** (Stage C size tuning): classical aperture, smoothstep
   edge, cold-start per diameter, read-out conventions, SOM-off as
   $k$-lesion with phantom Schur.
5. **Section 5** (D4 iso/cross): fixed $d_c = 20$ px centre, cold-start
   per contrast, CMI definition, link to Section 4 cache.
6. **Section 6** introduces the ICA pipelines as a complementary,
  learned-RF check on the same phenomena, including the image
   reconstruction view.

**Checklist beyond the parameter table** (4-pop methods text):

- Pipeline table (B′ / C / D4) and train-whitened vs test-raw.
- Nine-column layout, $r_{\text{col}}$, zero-pad vs periodic shift.
- Patch-size rationale tied to $\sigma_S$ and column ring.
- Stage C: classical stimulus, smoothstep aperture, cold-start, $4 \times 8$
  ori–phase grid, centre-column read-out $\tau_o = 5^{\circ}$.
- Run-time lesions ($k_S, k_V \to 0$) vs structural $W$ changes.
- D4 centre diameter 20 px (distinct from Stage C sweep).
- Cold-start default vs when continuation is appropriate.
- `RF_TAG` / reproducibility for each figure.

Numbers, parameter symbols, and equations above are written so they
can be lifted directly into the methods text with only minor stylistic
rewording. Script names are given in backticks for a reproducibility
table.