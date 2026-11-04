# What the four-population Hebbian SSN does — a readable walkthrough

This is a plain-prose companion to the technical spec. It explains, in order,
how the four-population network (E, P, S, V) is constructed and run, why each
step is taken, and where things currently stand.

Throughout, I use the partition from the technical note: the **reference** cells
are the pyramidal and PV populations, R = {E, P}, and the **latent**
interneurons are SOM and VIP, Z = {S, V}. The structural target C₊ is the
(rectified, normalised) covariance of the excitatory responses to natural images
— the Hebbian "who-fires-with-whom" matrix among E cells.

The whole procedure separates cleanly into three stages: first we *learn* a
connectivity kernel, then we *build* a fixed weight matrix from it, and finally
we *simulate* the network. Learning happens only in the first stage; once the
weights are built they never change.

## Stage one: learning the interneuron kernel

The recurrent excitatory connectivity is Hebbian, meaning the E→E weights are
proportional to the response covariance C₊. The difficulty is that E cells also
influence one another *indirectly*, through the interneurons: an excitatory cell
drives SOM, and SOM in turn feeds back onto the excitatory cells. This indirect
path is a loop with two legs, and the two legs multiply. If we want the indirect
loop to reproduce the same Hebbian term C₊ as the direct connection, each leg
must carry the square root of C₊ rather than C₊ itself, because

>  √C₊ · √C₊ = C₊ .

So the object we need to learn is a matrix H that behaves like a square root of
C₊. Two requirements pin it down. First, it must satisfy

>  H Hᵀ ≈ C₊ ,

so that the loop closes correctly. Second, all of its entries must be
non-negative, H ≥ 0, so that a single interneuron is purely inhibitory and Dale's
law is respected.

We obtain H as the steady state of a competitive Hebbian learning rule with two
phases — a stimulus-driven *wake* phase and a noise-driven *sleep* phase. During
wake, synapses are potentiated in proportion to stimulus-driven coactivity, which
builds up the covariance term C₊H. During sleep, the network runs on its own
internally generated activity and synapses are depressed in proportion to that
self-reverberation, which contributes the term H Hᵀ H. The net change is the
difference of the two,

>  ΔH  ∝  C₊H  −  H Hᵀ H ,   then   H ← max(H + η ΔH, 0) ,

where the first term is the wake potentiation, the second is the sleep
depression, and the rectification max(·, 0) enforces non-negativity at every
step. This rule uses only products of activities — there is no division of one
matrix by another anywhere in it — so it is the form one can imagine a network
implementing. Learning stops when potentiation and depression balance,
C₊H = H Hᵀ H, which is exactly the condition

>  H Hᵀ = C₊

that we wanted. In practice it converges to a reconstruction error of about
0.4%, with all weights non-negative.

There is also a faster, purely numerical way to find the same H, namely the
multiplicative update

>  H ← H ⊙ (C₊H) ⁄ (H Hᵀ H) ,

where ⊙ and the division are taken **entry by entry** (this is *not* a matrix
inverse). This is just an offline solver: it reaches the same fixed point and is
convenient because it keeps H non-negative without needing a learning rate. We
checked that the additive (network) rule and the multiplicative (solver) version
converge to the same factorisation, agreeing to about one percent. The kernel H
is computed once and stored, so later runs reuse it.

## Stage two: building the weight matrix

With H in hand, the full connectivity matrix W is assembled one block at a time,
where each block describes the connections from one population to another. Every
block has the same three-part form,

>  W_ab  =  sign_b  ×  g_ab  ×  K_ab ,

in which the sign is fixed by Dale's law (+ when the presynaptic population is
excitatory, − when it is inhibitory), the scalar g_ab is a gain that sets the
overall strength of that pathway, and K_ab is the connectivity pattern. The gains
are the only quantities tuned by hand; the patterns come from the data (C) or
from learning (H).

For the direct connections within the reference block — the E and P recurrence —
the pattern is simply the corresponding covariance, so these blocks remain
Hebbian in the ordinary sense. For the interneuron connections the pattern is the
learned kernel, but its orientation matters. A connection running *from* an
interneuron back to the reference cells uses H, while a connection running *to* an
interneuron from the reference cells uses its transpose Hᵀ. The reason is
precisely the loop closure: travelling E → S → E multiplies the two legs, and
with this choice of orientation the product is

>  W_ES · W_SE  =  H · Hᵀ  ≈  C₊ ,

which is the indirect path correctly reproducing the direct Hebbian term. This is
the four-population construction of the technical note in the simplest case, where
the lateral connections among interneurons are switched off and the feedforward
and feedback projections are taken to be transposes of one another. (Had we used
the same H on both legs, the loop would instead compute H · H, which bears no
relation to C₊ — a check confirms this is about 94% wrong, against 0.4% for the
correct orientation.)

The connections that are actually present are the following. The excitatory cells
receive recurrent excitation from themselves and inhibition from PV and SOM; PV
receives excitation from E and inhibition from itself and SOM; SOM receives
excitation from E and inhibition from VIP; and VIP receives excitation from E and
inhibition from SOM. Crucially, SOM and VIP receive no direct sensory input —
their feedforward drive is zero — so they are driven entirely by the recurrent
circuitry. SOM is the source of feedback inhibition onto the excitatory and PV
cells, while VIP influences the rest of the network only indirectly, by
inhibiting SOM and thereby releasing it (disinhibition).

## Stage three: simulating the network

Once W is built it is held completely fixed, and the network is run with the full
supralinear dynamics,

>  dx/dt = −x + W y + h ,    y = k · [x]₊² ,

where h is the feedforward input to the reference cells and [x]₊ denotes
rectification. The interneurons are simulated as genuine dynamical populations
with the same nonlinearity as the excitatory and PV cells; nothing about the
SOM–VIP loop is linearised or folded away in the simulation. No learning takes
place at this stage.

## Where things stand

The excitatory and PV populations behave as expected: their responses grow with
stimulus size and then show surround suppression, with the excitatory peak around
four hundred. The SOM and VIP populations, however, are currently almost silent.
This is a tuning problem rather than a flaw in the construction: the scalar gains
were originally chosen for an earlier version of the kernel whose overall scale
was about a hundred times different, so with the corrected kernel they no longer
push the interneurons above threshold. Re-tuning the interneuron gains on the
corrected network is the immediate next step.

## How this relates to the technical note

What we have implemented is the construction of the technical note in its
simplest setting: the lateral interneuron connections are switched off, and the
feedforward and feedback projections are transposes of one another, so that the
folded interneuron loop reduces to a non-negative factorisation of C₊ — exactly
the H we learn. We take C₊ itself from the existing pipeline (the covariance of
rectified receptive-field responses to whitened natural patches) rather than
re-deriving it from the wake/sleep rule; only the interneuron kernel H is learned
here. Two points remain open. The note itself raises a question about which
presynaptic trace should be paired with the dendritic echo during sleep, which is
a matter of biological plausibility and is independent of this implementation.
And the indirect loop through SOM contributes a term shaped like the E–E
covariance to the P ← E effective connectivity, whereas the direct P ← E block
uses the P–E covariance; reconciling these per-block covariances is a modelling
detail still to be settled.
