# Repair of the return-gap argument

2026-11-28. This replaces the general return-gap claim formerly called Theorem 1.2 in `THEORY_AND_HYPOTHESES.md`. The original four-way expression is a conceptual decomposition, not a proved numerical guarantee for this racing implementation. Its action-increment lag estimate omitted initialization; the source also has actuator memory.

## A proved actuator tracking lemma

Let the actuator be exactly

\[
z_{t+1}=\beta z_t+(1-\beta)q_t,\qquad 0\le\beta<1,
\]

where `q_t` is its commanded equilibrium. Define post-update error `e_t = ||z_{t+1}−q_t||`, initial mismatch `E_0=||z_0−q_0||`, and equilibrium changes `δ_t=||q_t−q_{t−1}||` for `t≥1`. For `0<γ<1`, with finite sums or absolutely summable discounted quantities,

\[
(1-\gamma)\sum_{t\ge0}\gamma^t e_t
\le
\frac{\beta}{1-\gamma\beta}
\left[(1-\gamma)E_0+(1-\gamma)\sum_{t\ge1}\gamma^t\delta_t\right].
\]

**Proof.** Direct substitution gives `e_0=βE_0`. For `t≥1`, insert and subtract `q_{t−1}` inside `β(z_t−q_t)`, giving `e_t ≤ βe_{t−1}+βδ_t`. Induction gives `e_t ≤ β^{t+1}E_0 + Σ_{k=1}^t β^{t−k+1}δ_k`. Multiply by `(1−γ)γ^t`, sum nonnegative terms, and evaluate the two geometric series. For a finite horizon, replacing the finite geometric sums by their infinite sums preserves the upper bound. ∎

If `q_t=q(a_t)` is `L_q`-Lipschitz, then `δ_t ≤ L_q ||a_t−a_{t−1}||`. If equilibrium also depends on state, `q(s,a)`, a state-change term is required: `δ_t ≤ L_{q,s}||s_t−s_{t−1}|| + L_{q,a}||a_t−a_{t−1}||`. Action smoothness alone cannot bound this latter contribution. This lemma applies separately to each actuator satisfying the stated linear contraction; it does not assert that L2F's asymmetric filter, nonlinear mixer and closed-loop dynamics satisfy one shared constant-β model.

**Initialization counterexample.** With constant `q_t=0`, `z_0=1`, `β=0.5`, action increments vanish but actuator error does not. With target plant `x_{t+1}=z_{t+1}`, source plant `x_{t+1}=a_t=0`, common `x_0=0`, and reward `r(x)=−x`, the absolute discounted return gap at `γ=0.9` is `γβ/(1−γβ)=0.8181818`. Dropping the initial term is therefore invalid. The regression test checks this case and random changing equilibria; the proof above supplies the mathematical justification.

## A valid, explicitly scoped return-gap identity

Let `X` be a **common augmented state space** on which both policy-induced processes are Markov. It must include actuator variables, in-flight action and observation queues, held sensor packets, task progress, and recurrent policy state where relevant. Let `P_S^π,P_T^π` be the policy-induced transition kernels and `r_S^π,r_T^π` their expected one-step rewards. Assume a common initial law `μ`, discount `γ∈(0,1)`, and bounded rewards. The same observation-to-action policy is used in each process; effects of its differing observations belong inside these induced kernels/rewards.

Writing `d_T^π=(1−γ)Σ_{t≥0}γ^t μ(P_T^π)^t`, the exact identity is

\[
J_T-J_S=\frac{1}{1-\gamma}\mathbb E_{X\sim d_T^\pi}
\left[r_T^\pi(X)-r_S^\pi(X)+\gamma(P_T^\pi-P_S^\pi)V_S^\pi(X)\right].
\]

**Proof.** Subtract the two Bellman equations:
`V_T−V_S=(r_T−r_S)+γ(P_T−P_S)V_S+γP_T(V_T−V_S)`.
Apply `(I−γP_T)^{-1}=Σ_{t≥0}γ^tP_T^t`, integrate against `μ`, and use the definition of `d_T`. Bounded rewards ensure convergence. ∎

For the convention `TV(P,Q)=sup_A |P(A)−Q(A)|`, if `|r_i|≤R_max`, `sup_X |r_T−r_S|≤ε_r` and `sup_X TV(P_T,P_S)≤ε_P`, it follows that

\[
|J_T-J_S|\le\frac{\varepsilon_r}{1-\gamma}
+\frac{2\gamma R_{\max}\varepsilon_P}{(1-\gamma)^2}.
\]

For distinct deterministic next states, the transition TV distance can equal one, making this bound vacuous. It is not automatically informative for two deterministic simulators. A physically meaningful embedding of normalized L2F rotor speeds and PyBullet RPM into one augmented state/metric must also be specified before application.

The factor 2 follows from `|∫V d(P−Q)|≤2||V||_∞ TV(P,Q)` and `||V_S||_∞≤R_max/(1−γ)`.

If instead `V_S` is known to be Lipschitz under a specified common metric, a Wasserstein bound can replace the TV step. That additional regularity is **not established for the implemented gate rewards**, and no numerical value for `ε_P` or the Lipschitz constants is estimated here. When augmented initial laws differ, add `(μ_T−μ_S)V_S` to the identity, with the target occupancy defined using `μ_T`; equality of visible position alone does not eliminate that term.

This identity and bound do not yield the old four-term formula automatically. A coupling and explicit operator bounds are needed to connect mechanics, lag, interface and observation errors to a shared transition metric. We therefore retain those four mechanisms as experimental motivation, not as a proved racing return bound.

## Delay and observation accounting

For any realized nonnegative integer delay, the deterministic triangle inequality gives

\[
\|a_t-a_{t-d_t}\|\le\sum_{j=0}^{d_t-1}\|a_{t-j}-a_{t-j-1}\|.
\]

Replacing the expectation of this random sum by `E[d] E[||Δa||]` requires additional stationarity/independence assumptions; discounted, transient trajectories do not justify it by themselves. The same caution applies to state increments accumulated during observation staleness. Under i.i.d. dropout and a stationary infinite past, ZOH has geometric extra age with mean `p/(1−p)`; reset transients need explicit treatment.

## Verification and interpretation

`real_sim/theory_checks.py` and `tests/test_report_repairs.py` check initialization, zero-memory and changing-equilibrium cases. They are implementation regression checks, not substitutes for the algebra above. Existing simulator checks of scalar delay stability, ZOH and delay-aligned residuals remain empirical results for their stated tasks. Neither they nor the new training experiments establish a universal smoothness-to-return guarantee.
