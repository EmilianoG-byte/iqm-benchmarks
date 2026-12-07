# Collapse of the estimated state to a pure state: an optimizer trap, and a remedy

Companion to [OPTIMIZATION.md](OPTIMIZATION.md), [VALIDITY.md](VALIDITY.md) and [FOUR_QUBIT_DEVICE.md](FOUR_QUBIT_DEVICE.md), written 2026-12-06 with Claude. The four-qubit rehearsal (FOUR_QUBIT_DEVICE 7.9) showed an estimated state that is exactly pure although the data resolve its impurity. This file answers one question:

> Why does the fit return a pure state, in which fits does it happen, and how can the optimizer avoid it?

It concerns the fit procedure as such (`mGST.trust_region` via `run_optimization_workflow`), not one number of qubits. Numerical results: notebook [`../state_collapse.ipynb`](../state_collapse.ipynb). **Provenance convention** as in the other files: **[Source: …]** literature, marked **(checked)** if compared with the text; **[Derived here]**; **[Numerical: …]**; **[Inferred]** a reading of numerical results that is not tested on its own.

---

## Contents

0. [Terms and symbols](#0-terms-and-symbols)
1. [Answers in brief](#1-answers-in-brief)
2. [Where it happens](#2-where-it-happens)
3. [Mechanism](#3-mechanism)
4. [The trajectories](#4-the-trajectories)
5. [Consequences for earlier results](#5-consequences-for-earlier-results)
6. [Remedies, tested at two qubits](#6-remedies-tested-at-two-qubits)
7. [Open, to decide](#7-open-to-decide)
8. [Files](#8-files)

---

## 0. Terms and symbols

| Term | Meaning |
|---|---|
| 1Q, 2Q, 4Q | one, two, four qubits |
| SPAM, POVM | state preparation and measurement; positive operator-valued measure (the measurement model) |
| $B$, $\rho = BB^\dagger$ | the state root, a $d\times r$ matrix with $\lVert B\rVert_F = 1$, and the state; $r = 4$ is the model's state rank, $d = 2^n$ |
| $\lambda_1\ge\lambda_2\ge\dots$ | eigenvalues of $\rho$; "collapsed": $\lambda_k\le10^{-10}$, numerically zero (the fits end at $10^{-21}$–$10^{-14}$) |
| deviance | $D = 2m\sum_{c,i}f_{ci}\log(f_{ci}/p_{ci})$; twice the cost above the saturated model, in nats. A gap of 10 in $D$ is 5 nats |
| $G$ | the Hermitian gradient of $D$ with respect to $\rho$, at fixed gates and POVM. $D$ depends on $\rho$ only through $p$, which is linear in $\rho$ |
| slope | $s(u) = \langle u\vert G\vert u\rangle - \operatorname{tr}(G\rho)$: the derivative $dD/dt$ at $t = 0$ of $\rho_t = (1-t)\rho + t\,\lvert u\rangle\langle u\rvert$, for a unit vector $u$ orthogonal to the support of $\rho$. "Most negative slope": the minimum over such $u$, $\lambda_{\min}(Q^\dagger GQ) - \operatorname{tr}(G\rho)$ with $Q$ an orthonormal basis of the complement. $s<0$: the data, with the gates and POVM of that moment, want more weight on $u$ |
| block | the optimization of one operator (POVM, Kraus operators or state) within an outer iteration, in this order; each block takes up to 5 inner trust-region steps with 10 conjugate-gradient iterations each |
| cold start | 2Q: the perturbed target of script 17 (`get_initial_gate_set_for_optimization`, state mixed with 1 % identity: $\lambda_{2,3,4} = 2.5\times10^{-3}$). 4Q: `device_fit.perturbed_target` (state after a random channel of strength 0.1: $\lambda_{2,3,4} = 1.1, 0.64, 0.39\times10^{-3}$) |
| oracle fit | the fit of OPTIMIZATION.md started at the truth, 60 outer iterations, 0.02 nat: on each 2Q dataset the best maximum found by any start |
| T3, tight, converged | stopping rules. T3: at most 20 outer iterations, stop below 1 nat or relative change $10^{-3}$. Tight: at most 60, 0.02 nat, $10^{-6}$. Converged: at most 60, $10^{-4}$ nat, $10^{-8}$ (OPTIMIZATION.md "cold, converged") |
| injection step | the rank-increasing step of Section 6.1 |

---

## 1. Answers in brief

1. **It happens in almost every fit from a cold start, at every number of qubits.** At 2Q, $\lambda_2$ is zero in 82 of 84 cold fits at noise 0.15–0.6, where the truth has $\lambda_2 = 2.5\times10^{-3}$–$3.8\times10^{-2}$; at noise 0.3 the oracle and warm fits keep it in 10 of 10. At 4Q, it is pure in all four rehearsal fits and in the February 2026 device fit. In 73 of 100 replicates of the 1Q device bootstrap, the second eigenvalue is zero although the replicates were simulated with 0.002 ([Section 2](#2-where-it-happens)).
2. **It is not the start of the state, and not the state as such: it is whichever SPAM operator is fitted second.** A 2Q start with the state 12× more mixed than usual, or exactly at the true state and POVM, collapses as well. With the blocks in the order state → Kraus → POVM instead of POVM → Kraus → state, the *POVM* collapses to a projective measurement in its first block and the state stays (too) mixed ([Section 3.3](#33-why-the-state-and-not-the-povm-or-the-gates)).
3. **Why the operator fitted second collapses.** Preparation and measurement errors have almost the same effect on the data: they can be told apart only through the gates. In the first outer iteration the gates are still far off, so the SPAM block that runs first takes up all of the preparation-and-measurement error: the POVM's small eigenvalues sum to 0.91 after its first block, against 0.076 in the truth. When the second SPAM block runs, the error is already explained, and any impurity of its own makes the fit worse: the slope toward rank 1 is large and positive ($+1.4\times10^5$ at 2Q, $+4\times10^4$ at 4Q). In the factorized parametrization an eigenvalue is a squared amplitude, so the deviance is quadratic in that amplitude and a Newton step lands at zero: within one block the small eigenvalues fall from $10^{-3}$ to $10^{-14}$–$10^{-19}$ ([Sections 3.1](#31-why-it-collapses-a-newton-step-onto-the-boundary), [3.3](#33-why-the-state-and-not-the-povm-or-the-gates)).
4. **Why it never comes back.** At a rank-deficient root, the gradient and every Hessian-vector product leave its kernel unchanged. So no trust-region step can raise the rank again, even after the slope has turned negative, which in the 2Q cold fit happens at outer iteration 13 ([Section 3.2](#32-why-it-does-not-come-back-an-invariant-set)). The first block's choice is permanent; the other SPAM operator stays too noisy to compensate (POVM 0.155 instead of 0.076 at the end).
5. **The gates do not collapse** in either order. Gate errors grow with the sequence length, which no preparation or measurement error can imitate, so the data ask for incoherent gate weight from the first Kraus block on: it rises steadily from 0.0024 to the truth's 0.0215 and never falls toward zero.
6. **It explains the "worse maximum" of OPTIMIZATION.md.** In 9 of the 10 cold "converged" 2Q fits there, the state is pure and the fit ends 12–36 deviance units (6–18 nats) below the oracle fit ([Section 5](#5-consequences-for-earlier-results)).
7. **Restore repairs the trap, but only later, and it needs iterations.** After each state block that ends with a collapsed state, it checks whether mixing in a missing direction would lower the deviance; if so it mixes in a small amount, which gives the trust region a nonzero amplitude to work with again ([Section 6.1](#61-the-remedies)). It does not prevent the collapse; it undoes it once the data ask for a mixed state, at outer iteration 9–13 at 2Q. At equal iteration counts on ten 2Q datasets: with 20 iterations (T3) it ends 25–43 above the best maximum against 35–62 without it (median 34 against 44): both far off; with 60 iterations, 0–5 against 12–325 (median 1 against 23) ([Section 6.3](#63-restore-on-ten-datasets-at-equal-iteration-counts)).
8. **Holding both SPAM operators fixed for the first outer iterations ("freeze") avoids the trap altogether, and works better than restore.** With the gates fitted first, the first POVM block takes only its share of the SPAM error (0.03 instead of 0.91), and the state block that follows has no reason to collapse. On ten 2Q datasets, freezing for 2 outer iterations ends 4.9–8.3 from the best maximum with the T3 rule (median 7.0, against 34 with restore and 44 without a remedy), and −1.4 to +1.0 with the tight rule (median 0.1, against 1.1 and 23). One frozen iteration is already enough at 2Q: the first gate-only block alone climbs 98 % of the deviance of the whole fit ([Section 6.5](#65-holding-both-spam-operators-fixed-first-freeze)). Restore comes from the rank-increase step of Journée et al. (2010); [Section 6.4](#64-where-restore-comes-from-and-the-reason-for-each-step) gives its origin and the reason for each step.
9. **The gate elements are robust; the SPAM split is not.**
   - At 2Q the trap leaves the error statistics of the gate elements unchanged: coverage 95.3–96.4 % and 99.7–99.9 % within $\delta$ in every arm. But it moves single elements by up to 3σ, and the worst element grows from $1.2$ to $1.65\times10^{-2}$.
   - With freeze, the T3 stop is good enough for the gate elements: a median of 0.13σ from the best maximum, with the statistics of the oracle fit.
   - It is not good enough for a separate state and measurement: at T3 the readout error is 0.057, against 0.077–0.082 at the maximum ([Section 6.6](#66-what-the-trap-and-the-t3-stop-do-to-the-gate-elements-and-to-the-spam-split)).
10. **Extra SPAM-only iterations after the stop, with the gates held fixed, do not fix the split.** Thirty of them close 31 % of the way in readout error and then stall: they find the best SPAM operators for the gates of the T3 stop. The split is weakly determined by the data even at the maximum: fits of equal deviance differ by up to 0.012 in readout error, against a spread over datasets of 0.0066. Freeze with $k = 1$, now the default of `device_fit`, holds on all ten 2Q datasets ([Section 6.7](#67-spam-only-iterations-after-the-stop-they-do-not-fix-the-split)).
11. **Why the split is hard to pin down, and why the gate elements do not care.**
   - Moving depolarizing noise between state and measurement is a gauge transformation, $\operatorname{diag}(1, q, \dots, q)$ in PTM form. It leaves unital gates unchanged and scales only each gate's non-unital column by $q$.
   - So only the gates' non-unital parts, and the positivity and rank constraints, fix the split. Every GST protocol has this freedom: it is the "blame gauge" of Lin et al. and the "SPAM gauge group" of Nielsen et al.
   - For the gate PTM elements this means a change of at most about 0.05σ, and none in the entanglement infidelity ([Section 6.8](#68-why-the-spam-split-is-hard-to-pin-down-and-what-it-does-not-affect)).
12. **At 4Q, freeze with $k = 1$ removes the trap and changes nothing else** (2026-12-07; the four checkpoint-2 fits re-run on Baldur).
   - Every state ends mixed, and no mixing the model allows lowers the deviance: the slope is 0 to −4, against −7400 to −11 000 without freeze.
   - The gate elements move by a median of 0.13–0.16σ. Their statistics, and the 1.4× one-qubit incoherent weight of FOUR_QUBIT_DEVICE 7.5, are unchanged. The deviance gains only 15–36.
   - The split at the T3 stop is still off: state λ₂ and λ₃ are about 4 LAN widths below the truth's, and the readout error is 7–10 % low. Both SPAM operators are too clean.
   - A fit takes 2.1–3.0 h instead of 1.6–1.9 h ([Section 6.9](#69-freeze-at-four-qubits)).

---

## 2. Where it happens

[Numerical: survey of all saved fits, 2026-12-06. Collapsed: $\lambda_k\le10^{-10}$.]

| fits | start | true or simulated $\lambda_{2,3,4}$ | collapsed |
|---|---|---|---|
| 2Q refits (script 17), noise 0.15–0.6, 84 fits in 10 groups | cold | $2.5\times10^{-3}$–$3.8\times10^{-2}$ for $\lambda_2$ | $\lambda_2$ in 82 of 84 |
| 2Q refits, noise 0.025–0.1, 150 fits in 11 groups | cold | $\lambda_2 = 7\times10^{-5}$–$1.1\times10^{-3}$ | $\lambda_2$ in 114 of 150 (not all resolved, see below) |
| 2Q oracle fits, noise 0.3 | truth | $1.0\times10^{-2}$, $2.3\times10^{-3}$, $2.9\times10^{-4}$ | $\lambda_2$ in 0 of 10, $\lambda_3$ in 1, $\lambda_4$ in 10 |
| 2Q warm fits, noise 0.3 | near the truth | same | $\lambda_2$, $\lambda_3$ in 0 of 10, $\lambda_4$ in 10 |
| 4Q rehearsal (FOUR_QUBIT_DEVICE 7.9), 4 fits | cold | $1.3$, $0.87$, $0.46\times10^{-2}$ (8.8, 5.6, 2.9σ) | all three in 4 of 4 |
| 4Q device fit, February 2026 (rank 4/4/4, least squares) | perturbed target | unknown | all three |
| 2Q device fit, 2026-11-30 | perturbed target | unknown | $\lambda_3$, $\lambda_4$; $\lambda_2 = 9.6\times10^{-3}$ kept |
| 2Q device bootstrap, 50 replicates | perturbed target | $9.6\times10^{-3}$, 0, 0 (the estimate) | $\lambda_2$ in 0 of 50, median $6.5\times10^{-3}$ |
| 1Q device bootstrap, 100 replicates | perturbed target | $\lambda_2 = 2\times10^{-3}$ (the estimate) | 73 of 100 |

**Which zeros are wrong.** A zero is a legitimate estimate for an eigenvalue the data do not resolve: by the positivity fold of VALIDITY 4.4, the maximum-likelihood estimate of a rate resolved at $u$ standard deviations is zero with probability $\Phi(-u)$, so about half the time for an unresolved one. The oracle and warm fits at noise 0.3 show what the data resolve there: they keep $\lambda_2$ and $\lambda_3$ in 10 of 10 and drop $\lambda_4 = 2.9\times10^{-4}$. The cold fits drop all three. At 4Q the Fisher information at the truth resolves all three at 2.9–8.8σ, so the collapse probability is $\Phi(-u) = 7\times10^{-19}$, $10^{-8}$ and $2\times10^{-3}$ (FOUR_QUBIT_DEVICE 7.9); the fits collapse all three in 4 of 4. At low noise (0.025–0.1) the eigenvalues are not all resolved, and the table does not separate the two causes.

**Not affected in these fits:** the POVM effects and the Kraus operators. Their small eigenvalues are not zero in the 4Q fits (FOUR_QUBIT_DEVICE 7.9, Fig. 8c; 7.5: the one-qubit incoherent weight is 1.4× the truth, not zero). The argument of Section 3.2 applies to them too; Section 3.3 shows that the POVM collapses as well when it is fitted after the state.

---

## 3. Mechanism

### 3.1 Why it collapses: a Newton step onto the boundary

[Derived here.] Write $B = B_0 + a\,w\,e^\dagger$ with $w\in\mathbb C^d$ a unit vector orthogonal to the support of $\rho_0 = B_0B_0^\dagger$ and $e\in\mathbb C^r$ a unit vector in the kernel of $B_0$. Then $BB^\dagger = \rho_0 + |a|^2\,ww^\dagger$, and after the normalization $\lVert B\rVert_F = 1$,

$$\rho(a) = \frac{\rho_0 + |a|^2\,ww^\dagger}{1+|a|^2} = (1-t)\rho_0 + t\,ww^\dagger,\qquad t = \frac{|a|^2}{1+|a|^2}.$$

So the mixing weight $t$ is $|a|^2$ to leading order, and with the slope $s(w)$ of Section 0,

$$D(a) = D(0) + s(w)\,|a|^2 + O(|a|^4).$$

Along $a$ the deviance is a quadratic with its stationary point at $a = 0$: the gradient $2s\,a$ vanishes there. If $s>0$, $a = 0$ is a minimum along this direction for the current gates and POVM, and a Newton step $a\mapsto a - D'(a)/D''(a) = a - 2sa/2s = 0$ lands on it exactly. The trust region's truncated conjugate gradients solve the quadratic model of the cost, so within one block they take steps of this kind. This explains two observations:
- the eigenvalues fall by 1–5 orders of magnitude per inner step (2Q: $2.5\times10^{-3}\to9.5\times10^{-5}\to10^{-7}\to9\times10^{-12}\to4\times10^{-14}\to5\times10^{-19}$), not gradually;
- they end at $10^{-21}$–$10^{-14}$, the size of what remains of $|a|^2$ after a few such steps in floating point, not at small positive values.

The block is not wrong to do this: with $s>0$ the pure state is the better state for the gates and POVM of that moment. What makes it a trap is Section 3.2.

### 3.2 Why it does not come back: an invariant set

[Derived here.] Let $B$ have a kernel vector $e$, $Be = 0$ (rank below $r$). Every quantity the trust region uses keeps $e$ in the kernel:
- **Gradient.** The cost depends on $B$ through $\rho = BB^\dagger$, so its Euclidean gradient with respect to $\bar B$ is $\nabla = G_c B$, with $G_c$ the Hermitian gradient of the cost with respect to $\rho$. Hence $\nabla e = G_cBe = 0$.
- **Hessian-vector products.** For a direction $\Delta$ with $\Delta e = 0$, the derivative of $G_cB$ along $\Delta$ is $G_c\Delta + (\mathrm dG_c[\Delta B^\dagger + B\Delta^\dagger])\,B$. Applied to $e$ both terms vanish.
- **Riemannian projection and retraction.** The tangent projection on the sphere $\lVert B\rVert_F = 1$ subtracts a multiple of $B$, and the retraction normalizes $B + \Delta$. Both keep $(\cdot)\,e = 0$.

The truncated conjugate gradients start at $\Delta = 0$ and build their iterates from the gradient and Hessian-vector products. So every step satisfies $\Delta e = 0$, every new point satisfies $Be = 0$, and the rank of $B$ never increases. Moving out of the collapsed set would need a direction with $\Delta e \ne 0$, along which the cost changes only at second order ($s\,|a|^2$, Section 3.1); the gradient and Hessian-vector products of the method never produce one. In floating point the kernel components are $10^{-11}$–$10^{-7}$ in amplitude rather than zero, and with $s<0$ they would grow only in proportion to themselves.

The argument applies to every factorized operator of the model: the POVM roots and the Kraus operators (whose number fixes the Kraus rank) have the same structure.

**Relation to VALIDITY 4.4.** VALIDITY 4.4 describes the same fold, rate = amplitude², as a property of the *estimator*: for a rate the data do not resolve, the maximum of the likelihood often sits at zero. Here the fold acts on the *optimizer*: it holds at zero a rate that the data do resolve, because the maximum of the likelihood is not at zero but the iterates cannot leave it. FOUR_QUBIT_DEVICE 7.9 named the fold as the likely mechanism; this section makes it precise and adds the invariant set.

### 3.3 Why the state, and not the POVM or the gates

**The block order decides.** [Numerical: script 40, 2Q realization 0, cold start, T3 settings, 20 outer iterations; notebook Figure 2.] The same fit, once in the order of every fit so far (POVM → Kraus → state) and once as state → Kraus → POVM, with the small eigenvalues of all three operators recorded after every block:

![Block order](figures/state_collapse_block_order.png)

*(a) $\lambda_2$ of the state; (b) the smallest of the 12 small eigenvalues of the four POVM effects (the readout errors); (c) the mean incoherent weight of the six gates (Choi eigenvalues 2–4 over $d$). Grey dashed: the truth. Orange: POVM → Kraus → state; aqua: state → Kraus → POVM.*

| | POVM → Kraus → state (as so far) | state → Kraus → POVM | truth |
|---|---|---|---|
| first SPAM block | POVM: its small eigenvalues sum to 0.913 | state: $\lambda_{2,3,4} = 9.3, 7.6, 6.4\times10^{-2}$ | POVM 0.076; state $1.0\times10^{-2}$, $2.3\times10^{-3}$, $2.9\times10^{-4}$ |
| second SPAM block | state collapses ($\lambda_{2,3,4}\approx10^{-19}$) | POVM collapses: all 12 small eigenvalues $\approx10^{-17}$, a projective measurement | |
| after 20 iterations | state pure; POVM sum 0.155 | POVM projective; state $1.5\times10^{-2}$, $8.6\times10^{-3}$, $3.9\times10^{-3}$ | |
| mean incoherent weight of the gates | 0.0215 | 0.0217 | 0.0214 |
| $D$ at the end | 1182.2 | 1213.4 | best maximum 1144.4 |

**Why the first SPAM block takes everything** [Derived for the empty circuit; Inferred for the general case]. For the empty circuit the outcome probabilities are $p_i = \operatorname{tr}(E_i\rho)$: a preparation error (weight $\epsilon$ on $|1\rangle$ instead of $|0\rangle$) and a readout error ($E_1$ detecting $|0\rangle$ with probability $\epsilon$) give exactly the same $p$. Gates tell them apart, because a gate moves the preparation error before it reaches the measurement while the readout error stays at the end. When the gates are far from right, as in the first outer iteration, this distinction is weak, and the block that runs first fits the whole preparation-and-measurement error, plus part of the gate error: its 0.913 is 12× the truth's 0.076.

**Why the second SPAM block collapses.** When the second SPAM block runs, the error it could describe is already described. Impurity of its own then predicts more error than the data show, so the slope toward rank 1 is positive and large: for the state $+1.4\times10^5$ at 2Q (and $+4.2\times10^4$ at 4Q, where the gates have had one Kraus block: deviance 44 900 against 27 000 at the end). Section 3.1 turns this into a collapse within one block, Section 3.2 makes it permanent. The slope falls as the gates improve and turns negative at 2Q at outer iteration 13; at the end of the 2Q fit it is about −1700, at the end of the 4Q rehearsal fits −7400 to −11 000 (FOUR_QUBIT_DEVICE 7.9). From then on, without the trap, the error would flow back from the first SPAM operator to the second over the iterations; the first one indeed drifts toward the truth (POVM sum 0.913 → 0.155, panel b), but the second cannot take it up.

**Why the start of the state does not matter.** The state's start is overwritten by the first SPAM block's choice: from the cold-start gates with the true state and POVM, the first state block collapses the true state too (Figure 1a, aqua), and a state 12× more mixed collapses one block later. What matters is how far the gates are from right when the second SPAM block first runs. From the truth (oracle, all three operators right), the 2Q slope is small (+338) and the resolved eigenvalues survive. At 4Q even the start at the truth sees positive slopes ($+2.7$ and $+2.1\times10^4$) at both state blocks, because the POVM and Kraus blocks before them move away from the truth toward the maximum of the likelihood.

**Why the gates do not collapse.** A gate's incoherent error acts once per application, so its effect grows with the sequence length; no preparation or measurement error can imitate that. The data therefore ask for incoherent gate weight from the first Kraus block on, in both orders: the mean weight rises from 0.0024 (start) to 0.0215 (truth 0.0214) and never moves toward zero (panel c). The smallest Choi eigenvalue of any gate stays above $2\times10^{-4}$ throughout.

---

## 4. The trajectories

[Numerical: scripts 37 (2Q, noise-0.3 truth, design $N = 600$, $m = 2200$, $L_{\max} = 28$, realization 0, T3 settings) and 38 (4Q rehearsal dataset 0, $N = 2300$, $L_{\max} = 40$, $m = 430$, first two outer iterations, run on the laptop, 17–20 min each); notebook Figure 1.] Every accepted inner step of every state block is recorded with its eigenvalues and slopes.

![State eigenvalues and slopes during the fit](figures/state_collapse_trajectories.png)

*(a) 2Q, $\lambda_2$ at every accepted inner step of every state block, five initial points. (b) 2Q, most negative slope at the start of each state block (symmetric log scale). (c) 4Q, $\lambda_2$ (solid) and $\lambda_4$ (dashed), two initial points; grey: the truth. (d) 4Q, most negative slope at the start of the two state blocks.*

| setup | start | $\lambda_{2,3,4}$ at start | after the first state block | at the end | most negative slope: first block; last block | $D$ at the end |
|---|---|---|---|---|---|---|
| 2Q | cold | $2.5\times10^{-3}$ ×3 | $10^{-19}$ | 0 | $+1.4\times10^5$; $-1659$ | 1182.2 |
| 2Q | cold, state mixed 12× more | $3\times10^{-2}$ ×3 | $7.5\times10^{-4}$, $2\times10^{-6}$, $4\times10^{-7}$ | 0 | $+1.4\times10^5$; $-1760$ | 1185.1 |
| 2Q | cold gates, true state and POVM | $1.0\times10^{-2}$, $2.3\times10^{-3}$, $2.9\times10^{-4}$ | $10^{-15}$–$10^{-18}$ | 0 | $+1.2\times10^5$; $-1641$ | 1180.3 |
| 2Q | oracle (all at the truth) | same | $9.1\times10^{-3}$, $2.1\times10^{-3}$, $5\times10^{-4}$ | $8.3\times10^{-3}$, $2.2\times10^{-3}$, 0 | $+338$; $+151$ | 1148.8 |
| 2Q | cold, then state remixed by hand | as cold; after 20 iterations $\rho\to0.96\rho + 0.04\,I/4$ | — | $1.1\times10^{-2}$, $5.5\times10^{-3}$, $9\times10^{-4}$ | $+1.4\times10^5$; $+1270$ | 1152.8 |
| 4Q | perturbed target (rehearsal) | $1.1$, $0.64$, $0.39\times10^{-3}$ | $10^{-14}$ | $10^{-19}$ (outer 1) | $+4.2\times10^4$; $+1.9\times10^4$ | 30 812 (outer 1) |
| 4Q | truth | $1.31$, $0.87$, $0.46\times10^{-2}$ | $9.4$, $4.3$, $0.70\times10^{-3}$ | $6.8\times10^{-3}$, $2.0\times10^{-3}$, $2\times10^{-9}$ (outer 1) | $+2.7\times10^4$; $+2.1\times10^4$ | 27 320 (outer 1) |

- **2Q.** All three cold starts lose the state's impurity in the first or second state block, whatever the state's start. The oracle fit keeps the two resolved eigenvalues. Remixing by hand after the collapsed fit escapes the trap: the eigenvalues come back near the truth and the deviance falls by 29, to within 4 of the oracle start with the same T3 settings (1148.8) and 8 of the oracle fit of OPTIMIZATION.md (1144.4) (Figure 1a, magenta).
- **4Q.** The rehearsal start collapses in the first state block, as at 2Q. From the truth, $\lambda_4$ (2.9σ) is lost after two iterations and $\lambda_2$, $\lambda_3$ are falling; whether they settle, as at 2Q, is not known from two iterations.

---

## 5. Consequences for earlier results

- **OPTIMIZATION.md, "cold starts stop at a worse maximum".** [Numerical: notebook, Figure 4 data.] In 9 of the 10 cold "converged" 2Q fits (60 outer iterations, $10^{-4}$ nat) the state is pure, and the fit ends 12–36 above the oracle fit in deviance (6–18 nats). The "same cost to the millinat" of the cold tight and converged runs is the invariant set of Section 3.2. The tenth dataset (realization 4) is a different failure: its state is *more* mixed than the truth's ($\lambda_2 = 2.8\times10^{-2}$) and it ends 325 above the oracle fit. Its cause is not explained here, but the cold fit with restore avoids it as well (Section 6.3).
- **The 4Q rehearsal (FOUR_QUBIT_DEVICE 7.9).** The gate elements are not affected (all within $\delta$), but the state infidelity comes out 0.010 against 0.036, with the impurity moved into the measurement. Separate state and measurement errors from such a fit are not meaningful. The part of the shortfall of $\Lambda/n_{\rm id} = 0.48$ (7.3) that this explains is unknown at 4Q.
- **The 1Q and 2Q device results (TRANSFERABILITY 3.6).** Both device estimates kept their largest small eigenvalue. The bootstraps did not reproduce it reliably: 73 of 100 1Q replicates zeroed $\lambda_2$; the 2Q replicates kept it but at a median of $6.5\times10^{-3}$ against $9.6\times10^{-3}$. The bootstrap spreads of SPAM quantities are therefore affected. For the gate elements, refits at 2Q with and without the trap have the same error statistics (Section 6.6), so the gate-element results of these runs stand; the bootstrap spreads themselves were not recomputed.
- **Fisher widths at an estimate.** At a collapsed state the Fisher information drops the collapsed directions (VALIDITY 4.4, P1). Widths at an estimate need a regular point: either a fit that avoids the collapse, or a small perturbation of the state as VALIDITY recommends.

---

## 6. Remedies, tested at two qubits

### 6.1 The remedies

[Numerical: script 39, the 2Q setup of Section 4, cold start throughout.] Implemented in the playground by wrapping `trust_region._optimize_single_operator`; nothing in `src/` changes.

**What restore does, in words.** It does not stop the collapse in the first state block; that collapse is, at that moment, what the data want (Section 3.3). It repairs it once the data want a mixed state again. After every state block it checks whether the state has fewer nonzero eigenvalues than the model allows (4). If so, it asks for every direction $u$ orthogonal to the current state: would the deviance fall if a little of $\lvert u\rangle\langle u\rvert$ were mixed in, with the gates and POVM as they are? That is the slope $s(u)$, available in closed form from one gradient. If some directions have negative slope, it mixes the best of them in with a small weight $t$ (tried on a grid, kept only if the deviance falls). The state is then of higher rank again, with small but nonzero amplitudes in the root $B$, and the trust region of the following blocks can grow them, which it cannot do from exactly zero (Section 3.2). If every slope is positive, it does nothing. Cost per check: one gradient of the deviance with respect to $\rho$ and, only if a slope is negative, up to 41 deviance evaluations.

In formulas:

- **Injection step** (used by polish and restore). [Derived here from Section 3.] At a state with $s$ eigenvalues above $10^{-8}$ and $s<r$: compute $G$ (one gradient of $D$ with respect to $\rho$), take the $r-s$ directions $u_j$ orthogonal to the support with the most negative slopes, keep those with negative slope, and mix them in with equal weights, $\rho_t = (1-t)\rho + \frac{t}{r-s}\sum_j\lvert u_j\rangle\langle u_j\rvert$. $t$ is chosen on a geometric grid $10^{-5}$–$0.1$ (41 points) by the smallest $D$ at fixed gates and POVM, and the step is kept only if $D$ decreases. If every slope is positive, the pure state is locally optimal and nothing is injected. The step can therefore not make the cost worse.
- **Polish:** the plain fit, one injection step, then a second plain fit.
- **Restore:** an injection step after every state block whose state is rank-deficient.
- **Delay $k$:** the state is held fixed during the first $k$ outer iterations.
- **Delay and restore:** both.
- **Freeze $k$:** both SPAM operators (state and POVM) held fixed during the first $k$ outer iterations, with the stopping rules suspended meanwhile (Section 6.5).

### 6.2 Realization 0

![Remedies on 2Q realization 0](figures/state_collapse_remedies.png)

*Deviance of each fit's end point above the oracle fit, 2Q realization 0. Grey: no remedy.*

| remedy | settings, cap | outer iterations | $D - D(\text{oracle fit})$ | $\lambda_{2,3,4}$ at the end |
|---|---|---|---|---|
| none | T3, 20 | 20 | +37.9 | 0, 0, 0 |
| none | T3, 40 | 28 | +21.7 | 0, 0, 0 |
| none | converged, 60 (OPTIMIZATION.md) | 60 | +15.2 | 0, 0, 0 |
| polish | T3, 20 + 20 | 20 + 12 | +8.6 | $3.8\times10^{-3}$, 0, 0 |
| restore | T3, 20 | 20 | +35.1 | $1.1\times10^{-3}$, 0, 0 |
| restore | T3, 40 | 31 | +9.1 | $3.8\times10^{-3}$, 0, 0 |
| restore | tight, 60 | 60 | **−0.1** | $7.0\times10^{-3}$, $6.3\times10^{-4}$, 0 |
| delay 5 | T3, 40 | 29 | +21.3 | 0, 0, 0 |
| delay 13 | T3, 40 | 30 | +8.1 | $4.7\times10^{-3}$, 0, 0 |
| delay 5 and restore | T3, 40 | 32 | +8.5 | $3.9\times10^{-3}$, 0, 0 |
| oracle fit (reference) | tight, 60 | — | 0 | $8.0\times10^{-3}$, $2.0\times10^{-3}$, 0 |

1. **Every remedy waits for the slope.** An injection is possible only once the slope is negative, at outer iteration 13 here. Restore injects there (and in the tight run a second time, at iteration 43, which brings back $\lambda_3$). Delay works only if the state is held until then: $k = 5$ collapses as soon as the state is released, $k = 13$ works. Restore finds the right moment by itself, so delay adds nothing.
2. **The remedy needs iterations after the injection.** With the T3 cap of 20, restore injects at 13 and has no time left (+35.1). With 40 it ends at +9.1, with the tight settings at the oracle fit's maximum. At the T3 settings the relative-change rule stops all remedies at about +8–9 with $\lambda_3$ still collapsed.
3. **Polish is as good as restore at the T3 settings** here, but it injects only once, so a collapse that the second fit produces again stays (in the tight restore run a second injection was needed).

### 6.3 Restore on ten datasets, at equal iteration counts

[Numerical: script 39 with `--remedy restore`, realizations 0–9: T3 with 20 outer iterations (about 95 s each) and tight with 60 (about 285 s each); notebook Figure 4. No remedy with the same iteration counts: the saved cold fits of script 17 on the same data and from the same start, tag "default" (T3, 20) and tag "conv" (60, $10^{-4}$ nat, $10^{-8}$). All four arms ran to their iteration cap on every dataset, so each pair compares fits with the same number of outer iterations; the stopping thresholds never acted.]

![Restore on ten 2Q datasets](figures/state_collapse_restore_ten_datasets.png)

*Distance from the oracle fit's maximum per dataset (symmetric log scale). Open circles: at most 20 outer iterations, T3; filled squares: at most 60 outer iterations. Grey: no remedy; blue: restore; aqua: freeze with $k = 2$ (Section 6.5).*

| realization | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 iterations, no remedy | 37.9 | 35.8 | 54.1 | 50.7 | 52.4 | 39.9 | 34.8 | 36.8 | 61.8 | 48.0 | 44.0 |
| 20 iterations, restore | 35.1 | 31.8 | 33.5 | 33.8 | 34.9 | 35.1 | 25.2 | 30.5 | 42.6 | 39.3 | 34.3 |
| 60 iterations, no remedy | 15.2 | 13.0 | 35.5 | 27.1 | 325.1 | 12.2 | 19.4 | 15.3 | 30.2 | 26.0 | 22.7 |
| 60 iterations, restore | −0.1 | 0.5 | 0.3 | 4.9 | 0.1 | 0.7 | 1.5 | 1.9 | 1.6 | 3.7 | 1.1 |
| restore at 60: $\lambda_2$ ($10^{-3}$) | 7.0 | 6.1 | 10.6 | 7.8 | 9.1 | 5.5 | 8.5 | 6.2 | 9.6 | 9.1 | |
| restore at 60: $\lambda_3$ ($10^{-3}$) | 0.63 | 1.0 | 1.6 | 0.30 | 0.60 | 1.7 | 1.6 | 1.4 | 0.57 | 0.43 | |
| restore at 60: injections at outer iteration | 13, 43 | 12, 39 | 10, 36 | 10, 40 | 10, 43 | 11, 31 | 11, 34 | 11, 32 | 9, 42 | 11, 46 | |

(Deviance above the oracle fit, $D - D(\text{oracle fit})$.)

1. **With 20 iterations restore helps every dataset, by 9 at the median, but both arms stay 25–62 from the best maximum.** The first injection comes at outer iteration 9–13 and leaves 7–11 iterations, and the cold fit converges slowly for a second reason, the conditioning of OPTIMIZATION 2. Without the trap the extra iterations pay off; with it, they do not: from 20 to 60 iterations the plain fit improves from a median of 44 to 23 and then stops improving (Section 5), the fit with restore from 34 to 1.
2. **With 60 iterations restore reaches the best maximum on every dataset**, to within 5 deviance units (median 1.1), against 12–36 for the nine collapsed plain fits and 325 for realization 4. The oracle fits have $\lambda_2 = 6.5$–$12\times10^{-3}$ and $\lambda_3$ up to $3.6\times10^{-3}$; restore ends at $\lambda_2 = 5.5$–$10.6\times10^{-3}$ and a smaller $\lambda_3$ (0.3–1.7 $\times10^{-3}$), still rising when the cap of 60 iterations stops every run. The remaining 0.1–5 units are the iteration cap, not the trap.
3. **Two injections every time**: the first when the slope turns negative (outer iteration 9–13), the second 21–35 iterations later for $\lambda_3$. None happened while the slope was positive. In 6 of the 600 checks the slope was only slightly negative (−14 to −23) and the smallest step on the grid, $t = 10^{-5}$, already raised $D$, so the step was rejected; the next block accepted it. The best $t$ was then below the grid; a finer grid, or $t$ from the quadratic model $D(t)\approx D_0 + st + \tfrac12ct^2$, would avoid the delay.
4. **Realization 4.** With restore, it does not end at the over-mixed local maximum of the plain cold fit (+325), but at the best maximum (+0.1). Why the plain cold fit ends there is not known (Section 7); freeze avoids it as well (Section 6.5).

### 6.4 Where restore comes from, and the reason for each step

**Origin.** Restore was put together in this work, on 2026-12-06, from the slope of Section 0, which was first computed to explain the trajectories of Section 4 (script 37). It is not a new idea. It is the rank-increase step of the low-rank method of Journée, Bach, Absil and Sepulchre, rewritten for a density matrix with a fixed rank $r$:

- **[Source: M. Journée, F. Bach, P.-A. Absil, R. Sepulchre, "Low-rank optimization for semidefinite convex problems", arXiv:0807.4423, published in SIAM J. Optim. 20, 2327–2351 (2010), doi:10.1137/080731359 (checked in the arXiv version; page numbers below are those of the arXiv PDF)].** They minimize a convex function $f(X)$ over positive semidefinite $X$ with linear constraints by writing $X = YY^T$ with $Y$ of $p$ columns, as our $\rho = BB^\dagger$. Their results used here:
  - **Theorem 3** (Section 3.1, p. 5 of the arXiv version): a local minimizer $Y$ gives the solution of the convex problem if and only if the "dual matrix" $S_Y = \nabla f(YY^T) - \sum_i\lambda_iA_i$ is positive semidefinite, with the multipliers of their eq. (8).
  - **Lemma 5** (p. 5): along a direction $Z$ with $YZ^T = 0$ (a new column, orthogonal to the old ones), the second-order change of the Lagrangian is $\operatorname{Tr}(Z^TS_YZ)$.
  - **Section 3.3 and Algorithm 1** (pp. 6–7): if $S_Y$ has a negative eigenvalue, append a zero column, $Y_0 = [Y\,|\,0]$. This point "is a saddle point … This can be a critical issue for many optimization algorithms." They give the descent direction $Z = [0\,|\,v]$ explicitly, with $v$ the eigenvector of the smallest eigenvalue of $S_Y$, so that the next optimization can leave it. They stop when $\lambda_{\min}(S_Y)\ge-\varepsilon$, with $\varepsilon = 10^{-12}$.
- **The analogy in quantum tomography** (not the source of restore, but the same invariance). [Source: J. Řeháček, Z. Hradil, E. Knill, A. I. Lvovsky, "Diluted maximum-likelihood algorithm for quantum tomography", Phys. Rev. A 75, 042108 (2007), arXiv:quant-ph/0611244, Section II, text before and at eq. (6) (checked).] The maximum-likelihood $R\rho R$ iteration, $\rho^{(k+1)} = \mathcal N[R(\rho^{(k)})\,\rho^{(k)}\,R(\rho^{(k)})]$, starts from the maximally mixed state, "which avoids any initial problems with zero $\mathrm{pr}_j$". [Derived here.] A multiplicative update of this kind cannot raise the rank, since $\operatorname{rank}(R\rho R)\le\operatorname{rank}\rho$, so a full-rank start is the usual protection. Section 4 shows why this protection is not enough here: the collapse happens in the middle of the fit, from any start.

**Why the theory applies to the state block.** [Derived here.] At fixed gates and POVM the outcome probabilities are linear in $\rho$, and $-\log$ is convex, so $D(\rho)$ is a convex function of $\rho$. The constraint $\operatorname{tr}\rho = 1$ is one linear constraint ($A_1 = I$, $b_1 = 1$ in their notation). Their eq. (8) then gives the multiplier $\lambda_1 = \operatorname{tr}(B^\dagger GB)/\operatorname{tr}(B^\dagger B)^2 = \operatorname{tr}(G\rho)$, so their dual matrix is

$$S = G - \operatorname{tr}(G\rho)\,I,\qquad\langle u\vert S\vert u\rangle = s(u),$$

and the slope of Section 0 is exactly a diagonal element of the dual matrix. Their Lemma 5 is the real-valued counterpart of Section 3.1: the second-order change along a new column $a\,w\,e^\dagger$ is $s(w)\,|a|^2$.

**Each step of restore, and why.** For each step: what it does, and the reason.

1. **When: after every state block, and only if the state is rank-deficient** (fewer than $r = 4$ eigenvalues above $10^{-8}$).
   - At full rank, every eigenvalue has a nonzero amplitude in $B$ and the trust region can move it; the trap of Section 3.2 exists only at a rank-deficient root.
   - Why after *every* state block rather than once: the slope turns negative only once the gates are good enough (2Q: outer iteration 9–13), which is not known in advance. A collapse can also recur: in the tight run of realization 0, a second injection at iteration 43 brought back $\lambda_3$ (Section 6.2).
   - Why the floor $10^{-8}$: collapsed eigenvalues end at $10^{-21}$–$10^{-14}$, and resolved ones at 2Q are above $10^{-4}$; $10^{-8}$ lies in the gap.
2. **Compute $G$**, the gradient of $D$ with respect to $\rho$, with the gates and POVM of that moment (one automatic-differentiation gradient).
   - By convexity, first-order information decides whether the current state is the best state for those gates and POVM (Theorem 3 of Journée et al. with their Lemma 1, the convex optimality conditions).
3. **Restrict $S$ to the orthogonal complement of the support and diagonalize it.**
   - The complement contains every direction the trust region cannot reach (Section 3.2); within the support it moves freely.
   - At a critical point of the block, $SB = 0$ (Journée et al., Lemma 2, p. 4: $(\nabla f - \sum_i\lambda_iA_i)Y = 0$), so the support lies in the kernel of $S$. Restricting therefore loses no negative direction, and it removes the zero eigenvalues of the support.
   - The minimum of $s(u)$ over unit $u$ in the complement is the smallest eigenvalue of the restricted matrix (Rayleigh quotient), and its eigenvector is the steepest direction to mix in: their $v$.
4. **If every slope is $\ge 0$, do nothing.**
   - Then $S\succeq0$ (on the complement by this test, on the support by step 3), and by Theorem 3 the collapsed state is the *global* minimizer of $D$ over all density matrices, at the current gates and POVM. Mixing anything in would raise $D$. This is the situation of the first outer iterations (Section 3.3): the collapse there is not an error of the block.
5. **If some slope is negative, take the $r-s$ most negative directions and keep those with negative slope** ($s$ the current rank).
   - A negative slope means the state is not a minimizer, and in the root $B$ it is a saddle point (Journée et al., Lemma 5 and Section 3.3; here Section 3.1 with $s<0$). The trust region cannot leave it, because its Krylov space never contains a direction with $\Delta e\ne0$ (Section 3.2).
   - Why up to $r-s$ directions and not one, as in Algorithm 1: their $Y$ gains one column per round, while our $B$ already has $r$ columns of which $r-s$ are empty. Filling all of them at once lets the next state block move all missing eigenvalues together.
6. **Mix them in, $\rho_t = (1-t)\rho + \frac{t}{k}\sum_j\lvert u_j\rangle\langle u_j\rvert$** ($k$ the number kept).
   - The same step as Journée et al.'s, written in $\rho$. Their step $B\to[B\,|\,\varepsilon v]$, renormalized to $\lVert B\rVert_F = 1$, gives $(\rho + \varepsilon^2vv^\dagger)/(1+\varepsilon^2)$: a mixture with $t = \varepsilon^2/(1+\varepsilon^2)$ (Section 3.1).
   - A convex mixture stays a density matrix (trace 1, positive) for every $t\in[0,1]$, so no projection is needed.
   - $dD/dt$ at $t = 0$ is the mean slope of the chosen directions, $\frac1k\sum_js(u_j) < 0$. So small $t$ lowers $D$.
   - [From memory, not checked] The same step, mixing in the minimizer of the linearized cost over the feasible set, is the Frank–Wolfe (conditional-gradient) step. Over density matrices, $\min_\sigma\operatorname{tr}(G\sigma) = \lambda_{\min}(G)$ at $\sigma = \lvert u\rangle\langle u\rvert$. [Derived here: for $\sigma = \sum_kp_k\lvert v_k\rangle\langle v_k\rvert$, $\operatorname{tr}(G\sigma) = \sum_kp_k\langle v_k\vert G\vert v_k\rangle\ge\lambda_{\min}(G)$.]
   - Equal weights: the simplest choice, not tuned. The following trust-region block sets the relative weights.
7. **Choose $t$ on a geometric grid $10^{-5}$–$0.1$ (41 points), by the smallest $D$ at fixed gates and POVM.**
   - The size of the step is not known in advance: the eigenvalues to restore range from $10^{-4}$ to $10^{-2}$, so a geometric grid covers all scales with few points.
   - [Derived here.] $D(\rho_t)$ is convex in $t$ (convex $D$ on a line segment), so a grid finds a step near the best one along that line.
   - The cap 0.1 keeps the state close to the one the gates and POVM were fitted with.
   - Weak point: since $dD/dt<0$ at 0, some small $t$ always lowers $D$. The 6 rejected injections of Section 6.3 had a negative slope but too small a gain for the grid's smallest step, $10^{-5}$. An exact one-dimensional minimization, which convexity makes easy, would remove these rejections.
8. **Keep the step only if $D$ decreases.**
   - The cost then never increases. The outer loop's stopping rules compare costs between outer iterations and assume they do not rise. Journée et al. take their zero-column start for the same reason: "to ensure a monotone decrease of the cost function" (Section 3.3).
9. **New root: the rank-$r$ factor of $\rho_t$** ($B = V\sqrt\Lambda$ from its eigendecomposition).
   - The new columns now have amplitudes $\sqrt{t/k}$, about $3\times10^{-3}$ for $t = 10^{-5}$, $k = 1$: nonzero, far above the floating-point remnants of Section 3.2.
   - The gradient of the next state block has components along them, so the trust region can grow or shrink them together with the other eigenvalues and with the full curvature. Restore sets only the directions, and a rough size.

**What restore does not do.**
- **It does not prevent the first collapse,** which at that moment is the optimum of the state block (step 4).
- **It acts only on the state.** In the order state → Kraus → POVM, the POVM would need its own version (Section 3.3). For the POVM roots the constraint is $\sum_iE_i = I$ rather than a trace, so the mixture of step 6 has to keep the effects summing to the identity; this is not worked out.
- **It does not choose when to stop.** It needs outer iterations after the injection (Section 6.3).

### 6.5 Holding both SPAM operators fixed first ("freeze")

**Idea.** Restore repairs the collapse after the fact. Freeze removes its cause (Section 3.3). During the first $k$ outer iterations, the POVM and state blocks return their input unchanged, so only the gates are fitted, with the state and POVM of the cold start (1 % depolarized). From outer iteration $k$ on, all three blocks run as usual, in the usual order. Delaying only the state (delay, Section 6.2) is not enough, because the POVM then takes up the whole SPAM error.

[Numerical: script 39 with `--remedy freeze --freeze k`; notebook Figures 3–5.] One change to the stopping rules was needed: they are suspended during the frozen iterations. Without this, the gate-only fit flattens out and the relative-change rule ended a $k = 10$ run at outer iteration 8, before the SPAM operators had been fitted at all ($D$ = 1883, above the truth).

**Realization 0, by $k$:**

| $k$ | T3, cap 20: $D - D(\text{oracle fit})$ | outer iterations | tight, cap 60 | outer iterations |
|---|---|---|---|---|
| 0 (no remedy) | +37.9 | 20 | +15.2 (converged rule) | 60 |
| 1 | +6.2 | 14 | | |
| 2 | +6.9 | 15 | +1.0 | 60 |
| 5 | +7.0 | 19 | +1.2 | 60 |
| 10 | +17.0 | 20 | +1.3 | 60 |
| restore (for comparison) | +35.1 | 20 | −0.1 | 60 |

![Freeze on realization 0](figures/state_collapse_freeze.png)

*2Q realization 0, T3 settings, after every block. (a) Total readout error of the POVM (sum of the 12 small eigenvalues of the four effects); (b) state $\lambda_2$; (c) state $\lambda_4$. Orange: no remedy (script 40). Yellow, aqua, magenta: freeze with $k = 1, 2, 5$. Grey dashed: the truth.*

**Ten datasets** ($k = 2$; Figure 4 above, aqua). $D - D(\text{oracle fit})$:

| realization | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T3, cap 20: no remedy | 37.9 | 35.8 | 54.1 | 50.7 | 52.4 | 39.9 | 34.8 | 36.8 | 61.8 | 48.0 | 44.0 |
| T3, cap 20: restore | 35.1 | 31.8 | 33.5 | 33.8 | 34.9 | 35.1 | 25.2 | 30.5 | 42.6 | 39.3 | 34.3 |
| T3, cap 20: **freeze** | 6.9 | 8.3 | 4.9 | 8.2 | 7.5 | 7.1 | 7.0 | 5.9 | 6.0 | 4.9 | **7.0** |
| outer iterations of freeze (T3 rule stopped it) | 15 | 16 | 15 | 16 | 15 | 17 | 16 | 14 | 16 | 17 | |
| cap 60: no remedy (converged rule) | 15.2 | 13.0 | 35.5 | 27.1 | 325.1 | 12.2 | 19.4 | 15.3 | 30.2 | 26.0 | 22.7 |
| tight, cap 60: restore | −0.1 | 0.5 | 0.3 | 4.9 | 0.1 | 0.7 | 1.5 | 1.9 | 1.6 | 3.7 | 1.1 |
| tight, cap 60: **freeze** | 1.0 | 0.5 | 0.0 | 0.1 | −0.1 | 0.1 | 0.2 | 0.0 | −1.4 | −0.0 | **0.1** |
| outer iterations of freeze | 60 | 60 | 56 | 59 | 58 | 60 | 60 | 60 | 60 | 44 | |

Wall time per fit: 100–160 s for T3 and 230–430 s for tight, with five fits in parallel on the laptop.

1. **Freeze prevents the collapse on every dataset.** No freeze fit ends with a pure state. $\lambda_2$ and $\lambda_3$ stay near the truth throughout. $\lambda_4$ ($2.9\times10^{-4}$ in the truth) falls slowly over many iterations, toward the oracle fit's value of zero, without the one-block drop of Section 3.1 (Figure 5c).
2. **The mechanism of Section 3.3 is confirmed.** After two gate-only iterations, the first POVM block takes a readout error of only 0.033–0.039. Without freezing it takes 0.913, and the truth is 0.076. From there, the POVM and the state share the SPAM error, and both approach the truth from below (Figure 5a, b). The slope of the first state block is therefore no longer large and positive, and the state does not collapse.
3. **At 20 iterations, freeze is far better than restore.** Freeze ends 4.9–8.3 from the best maximum (median 7.0), against 25–43 for restore and 35–62 without a remedy. It also stops earlier (14–17 iterations, on the T3 rule), whereas the other two arms ran to the cap. Restore has to wait for the slope to turn negative (outer iteration 9–13) and then needs further iterations; freeze has no such wait.
4. **At 60 iterations, freeze reaches the best maximum on every dataset**, at −1.4 to +1.0 (median 0.1). Restore reaches 1.1 at the median and up to 4.9. On realization 8 it ends 1.4 below the oracle fit's deviance, at a higher likelihood: the oracle fit, too, stops slightly short of the maximum.
5. **Realization 4 is solved as well.** The plain fit's over-mixed local maximum (+325 at 60 iterations) does not appear (+7.5 at T3, −0.1 tight).
6. **$k$ hardly matters between 1 and 5.** One gate-only outer iteration is enough here. $k = 10$ costs iterations: at the T3 cap of 20, it leaves only 10 for the SPAM operators (+17.0). Freeze with $k = 1$ amounts to running one Kraus block before any SPAM block. [Inferred, not tested:] the order Kraus → POVM → state might therefore do the same.
   - *Why one is enough* [Numerical: script 41, realization 0]. The first gate-only Kraus block climbs 98.3 % of all the deviance the fit climbs: $2.93\times10^5$ of $2.98\times10^5$ units. The second climbs $4.2\times10^3$ (1.4 %), the next three 139 together. After that one block, the first POVM block that is not frozen takes a readout error of 0.030 ($k = 1$); after two, 0.033; after five, 0.043; after ten, 0.042. All are below the truth's 0.076: with the SPAM operators frozen, the gates take up part of the SPAM error [Inferred], and the gates do not get trapped.
   - *What extra frozen iterations cost.* Each added about one outer iteration to the fit: 14, 15 and 19 outer iterations for $k = 1$, 2 and 5.
7. **Freeze costs nothing extra:** the frozen blocks are skipped, and the gate blocks dominate the run time anyway.

**What freeze does not guarantee.** [Inferred.] It relies on the cold-start gates becoming good enough within $k$ iterations for the SPAM split to be identifiable.
- At 4Q, whether one gate-only iteration is enough is not known. In the 4Q rehearsal, most of the start's misfit was in the SPAM operators: the first POVM block removed 93 % of the deviance between start and truth (FOUR_QUBIT_DEVICE 7.3). With the SPAM operators frozen, the first Kraus block faces this misfit too, and will take up part of it, as at 2Q.
- Two numbers of the 4Q check show whether this is harmless: the POVM readout error after the first block that is not frozen (at or below the truth's, as at 2Q), and the state eigenvalues after the first state block (no collapse).
- The trap of Section 3.2 also remains possible later in the fit, if a SPAM slope ever becomes large and positive again. Restore can cover that case, and the two remedies combine (`--remedy freeze_restore`, not run yet).

**In the code.** Freeze is implemented as a wrapper in script 39 (the SPAM blocks return their input; the stopping rules are suspended while frozen), and since 2026-12-07 in `device_fit.operators_held_fixed`, used by `device_fit.fit` with `freeze_outer = 1` by default. [Inferred, not checked:] `OperatorSchedule` in `mGST.typing` already allows per-iteration options for each operator, so a schedule with zero inner steps for the POVM and state during the first $k$ iterations might express freeze without a wrapper, if `_optimize_single_operator` accepts zero steps. The stopping rule would still need the suspension.

### 6.6 What the trap and the T3 stop do to the gate elements and to the SPAM split

[Numerical: script 41 on the saved fits of scripts 17 and 39, ten 2Q datasets, about 30 s. Widths: LAN and vT ($\tau = 2\tau_0$) at the truth, as in OPTIMIZATION 7. 1440 gate PTM elements per dataset, gauge-fixed to the target.] Two questions:
- Does the trap change the gate elements, which are what the design is for?
- With freeze, the T3 rule stops 5–8 units short of the best maximum. Does that matter?

**Gate elements.**

| fit | outer iterations | $D - D(\text{oracle fit})$, median | distance from the oracle fit in $\sigma^{\rm LAN}$: median; 99th percentile; largest | rmse $/\sigma^{\rm vT}$ | coverage of $\pm1.96\sigma^{\rm vT}$ | within $\delta$ | worst $\lvert\text{error}\rvert$ |
|---|---|---|---|---|---|---|---|
| no remedy, T3 | 20 | 44.0 | 0.25; 1.29; 3.1 | 0.889 | 95.3 % | 99.67 % | $1.65\times10^{-2}$ |
| no remedy, converged rule | 60 | 22.7 | 0.17; 1.07; 2.3 | 0.899 | 95.7 % | 99.83 % | $1.16\times10^{-2}$ |
| restore, T3 | 20 | 34.3 | 0.25; 1.29; 3.1 | 0.883 | 95.4 % | 99.67 % | $1.65\times10^{-2}$ |
| restore, tight | 60 | 1.1 | 0.07; 0.75; 1.5 | 0.880 | 96.1 % | 99.87 % | $1.29\times10^{-2}$ |
| freeze $k = 2$, T3 | 14–17 | 7.0 | 0.13; 0.83; 2.2 | 0.876 | 96.4 % | 99.88 % | $1.22\times10^{-2}$ |
| freeze $k = 2$, tight | 44–60 | 0.1 | 0.03; 0.70; 1.95 | 0.885 | 96.2 % | 99.89 % | $1.17\times10^{-2}$ |
| oracle fit | 60 | 0 | — | 0.885 | 96.4 % | 99.89 % | $1.18\times10^{-2}$ |

(rmse: over the ten datasets per element, then the median over elements, as in OPTIMIZATION 7, item 4. Coverage and within $\delta$: over all elements and datasets.)

**SPAM split.**

| fit | POVM readout error: median (range) | state $\lambda_2$ (median) | state $\lambda_3$ (median) |
|---|---|---|---|
| truth | 0.076 | $1.0\times10^{-2}$ | $2.3\times10^{-3}$ |
| no remedy, T3 | 0.155 (0.147–0.162) | 0 | 0 |
| freeze, T3 | 0.057 (0.051–0.070) | $1.10\times10^{-2}$ | $3.8\times10^{-3}$ |
| freeze, tight | 0.077 (0.061–0.085) | $1.04\times10^{-2}$ | $2.7\times10^{-3}$ |
| restore, tight | 0.093 (0.082–0.098) | $8.2\times10^{-3}$ | $0.8\times10^{-3}$ |
| oracle fit | 0.082 (0.066–0.087) | $1.00\times10^{-2}$ | $2.0\times10^{-3}$ |

1. **The trap leaves the error statistics of the gate elements unchanged, but it moves single elements.**
   - In every arm: rmse/$\sigma^{\rm vT}$ 0.876–0.899, coverage 95.3–96.4 %, and 99.67–99.89 % within $\delta$.
   - It moves single elements away from the best maximum: by a median of 0.17–0.25σ, and by up to 2.3–3.1σ.
   - At T3, the worst element is $1.65\times10^{-2}$ without a remedy, against $1.22\times10^{-2}$ with freeze and $1.18\times10^{-2}$ for the oracle fit. The "worst-element excess" of OPTIMIZATION 7, item 4 therefore came from the trap and the early stop together.
   - [Inferred] The trap puts impurity in the wrong SPAM operator, but the predicted probabilities stay right. At 4Q they matched the truth's to 0.29–0.44 standard deviations (FOUR_QUBIT_DEVICE 7.9), so the gates have no reason to move much.
2. **With freeze, T3 is good enough for the gate elements.**
   - The 5–8 units that T3 leaves move the elements from the best maximum by a median of 0.13σ (99th percentile 0.83σ).
   - The error statistics against the truth are those of the oracle fit.
   - The tight rule brings the median to 0.03σ, but it does not change the statistics.
   - The largest distances, about 2σ, are the same for freeze with T3 and with the tight rule. They lie in flat directions, where fits of practically the same deviance differ. They are not what T3 leaves undone.
3. **For the SPAM split, T3 is not enough.**
   - At the T3 stop, the split is still moving: readout error 0.057, against 0.077–0.082 (tight, oracle fit); $\lambda_3$ $3.8\times10^{-3}$, against $2.0$–$2.7\times10^{-3}$.
   - Both approach from the side where the frozen start leaves them (Figure 5).
   - Separate state and measurement errors need the tight rule, or a check that the split has stopped moving. SPAM-only iterations after the stop do not suffice (Section 6.7).
4. **No arm inflates the incoherent weight.** The ratio estimate/truth per gate is 0.96–1.06 in every arm, trapped or not. The 2Q data therefore do not show the 4Q systematic error (FOUR_QUBIT_DEVICE 7.5: 1.4× on the one-qubit gates), and they do not tie it to the trap either. At 4Q freeze does not change it: 1.42–1.48× with freeze against 1.41–1.51× without (Section 6.9).

**Why the T3 rule may carry over to 4Q** [Derived here; whether the remaining gap spreads over the elements in the same way is Inferred].
- The relative-change rule stops when one outer iteration lowers $D$ by less than $10^{-3}D$. The logs report "relative change in reducible cost"; at 4Q a gain of 17 at $D$ = 27 032 gave $6.4\times10^{-4}$ (FOUR_QUBIT_DEVICE 7.2).
- With $D$ at the estimate, about 1150 at 2Q and 27 000 at 4Q, the threshold per identifiable parameter is similar at the two sizes:
  - 2Q: $1.15/624 = 1.8\times10^{-3}$ units;
  - 4Q: $27/17\,376 = 1.6\times10^{-3}$ units.

### 6.7 SPAM-only iterations after the stop: they do not fix the split

**Idea.** The T3 stop leaves the split between state and measurement short of the maximum (Section 6.6, item 3). After the fit stops, continue with outer iterations in which the gates are held fixed and only the POVM and state blocks run. If the split still moves only because the SPAM blocks lack iterations, this finishes the job at a fraction of a full iteration's cost.

[Numerical: script 42, ten 2Q datasets, 2026-12-07.] The fit is `device_fit.fit`, the function of the 4Q fits: T3 rule, freeze with $k = 1$, then 30 SPAM-only outer iterations (`spam_polish_outer = 30`, stopping rules suspended).
- *Check of the code.* On realization 0 the new freeze in `device_fit` reproduces script 39 with $k = 1$: +6.18 against +6.2, 14 outer iterations.
- *Run time.* Main fit 72–113 s; 30 SPAM-only iterations 51–63 s.

| | at the T3 stop | after 1 | after 10 | after 30 SPAM-only iterations | freeze, tight rule ($k = 2$) | oracle fit |
|---|---|---|---|---|---|---|
| $D - D(\text{oracle fit})$, median (range) | 6.9 (5.8–11.9) | 6.6 | 6.3 | 6.2 (5.2–11.2) | 0.1 (−1.4 to 1.0) | 0 |
| POVM readout error, median (range) | 0.060 (0.051–0.070) | 0.062 | 0.065 | 0.066 (0.057–0.074) | 0.077 (0.061–0.085) | 0.082 (0.066–0.087) |
| state $\lambda_3$ ($10^{-3}$), median | 3.4 | | | 2.8 | 2.7 | 2.0 |

(Truth: readout error 0.076, $\lambda_3 = 2.3\times10^{-3}$.)

1. **Freeze with $k = 1$ holds on all ten datasets.** No state collapses ($\lambda_2$ = 7.5–11.7, $\lambda_3$ = 1.4–5.4 ×10⁻³ at the stop). The T3 rule stops after 14–18 outer iterations at a median of 6.9 from the best maximum, the same as $k = 2$ (7.0). The spread is somewhat wider: realization 2 ends at 11.9, against 4.9 with $k = 2$.
2. **The SPAM-only iterations stall early.** They close a median of 13 % (5–23 %) of the deviance gap between the T3 stop and the tight fit, and 31 % (26–53 %) of the change in readout error. Most of this comes in the first 10 iterations: between iterations 10 and 30, $D$ falls by 0–0.6. So they find the best SPAM operators for the gates of the T3 stop, and those are still far from the split at the maximum. [Inferred] The rest of the way needs the gates to move with the SPAM operators.
3. **The split is weakly determined by the data, even at the maximum.**
   - Fits at practically the same deviance disagree on it. On realization 8 the tight fit has readout 0.066 and the oracle fit 0.077, although the tight fit's deviance is 1.4 lower. On realization 9 they have 0.061 and 0.066 at equal deviance.
   - Over the ten datasets, the oracle fit's readout error has a standard deviation of 0.0066 around the truth's 0.076.
   - The T3 stop is 0.016 (against the tight fit) to 0.021 (against the oracle fit) below at the median: about 2.5–3 times that spread.
   - In the full fit with the tight rule, the readout error comes within 10 % of its final value only after 19–35 outer iterations, while $D$ changes by 0.4–2.2 from iteration 30 on (script 39 records). The split lies along a nearly flat direction of the likelihood.

**Why the split is weakly determined** is the subject of [Section 6.8](#68-why-the-spam-split-is-hard-to-pin-down-and-what-it-does-not-affect): moving depolarizing noise between state and measurement is a gauge freedom for unital gates.

**But the drift from the T3 stop to the maximum is not mainly that gauge move** [Numerical: script 43].
- The change in readout error corresponds to $p$ = −0.002 to −0.008.
- The predicted state changes have the right sign for $\lambda_3$, which falls in 8 of 10 datasets. But $\lambda_2$ rises in 4 of 10 datasets where the move predicts a fall.
- The gates' non-unital norms change by factors of 0.85–1.09 per gate, against a predicted 1.002–1.008.
- So the identity explains why the split can be weakly determined, but not the drift itself.

**Consequence for reporting the split (R4).** The SPAM-only continuation is not the fix. It stays in `device_fit` as an option, off by default. Section 7, item 2 lists what remains.


### 6.8 Why the SPAM split is hard to pin down, and what it does not affect

[Derived here, unless marked otherwise; the literature section at the end gives the same statements in published form.] Three reasons, from the simplest circuit to the model.

**1. The empty circuit cannot tell them apart** (Section 3.3). Without gates, a preparation error and a readout error give exactly the same outcome probabilities.

**2. Gates without a non-unital part cannot tell the depolarizing part apart either: for them the split is a gauge freedom.**
- Write a trace-preserving gate's Pauli transfer matrix (PTM) in blocks as $R = \begin{pmatrix}1 & 0\\ t & T\end{pmatrix}$. Here $t$ (column 0, rows $1..d^2-1$) is the non-unital part: $t = 0$ exactly when the gate maps the identity to itself, as unitary and Pauli channels do. $T$ is the unital block.
- The global depolarizing map is $D_p = \operatorname{diag}(1, q, \dots, q)$ with $q = 1 - p$. Then

$$D_p\,R\,D_p^{-1} = \begin{pmatrix}1 & 0\\ q\,t & T\end{pmatrix}.$$

- So the gauge transformation $G = D_p$ does three things, and leaves every outcome probability unchanged:
  - it scales the state's Pauli vector by $q$ (more mixed for $p > 0$);
  - it scales the effects' Pauli vectors by $1/q$ (sharper for $p > 0$);
  - it scales every gate's non-unital part by $q$, and leaves its unital block, and so every unital gate, unchanged.
- *With unital gates* the depolarizing part of the split is therefore not identifiable at all, within the range that positivity allows.
- *With our gates* only the non-unital parts tell the two apart. At 2Q they are small: $\lvert t_g\rvert$ = 0.014–0.020 on realization 0 (script 43). So the information is small, and the likelihood is nearly flat along the split (Section 6.7, item 3).
- *Why it is weakly identifiable rather than not at all.* In our model the move is not exactly available. The transformed gate need not be completely positive, and a rank-4 Kraus gate sits on the boundary of the completely positive set. At 4Q, $D_p(\rho)$ also has rank 16, outside the rank-4 state model. These constraints, and the non-unital parts, are what fix the split in the fit.

**3. SPAM errors are not amplified by depth** [Source: Nielsen et al. 2021, Section 6.2, p. 29 (checked)]. A gate acts up to $L$ times per circuit, so its estimation error scales as $O(1/(L\sqrt{m}))$. Preparation and measurement act once per circuit, so theirs scales as $O(1/\sqrt{m})$. (The paper writes $N$ for the repetitions of a circuit, which is $m$ here.)

**What the split does not affect: the gate PTM elements.**
- *Derived.* The gauge move changes only each gate's non-unital column, by the factor $q$; every other gate element is unchanged.
  - With $\lvert p\rvert$ = 0.002–0.008, the drift-equivalent values of script 43, and $\lvert t_g\rvert\le0.020$, that is at most $1.6\times10^{-4}$ per column vector. This is about 0.05 of the median vT width ($3.15\times10^{-3}$).
  - The unitary gauge fixing to the target does not remove this freedom, but it is this small.
  - The entanglement infidelity to a unitary target, $1 - \operatorname{tr}(R_{\rm target}^{\mathsf T}R)/d^2$, does not change at all: the target's non-unital column is zero, so the trace involves only the unital block.
- *Numerical* (Section 6.6). Fits whose split is off have the gate-element error statistics of the oracle fit. This holds for the T3 stop (readout error 0.016–0.021 low) and even for the trapped fits (pure state). At 4Q, the trapped rehearsal fits passed every gate criterion (FOUR_QUBIT_DEVICE 7.2, 7.9).
- *Caveats.*
  - The drift from the T3 stop to the maximum is not purely the gauge move (Section 6.7), so the derived bound alone does not cover everything; the numerical evidence does, at 2Q and for the trapped 4Q fits.
  - The trapped fits did move single elements by up to 3σ (Section 6.6, item 1). That came from the trap and the early stop together, not from the split as such.
  - The 1.4× incoherent weight on the 4Q one-qubit gates (FOUR_QUBIT_DEVICE 7.5) is not caused by the trap: the freeze fits have it too (Section 6.9).

**Is this a problem of GST in general? Yes.**
- *Gauge freedom.* Every self-consistent tomography, of which GST is the standard example, determines the gate set only up to a gauge transformation $\rho\to B\rho$, $E\to EB^{-1}$, $\Phi\to B\Phi B^{-1}$, and "most quality metrics for individual components (such as [the state-preparation and measurement error rates] or gate error rates) are not gauge-invariant" [Source: Lin, Wallman, Hincks, Laflamme, *Independent state and measurement characterization for quantum computers*, arXiv:1910.07511, Section II, Eq. (4) and text, p. 2 (checked)].
- *Even ideal unitary gates do not help.* Lin et al. show this in Eqs. (5)–(7) on p. 2 (checked). The state's Pauli components $s_Q$ and the measurement's $m_{P,i}$ enter the probabilities only as products, so $s_Q\to x\,s_Q$, $m_{P,i}\to m_{P,i}/x$ leaves them unchanged. They call this the "blame gauge", after Jackson and van Enk [Phys. Rev. A 92, 042312 (2015); not checked]. Their footnote [20] notes that it leaves unitary gates intact. This is point 2 above with $x = q$.
- *The same group in the GST review.* Nielsen et al., *Gate set tomography*, Quantum 5, 557 (2021), arXiv:2009.07301, Section 6.2, p. 29 (checked) defines a "SPAM gauge group" $\{\operatorname{diag}(\alpha, \beta, \dots, \beta)\}$; for trace-preserving gate sets it is $\{\operatorname{diag}(1, \beta, \dots, \beta)\}$.
  - Its matrices "slosh error between SPAM operations and the non-unital part of the gates".
  - The staged gauge optimization described there ends with an optimization over this group, with all weight on the SPAM operations, under a positivity constraint.
  - [Inferred] So the separate preparation and measurement errors a GST report gives are, along this direction, a convention of the gauge optimization (the smallest SPAM error compatible with positivity), not a measurement.
- *How the literature breaks it.* An additional assumption is needed. Lin et al. assume one qubit, or an ancilla, whose state can be prepared and measured independently of the others: "a sufficient condition for breaking the gauge symmetry" [p. 3 (checked)]. In our fits, what breaks it is physical but weak information: the non-unital parts of the gates and the positivity and rank constraints of the model.
- *What can be reported without a convention.* The outcome probabilities of circuits, in particular of the empty circuit: the combined SPAM error, which is how Lin et al. define the "SPAM error" (Eq. (3), p. 2, checked). Also gate quantities that do not involve the non-unital column, such as the entanglement infidelity above.

### 6.9 Freeze at four qubits

[Numerical: Baldur, 2026-12-07, commit 21e564e; the four checkpoint-2 fits (datasets d0 and d1 of the rank-4 truth; tests A and B with truths outside the rank-4 model) re-run with `device_fit.fit(freeze_outer=1)`, the same data, start and T3 rule; notebook [`../rehearsal_4q_freeze.ipynb`](../rehearsal_4q_freeze.ipynb). Full report: FOUR_QUBIT_DEVICE 7.10.]

| | d0 | d1 | A | B |
|---|---|---|---|---|
| outer iterations: no freeze → freeze | 9 → 11 | 9 → 10 | 9 → 11 | 9 → 14 |
| $D$(no freeze) − $D$(freeze) | 15.1 | 36.2 | 15.2 | 36.3 |
| state rank; most negative allowed slope (no freeze: rank 1, −7400 to −11 000) | 3; −0.1 | 4; −4.4 | 3; −0.0 | 4; −1.1 |
| state λ₂, λ₃, λ₄ ($10^{-3}$); truth 13.1, 8.7, 4.6 (B: 17.5, 12.9, 4.4) | 6.9, 2.1, 0 | 7.4, 2.6, 0.05 | 7.3, 2.1, 0 | 13.3, 9.8, 1.2 |
| POVM readout error: no freeze → freeze; truth 1.738 (B: 2.354) | 1.751 → 1.606 | 1.727 → 1.565 | 1.730 → 1.596 | 2.313 → 2.049 |
| gate elements moved by freeze: median; largest ($\sigma^{m vT}$) | 0.15; 1.8 | 0.13; 1.7 | 0.16; 2.0 | 0.15; 2.3 |
| one-qubit incoherent weight / truth: no freeze → freeze | 1.41 → 1.42 | 1.43 → 1.42 | 1.45 → 1.43 | 1.51 → 1.48 |

(Readout error: the sum of all but the largest eigenvalue of the 16 effects, as in Section 3.3. "Allowed" slope: over unit vectors $u$ that keep $\rho_t$ in the rank-4 model, i.e. any $u$ if the state has rank below 4, and $u$ in its support if it has rank 4. This extends the slope of Section 0, defined for a rank-deficient state.)

1. **One frozen iteration is enough at 4Q.** The first, gate-only block climbs 87 % of the deviance of the whole fit (B: 92 %; 2Q: 98 %, Section 6.5). No state collapses. In d0 and A, λ₄ ends at $3$–$6\times10^{-10}$, on the boundary, but with a slope of −0.1 or less: the data do not ask for more weight there. The per-block operators were not saved, so the readout error after the first unfrozen POVM block (Section 7, item 1) cannot be read off. The final slopes make that check unnecessary.
2. **The trap cost the 4Q fits little deviance:** 15–36 units, 0.1–0.2 % of $n_{\rm id}$. This is well below the estimate of about 117 units in FOUR_QUBIT_DEVICE 7.9, and far from the shortfall of $\Lambda$ there ($\approx 9000$).
3. **The gate elements behave as at 2Q** (Section 6.6, items 1–2). Freeze moves them by a median of 0.13–0.16σ. The coverage, tails and within-δ shares stay within a few tenths of a percent.
4. **The split at the T3 stop differs from 2Q.**
   - At 2Q with freeze the T3 stop had the state about right and the POVM too clean (Section 6.6).
   - At 4Q both are too clean. λ₂ and λ₃ are 3.8–4.2 LAN widths below the truth's in all three fits with a rank-4 truth (widths at the truth: $1.5$–$1.6\times10^{-3}$), and the readout error is 7–10 % low.
   - Freeze moved the split from the measurement toward the state, the direction of the gauge move of Section 6.8, but not far enough on the state side.
   - [Inferred] Two readings are open. (i) T3 stops before the split settles: at 2Q the split needed 19–35 iterations, and the 4Q fits stop after 10–14. (ii) A bias along a weakly determined direction. A tight-rule fit of d0, about 14 h on Baldur, would separate them.
   - The predicted probabilities of the empty circuit, which do not depend on the split, are unchanged by freeze.
5. **The state block is about 3× slower once the state is mixed**: 4.4–5.0 min against 1.2–1.6 min, out of an outer iteration of about 14.5 min. Fits take 2.1–3.0 h with four at once on 2 cores each. [Inferred] A pure state leaves the trust region fewer directions; inner steps are not recorded.

---

## 7. Open, to decide

1. **Freeze in the device fit: done 2026-12-07** (`device_fit.fit(freeze_outer=1)`, the default; `freeze_outer=0` reproduces the earlier fits; checked on 2Q in Section 6.7). **The four 4Q fits of checkpoint 2 were re-run with it on Baldur the same day** (`playground/baldur/stage3_rehearsal.sh freeze`, outputs `d<k>_T3[_<truth>_k16]_fz1`): the trap is gone, and the gate results and the decisions of checkpoint 2 stand (Section 6.9, FOUR_QUBIT_DEVICE 7.10). At 2Q, freeze beat restore at both iteration caps (Section 6.5). The notes below were written before the re-run.
   - *Why all four.* All checkpoint-2 numbers come from fits with the trap. The gate-element criteria are expected to hold (Section 6.6), but these must be measured again: $\Lambda$ and the iteration count; the fit time behind D1 ($B$ = 50); the one-qubit systematic error of FOUR_QUBIT_DEVICE 7.5; test B's 7 % widening; and the state eigenvalues against the truth's 8.8/5.6/2.9σ.
   - *Not affected:* the design scan of checkpoint 1, which uses the Fisher information at the priors and no fit.
   - *$k = 1$.* At 2Q the first gate block climbs 98 % of the deviance, and $k$ up to 5 changed only the iteration count (Section 6.5, item 6). The earlier suggestion of $k = 2$–3 at 4Q was a guess without a derivation. The 4Q fits show whether one block is enough: the POVM readout error after the first unfrozen block, and the state after the first state block. If it is not, use $k = 2$.
   - *Restore as well* (`freeze_restore`)? It is insurance against a later collapse, at one gradient per rank-deficient state block. Not needed at 4Q: no state collapsed (Section 6.9, item 1).
2. **The stopping rule.** With freeze, T3 is good enough for the gate elements at 2Q (Section 6.6), and per identifiable parameter it is about as strict at 4Q as at 2Q. A tighter rule is needed only if the state and measurement errors are to be reported separately (R4). At T3 the 2Q readout error is still 25 % below its value at the maximum, and SPAM-only iterations do not close the gap (Section 6.7). Options for R4:
   - report only split-independent SPAM quantities, such as the outcome probabilities of the empty circuit, as FOUR_QUBIT_DEVICE 7.9 proposes. T3 already gets them right, at no cost. This is also what the GST literature can report without a convention (Section 6.8).
   - the tight rule for the device fit alone. At 2Q it took 44–60 outer iterations; at 4Q, at about 14.5 min per iteration with freeze (FOUR_QUBIT_DEVICE 7.10), up to about 14.5 h on Baldur. At the 4Q T3 stop the state is about 4 LAN widths too clean (Section 6.9, item 4); whether the tight rule fixes that is untested. A tight-rule fit of the rehearsal dataset d0 would test it first. The split would then come without a bootstrap error bar, since a tight bootstrap would take days. Even at the maximum, the split is uncertain by about 0.007 in readout error at 2Q (Section 6.7, item 3).
3. **The 4Q start from the truth** (two iterations so far, Section 4): run to convergence on Baldur to see whether $\lambda_2$ and $\lambda_3$ settle, as at 2Q, or vanish. With freeze in place this matters less.
4. **Earlier results** to revisit, if wanted: the T3 statistics of OPTIMIZATION.md, and the 1Q/2Q bootstrap spreads of SPAM quantities, which came from fits with the trap.
5. **Realization 4 of the 2Q refits:** the over-mixed local maximum of the plain cold fit. It is avoided by both remedies, but not explained.
6. **Where the remedy lives.** In the playground wrapper (as now), or in `mGST`:
   - freeze, as a per-operator schedule (Section 6.5, "In the code");
   - restore, as an option of `run_riemannian_optimization`. A general restore would have to cover the POVM as well (Section 6.4, "What restore does not do").
7. **The order Kraus → POVM → state**, which freeze with $k = 1$ nearly amounts to (Section 6.5, item 6). It was not tested; it would change the default block order in `src/`.

---

## 8. Files

| File | What it does |
|---|---|
| [`scripts/37_state_trajectory_2q.py`](scripts/37_state_trajectory_2q.py) | 2Q fit (script-17 setup) from five initial points (`--start`), recording eigenvalues and slopes of every accepted state step; `cold_then_remix` remixes the state after the fit and continues |
| [`scripts/38_state_trajectory_4q.py`](scripts/38_state_trajectory_4q.py) | the same for the 4Q rehearsal dataset 0, `--start perturbed_target` or `truth`, `--num-outer` (default 2). A 4Q fit: run on Baldur, or ask before running it on a laptop |
| [`scripts/39_state_remedies_2q.py`](scripts/39_state_remedies_2q.py) | 2Q cold fits with a remedy (`--remedy none, polish, restore, delay, delay_restore, freeze, freeze_restore`), `--tight`, `--num-outer`, `--delay`, `--freeze`, `--realization`; compares with the oracle fit of OPTIMIZATION.md; records the state eigenvalues and the POVM readout error after every block |
| [`scripts/40_block_order_2q.py`](scripts/40_block_order_2q.py) | 2Q cold fit with the block order changed (`--order povm_kraus_state` or `state_kraus_povm`, without touching `src/`), recording the small eigenvalues of state, POVM effects and gates after every block |
| [`scripts/41_gate_elements_by_remedy_2q.py`](scripts/41_gate_elements_by_remedy_2q.py) | the tables of Section 6.6 and the gains per gate-only block of Section 6.5, item 6, from the saved fits of scripts 17 and 39 (about 30 s; uses the cached PTMs of `../warm_start_2q.ipynb` in `data/warm_start/`) |
| [`scripts/42_spam_polish_2q.py`](scripts/42_spam_polish_2q.py) | 2Q fit with `device_fit.fit` (T3, `--freeze`, default 1), then `--polish` SPAM-only outer iterations (default 30); the deviance, readout error and state eigenvalues after each, against the oracle fit and the tight freeze fit (Section 6.7) |
| [`scripts/43_split_direction_2q.py`](scripts/43_split_direction_2q.py) | whether the drift of the split from the T3 stop to the tight fit is a depolarizing gauge move (Section 6.7); saved fits only, about 10 s |
| `data/state_collapse/` | outputs of scripts 37–40 and 42 (npz, logs; the freeze runs log to `logs_freeze/`, script 42 to `logs_polish/`) |
| [`../state_collapse.ipynb`](../state_collapse.ipynb) | Figures 1–5 and the tables, read-only |
| [`../rehearsal_4q_freeze.ipynb`](../rehearsal_4q_freeze.ipynb) | the 4Q fits with and without freeze, paired (Section 6.9, FOUR_QUBIT_DEVICE 7.10), read-only; figures `figures/4q_freeze_*.png` |
