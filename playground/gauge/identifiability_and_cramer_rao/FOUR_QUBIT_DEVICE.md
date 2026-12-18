# Four qubits on IQM Garnet: experiment design, device run, fit and bootstrap

Companion to [TRANSFERABILITY.md](TRANSFERABILITY.md), [VALIDITY.md](VALIDITY.md), [PTM_PRECISION.md](PTM_PRECISION.md) and [OPTIMIZATION.md](OPTIMIZATION.md), written 2026-12-03 with Claude. It starts as the plan of the four-qubit run. Sections 6–8 are filled at the three checkpoints of the plan. It answers one question:

> The design recipe of TRANSFERABILITY §4 reached its target on Garnet at one and two qubits. Which four-qubit design $(N, m, L_{\max})$ does it give, does the four-qubit fit and bootstrap work as at two qubits, and does the design reach $\delta$ on the device?

**Provenance convention** as in the other files: **[Source: …]** literature, marked **(checked)** if compared with the text; **[Derived here]**; **[Numerical: …]**.

---

## Contents

0. [Terms](#0-terms)
1. [Plan in brief](#1-plan-in-brief)
2. [Status: what is at the level of the one- and two-qubit runs](#2-status-what-is-at-the-level-of-the-one--and-two-qubit-runs)
3. [Design points, and why](#3-design-points-and-why)
4. [Stages and checkpoints](#4-stages-and-checkpoints)
5. [Compute, files, verification, risks](#5-compute-files-verification-risks)
6. [Checkpoint 1: design scan](#6-checkpoint-1-design-scan) — done 2026-12-04; D2: (2300, 40)
7. [Checkpoint 2: rehearsal](#7-checkpoint-2-rehearsal) — results 2026-12-05; decided: D3 go to the device, D1 $B = 50$ on 4 × 2 cores; diagnostic fits deferred (7.8); tests A and B with truths outside the model, results 2026-12-06: both pass; the estimated state is pure in every fit (7.9): an optimizer trap, analysed with remedies in [STATE_COLLAPSE.md](STATE_COLLAPSE.md); the four fits re-run with the remedy, freeze (7.10, 2026-12-07): trap gone, gate results and decisions unchanged; the two diagnostic fits (7.11, 2026-12-08): the one-qubit bias is not the optimizer, falls as $1/\sqrt m$ (about 2σ per gate), cannot be removed by design within the budget, R6 required; plan of the bootstrap check of R6 (7.12); why more circuits resolve the rates better, the 2σ rule does not hold at two qubits, proposed design evaluations, and the untested ×1 truth (7.13); what the design criterion certifies and misses, and the plan: [ONE_QUBIT_BIAS_PLAN.md](ONE_QUBIT_BIAS_PLAN.md); the bootstrap check (7.14, 2026-12-08): partial, it captures 63 % of the one-qubit bias because the bias shrinks with the source's incoherent weight; a slope-aware correction brings the one-qubit mean to 0.97 (post hoc); single gates stay uncertain by 25–30 %; the designs with more circuits (7.15, 2026-12-09): $\bar u$ rises only to 1.90 and 2.06 at (3500, 40) and (4600, 40), predicted ratio 1.36 and 1.33, so keep (2300, 40); the one-qubit bias at larger shot budgets, up to $10^7$ (7.16); part 1 (7.17, 2026-12-09): at 5× the shots the ratio is 1.222, as predicted, but the excess stays at 2.3σ and CZ–CZ is 3σ low, so more shots do not fix the error bars; part 2 (7.18, 2026-12-10): at $10^7$ shots 1.16–1.17 at both designs, the bias follows $M^{-0.40}$ in the total shots regardless of design (rule refuted), CZ–CZ stays 10 % low, 1.10 would need $3.5\times10^7$; the truth-start test (7.19, prepared 2026-12-10); its results (7.20, 2026-12-10): the estimator, in all three pairs: started at the truth, the fit walks to the same biased maximum (ΔD = 0, +14, −111), and the one-qubit excess appears with SPAM held at the truth; the depth test and the stopping-rule check (7.21, prepared 2026-12-10); their results (7.22, 2026-12-11): deeper helps, far more than predicted: the one-qubit ratio is 1.82, 1.42 and 1.24 at $L_{\max}$ = 24, 40 and 64 (excess ∝ $L_{\max}^{-1.27}$), so (2300, 64) at $10^6$ shots matches (2300, 40) at $4\times10^6$; CZ–CZ is not helped, coverage reaches 57 %; a 10× stricter stopping rule moves the end points by at most 0.016: not the stopping rule; the device budget raised to about $10^7$ shots, and the plan for depth and shots together, a second dataset at depth 64, Fisher evaluations at depth 96 and 128, and whether CZ–CZ gets worse with depth (7.23, prepared 2026-12-12): CZ–CZ stays about 10 % low from $10^6$ to $10^7$ shots, so it gets worse relative to its shrinking error bar, not in ratio; their results (7.24, 2026-12-13): shots and depth combine, the one-qubit ratio is 1.10 at (2300, 64) and $10^7$ shots (coverage 41 %), as the product form predicted; a second dataset confirms the depth effect; CZ–CZ is unchanged by depth (0.906 against 0.903) and its information does not saturate first (both peak at about 96–128), so the noisiest-gate hypothesis is not supported; the per-gate pattern belongs to the gates, not the circuit set (corrects 7.22); what the Fisher information says about deeper designs (7.25, 2026-12-13): $\delta$ is not binding at any depth, every quantity saturates at about 96–128 (×2), and the survival entries' van Trees widths are set by the prior; whether (2300, 64) at 4300 shots is enough (7.26, 2026-12-13): every element within $\delta$, 99.6 % of them with honest error bars, the coherent part of the error generators fine, but the decay rates 10 % high (one-qubit) and 9 % low (CZ–CZ); the 10× coverages since 7.17 used too-narrow widths; one shift per gate class would correct the decay, but CZ–CZ's has no estimator yet; the plan of the bootstrap at (2300, 64) and $10^7$ shots, four replicates first, the start of the 20 for the experimental side (7.27, prepared 2026-12-15); its first four replicates (7.28, 2026-12-16): the bootstrap sees both shifts at $10^7$ (one-qubit share 0.72, CZ–CZ 0.59), the class correction brings the decay totals to 1.03 and 0.96 and one-qubit survival coverage to 94 %, but its widths are the noise only: every element error carries a systematic part of about 0.4σ that repeats across independent datasets, so bootstrap error bars cover 92 % (other entries) and 64–78 % (survival); a per-element bias correction makes it worse; update (2026-12-17): the fidelities inherit the bias (at most 0.1 percentage points, but 0.4–24 bootstrap SDs) and the ranking of the one-qubit gates is mostly bias; the bootstrap RMSE about the estimate, which includes the bias, covers 8 of 9 gates (preliminary, to validate); the per-gate pattern may be the design draw's rather than the gates' (corrects 7.24); continued in [UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md](UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md) (2026-12-18)
8. [Checkpoint 3: device](#8-checkpoint-3-device)

---

## 0. Terms

| Term | Meaning |
|---|---|
| 1Q, 2Q, 4Q | one, two, four qubits |
| GST, PTM, RB | gate set tomography; Pauli transfer matrix; randomized benchmarking |
| SPAM, POVM | state preparation and measurement; positive operator-valued measure (the measurement model) |
| $N$, $m$, $L_{\max}$ | number of circuits; shots per circuit; maximal sequence length |
| $\delta$ | $10^{-2}$, the target half-width per PTM element |
| $F_1$ | one-shot Fisher information in tangent coordinates, $D\times D$ with $D = 18\,047$ at 4Q with ranks 4/4/4 |
| LAN width | local-asymptotic-normality width $\sigma_f^{\rm LAN} = \sqrt{\mathbf d_f^\top F^+\mathbf d_f}$, $\mathbf d_f$ the gauge-fixed gradient of element $f$ |
| vT width | van Trees width $\sigma_f^{\rm vT}(\tau)$ with prior width $\tau = 2\tau_0$ ([3.3](#33-the-prior-width-tau_0-and-its-reference-design)) |
| $m_{\rm vT}$ | the smallest $m$ with $1.96\max_f\sigma_f^{\rm vT}\le\delta$ |
| $n_{\rm id}$, $N_{\rm id}$ | number of identifiable parameters; $\lceil n_{\rm id}/15\rceil$, the smallest $N$ that can reach full rank with 16 outcomes |
| prior ×1, ×2, ×4 | rough prior (TRANSFERABILITY §0) matched to 1, 2 or 4 times the calibration infidelities; ×1 = nominal, ×2 = high |
| $m_{\rm run}$ | $\lfloor10^6/N\rfloor$, rounded down to a multiple of 10: the full shot budget |
| margin | $m_{\rm run}/(1.5\,m_{\rm vT})$; a design is feasible if the margin is at least 1 |
| T3 settings | optimizer settings of the 2Q refit test: 20 outer iterations, stop below 1 nat or $10^{-3}$ relative change (script 17 "default") |
| deviance | $D = 2m\sum f\log(f/p)$ over circuits and outcomes; $\Lambda = D(\text{truth}) - D(\text{estimate})$ |
| Baldur | the remote compute server, shared with other users: 8 physical cores (16 logical CPUs through two threads per core), 70 GB of available memory (Stage 0, 2026-12-04) |
| BLAS, JIT | the linear-algebra library behind numpy/scipy; just-in-time compilation (JAX) |

---

## 1. Plan in brief

- **System.** Garnet qubits QB1, QB2, QB4, QB5, a square of the lattice. The gate set of `create_4q_gst_config`:
  - $R_x(\pi/2)$ on each qubit;
  - $R_y(\pi/2)$ on each qubit;
  - one CZ–CZ layer on QB1–QB2 and QB4–QB5.

  Nine gates; this is the layout of both earlier 4Q runs (October 2025, February 2026). Model ranks: Kraus 4, state 4, POVM 4.
- **Budget.** All of it: $Nm = 10^6$, $m\le10^4$.
- **Recipe.** As at 2Q (TRANSFERABILITY §4):
  - a rough prior from four calibration numbers per qubit;
  - design at ×2, check at ×1;
  - $m\ge1.5\,m_{\rm vT}$;
  - one fit from the perturbed target with the T3 settings;
  - a parametric bootstrap.
- **Selection** (revised 2026-12-04, after round 1 wave a; see 3.6). Among feasible designs, the smallest predicted worst-element error at the full budget, $1.96\max_f\sigma_f^{\rm vT}(m_{\rm run})$, the larger of ×1 and ×2. Designs within 20% of the best count as tied, and among them the smallest $N L_{\max}$ wins, because fit time grows with it. The selection is a proposal; the design is fixed at checkpoint 1.
- **Three checkpoints.** At each one all outputs are saved, fetched from Baldur and plotted in a notebook, and the learnings are written here. Then the next step is decided.
  1. **Design scan**, before any fit: designs, predicted errors, the two priors compared, costs.
  2. **Rehearsal**: two simulated fits at the chosen design, with convergence trajectories.
  3. **Device**: fit, bootstrap and the results R1–R5 of the 2Q run.
- **No automatic escalation.** If a rehearsal fit does not converge satisfactorily, the trajectories are inspected and the plan is revised. The tight stopping rule (60 outer iterations, 0.02 nat) is not applied by default.

---

## 2. Status: what is at the level of the one- and two-qubit runs

[Derived here, from a read of the scripts and of VALIDITY 8.1–8.3 on 2026-12-03.]

**The design side is, once the existing pieces are connected. The fitting side is not.**

| Step of the 1Q/2Q recipe | 4Q status |
|---|---|
| Rough prior from calibration (`device_prior.py`) | **Missing.** It knows only the 1Q/2Q gate-set names and the 2Q embedding factor 6/5. State and POVM rank are fixed at $d$, which is 16 at 4Q (`device_prior.py:210`) |
| Fisher information per design | **Validated.** `fisher_dense.py` matches the 2Q SVD route to $10^{-8}$, including `design_requirements`. At 4Q it matches the matrix-free route, and the rank reached $n_{\rm id}$ (VALIDITY 8.3). Never run at Garnet-level noise, so $\lambda_{\min}/\lambda_{\max}\gg10^{-12}$ has to be checked there |
| $\tau_0$, $m_{\rm vT}$, selection, predicted fraction within $\delta$ (`device_design.py`, script 31) | **Not connected.** `fisher_dense.design_scan_row` feeds `ptm_design.design_requirements` (`num_gates=9`, gate rates only). Scripts 31 and 33 call the SVD route, which needs arrays of 23–97 GB at 4Q |
| Simulated refit test of the rule | 2Q: T3, noise mismatch, model violation, warm starts (TRANSFERABILITY 3.1–3.5). **4Q: none** (VALIDITY 8.2, "What does not carry over", item 1) |
| Fit: log-likelihood, T3 settings, perturbed-target start | 2Q: 63 s. **4Q: never run.** The only rank-4/4/4 4Q fit minimized least squares, with code older than the JIT objective: 7.75 h at $N = 10^4$, $L_{\max} = 19$, 3 outer iterations [Numerical: `../../4q_gst/high_num_sequences_higher_rank.ipynb`] |
| Bootstrap | 2Q: 50 replicates of 26 s each. **4Q:** depends on the fit time. Script 33 runs serially and simulates with an eager Python loop. Its optimizer certificate and its GL-gauge diagnosis (GL: the full group of gauge frame changes) need arrays of 0.1–0.3 TB at 4Q |
| Submission (`32_device_submit.py`, `device_run.py`) | **Small gap:** no 4Q gate-set branch. Bit order and the transpilation checks already work for any number of qubits |

- **Design.** It needs wiring and one precision check, no new numerics.
- **Fitting.** The 4Q fit is the gap. Its run time sets the bootstrap size, and its accuracy has never been measured. The fit probe (Stage 2) and the rehearsal (Stage 3) close it before any device time is spent.
- **Already settled by the recipe.** VALIDITY 8.3 left open whether the small eigenvalues of the state and the effects enter the rate criterion. In the recipe the rate criterion is context only, because it raised false alarms (TRANSFERABILITY 3.2, §4.3), so the question does not affect the decision.

---

## 3. Design points, and why

All numbers in this section use the Garnet calibration set `3dc26f68-137a-464b-9fb4-e835859d472a` (2026-11-30, saved in `data/device/2026-11-30_garnet_QB1_QB2/calibration_raw.json`) for QB1, QB2, QB4, QB5. **This is a provisional snapshot.** The calibration of the run day replaces it in Stage 4.

### 3.1 Target infidelities at four qubits

[Derived here, generalizing the docstring of `device_prior.py`.]

- From $F_{\rm avg} = (DF_e + 1)/(D + 1)$ [Source: Horodecki et al. 1999; Nielsen 2002; from memory, not checked, as in `device_prior.py`]: $r_{\rm avg} = \tfrac{D}{D+1}\,r_e$ with $r_e = 1 - F_e$.
- For a trace-preserving channel with PTM $R$, $F_e = \operatorname{tr}R/D^2$. Since $\operatorname{tr}(R_A\otimes R_B) = \operatorname{tr}R_A\operatorname{tr}R_B$:
  - $F_e$ is multiplicative under tensor products;
  - a channel tensored with the identity keeps its $F_e$;
  - $r_e$ of a product adds to first order.
- **One-qubit gate in four qubits:** $r_{\rm avg,4Q} = \tfrac{16}{17}\cdot\tfrac32\,r_{\rm avg,1Q} = \tfrac{24}{17}\,r_{\rm avg,1Q}$. At $D = 4$ the same formula gives the $\tfrac65$ of the 2Q run.
- **CZ in four qubits:** $r_{\rm avg,4Q} = \tfrac{16}{17}\cdot\tfrac54\,r_{\rm cz} = \tfrac{20}{17}\,r_{\rm cz}$.
- As at 2Q, each one-qubit slot counts the errors of all qubits: the spectators idle for one prx duration, and their error is taken as their prx error.

| Operator | Rule | ×1 | ×2 |
|---|---|---|---|
| each of the 8 $R_x$/$R_y$ slots | $\tfrac{24}{17}\sum_qr_{{\rm prx},q}$, with $\sum_q r_{{\rm prx},q} = 2.13\times10^{-3}$ | $3.0\times10^{-3}$ | $6.0\times10^{-3}$ |
| CZ–CZ | $\tfrac{20}{17}(2.56 + 5.05)\times10^{-3}$ | $9.0\times10^{-3}$ | $1.8\times10^{-2}$ |
| state | $1 - \prod_q(1 - \epsilon_q)$ | $1.8\times10^{-2}$ | $3.6\times10^{-2}$ |
| POVM | $1 - \prod_q(1 - e_q)$; QB5 has a readout assignment error of 4.1% | $7.5\times10^{-2}$ | $1.5\times10^{-1}$ |

### 3.2 Why two priors, and a third at the chosen design

- **The 1Q/2Q recipe.** Design at ×2 and check at ×1: $m\ge1.5\,m_{\rm vT}$ at both.
- **Why ×2 decides.** A design holds for every less noisy truth and fails for noisier ones beyond a factor of about 1.4 in noise strength, i.e. about 2 in infidelity (TRANSFERABILITY 3.2). The ×1 check therefore rarely binds: at 2Q, $m_{\rm vT}$ was 227 at ×2 and 166 at ×1 (`data/device/2026-11-30_garnet_QB1_QB2/design.json`).
- **What the device showed** (TRANSFERABILITY 3.6, points 3 and 4).
  - Its incoherent weight per gate was 1–3.7 times the ×1 prior. For several gates it exceeded even ×2: $R_x$ and $R_y$ at 1Q; the Idle, $R_x$ on QB2 and $R_y$ on QB1 at 2Q.
  - At the chosen designs the device needed 0.98–0.99 times the ×2 prior's $m_{\rm vT}$. Over the whole grid it needed up to 1.4 times.
  - So neither the doubling alone nor the 1.5 margin alone was conservative everywhere; together they were.
- **Here.**
  - Both priors at **every** scan point, so that checkpoint 1 shows how far they differ and whether that changes the design.
  - A **×4 prior at the selected design only.** Together with ×1 and ×2 it shows how much noisier than its calibration the device may be before the design misses $\delta$ at the full budget.

### 3.3 The prior width $\tau_0$ and its reference design

- **Why a prior width is needed.** The van Trees width needs a prior width $\tau$ for the directions that the data barely constrain, which are the incoherent rates. Without it those widths are LAN widths, which at 2Q overstated the real spread 5–19 times (TRANSFERABILITY 3.6, point 2).
- **The formula.** The recipe uses $\tau = 2\tau_0$ (PTM_PRECISION 3.6; `fisher_dense.prior_width`), with

  $$
  \tau_0 = \sqrt{\frac{d\sum_g(1-\mu_{1,g})}{n_{\rm id} - n_{\rm eff}}},\qquad n_{\rm eff} = \#\{k:\ 1000\,\lambda_k > \varepsilon^{-2}\},\ \varepsilon = 10^{-2}.
  $$

  This is the squared norm of the prior's incoherent part, spread evenly over the directions that the data do not resolve.
- **Why a reference design.** $n_{\rm eff}$ depends on the design. So $\tau_0$ is computed once per prior at one fixed reference design and then used for every design; this way all designs are compared under the same prior.
- **The choice.**
  - At 2Q the reference was $N = 400\approx2N_{\rm id}$, $L_{\max} = 14$.
  - At 4Q it is **$(N, L_{\max}) = (2300, 24)$**: about $2N_{\rm id}$, at the shallowest depth of the grid.
  - This is the first scan point, so the reference costs no extra evaluation.
  - Each prior (×1, ×2, ×4) gets its own $\tau_0$, because $\tau$ must follow the assumed noise (TRANSFERABILITY 3.2).

### 3.4 The grid

**Number of circuits: $N\in\{1750, 2300, 3500\} = \{1.5, 2, 3\}\times N_{\rm id}$**, so $m_{\rm run}\in\{570, 430, 280\}$.

- $n_{\rm id}$ by the counting of VALIDITY 8, with 9 gates, $d = n_{\rm out} = 16$ and all ranks 4:

  $$
  n_{\rm id} = 9\,(2\cdot256\cdot4 - 256 - 16) + (2\cdot16\cdot4 - 16 - 1) + (2\cdot16\cdot16\cdot4 - 256 - 16\cdot16) - 255 = 17\,376,
  $$

  so $N_{\rm id} = 1159$. At $N = 2000$ the numerical rank reached this value (VALIDITY 8.3).
- 1.5× is close to the 2Q device's 1.44× ($N = 300$ against 208), which reached $\delta$.
- 2× is the recommendation of VALIDITY 7.1, item 5.
- 3× is where the 2Q scan stopped improving. At $L_{\max} = 48$, $N\,m_{\rm vT}$ was $68\times10^3$, $55\times10^3$, $50\times10^3$ and $50\times10^3$ for $N = 300$, 400, 600 and 1000 [Numerical: `data/device/2026-11-30_garnet_QB1_QB2/requirements_high.csv`].

**Maximal depth: $L_{\max}\in\{24, 40, 64\}$.**

- **Rule.** The useful depth is about $L^*\approx1/(2\bar r)$, with $\bar r$ the incoherent rate per gate (PTM_PRECISION 4.3, a heuristic). At 2Q, noise 0.3 ($1-\mu_1\approx2\times10^{-2}$), it predicts 20–25, and the gain stopped at about $L_{\max} = 23$ (`../depth_check_2q.ipynb`, conclusion 2).
- **Proxy for $\bar r$.** The target infidelity: in the 2Q priors the incoherent weight per gate was 0.77–1.03 times its target [Numerical: 2Q `design.json`, `incoherent_weight_per_gate`].
- **Values** [Derived here]. Averaged over a random sequence, $\bar r = (8\,r_{1Q} + r_{\rm CZCZ})/9$:
  - $L^*\approx136$ at ×1;
  - $L^*\approx68$ at ×2;
  - $L^*\approx28$ for CZ–CZ alone at ×2.
- **Cap at 64.**
  - The 2Q device's incoherent weight was 1–3.7 times ×1.
  - Leakage and drift are outside the model and can only lower $L^*$.
  - 64 is just below the ×2 value and equals the 1Q device cap.
- **The other depths.** 24 lies below the worst gate's $L^*$ at ×2; 40 is between.
- **Fit cost.** It grows about linearly with $L_{\max}$, because sequences are padded to $L_{\max}$ in the contraction; the tie-break of the selection accounts for this.

### 3.5 Order of evaluation

One evaluation is one prior at one design: $F_1$, its eigendecomposition, and the widths of all 587 520 elements on the 101-point $m$ grid. On the M2 Pro laptop this took about 21 min and 5.2 GB (VALIDITY 8.3); the Baldur numbers come from round 1.

1. **Round 1, 6 evaluations in parallel.**
   - $(2300, 24)$, $(2300, 40)$, $(2300, 64)$, each at ×1 and ×2.
   - The widths step of each process waits for the $\tau_0$ of its prior from the reference point, so all six eigendecompositions run at once.
2. **Round 2, 4 evaluations.** $N = 1750$ and $3500$ at ×1 and ×2, at the depth that `select` proposes after round 1 (3.6).
3. **Round 3, 3 evaluations.** Two diagnostics at the design that the selection proposes.
   - **×4 prior** (2 evaluations: its $\tau_0$ at the reference, then the design), for the reason of 3.2.
   - **Rare outcomes** (1 evaluation).
     - *Why.* At 4Q many outcomes have expected counts $mp < 5$: 46% in the February 2026 device data and 14–53% in simulation (VALIDITY 8.1). The Fisher information treats every outcome as if its count were large, which is poor below about 5.
     - *The check* (VALIDITY 4.5(c)). Per circuit, merge all outcomes with $mp < 5$ at $m_{\rm run}$ into one, recompute $F_1$ and the width of the worst element.
     - *Reading.* If the width barely changes (2Q: +2.7%, VALIDITY 8.1), the prediction does not rely on rare outcomes. VALIDITY 8.2 lists this check as open at 4Q.

If round 1 shows that Baldur runs about 9 evaluations at once without slowing down, rounds 1 and 2 become a full $3\times3$ grid in one round.

### 3.6 Criterion

- $m_{\rm vT}$ as at 2Q, per prior, with $\tau = 2\tau_0$ of that prior.
- A design is **feasible** if:
  - $1.5\max\big(m_{\rm vT}(\times2), m_{\rm vT}(\times1)\big)\le m_{\rm run}$;
  - the numerical rank is 17 376;
  - every element is estimable;
  - $\lambda_{\min}/\lambda_{\max}\gg10^{-12}$ (the precision bound of the Gram route, VALIDITY 8.2–8.3).
- **Ranking** (revised 2026-12-04). Among feasible designs, the smallest predicted worst-element half-width at the full budget, $\max_{\times1,\times2} 1.96\max_f\sigma_f^{\rm vT}(m_{\rm run})$; within 20% of the best, the smallest $N L_{\max}$.
  - *Why the change.* The first rule ranked by the margin $m_{\rm run}/(1.5\,m_{\rm vT})$. In round 1 wave a, three of four evaluations reached $\delta$ already at the lowest point of the shot grid, $m = 10^{1.5} \approx 32$. There $m_{\rm vT}$ is only an upper limit and the margin only a lower limit. In round 2 every design at $L_{\max} = 64$ would then have had margin $m_{\rm run}/47$, and the rule would have picked the smallest $N$ for its larger $m_{\rm run}$, not for what it measures.
  - *Why this metric.* Every design spends the full budget, so the worst-element error at $m_{\rm run}$ compares directly what each design delivers, and it does not depend on the grid floor.
  - *Shot grid: not extended.* The widths stay on $m = 10^{1.5}$ to $10^{6.5}$. Below about 100 shots most outcomes of a four-qubit circuit have expected counts under 5, where the Fisher and van Trees widths are not trustworthy, and no design runs there. An $m_{\rm vT}$ at the floor is reported as an upper limit ($\le 32$). Neither feasibility ($1.5\,m_{\rm vT}\le m_{\rm run}$, with $m_{\rm run}\ge 280$) nor the ranking needs its exact value.

---

## 4. Stages and checkpoints

### Stage 0: Baldur setup

1. **Code and data.** Push the branch and pull it on Baldur (`~/iqm-benchmarks`, venv `~/venvs/qcvv-env`, installed as in `../../baldur/qcvv-requirements-minimal.txt`). Copy `data/device/2026-11-30_*`.
2. **Machine.** Record `nproc`, free memory, `numpy.show_config()` and the jax version (x64 enabled).

**Stage 0 result** [Measured: `logs/stage0_check_baldur_2026-12-04_1618.log`, commit ac74ab7].
- *Machine.* One AMD EPYC 7262: 8 physical cores with 2 threads each (`nproc` = 16), one memory domain. 251 GB of memory, of which other users held 180 GB; **70 GB available**. Load 0.7, with several other users' Python processes running.
- *Tools and environment.* tmux, taskset and rsync are present; GNU time is not (optional: the scripts log their own times and peak memory). Python 3.11.2, numpy 1.26.4 with OpenBLAS, scipy 1.15.0, jax 0.4.38 with 64-bit floats, qiskit 1.1.2, iqm.qiskit_iqm 15.6; mGST is imported from the repository. nbformat is missing; it is only needed for the notebooks, which run on the laptop.
- *Eigendecomposition* (scipy `eigh`, driver `evr`, $n = 4000$, scaled by $(18047/4000)^3$ to the four-qubit $F_1$):

  | threads (pinned to CPUs 0 … threads−1) | 1 | 4 | 8 | 16 |
  |---|---|---|---|---|
  | minutes at $D = 18\,047$ | 17.1 | 7.4 | 6.3 | 36.0 |
  | speed-up against 1 thread | 1 | 2.3 | 2.7 | 0.48 |

  Laptop (M2 Pro): 9.1 min (VALIDITY 8.3).

**Consequences** [Inferred from the table].
- **At most 8 cores, one process per physical core block.** 16 threads are 5.7× slower than 8: two threads per physical core (and the other users' processes) make the threaded LAPACK steps wait for each other. So every launcher runs with `MAX_CORES=8`. This needs CPUs 0–7 to be 8 different physical cores, which they are: the thread-sibling map pairs CPU $k$ with CPU $k+8$ (checked 2026-12-04; `stage0_check.sh` now prints this map).
- **Few threads per process are the efficient choice.** Going from 4 to 8 threads gains only 15%. Eight processes on 1 core each would finish the most evaluations per hour, but would need about 55 of the 70 GB.
- **Round 1 runs in two waves** of four processes on 2 cores each (`round1a`: $L_{\max}$ 24 and 64; `round1b`: $L_{\max}$ 40 and the two fit probes), about 28 GB per wave. Expected eigendecomposition time on 2 cores: between the 17.1 and 7.4 min above; the full evaluation time is measured in wave a.
3. **Runner** `../../baldur/run.sh <name> <command>`:
   - starts the command in tmux;
   - sets the threads per process (OMP, OpenBLAS, MKL, XLA intra-op), so that parallel processes do not oversubscribe the cores;
   - logs to `logs/<name>.log` with `/usr/bin/time -v`, which records wall time and peak memory.
   - Every script skips outputs that already exist, so interrupted runs resume.
4. **Retrieval.** `../../baldur/fetch.sh` copies `data/design_4q/`, `data/rehearsal_4q/`, `data/device/…` and `logs/` back with rsync. Large arrays stay out of git; the notebooks read the local copies.

**How to run Stages 0–2 on Baldur** (implemented 2026-12-03). The exact order of the commands, with what to wait for between them, is in [`../../baldur/README.md`](../../baldur/README.md); below is the short form. `../../baldur/stage2_design.sh` calls scripts 34 and 35 through `run.sh`: one tmux session per process, the allowed cores split evenly between the processes of a step. Environment options of the launchers:
- `MAX_CORES=n FIRST_CORE=k`: use only cores $k$ to $k+n-1$; set this when others use Baldur;
- `DRY_RUN=1`: print the jobs and their cores without starting them.

```bash
# <n>: a whole number of cores; 8 on Baldur (Stage 0 result above)
# Stage 0: code and a read-only check of the machine (about 5 min)
cd ~/iqm-benchmarks && git pull
playground/baldur/stage0_check.sh            # cores, memory, load, tools, BLAS, jax x64, eigendecomposition benchmark
                                             # -> logs/stage0_check_<host>_<date>.log; decide MAX_CORES from it
# Stage 1: the rough priors (also the first real run of the runner; 10-20 min)
playground/baldur/stage2_design.sh setup     # snapshot of 2026-11-30, QB1 QB2 QB4 QB5 -> data/design_4q/2026-12-03_provisional
MAX_CORES=<n> playground/baldur/stage2_design.sh priors    # priors x1, x2, x4 in parallel; check logs/prior_x*.log
# Stage 2
DRY_RUN=1 MAX_CORES=<n> playground/baldur/stage2_design.sh round1a  # look at the core split first
MAX_CORES=<n> playground/baldur/stage2_design.sh round1a   # wave a: (2300, 24) and (2300, 64) at x1 and x2
MAX_CORES=<n> playground/baldur/stage2_design.sh round1b   # wave b, after wave a: (2300, 40) at x1, x2 and the fit probes at L_max = 24, 64
playground/baldur/stage2_design.sh status    # running sessions and finished evaluations (tail -f logs/<name>.log)
playground/baldur/stage2_design.sh select    # requirements table and proposed depth
MAX_CORES=<n> playground/baldur/stage2_design.sh round2    # N = 1750, 3500 at that depth
playground/baldur/stage2_design.sh select    # proposed design
MAX_CORES=<n> playground/baldur/stage2_design.sh round3    # x4 prior and rare-outcome check at the proposed design
playground/baldur/stage2_design.sh select
# on the workstation:
BALDUR=<ssh host> playground/baldur/fetch.sh
```

Stage 3 on Baldur, after the design is fixed at checkpoint 1 (`../../baldur/stage3_rehearsal.sh`):

```bash
playground/baldur/stage3_rehearsal.sh setup    # rehearsal folder from the design run and its selection.json
playground/baldur/stage3_rehearsal.sh truth    # the truth: prior x2 with noise seed 42
playground/baldur/stage3_rehearsal.sh run      # fits of datasets 0 and 1, and the vT widths at the truth, in parallel
```

**Implementation status (2026-12-03).**

| Piece | Status |
|---|---|
| `scripts/device_prior.py`: 4QXYCZ, embedding rule general in $D$, state and POVM rank, CZ pairs in the snapshot | done; self-check passed |
| `scripts/device_design_dense.py`, `scripts/34_device_design_4q.py` (setup, prior, point, merged, select) | done; tested at 2Q |
| `scripts/device_fit.py`, `scripts/35_rehearsal_4q.py` (probe, setup, fit) | done; tested at 2Q |
| `../../baldur/stage0_check.sh`, `run.sh`, `stage2_design.sh`, `stage3_rehearsal.sh`, `fetch.sh` | written; bash syntax checked; launcher dry runs checked locally; first real run on Baldur |
| notebooks `../device_design_4q.ipynb`, `../rehearsal_4q.ipynb` | done; executed on the 2Q test outputs |
| `device_run.py`, `32_device_submit.py`: 4QXYCZ branch | done; the 9 placed gates equal the mGST targets ($|\operatorname{tr}U^\dagger U_{\rm target}|/d = 1$ to $10^{-12}$) |
| Stage 4 `pin` (run-day re-evaluation and pre-registration), script 36, `../device_transferability_4q.ipynb` | not yet; written while Stages 2–3 run |

**Checks of the new code** [Numerical: 2026-12-03, laptop; outputs in the session scratchpad, not kept].

- *Embedding rule* (`device_prior.py selfcheck`): depolarizing channels embedded by tensor product give $r_{\rm avg}$ ratios 1.200000 (1Q in 2Q), 1.411765 = 24/17 (1Q in 4Q) and 1.176471 = 20/17 (2Q in 4Q); the rule agrees to $1.5\times10^{-14}$. The targets of the saved 1Q and 2Q runs are reproduced exactly.
- *Four-qubit priors* (`selfcheck --four-qubits`, example calibration numbers with POVM targets up to 0.39, above Garnet's 0.30 at ×4): every operator within $3\times10^{-10}$ of its target at ×1, ×2 and ×4. POVM noise strengths 0.62, 0.90 and 1.36, inside the search interval [0, 2]. $1-\mu_1$ is 0.78 times the target for the one-qubit slots and for CZ–CZ, inside the 0.77–1.03 of the 2Q priors. 13–16 min per prior on a shared laptop.
- *Design pipeline at two qubits* (script 34 on the 2Q gate set with the 2Q snapshot and reference design $(400, 14)$). It reproduces the saved 2Q design of TRANSFERABILITY 3.6:

  | | new code | saved 2Q run |
  |---|---|---|
  | $\tau_0$ at ×2 / ×1 | $1.0307\times10^{-2}$ / $7.2793\times10^{-3}$ | 0.010307 / 0.0072793 |
  | $(400, 14)$ at ×2: $m_{\rm vT}$, $m_{\rm LAN}$, $m_{\rm rate}$ | 945, 7721, $5.47\times10^5$ | 944.9, 7721.1, $5.47\times10^5$ |
  | $(300, 48)$: $m_{\rm vT}$ at ×2 / ×1, $m_{\rm LAN}$ at ×2 | 227 / 166, 3473 | 227.4 / 166.5, 3472.9 |

  The selection proposes $(300, 48)$, the design that ran on the device. The rare-outcome check merges nothing at 2Q and returns the unmerged widths (LAN ratio 1.0000000000, vT ratio 0.99994).
- *Fit and rehearsal at two qubits* (script 35 at $(300, 48)$, $m = 3330$, truth = 2Q prior ×2 with seed 42).
  - The T3 fit stopped on its relative-change tolerance after 19 outer iterations, in 2.6 min. The trajectory recorder gave the time of every block: about 7 s per outer iteration, and 11 s of setup before the first block.
  - $\Lambda = 365$, i.e. $0.58\,n_{\rm id}$.
  - All elements are within $\delta$.
  - Median $|{\rm error}|/\sigma^{\rm vT}$ is 0.86 times the Gaussian 0.674 at the design prior, and 0.81 at the truth (2Q device: 0.81–1.08).

**Sizes.** A four-qubit point file holds about 30 MB of per-element arrays. `data/design_4q/` and `data/rehearsal_4q/` ignore `*.npz` in git; the JSON summaries, which hold every number of the tables, can be committed.

### Stage 1: four-qubit rough prior (extend `scripts/device_prior.py`)

- **Gate set.** A playground-only name `"4QXYCZ"`. Targets are built as in `four_qubit_gate_set` of `scripts/27_dense_fisher_four_qubits.py`: `create_4q_gst_config`, `target_kraus_tensor_from_configuration`, `generate_target_povm(16)`, `generate_target_state(16)`.
- **Infidelities.** `target_infidelities` becomes general in $D$, with the rules of 3.1. The snapshot accepts any list of qubits plus the CZ pairs of the gate set.
- **Ranks.** `state_rank` and `povm_rank` become arguments: 4 at 4Q, default $d$ so that 1Q and 2Q are unchanged.
- **Strength search.** The POVM target is 0.15 at ×2 and 0.30 at ×4. Check that the infidelity is monotone in the noise strength and that the search interval [0, 2] reaches the target; widen it if not. If the search is slow (about 1200 four-qubit assemblies), cache the noise tensors per strength.
- **Self-check.**
  - A depolarizing 1Q channel and a 2Q channel embedded in four qubits reproduce 24/17 and 20/17.
  - Every operator of each prior is within 1% of its target.

### Stage 2: design scan and fit probe

**Design scan** (new module `scripts/device_design_dense.py`, new script `scripts/34_device_design_4q.py`).

- **Module.** Thin wrappers over `fisher_dense`:
  - `evaluate_design` at the prior gauge-fixed by `fisher_matrix_free.gauge_fix_to_target`;
  - $\tau_0$ from `prior_width` at the reference;
  - `design_scan_row`, with the rates restricted to the gate eigenvalues;
  - `ptm_design.design_requirements(..., num_gates=9, tau_index=0)`;
  - the margin selection.
- **Script modes.**
  - `prior`: snapshot, then `priors.npz` at ×1, ×2 and ×4.
  - `point --N --L --scale`: one process per evaluation.
  - `merged`: the rare-outcome check.
  - `select`: requirements table and proposed design.
  - `pin`: run day, Stage 4.
- **Saved per evaluation** (`data/design_4q/points/N<N>_L<L>_x<scale>.npz`, about 50 MB):
  - configuration and circuit indices;
  - wall time and peak memory per step (tangent basis, Jacobian, $F_1$, eigendecomposition, gauge correction, element widths, rates);
  - all eigenvalues, rank, $\lambda_{\min}/\lambda_{\max}$, spectral gap, $\tau_0$, $n_{\rm eff}$;
  - per element: estimability, kernel share, LAN width, vT width at $m_{\rm run}$ and at $m_{\rm vT}$;
  - the worst vT width over the $m$ grid and its element;
  - small eigenvalues of gates, state and effects, with widths and rate resolutions;
  - shares of outcomes with $mp < 5$ and $mp < 1$ at $m_{\rm run}$;
  - $m_{\rm vT}$, $m_{\rm LAN}$, $m_{\rm rate}$, regime, margin, and the predicted fraction of elements within $\delta$ at $m_{\rm run}$.
- Scripts 31 and 33 stay unchanged; they produced the 1Q/2Q results.

**Fit probe** (new module `scripts/device_fit.py`, in parallel with round 1).

- **The fit function used everywhere after this** (rehearsal, device, bootstrap): `run_optimization_workflow` with:
  - the log-likelihood, the T3 settings, `gauge_optimize=False`;
  - a perturbed-target start: `get_compressed_perturbed_kraus_from_superop` with seed 42, and state and POVM perturbed, then truncated to rank 4;
  - `compute_least_squares` off (a Python loop after every block);
  - no optimizer certificate. It is not meaningful with the LAN widths (TRANSFERABILITY 3.6, point 6) and is infeasible at 4Q.
- **Trajectory.** After every block (POVM, Kraus, state) of every outer iteration: wall-clock time, cost converted to deviance, and gradient norm where available, plus the stopping reason. If `run_optimization_workflow` does not expose this, an additive callback goes into the playground wrapper; failing that, a minimal optional hook into `src/mGST/trust_region.py`.
- **Simulation.** Probabilities from `gauge_analysis._circuit_probabilities` (vectorized), then multinomial sampling. This replaces the eager loop of `compute_probability_matrices`.
- **Probe.**
  - At $(2300, 24)$ and $(2300, 64)$, one dataset from the ×2 prior.
  - Time the JIT compilation, one cost and gradient, and one outer iteration; record peak memory.
  - This extrapolates the fit time per design: at most 20 outer iterations.
- **Compilation.** If it takes more than about 10% of a fit, the data become arguments of the jitted objective instead of constants (`src/mGST/jitted_objective.py`). Only if needed.

### ■ Checkpoint 1: design report

**Notebook** `../device_design_4q.ipynb`, read-only, from the fetched outputs. Figures:

1. Scan map: worst-element $1.96\,\sigma^{\rm vT}$ at $m_{\rm run}$ against $L_{\max}$, one line per $N$, at ×1 and ×2, with a line at $\delta$.
2. Margins: $m_{\rm run}$ against $1.5\,m_{\rm vT}$ per design and prior, feasible designs marked.
3. Design curves: worst-element width against $m$ per design (×1, ×2, and ×4 at the selected design), with $\delta$ and $m_{\rm run}$.
4. Predicted fraction of elements within a tolerance $t$, for every $t$, at the selected design and each prior. The device bootstrap is compared with this curve later.
5. Priors compared:
   - $m_{\rm vT}(\times2)/m_{\rm vT}(\times1)$ per design;
   - per-element widths at ×2 against ×1;
   - the width at $m_{\rm run}$ against the noise factor (×1, ×2, ×4), and the factor at which the design reaches $\delta$.
6. Where the widths come from: the worst element per gate ($R_x$, $R_y$, CZ–CZ) and a histogram of widths per gate.
7. Health:
   - eigenvalue spectra ($\lambda_k/\lambda_{\max}$ and the distance to $10^{-12}$);
   - rate resolutions of gates, state and effects;
   - share of rare outcomes against depth;
   - the merged-outcome result.
8. Baldur:
   - wall time and peak memory per step and per evaluation;
   - speed-up from parallel processes;
   - probe fit times and the extrapolated fit time per design.

**Learnings:** [Section 6](#6-checkpoint-1-design-scan), with the main figures embedded (`figures/4q_design_*.png`): answers in brief, the scan tables, the two priors compared, the noise factor the design tolerates, costs on Baldur, and the decision.

**Decisions.**
- **D2:** the design.
- An early estimate of fit and bootstrap cost.
- If no design is feasible: the constraints (budget, $\delta$, qubits, ranks) are discussed with the hardware side before anything else is run.

### Stage 3: rehearsal, two simulated fits (new script `scripts/35_rehearsal_4q.py`)

- **Truth.** The 4Q rough prior at ×2 with noise seed 42, against seed 7 for the design prior. This is the T4 analog: a different noise structure, at the noisy end, because the 2Q device had up to 3.7 times the ×1 incoherent weight.
- **Data.** Two datasets at the selected design $(N, L_{\max}, m_{\rm run})$, sampling seeds 0 and 1.
- **Fits.** Two fits with the Stage 2 fit function, run in parallel.
  - Alongside, one dense evaluation at the truth gives $\sigma^{\rm vT}$ at the truth. It separates the calibration of the width from the transfer of the design.
- **Why two fits.** With one, a fluke of one dataset cannot be told from a systematic miss. The second costs no extra wall time.
- **Saved per fit:**
  - the trajectory of Stage 2;
  - compile time, total time, peak memory;
  - the final operators and the gauge-fixed PTMs;
  - per-element errors against the truth;
  - the deviance at the estimate and at the truth;
  - the stopping reason.

### ■ Checkpoint 2: rehearsal report

**Notebook** `../rehearsal_4q.ipynb`. Figures:

1. **Convergence.**
   - $D(\text{estimate at iteration }k) - D(\text{truth})$ against outer iteration and against wall time, both fits.
   - Lines at 0 (the estimate is as likely as the truth) and at $-n_{\rm id}$, the expected level of the maximum under LAN (2Q, truth inside the model: $-0.97\,n_{\rm id}$, TRANSFERABILITY 3.4).
   - The steps of each block (POVM, Kraus, state) are marked.
2. **Errors.** Fraction of elements with |error| $\le t$ for every $t$, for both fits. It is compared with the vT prediction at the design prior and at the truth, as in the 2Q coverage figure, with a log-scale tail panel.
3. Histogram of |error|$/\sigma^{\rm vT}$ against a half-normal; per-gate errors; state and POVM errors.
4. Time per outer iteration and per block; compile time; memory.

**Learnings:** [Section 7](#7-checkpoint-2-rehearsal), with figures embedded (`figures/4q_rehearsal_*.png`).

**Converged satisfactorily** means all of:
1. the T3 rule stopped on its tolerance, not on the cap of 20 outer iterations;
2. $\Lambda = D(\text{truth}) - D(\text{estimate}) > 0$: the estimate is at least as likely as the truth. $\Lambda/n_{\rm id}$ is reported;
3. at least 95% of the pairs are within $\delta$, close to the vT prediction of the design prior (2Q device: within 0.05 percentage points);
4. the median of |error|$/\sigma^{\rm vT}$ is near 0.674, the median of $|Z|$ for a Gaussian (2Q device: ratio 0.81–1.08).

**Decisions.**
- **D3:** device, or replan. If any criterion fails, the trajectories and errors are inspected together and the plan is revised. No tight rule or other change is applied before that.
- **D1:** bootstrap size $B$ and number of parallel workers $P$, from the measured fit time $T_{\rm fit}$:
  - $B = 50$ (as at 2Q) if $B\,T_{\rm fit}/P\le48$ h;
  - otherwise the largest $B\ge20$ that fits in 48 h;
  - below 20, discuss.

### Stage 4: device run (extend `scripts/32_device_submit.py` and `scripts/device_run.py`)

1. **Pin** (`34 … pin`), on the run day, shortly before submission.
   - Fresh calibration snapshot, priors ×1 and ×2.
   - $\tau_0$ at the reference and the widths at the chosen design for both: 4 evaluations in 2 parallel rounds, about 1 h.
2. **Pre-register** `data/device/<date>_garnet_QB1_QB2_QB4_QB5/design.json` with $m_{\rm run}$ and the predictions: fraction within $\delta$ and worst-element width at both priors. If the design fails at the ×2 prior of the run day, stop and discuss.
3. **4Q branch.**
   - `NUM_GATES["4QXYCZ"] = 9`.
   - `device_gate_set` places $[R_x\,q_0..q_3]$, $[R_y\,q_0..q_3]$, $[{\rm CZ}(0,1), {\rm CZ}(2,3)]$ in the order of the targets.
   - `--qubits QB1 QB2 QB4 QB5`.
4. **Submit.**
   - At most 100 circuits per job: 18–35 jobs of about 15 s each (2Q jobs: 11 s).
   - Pinned calibration set, shuffled circuit order.
   - Check the first job: format, calibration-set id, and a sane deviance from the initial to the final point. A bit-order error shows as a huge deviance.
   - Submit from the workstation as before (`IQM_TOKEN`), then copy the counts to Baldur.

### Stage 5: post-processing on Baldur (new script `scripts/36_device_fit_bootstrap_4q.py`, using `device_fit.py`)

1. **Fit.** One perturbed-target start (seed 42), with the settings fixed at checkpoint 2, trajectory saved. A short look before the bootstrap: the trajectory has flattened and the stopping reason is the tolerance.
2. **Bootstrap.**
   - $B$ replicates from the estimate, with the same circuits, $m$ and fit procedure.
   - `--first/--count` per worker, $P$ workers, resumable `replicates/b<b>.npz`.
   - Deviance and trajectory saved per replicate.
3. **Analysis**, as R1–R5 of the 2Q run. Each replicate is gauge-fixed with `fisher_matrix_free.gauge_fix_to_target`.
   - **R1:** bootstrap pairs within $\delta$ ($587\,520\times B$ pairs).
   - **R2:** $s_f$ against $\sigma^{\rm vT}$ (×2, ×1, estimate) and $\sigma^{\rm LAN}$ (estimate).
   - **R3:** design transfer, with the 5 scan points re-evaluated at the estimate. These include the reference and the chosen design, so R2 needs nothing extra.
   - **R4:** infidelity and $1-\mu_1$ per gate against the targets; the same for SPAM.
   - **R5:**
     - deviance of the data against the bootstrap deviances;
     - the spread inflated by $\sqrt{D_{\rm data}/\bar D_{\rm boot}}$ and by 1.25, as at 2Q;
     - the excess per depth: growth with depth means a structured model violation (VALIDITY 7.2, item 4).
   - **Not done at 4Q:** `gl_gauge_residuals`, which needs a matrix of about 310 GB.

### ■ Checkpoint 3: device report

- Notebook `../device_transferability_4q.ipynb`, read-only: the 2Q figures (coverage, design curve, transfer) plus the fit trajectory.
- [Section 8](#8-checkpoint-3-device) of this file.
- Summary §3.7 in TRANSFERABILITY.md with the figures embedded. Updates to §1, §4 (24/17, 20/17, the $\tau_0$ reference, the depth rule) and §5.
- VALIDITY 8.3, "Still open": close the 4Q refit test and the precision check.

---

## 5. Compute, files, verification, risks

### 5.1 Compute

Estimates at laptop speed (VALIDITY 8.3). The Baldur speed is measured in round 1.

| | dense Fisher evaluations (about 21 min each) | fits |
|---|---|---|
| Stage 2, checkpoint 1 | 13, in 3 rounds | probe: up to about 1 h |
| Stage 3, checkpoint 2 | 1 | 2 in parallel: one fit time |
| Stage 4, run day | 4, in 2 rounds | — |
| Stage 5, checkpoint 3 | 5 | $1 + B\,T_{\rm fit}/P$ ($\le48$ h by D1) |

Memory: about 5–6 GB per evaluation (11 GB with LAPACK's `evd` driver) and a few GB per fit. Baldur had 70 GB available at Stage 0 (2026-12-04), so at most four evaluations run at once (round 1 in two waves).

### 5.2 Files

| | |
|---|---|
| **New** | `scripts/device_fit.py`, `scripts/device_design_dense.py`, `scripts/34_device_design_4q.py`, `scripts/35_rehearsal_4q.py`, `scripts/36_device_fit_bootstrap_4q.py`; `../../baldur/run.sh`, `../../baldur/fetch.sh`; notebooks `../device_design_4q.ipynb`, `../rehearsal_4q.ipynb`, `../rehearsal_4q_freeze.ipynb` (7.10), `../device_transferability_4q.ipynb` |
| **Changed** | `scripts/device_prior.py` (4Q gate set, general embedding, ranks, self-check); `scripts/device_run.py`, `scripts/32_device_submit.py` (4Q branch only); TRANSFERABILITY.md and VALIDITY.md at checkpoint 3. Only if needed: `src/mGST/jitted_objective.py` (data as arguments), a trajectory hook in `src/mGST/trust_region.py` |
| **Unchanged** | `scripts/ptm_design.py`, `scripts/fisher_dense.py`, `scripts/fisher_matrix_free.py`, scripts 31 and 33 |
| **Reused** | `fisher_dense.{evaluate_design, prior_width, design_scan_row, ptm_element_widths, dense_fisher_information(merged_outcome_mask=…), small_eigenvalues}`; `fisher_matrix_free.gauge_fix_to_target`; `ptm_design.{design_requirements, required_shots, seq_len_list}`; `device_design.select_design` (template); `mGST.simulate.{generate_sequence_indices, run_optimization_workflow, get_random_noisy_kraus_tensors_for_gate_set, apply_noisy_kraus_tensors_to_target_gate_set}`; `mGST.utility_functions_comparisons.{create_4q_gst_config, get_compressed_rep_from_mgst_output, get_compressed_perturbed_kraus_from_superop}`; `mGST.gauge_analysis._circuit_probabilities`; `device_run.{design_circuits, transpile_for_device, submit_in_jobs, retrieve_counts, counts_to_frequencies}` |

### 5.3 Verification

1. **Stage 1.** The self-check passes. The embedding factors match 24/17 and 20/17 to $10^{-6}$, and every prior operator is within 1% of its target.
2. **Stage 2**, at every point:
   - the rank is 17 376, $\lambda_{\min}/\lambda_{\max}\gg10^{-12}$, and every element is estimable;
   - at the first point, $m_{\rm vT}$ from `design_requirements` equals the value read directly from the saved worst-element vT curve.
3. **Checkpoints 1 and 2.** The notebooks run from the fetched data alone.
4. **Stage 4.** The first-job checks pass, and the pre-registered `design.json` exists before the first job is submitted.
5. **Stage 5.** R1–R5 are produced. The new analysis code, applied to the 2Q data, reproduces the 2Q R1 to $10^{-3}$.

### 5.4 Risks

| Risk | Mitigation |
|---|---|
| 4Q fits take many hours, so $B$ is small | D1 rule ($B\ge20$); tie-break toward small $NL_{\max}$; compilation fix if it dominates |
| Gram-route precision at Garnet-level noise | $\lambda_{\min}/\lambda_{\max}$ reported per point; values above $10^{-12}$ were safe at 2Q |
| Strength search for POVM targets of 15–30% | monotonicity check, wider interval |
| Kraus rank 4 out of 256 possible (assumption A1, the main 4Q risk, VALIDITY 8) | 1.5 margin and the full budget; deviance per depth in R5; a violation is a result in itself |
| Rare outcomes (46% with $mp < 5$ in the February 2026 data) | merged-outcome check at checkpoint 1; the bootstrap includes them |
| Calibration changes between scan and run | the run-day pin re-evaluates the design; pinned calibration set |
| Leakage at depth 64 | outside the model; shows as deviance growing with depth |
| The target start ends at a worse maximum | convergence figure and criteria 1–2 at checkpoint 2 |

---

## 6. Checkpoint 1: design scan

[Numerical: Baldur, 2026-12-04, commits 11a99fe–541d1ee; outputs in `data/design_4q/2026-12-03_provisional/` (JSON in git, per-element arrays fetched with `../../baldur/fetch.sh`); figures and tables from [`../device_design_4q.ipynb`](../device_design_4q.ipynb).] Calibration: the provisional snapshot of 2026-11-30 (Section 3.1). "Worst error" below always means the worst of the 587 520 PTM elements, as $1.96\,\sigma$ (the 95 % half-width) at the full budget $m_{\rm run}$.

### 6.1 Answers in brief

- **Every evaluated design reaches $\delta$ with room to spare.** All 12 evaluations have full rank (17 376), every element estimable, and 100 % of the elements within $\delta$ by the vT prediction. The binding prior ×2 needs $m_{\rm vT}$ = 40–81 shots per circuit against $m_{\rm run}$ = 430–710: margins 3.5 to above 9.
- **Depth pays, with diminishing returns.** At $N = 2300$, going from $L_{\max}$ = 24 to 40 lowers the worst error by 25 %, from 40 to 64 by another 16 %. The fit time grows about in proportion to $L_{\max}$ (6.8).
- **Fewer circuits cost almost no predicted accuracy, but lean more on the prior.** At the same $10^6$ shots, $N$ = 2300 → 1400 raises the worst vT error by only 7 %, but the data-only (LAN) worst error doubles and the conditioning drops 13× as $N$ approaches $N_{\rm id} = 1159$ (6.3, 6.4).
- **Two candidates:** (2300, 40), proposed by `select`, and (1750, 40), 24 % fewer circuits. Same predicted accuracy within 6 %; both pass at the ×4 prior; they differ in how much they rely on the prior and in cost (6.5).
- **Noise tolerance.** Both candidates still meet the 1.5× margin at ×4, a device twice as noisy as the high prior. A power-law extrapolation puts the vT worst error at $\delta$ only near ×10 (6.6).
- **Rare outcomes do not drive the prediction** (+0.03 % to +2.3 % in the worst vT width when merged; 2Q: +2.7 %), although they carry much of the data-only information at the nominal prior (6.7).
- **The fit is now the main cost:** about 4 h per T3 fit at (2300, 40) on 2 cores, so the bootstrap takes about 2 days on 4 workers (6.8).
- **Decision D2: (2300, 40)** with $m_{\rm run} = 430$ (decided 2026-12-04; reasons in 6.9).

### 6.2 What ran, and what changed from the plan

| Round | Evaluations (design $(N, L_{\max})$, prior) | Change from the plan (Section 3.5) | Why |
|---|---|---|---|
| Stage 1 | priors ×1, ×2, ×4 (4.7 min, 0.8 GB each) | — | |
| 1, wave a | (2300, 24), (2300, 64) at ×1, ×2 | split into two waves of 4 | Baldur: 8 physical cores, 70 GB available (Stage 0) |
| 1, wave b | (2300, 40) at ×1, ×2; fit probes at $L_{\max}$ 24 and 64 | | |
| 2 | (1400, 40), (1750, 40) at ×1, ×2 | $N$ = 1400 and 1750 instead of 1750 and 3500 | circuits cost more on the device than shots: spend the slack on fewer circuits |
| 3 | ×4 at (2300, 40) and (1750, 40), $\tau_0$(×4) at the reference; rare-outcome check at ×1 and ×2 at both | at two designs; check also at ×1 | D2 open between the two; rare outcomes are 5–10× more common at ×1 |

Two changes to the method (Section 3.6): **the ranking** is the smallest predicted worst error at $m_{\rm run}$, not the largest margin, because $m_{\rm vT}$ sat at the lowest grid point $m = 10^{1.5}\approx 32$ in 6 of 12 evaluations (it is then only an upper limit). **The shot grid was not extended** below 32: there the Fisher prediction is not trustworthy, and no design runs there.

### 6.3 The scan

![The scan](figures/4q_design_scan_map.png)

*Worst error at $m_{\rm run}$. (a) Depth at $N = 2300$; (b) number of circuits at $L_{\max} = 40$ with $N m = 10^6$. Solid: vT; dashed: LAN (data alone); colour: prior.*

| Design | $m_{\rm run}$ | prior | worst vT | worst LAN | $m_{\rm vT}$ | $m_{\rm LAN}$ | $\lambda_{\min}/\lambda_{\max}$ | outcomes with $m_{\rm run}p<5$ |
|---|---|---|---|---|---|---|---|---|
| (2300, 24) | 430 | ×1 / ×2 | 4.9e-3 / 5.8e-3 | 9.2e-3 / 1.13e-2 | ≤ 32 / 81 | 367 / 546 | 5.0e-6 / 7.4e-6 | 43 % / 10 % |
| **(2300, 40)** | 430 | ×1 / ×2 / ×4 | 3.6e-3 / 4.3e-3 / 6.2e-3 | 6.5e-3 / 8.2e-3 / 1.17e-2 | ≤ 32 / 40 / 108 | 180 / 288 / 589 | 9.1e-6 / 1.4e-5 / 2.1e-5 | 33 % / 6 % / 0.2 % |
| (2300, 64) | 430 | ×1 / ×2 | 2.8e-3 / 3.6e-3 | 5.1e-3 / 6.7e-3 | ≤ 32 / ≤ 32 | 113 / 194 | 1.2e-5 / 1.9e-5 | 22 % / 4 % |
| **(1750, 40)** | 570 | ×1 / ×2 / ×4 | 3.7e-3 / 4.5e-3 / 6.5e-3 | 8.7e-3 / 1.07e-2 / 1.50e-2 | ≤ 32 / 58 / 160 | 428 / 655 / 1279 | 3.4e-6 / 5.4e-6 / 8.8e-6 | 19 % / 2 % / 0 % |
| (1400, 40) | 710 | ×1 / ×2 | 3.7e-3 / 4.6e-3 | 1.31e-2 / 1.62e-2 | ≤ 32 / 68 | 1216 / 1867 | 6.1e-7 / 1.0e-6 | 10 % / 0.6 % |

- **Depth** (a): both widths fall with $L_{\max}$ at every prior, consistent with the depth rule $L^*\approx 1/(2\bar r)\approx 68$ at ×2 (3.4): depth still pays at 64, but the step from 40 to 64 gains less than the step from 24 to 40.
- **Circuits** (b): at fixed total shots the vT width is almost flat in $N$ (×1: 3.6–3.7e-3 at all three $N$), while the LAN width rises steeply towards $N_{\rm id}$. The flat vT curve means the prior fills in exactly the directions that fewer circuits leave weak.

### 6.4 How much each design leans on the prior

![Reliance on the prior](figures/4q_design_prior_reliance.png)

*$m_{\rm LAN}/m_{\rm run}$ per design and prior. Dashed: the 2Q device design (300, 48), where the vT prediction was confirmed on hardware.*

[Derived here.] The LAN width falls exactly as $1/\sqrt m$ ($\sigma^{\rm LAN}_f(m) = \sigma^{\rm LAN}_f(1)/\sqrt m$), and $m_{\rm LAN}$ is defined by $1.96\max_f\sigma^{\rm LAN}_f(1)/\sqrt{m_{\rm LAN}} = \delta$. Hence the data-only worst error at the run is

$$1.96\max_f\sigma^{\rm LAN}_f(m_{\rm run}) = \delta\,\sqrt{m_{\rm LAN}/m_{\rm run}},$$

so $m_{\rm LAN}/m_{\rm run} > 1$ means some elements reach $\delta$ only through the prior term of the van Trees width. The 2Q device design had $3473/3330 = 1.04$ (TRANSFERABILITY 3.6), and there the vT prediction held on the device. At ×2: (2300, 64) 0.45, (2300, 40) 0.67, (1750, 40) 1.15, (2300, 24) 1.27, (1400, 40) 2.63. At ×4: (2300, 40) 1.37, (1750, 40) 2.24. So (2300, 40) stays close to the validated regime even at ×4; (1750, 40) matches it at ×2 and exceeds it at ×4; (1400, 40) is outside it already at ×2.

### 6.5 The two candidates

![Design curves](figures/4q_design_design_curves.png)

*Worst error against shots per circuit $m$ for the three priors; vertical line: $m_{\rm run}$.*

![Predicted error distribution](figures/4q_design_predicted_coverage.png)

*Predicted share of elements with $|{\rm error}| > t$ at $m_{\rm run}$, assuming Gaussian errors with the predicted widths: $\operatorname{mean}_f 2\bar\Phi(t/\sigma_f)$. This is the curve the device bootstrap is compared with at checkpoint 3.*

![Widths per gate](figures/4q_design_widths_per_gate.png)

*Worst and median element per gate, vT at ×2.*

| | **(2300, 40)** | **(1750, 40)** |
|---|---|---|
| circuits; jobs of ≤ 100 circuits | 2300; 23 | 1750; 18 |
| $m_{\rm run}$; $N/N_{\rm id}$ | 430; 1.98 | 570; 1.51 |
| worst vT ×1 / ×2 / ×4 | 3.6e-3 / 4.3e-3 / 6.2e-3 | 3.7e-3 / 4.5e-3 / 6.5e-3 |
| median vT ×2 | 2.41e-3 | 2.44e-3 |
| predicted share outside $\delta$, vT ×2 / ×4 | 1.5e-8 / 2.1e-5 (≈ 0 / 13 elements) | 2.9e-8 / 3.1e-5 (≈ 0 / 18 elements) |
| predicted share outside $\delta$, LAN ×2 / ×4 | 0.4 % / 4.9 % | 2.4 % / 11.7 % |
| $m_{\rm LAN}/m_{\rm run}$ ×2 / ×4 (2Q device: 1.04) | 0.67 / 1.37 | 1.15 / 2.24 |
| weakest gate rate resolved at, ×2 | 1.35 σ | 1.02 σ |
| residual degrees of freedom $15N - n_{\rm id}$ | 17 124 | 8 874 |
| outcomes with $m_{\rm run}p < 5$, ×1 / ×2 | 33 % / 6 % | 19 % / 2 % |
| T3 fit; fit + 50 bootstrap replicates on 4 workers (estimates, 6.8) | 4.0 h; 54 h | 3.1 h; 41 h |

- **Per gate** the worst elements are even, 4.0–4.5e-3 for all nine gates at both designs. The median element is about 30 % wider for CZ–CZ (2.6e-3) than for the one-qubit slots (2.0e-3), as expected from its larger incoherent weight (Section 0 of the notebook).
- **Residual degrees of freedom** set how sharply the deviance tests the rank-4 model on the device data (R5): 16 outcomes give 15 free probabilities per circuit, and the fit uses $n_{\rm id}$ of them.

### 6.6 How much noisier than the calibration the candidates tolerate

![Noise tolerance](figures/4q_design_noise_tolerance.png)

*(a) Worst error at $m_{\rm run}$ against the noise factor of the prior; dotted: power law through ×2 and ×4, extended to $\delta$. (b) Predicted share of elements outside $\delta$.*

- Between ×2 and ×4 the worst vT error grows as (noise factor)$^{0.52}$ at (2300, 40) and $^{0.51}$ at (1750, 40). Extended as a power law, it reaches $\delta$ at about **×10.2** and **×9.5** [Extrapolated from two points; not an evaluation].
- The data-only worst error reaches $\delta$ at ×2.95 for (2300, 40) and at ×1.59 for (1750, 40) [interpolated between evaluations].
- With the 1.5× margin, $m_{\rm run}/(1.5\,m_{\rm vT})$ at ×4 is 2.7 and 2.4: both designs meet the full criterion at a noise level twice the high prior. On the 2Q device the incoherent weight was 1–3.7× the nominal prior (TRANSFERABILITY 3.6.3).

### 6.7 Health checks and rare outcomes

![Health checks](figures/4q_design_health.png)

*(a) Fisher spectra at ×2; dashed: the feasibility threshold. (b) Share of outcomes with $m_{\rm run}p<5$ against sequence length at the candidates. (c) Rare-outcome check: change of the widths of the 200 worst elements when all outcomes with $m_{\rm run}p<5$ are merged into one per circuit.*

- **Precision of the Gram route.** $\lambda_{\min}/\lambda_{\max}$ = 6.1e-7 to 2.1e-5 over all 12 evaluations, at least 4.8 decades above the $10^{-11}$ threshold. The value falls with fewer circuits (13× from 2300 to 1400 at ×2) and rises with depth and noise.
- **Rare outcomes are a short-sequence effect.** Short circuits have peaked outcome distributions: at ×1 up to 94 % of the outcomes of the shortest sequences have $m_{\rm run}p<5$, falling to about 10 % at length 40 (b). Noisier priors and more shots per circuit both reduce the share.
- **The prediction does not rely on them.** Merging changes the worst vT width by +2.3 % ((2300, 40) ×1), +0.7 % ((1750, 40) ×1) and below +0.2 % at ×2; the rank stays 17 376 (2Q check: +2.7 %, VALIDITY 4.5(c)).
- **But the data-only information does, at ×1.** The median LAN width of those elements grows by 81 % ((2300, 40)) and 43 % ((1750, 40)) when merged, against 1–3 % at ×2. The fit and the bootstrap use all outcomes anyway; whether the Fisher information describes the spread correctly with so many small counts is what the rehearsal (Stage 3) and the device bootstrap test.
- **Rate resolution** (context only, as at 2Q): the smallest gate rate is resolved at 0.9–1.8 σ at (2300, 40) and 0.7–1.4 σ at (1750, 40) over ×1–×4; state and effect rates at 1.2–21 σ.

### 6.8 Costs on Baldur

![Costs](figures/4q_design_costs.png)

*(a) Wall time per evaluation by step (2 cores per process, 4 processes at a time); (b) peak memory.*

- **One evaluation** at ×1 or ×2: 28–32 min, peak 7.1 GB. The eigendecomposition takes 11–14 min (as the Stage 0 benchmark predicted for 2 cores), the per-element widths 11–12.5 min, the Fisher information 3–6 min (more at larger $N L_{\max}$).
- **The ×4 evaluations took 45–47 min**, mostly a slower eigendecomposition (25 min at (2300, 40)); they ran alongside the rare-outcome checks, which peak at 11.9 GB, so memory-bandwidth contention is the likely cause [Inferred; not measured].
- **All of Stages 1–2**: about 5 h of wall time on Baldur (17:18–22:21), in 6 waves.

Fit probes (2 outer iterations of the T3 fit on data from the ×2 prior, 2 cores, beside 3 other processes):

| probe | setup | outer iterations 1, 2 | extrapolated T3 fit (20 iterations) | deviance: start → after 2 iterations | peak memory |
|---|---|---|---|---|---|
| (2300, 24) | 11 s | 482 s, 439 s | 2.5 h | 4.61e5 → 3.17e4 | 3.8 GB |
| (2300, 64) | 47 s | 1075 s, 1143 s | 6.3 h | 4.18e5 → 2.99e4 | 8.7 GB |

- The Kraus block takes 60–65 % of an outer iteration; the state block is a quarter to a third.
- Two iterations remove 93 % of the initial deviance. A rough $\chi^2$ count puts the truth near $15N \approx 34\,500$ and the maximum near $34\,500 - n_{\rm id} \approx 17\,000$ [Derived here; rough with many rare outcomes], so after two iterations the fits are near the truth's level but not converged — as expected. Convergence is tested in the rehearsal.

Fit and bootstrap per design [Inferred: per-iteration time linear in $L_{\max}$ between the probes and proportional to $N$; neither is measured]:

| design | T3 fit | bootstrap $B$ within 48 h, 4 workers (rule D1) | fit + 50 replicates on 4 workers |
|---|---|---|---|
| (2300, 24) | 2.5 h | 50 | 33 h |
| (1400, 40) | 2.4 h | 50 | 33 h |
| (1750, 40) | 3.1 h | 50 | 41 h |
| **(2300, 40)** | 4.0 h | 47 | 54 h |
| (2300, 64) | 6.3 h | 30 | 86 h |

### 6.9 Decisions

**D2, the design: decided 2026-12-04 — (2300, 40)**, $m_{\rm run} = 430$, the design `select` proposes. The reasons are the recommendation below; (1750, 40) remains the fallback if circuits on the device turn out to be the binding cost.

- **Recommendation: (2300, 40).** It reaches $\delta$ from the data alone up to about ×3 (6.6), stays close to the regime the 2Q device validated even at ×4 (6.4), and gives twice the residual degrees of freedom to test the rank-4 model — the main 4Q risk (VALIDITY 8, A1). Its extra cost is 5 jobs on the device, about 1 h per fit and about 13 h of bootstrap.
- **Alternative: (1750, 40)**, if circuits on the device are the binding cost: the same predicted accuracy (within 6 %), also passes at ×4, $N/N_{\rm id}$ = 1.51 as on the 2Q device (1.44), and a full $B = 50$ bootstrap in about 41 h. It relies on the prior at ×2 about as much as the validated 2Q design did, and twice as much at ×4.
- **Not recommended:** (1400, 40) (2.6× the validated reliance on the prior already at ×2; conditioning 13× worse) and (2300, 64) (6.3 h per fit, $B = 30$, for 16 % less error than (2300, 40)).

**Open questions for the hardware discussion** (not blocking Stage 3).

- *The selection rule.* When every design passes with a margin above 3, "smallest error" may not be the right objective; "fewest circuits that pass with the 1.5 margin and a data-only reliance near the validated 1.04" would match the cost of circuits on the device better. To decide with the device results in hand.
- *The slack.* At $10^6$ shots the criterion $\delta = 10^{-2}$ is met with a margin of 3.5–9. The slack can stay as protection against what the prediction does not model (rank 4 of 256, leakage, drift), or buy a smaller $\delta$ or fewer shots.
- *The total-shot cap.* If shots are cheap compared to circuits, whether $10^6$ is a firm limit.

**Next: Stage 3**, the rehearsal at (2300, 40): the truth (prior ×2 with noise seed 42), two T3 fits in parallel and the vT widths at the truth; about one fit time (4 h). Commands in [`../../baldur/README.md`](../../baldur/README.md), Steps 11–14. Fit d0 runs on 2 cores and fit d1 on 4, so the rehearsal also measures how the fit time scales with cores: this sets the bootstrap layout (D1: 4 workers on 2 cores, or 2 workers on 4).

## 7. Checkpoint 2: rehearsal

[Numerical: Baldur, 2026-12-04 23:54 – 2026-12-05 02:02, scripts of commit 1486101, outputs fetched in 6ef7752; data in `data/rehearsal_4q/2026-12-03_provisional/` (fit arrays fetched with `../../baldur/fetch.sh`); figures and tables from [`../rehearsal_4q.ipynb`](../rehearsal_4q.ipynb); the analysis of the systematic error in 7.5 is a script run on the same files, numbers quoted here.] Design (2300, 40), $m = 430$. Truth: the rough prior ×2 with noise seed 42 (the design used seed 7). Two datasets (sampling seeds 0 and 1), each fitted with the T3 settings from the perturbed target. Fit d0 ran on 2 cores, fit d1 on 4 cores; the two van Trees evaluations at the truth ran alongside on 1 core each and finished after 45 min. "Error" means estimate − truth of one of the 587 520 gate PTM elements (rows 1–255 of the nine gates), both gauge-fixed to the target. State and POVM errors are not in this report.

### 7.1 Answers in brief

- **All four convergence criteria of the plan pass for both fits** (7.2): stopped on the tolerance after 9 outer iterations; the estimate is more likely than the truth ($\Lambda/n_{\rm id}$ = 0.48 and 0.47); 100 % of the elements within $\delta$; median $|{\rm error}|/\sigma^{\rm vT}$ 0.83 times the Gaussian value.
- **The prediction made before any data is accurate and slightly conservative** (7.4). The errors are 17 % smaller than the vT widths of the design prior predict, the same as on the 2Q device (0.81–0.83, TRANSFERABILITY 3.6). The design prior and the truth give practically the same widths ($\tau_0$ 0.3 % apart), so the mismatched noise seed costs nothing.
- **One systematic error, small against $\delta$** (7.5). Both fits put about 1.4× the truth's incoherent weight on the eight one-qubit gates, uniformly over the Paulis, like extra depolarizing noise. It is gauge-invariant, and its largest effect is $5.6\times10^{-3}$ on 804 elements (0.14 %). Inside the model the estimate is at a minimum of the deviance along this shift, so the optimizer converged there. The likely cause is the finite-sample bias of a squared norm (noise in the small Kraus operators always adds incoherent weight). Two simulated fits would test it; they are documented and deferred (7.8). The device bootstrap measures the bias directly (R6).
- **Two cores per fit are faster than four** (7.6): 10.9 against 12.9 min per outer iteration. A T3 fit takes 1.6 h, not the 4 h extrapolated at checkpoint 1, because it stopped after 9 iterations instead of 20.
- **Decided (7.7):** D3 go to the device, settings unchanged; D1 $B = 50$ on 4 workers × 2 cores, about 1 day.
- **Tests A and B, truths outside the rank-4 model, pass** (7.9, run after D3). Gates of Kraus rank 16 cost nothing measurable. A full-rank state and POVM widen the one-qubit gate errors by about 7 % (coverage 95.6 % instead of 97 %); 100 % of the elements stay within $\delta$, worst $7.9\times10^{-3}$.
- **New: the estimated state is exactly pure in all four fits**, while the truth's three small eigenvalues ($0.5$–$1.3\times10^{-2}$) are resolved at 2.9–8.8σ by the Fisher information. The preparation error moves into the measurement, and the predicted probabilities stay correct, so the gate elements are not affected. The state optimization stops at a point where a small mixing still lowers the deviance (7.9). State and measurement errors from the device fit cannot be reported separately as it stands.
- **Re-run with freeze (7.10, 2026-12-07): the trap is gone and nothing else changes.**
  - The state is mixed and at its maximum.
  - Every gate criterion is the same within a few tenths of a percent, and so is the 1.4× one-qubit systematic error. The trap was not its cause.
  - $\Lambda$ gains only 15–36 units.
  - The state and measurement are still both too clean (state λ₂, λ₃ about 4σ low), so R4 stays with split-independent quantities.
  - A fit takes 2.1–3.0 h with four at once, and D1 ($B = 50$) still fits in 48 h.

### 7.2 The criteria

| | fit d0 (2 cores) | fit d1 (4 cores) | criterion (Section 4, Checkpoint 2) |
|---|---|---|---|
| outer iterations; stop reason | 9; relative change $6.4\times10^{-4}$ below $10^{-3}$ | 9; relative change $6.5\times10^{-4}$ | (1) tolerance, not the cap of 20 ✓ |
| deviance at the truth $D$(truth); $D$(truth)$/15N$ | 35 336; 1.024 | 35 057; 1.016 | |
| $D$(estimate) | 27 032 | 26 913 | |
| $\Lambda = D$(truth) − $D$(estimate); $\Lambda/n_{\rm id}$ | 8305; 0.478 | 8144; 0.469 | (2) $\Lambda > 0$ ✓ |
| elements within $\delta$: observed; predicted (vT, design prior) | 100 %; 100 % | 100 %; 100 % | (3) ≥ 95 % ✓ |
| median $\lvert{\rm error}\rvert/\sigma^{\rm vT}$ ÷ 0.674: design prior; truth | 0.835; 0.837 | 0.833; — | (4) near 1 (2Q: 0.8–1.1) ✓ |
| rms $\lvert{\rm error}\rvert/\sigma^{\rm vT}$ (design prior) | 0.88 | — | |
| coverage of $\pm1.96\,\sigma^{\rm vT}$ | 97.2 % | 96.9 % | |
| median; worst $\lvert{\rm error}\rvert$ | $5.8\times10^{-4}$; $6.8\times10^{-3}$ | —; $7.6\times10^{-3}$ | |
| fit time; peak memory | 1.64 h; 5.6 GB | 1.94 h; 5.7 GB | |

$D$(truth)$/15N \approx 1.02$ confirms the $\chi^2$ count of 6.8: the deviance of the truth is close to the number of free outcome probabilities, $15N = 34\,500$, despite the 6 % of outcomes with $m p < 5$.

### 7.3 Convergence

![Convergence](figures/4q_rehearsal_convergence.png)

*(a) $D$(estimate) − $D$(truth) at the end of every block (square: POVM, circle: Kraus, triangle: state) against outer iteration; symmetric log scale. Solid line: 0 (as likely as the truth); dashed: $-n_{\rm id}$, the expected level of the maximum under local asymptotic normality. (b) The same against wall time. (c) Decrease of $D$ in each outer iteration.*

- **The two fits are nearly identical** in path and speed per iteration; the first iteration removes 97 % of the $3.6\times10^5$ deviance units between start and truth (its POVM block alone 93 %), and the estimate is more likely than the truth from the POVM block of iteration 2 on.
- **The progress per iteration falls geometrically**: 136, 56, 29, 17 in iterations 6–9, a ratio of 0.4–0.6. Continuing the geometric series from 17.3 with ratio 0.6 leaves about $17.3\times0.6/0.4\approx 26$ deviance units along this path [Derived here; an extrapolation].
- **So the stop is not what keeps $\Lambda$ at 0.48 $n_{\rm id}$.** The remaining $0.52\,n_{\rm id}\approx 9000$ units either lie on another path (cold starts at the 2Q noise-0.3 design stopped 7–160 nats below the best maximum while locally converged, OPTIMIZATION 7, item 1), or are not there because $\Lambda\approx n_{\rm id}$ does not hold here. The 2Q references: the 2Q rehearsal of the new code gave 0.58 (Section 4, "Checks of the new code"); the 2Q noise-0.3 refits gave 0.89 (cold) and 0.95 (warm), with the same accuracy (OPTIMIZATION 7, item 4). The systematic error of 7.5 does not settle which applies: along its direction the fit is converged.

### 7.4 Errors against the prediction

![Coverage](figures/4q_rehearsal_coverage.png)

*Share of elements with $|{\rm error}|\le t$ (a) and $> t$ (b) for every tolerance $t$. Observed in both fits against the prediction $\operatorname{mean}_f 2\bar\Phi(t/\sigma_f)$ with three sets of widths: vT at the design prior (made before any data), vT at the truth, LAN at the design prior. Grey: $\delta$.*

![Calibration](figures/4q_rehearsal_errors.png)

*(a) $|{\rm error}|/\sigma^{\rm vT}$ against the half-normal density. (b) Elements in 20 groups by predicted width: rms error against rms predicted width; dashed: calibrated. (c) rms error per gate; ticks: rms predicted width.*

- **The vT prediction tracks the observed distribution over five decades of the tail** (Fig. 2b), the design-prior and truth curves on top of each other. The LAN prediction (data alone) is about 3× too wide, as expected in regime B where the prior term matters (6.4).
- **The calibration depends on the width** (Fig. 3b): the elements with the narrowest predicted widths ($\sigma^{\rm vT}\approx7\times10^{-4}$, groups 2–4) have errors 0.72× predicted; the widest groups ($1.8\times10^{-3}$) are calibrated (1.00–1.01×). Overall the widths overstate the error by 12 % (rms) to 17 % (median).
- **The exception is the narrowest group** (first point of Fig. 3b), 1.15–1.17× predicted. It holds most of the systematic error of 7.5; without those 804 elements the median ratio is unchanged (0.834 and 0.832).
- **Per gate** (Fig. 3c) the rms error is 4–14 % below the rms width for all nine gates, CZ–CZ included.
- **Fit d1's tail** (Fig. 2b) runs slightly above the prediction near $6\times10^{-3}$; that is a handful of elements (one element is $1.7\times10^{-6}$ of the total).

### 7.5 A systematic error: too much incoherent noise on the one-qubit gates

[Numerical: notebook Figures 4–5, and scripts on the same files, 2026-12-05.] Two independent datasets share design, start and settings. An error that recurs in both, with the same sign, is a property of the procedure, not of the data.

![Bias check](figures/4q_rehearsal_bias.png)

*(a) Error of fit d0 against the truth's deviation from the target, with the least-squares line error = −α × deviation. (b) Errors of the two fits against each other.*

**Overall the systematic part is small.**
- **No pull towards the target:** α = 0.022 (d0) and 0.016 (d1). Removing the pull leaves the rms error unchanged ($1.22\times10^{-3}$).
- **Weakly correlated errors:** the two fits' errors correlate at 0.074 (Fig. 4b). The isolated islands at deviations ±0.025 in Fig. 4a are 263 CZ–CZ elements with the largest coherent deviation, and their errors are normal.
- **Size of the shared part:** $\sqrt{\operatorname{mean}_f e_{0f}e_{1f}} = 3.3\times10^{-4}$, i.e. 0.35σ rms.
  - [Derived here] For errors $e_{if} = b_f + n_{if}$ with independent noise $n$, the mean of $e_0e_1$ is the mean of $b^2$.
  - This is the size of the estimator's finite-sample bias at the 2Q noise-0.3 design: about 0.4σ rms (TRANSFERABILITY 3.4, item 2).

**But part of it is concentrated, and it has a structure.**

| | value |
|---|---|
| elements beyond 3σ (vT, design prior): fit d0; fit d1; both; expected in both if independent | 1688; 2216; **804**; 6 |
| same sign in both fits | 804 of 804 |
| their mean; largest $\lvert{\rm error}\rvert$ (mean of the two fits) | $2.9\times10^{-3}$ (4.4σ); $5.6\times10^{-3}$ (6.6σ) |
| target value of these elements | ±1 for 796, 0 for 8 (376 on the diagonal) |
| gates | Ry QB5 254, Rx QB2 226, Rx QB5 173, Ry QB1 55, Ry QB4 50, Rx QB1 38, Ry QB2 8; CZ–CZ 0 |

The entries with target ±1 are the *survival* entries: the gate maps a Pauli to ± a Pauli, and decay shrinks the entry below 1. The 804 elements are where the shift described next is largest compared to their narrow predicted width ($\sigma^{\rm vT}\approx 6.6\times10^{-4}$).

![The systematic error](figures/4q_rehearsal_systematic.png)

*(a) Incoherent weight per gate, $\lambda_2+\lambda_3+\lambda_4$ of the Choi matrix (eigenvalues of a rank-4 channel, trace 1): truth and both fits. (b) Extra decay of the survival entries of each one-qubit gate (truth − estimate, mean of the two fits), split by the qubits the Pauli acts on. (c) Deviance of the estimate moved towards less one-qubit decay, against the share $x$ of the measured survival shift removed. Solid: inside the model; dashed: outside it (both explained below).*

**What the fits get wrong** (Fig. 5a, b):
- **About 1.4× the truth's incoherent weight on the one-qubit gates.**
  - Mean over the eight one-qubit gates: 1.41× the truth (d0) and 1.43× (d1). Per gate: 1.14–1.78×.
  - CZ–CZ is not inflated: 0.97× and 0.85×.
  - In survival terms, the eight one-qubit gates are $2.1$–$2.2\times10^{-3}$ too low on average. The truth's decay is $6.2\times10^{-3}$.
- **The shift is the same for every Pauli of a gate.** For Rx QB2 it is $2.75$–$2.79\times10^{-3}$ whether the Pauli acts on QB1, QB2, QB4 or QB5 (Fig. 5b, and likewise in every row). That is what added depolarizing noise looks like. It is not an error located near one qubit.
- **It is gauge-invariant.** The Choi eigenvalues in (a) do not depend on the gauge. Neither do the PTM eigenvalues: the mean eigenvalue modulus of every one-qubit gate is 0.0007–0.0038 below the truth's in both fits.
- **It is not a pull towards the start.** The start has *less* decay than the truth (survival 0.997 against 0.994), and the estimate goes past the truth to more decay.

**Is the estimate at a maximum along the shift?** (Fig. 5c) The test moves the estimate towards less one-qubit decay along two paths and recomputes the deviance with the fit's own data.
- **The probability code is checked.** The probabilities from PTMs reproduce `device_fit.outcome_probabilities` to $10^{-14}$, and $D$(estimate) is reproduced to $10^{-8}$.
- **Inside the model (solid).** The three minor canonical Kraus operators of every one-qubit gate are scaled by $1-a$, then trace preservation is restored, $K_k\mapsto K_kS^{-1/2}$ with $S=\sum_kK_k^\dagger K_k$. Every point is a rank-4 completely positive trace-preserving channel.
  - The deviance has its minimum at the estimate: +150 to +160 at $x=\pm0.3$.
  - Restoring the truth's survival ($x\approx0.9$) costs about +1300.
  - So along this direction the optimizer *has* converged. Given the rest of the estimate, the data favour the extra incoherent weight.
- **Outside the model (dashed).** Rows 1–255 of every one-qubit PTM are scaled by $s_g = 1 + x\,|\text{shift}_g|/\text{survival}_g$, which removes depolarizing noise.
  - This lowers the deviance by up to 200–210 at $x\approx0.25$–$0.5$.
  - But for $s_g>1$ it subtracts a multiple of the identity from a rank-4 Choi matrix. Its 252 zero eigenvalues turn negative: the channel is not completely positive. The fit cannot go there.

**Explanation (hypothesis): the bias of a squared norm.** [Derived here.] **Refuted on 2026-12-08 in its $1/m$ form (7.11): the bias falls as $1/\sqrt m$, and it is not the optimizer.** The text below is kept as it was.
- Incoherent noise enters the model as the squared norms of the small Kraus operators: $w = \sum_{k\ge2}\lVert K_k\rVert^2/d$.
- If the estimate is $\hat K_k = K_k+\delta K_k$ with zero-mean noise $\delta K_k$, then $\mathbb E\,\hat w = w + \sum_{k\ge2}\mathbb E\lVert\delta K_k\rVert^2/d \;>\; w$, because the cross term has zero mean. This is the same reason $|\hat x|^2$ overestimates $|x|^2$ for a noisy vector.
- Noise without a preferred direction in operator space adds, on average, a depolarizing-like channel: uniform over the Paulis, as in Fig. 5b.
- In PTM language, the sampling noise would push the depolarizing component up or down symmetrically. "Down" leaves the completely positive set when the incoherent weight is small (dashed curve), so the rank-4 model keeps only the "up" side.

The hypothesis has testable predictions; the tests are in 7.8, deferred. One prediction changes an earlier statement: the bias does not grow with the truth's decay as such. It depends on the noise of the estimate, so a noisier device changes it mainly through the Fisher information [Inferred; not tested]. This replaces the extrapolation to ×4 in the first version of this section.

**Not explained:** CZ–CZ. The simple picture predicts the same positive bias for every gate, but CZ–CZ gets −3 % and −15 % instead. A trade-off with the one-qubit gates is possible: the data fix each circuit's total decay best. This is open.

**What it does not answer:** the shortfall of $\Lambda$ in 7.3. The fit is converged along this one direction, which does not exclude a better maximum elsewhere.

**Size against the goal, and the device bootstrap.**
- The largest systematic error is 56 % of $\delta$ at the ×2 truth. With the statistical error on top, the worst element is at 68–76 % of $\delta$, and these 804 elements are not the worst.
- The device bootstrap simulates replicates from the estimate and fits them with the same procedure. If the hypothesis holds, every replicate gains the same extra incoherent weight. The bias then shows as bootstrap mean − estimate, not in the spread $s_f$, so R1 and R2 do not see it.
- The bootstrap mean is computed anyway, so reporting it (R6) costs nothing. Subtracting it is the standard bootstrap bias correction [Source: Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993, Ch. 10; from memory, not checked].

### 7.6 Time and cores

![Timing](figures/4q_rehearsal_timing.png)

*(a) Wall time per outer iteration; (b) mean time per block.*

| | fit d0, 2 cores | fit d1, 4 cores |
|---|---|---|
| setup before the first block | 22 s | 19 s |
| per outer iteration (mean) | 10.9 min | 12.9 min |
| per block: POVM, Kraus, state | 1.2, 7.8, 1.8 min | 1.6, 9.1, 2.2 min |
| T3 fit (9 iterations) | 1.64 h | 1.94 h |

- **Four cores are slower than two, in every iteration and every block.** It is not contention with the truth evaluations: after they finished (45 min, iteration 5 on), d1 still took 12.6–13.2 min against 10.5–10.9 min for d0. The fit's linear algebra is too small to gain from more threads, so the threading overhead dominates [Inferred; not profiled].
- **The fit was 2.4× shorter than estimated at checkpoint 1** (1.6 h against 4.0 h), because T3 stopped after 9 iterations instead of the 20 assumed. The time per iteration matches the probe extrapolation (10.9 min against $L_{\max}$-scaled 12–13 min from the probe, which ran beside 3 other processes).
- **The vT evaluation at the truth** on 1 core took 45 min (on 2 cores: 28–32 min, 6.8).

### 7.7 Decisions

**D3, go to the device or replan: decided 2026-12-05 — go to the device (Stage 4)**, with the T3 settings unchanged. All four criteria pass with room to spare, and the prediction made before any data matched the outcome as well as at 2Q. The systematic error of 7.5 stays below $\delta$ at the ×2 truth. It does not change what to measure on the device, only how the estimate is reported and possibly corrected.

- **The two diagnostic fits for the systematic error are deferred** (7.8): they would tell its cause, but the correction does not depend on the cause, and R6 measures the bias on the device data at no extra cost.
- **Add R6 to the device analysis:** bootstrap mean − estimate per element, compared with $s_f$ and $\delta$, and the incoherent weight per gate of the replicates against the estimate. At the rehearsal truth the shift would show as about 1.4× incoherent weight on the one-qubit gates.

**D1, bootstrap size and layout: decided 2026-12-05 — $B = 50$ on $P = 4$ workers × 2 cores.** 50 replicates on 4 workers are 13 rounds; at the measured $T_{\rm fit} = 1.64$ h that is 21 h, plus the device fit, about 23 h. Four fits at once share memory bandwidth more than the rehearsal did; the probes, run 4 at a time, suggest up to 20 % longer [Inferred], so about 27 h, inside the 48 h of the rule.

- *Caveat:* device data may need more iterations. If the device fit runs to the cap of 20 iterations ($T_{\rm fit}\approx 4.3$ h), $B = 50$ takes 56 h; the rule then gives $B = 44$ (11 rounds, 47 h). $B$ is set after the device fit, with its measured time.
- *Re-checked with freeze (7.10):* $T_{\rm fit}$ = 2.1–3.0 h with four fits at once, so 30–42 h in total; $B = 50$ holds. At the cap of 20 iterations, about 4.7 h per fit, the rule gives $B = 40$.
- *Not measured:* 8 workers × 1 core. The eigendecomposition on 1 core was only 1.4× slower than on 2 (1083 s against 11–14 min, Stage 0 and 6.8), and the fit gained nothing from 2 → 4 cores, so 1 core per fit might almost double the throughput. A one-iteration timing at the start of Stage 5 would settle it.

**Added after D3: tests A and B (7.9), truths outside the rank-4 model.** Run 2026-12-05: both pass, so the model ranks of the device fit stay 4/4/4. They also showed that the estimated state is pure in every fit (7.9), which affects how preparation and measurement errors are reported (R4); the options are listed at the end of 7.9.

**Next:** Stage 4, the run-day pin and pre-registration (script 34 `pin` mode, not yet written), the 4Q branch of the submission scripts, and script 36 for the fit and bootstrap.

### 7.8 Deferred: two diagnostic fits for the systematic error

[Proposed 2026-12-05; deferred at D3. Run 2026-12-08 (launcher step `stage3_rehearsal.sh diagnostic`, analysis script 45); results in 7.11; changes against the plan below at the end of this section.] These fits would find the *cause* of the extra one-qubit incoherent weight of 7.5. They are not needed for the device run or for its error bars, for three reasons:
- **The design and the device data do not depend on the cause.** The error stays below $\delta$ at the ×2 truth (largest 56 % of $\delta$), and all four criteria pass with it included (7.2).
- **The device bootstrap measures the bias anyway** (R6, 7.7). Replicates are simulated from the estimate and fitted with the same procedure. A shift the procedure adds, whether from the estimator or from the optimizer, shows as bootstrap mean − estimate.
- **The correction is the same for both causes.** Subtracting the bootstrap bias (7.5, last item) works for any shift that the procedure adds reproducibly.

**When to run them.** If R6 on the device data shows a bias that matters, either per element against $\delta$ or for the reported infidelity and incoherent weight per gate (R4), and we want to say *why* it is there. They also need to be run before claiming that the estimator, rather than the optimizer, overstates the incoherent noise.

**The question.** Two causes fit the observations of 7.5:
1. **Estimator bias (the hypothesis of 7.5).** Incoherent weight is a sum of squared norms of the small Kraus operators, so zero-mean noise in the estimate adds to it on average: $\mathbb E\,\hat w = w + \sum_{k\ge2}\mathbb E\lVert\delta K_k\rVert^2/d$ [Derived in 7.5]. Noise without a preferred direction adds a depolarizing-like channel, uniform over the Paulis, which matches Fig. 5b. The maximum of the likelihood itself sits at the inflated value. This agrees with the within-model scan (Fig. 5c, solid): the estimate is at a minimum of the deviance along the shift.
2. **Optimizer or start.** The fit stops at a point that is locally converged along this direction but is not the global maximum. 7.3 leaves room for this: $\Lambda/n_{\rm id} = 0.48$ against about 1 under local asymptotic normality, and at 2Q cold starts stopped 7–160 nats below the best maximum (OPTIMIZATION 7, item 1). Against it: the start has *less* decay than the truth, and the estimate goes past the truth.

**The tests.** Both use the rehearsal design (2300, 40), the same ×2 truth (noise seed 42), the perturbed-target start (seed 42) and the T3 settings: no warm start, no tight rule.

| test | what changes | prediction of the estimator-bias hypothesis | if the shift behaves differently |
|---|---|---|---|
| 1. exact probabilities | the truth's outcome probabilities in place of sampled frequencies (formally $m\to\infty$ in the data, with $m = 430$ kept in the cost) | no shift: the maximum of the likelihood is the truth, so the one-qubit incoherent weight ends at 1.0× the truth, survival shift ≈ 0 | a shift that persists without sampling noise comes from the optimizer or the start, not from the estimator |
| 2. 4× the shots | $m = 1720$, same circuits; simulation only, outside the device budget | the bias is a noise variance, so it scales as $1/m$: the survival shift falls from $2.2\times10^{-3}$ to about $0.55\times10^{-3}$, i.e. from about 3.3σ to 1.7σ on the narrowest elements, since σ halves | a shift that falls more slowly than $1/m$ points to the optimizer; a shift that does not fall at all points to a fixed systematic (start or model) |

[Derived here] The ratio in test 2: σ ∝ $m^{-1/2}$ and bias ∝ $m^{-1}$, so bias/σ ∝ $m^{-1/2}$ and falls by 2 at 4× the shots. The 3.3σ is the mean survival shift, $2.2\times10^{-3}$, divided by the predicted width of the 804 elements where the shift stands out, $\sigma^{\rm vT}\approx6.6\times10^{-4}$ (7.5); for wider elements it is fewer σ.

- **Why both.** Test 1 separates the two causes in one run. Test 2 checks the *scaling* that the hypothesis predicts, so that a bias correction can be argued from theory and not only from the bootstrap.
- **What they need.** Two options in `scripts/35_rehearsal_4q.py`: `fit --exact` (frequencies = truth probabilities) and `--shot-factor` (multiplies $m_{\rm run}$ in sampling and cost). Analysis: the incoherent weight per gate and the survival shift per gate of Figure 5 (a, b), against the two rehearsal fits.
- **Cost.** Each fit takes about 1.6–2 h on 2 cores of Baldur (7.6); both fit in one run on 4 cores. Test 2 may need more outer iterations, because the likelihood is sharper at 4× the shots.
- **What they do not settle.** The CZ–CZ exception (7.5: 0.97× and 0.85× instead of an inflation) and the shortfall of $\Lambda$ (7.3).

**Changes when preparing the run (2026-12-08).**
- **Freeze of 1 outer iteration**, as every fit since 7.10. The references are therefore `d0_T3_fz1` and `d1_T3_fz1`: one-qubit ratio 1.419 and 1.420, extra survival decay $2.12$ and $2.16\times10^{-3}$, CZ–CZ 0.97 and 0.87 (recomputed by script 45 from the fit files).
- **Test 1 needs a matched stopping point.** [Derived here, from `trust_region.convergence_criteria_from_relative_precision`.] The T3 relative rule stops when an outer iteration removes less than $10^{-3}$ of the reducible cost $R = f - f_0$. The reference fits stopped at $R\approx1.35\times10^4$ nats, i.e. at a decrease below about 13 nats per iteration. With exact probabilities $R\to0$ at the truth, so the same rule asks for ever smaller steps, and the exact fit converges further than a sampled fit would. That alone could remove a shift caused by stopping early, and "no shift" would then not separate the two causes. Test 1 therefore stores the Kraus operators after every outer iteration, and script 45 also reads the incoherent weight at the first iteration $k$ (after the freeze) with $R_{k-1}-R_k < 10^{-3}(R_{k-1}+R_{\rm sampled})$, where $R_{\rm sampled}$ is the reference fits' final reducible cost: the stop a sampled fit would have made. Test 2 needs no such correction: at the optimum $R = m\sum_c\mathrm{KL}(y_c\Vert\hat p_c)$, and $y-\hat p\propto m^{-1/2}$ makes each KL term $\propto 1/m$, so $R$ does not depend on $m$ to leading order (it is not the $\chi^2$ value either: $1.35\times10^4$ nats against $(15N-n_{\rm id})/2\approx0.86\times10^4$, the miscalibration of the $\chi^2$ reference noted in the report). The rule then stops at the same number of nats, and an optimizer shift stays at the same number of standard deviations (the $1/\sqrt m$ line of the table).
- **Outputs.** `fits/exact_T3_fz1` and `fits/d0_T3_m4x_fz1` (`.json`, `.npz` with `trajectory_kraus`); every fit JSON now holds a `systematic` block (incoherent weight per gate, extra survival decay per gate). Figure `figures/4q_diagnostic_fits.png` from script 45.

### 7.9 Tests A and B: a truth outside the rank-4 model

[Prepared 2026-12-05; not run. Code: `scripts/35_rehearsal_4q.py fit --truth gates | gates_spam`, `device_prior.product_spam_from_calibration`; launcher `playground/baldur/stage3_rehearsal.sh rank`. The truth numbers below are from a local check of the truth construction, not from fits.] The rehearsal truth had exactly the model's ranks (Kraus 4, state 4, POVM 4), so the model was correct by construction. On the device it is not. These two fits measure what a too-small model costs at four qubits.

**Why this test is needed.**
1. **VALIDITY 8 asks for it.** It calls the model rank the main four-qubit risk and asks for "one refit test at four qubits, with a truth of the model's own rank and one of higher rank" before trusting any error bar. The rehearsal was the first half.
2. **The device analysis cannot see the error.** Bootstrap replicates are simulated from the rank-4 estimate, so they never leave the model. At 2Q the deviance did not flag a rank violation either; it came out *lower* (TRANSFERABILITY 3.4, item 4).
3. **Gates: a larger share of the noise lies beyond rank 4 than at 2Q** [Derived here; first-order counting]. With independent noise on each qubit, every qubit adds up to 3 first-order Kraus directions: 12 for a one-qubit slot with three idle spectators. CZ–CZ has up to 15 directions per pair, 30 in all. A rank-4 model keeps 3, so about 3/4 of the incoherent weight of a one-qubit slot and up to 9/10 of CZ–CZ lies beyond it. At 2Q the model kept 3 of 6. The 2Q test at noise 0.3 went up to $w = 1.3\times10^{-2}$ and the design held, with 15–25 % more spread and no extra bias (TRANSFERABILITY 3.4).
4. **State and POVM: never tested.** At 1Q and 2Q their rank was full ($d$), so no test truncated them. At 4Q it is 4 out of 16. With independent readout errors $e_q$, every effect has, to first order, eigenvalues $\prod_q(1-e_q)$ and the four values $e_q\prod_{p\ne q}(1-e_p)$ (docstring of `product_spam_from_calibration`). Rank 4 drops the smallest first-order one, about $\min_q e_q$: $8\times10^{-3}$ (QB4) at ×1 and about $1.6\times10^{-2}$ at ×2, plus second-order terms. That is of the order of $\delta$.

**The two truths.** Both keep the rehearsal truth's coherent error and incoherent weight per gate, so the only change against the checkpoint-2 fits is the rank. The fit is unchanged: rank 4/4/4, perturbed-target start, T3, design (2300, 40) with $m = 430$, dataset 0 (sampling seed 1000).
- **A, gates only** (`--truth gates`). Every gate at Kraus rank 16 with `ptm_design.controlled_rank_gate_set`: the unitary part and $1-\mu_1$ of the rehearsal truth, the incoherent weight spread over 15 random Kraus operators. State and POVM are the rehearsal truth's (rank 4).
- **B, realistic** (`--truth gates_spam`). As A, plus a full-rank state and POVM from independent per-qubit preparation and readout errors at 2× the calibration (QB1, QB2, QB4, QB5; symmetric readout error). Only calibration numbers enter, no $T_1$/$T_2$ model.

| truth (local check) | rehearsal (rank 4) | A | B |
|---|---|---|---|
| ranks: Kraus, state, POVM | 4, 4, 4 | 16, 4, 4 | 16, 16, 16 |
| incoherent weight $1-\mu_1$: one-qubit mean; CZ–CZ | $4.8\times10^{-3}$; $1.42\times10^{-2}$ | same | same |
| Choi weight beyond rank 4, $w$: one-qubit mean; CZ–CZ | 0; 0 | $3.5\times10^{-3}$; $1.04\times10^{-2}$ | same as A |
| state: infidelity; weight beyond rank 4 | 0.036; 0 | same | 0.036; $1.2\times10^{-3}$ |
| POVM: infidelity; weight beyond rank 4 per effect | 0.151; 0 | same | 0.147; $2.1\times10^{-2}$ |
| eigenvalues of $E_{0000}$, largest 6 | 0.894, 0.058, 0.031, 0.020, 0, 0 | same | 0.853, 0.077, 0.031, 0.018, **0.014**, 0.003 |
| $D$(truth) on dataset 0; $15N$ | 35 336; 34 500 | 35 566 | 35 833 |

- The share of the one-qubit incoherent weight beyond rank 4 is 0.73, near the 3/4 of the first-order count above. CZ–CZ's $1.04\times10^{-2}$ is close to the largest $w$ of the 2Q test.
- The gauge-fixed PTM elements of the rank-16 gates differ from the rehearsal truth's by at most $2.8\times10^{-3}$. The comparison is against each test's own truth.
- The script also records the deviance of the truth cut to the model ranks, without refitting, as a measure of how far outside the model the truth lies. For B it is infinite: the cut state and effects give probability 0 to outcomes that occur. So only the fit itself tells how much of the violation the model absorbs.

**What is compared**, against the two checkpoint-2 fits (7.2, 7.4):
- elements within $\delta$; coverage of $\pm1.96\sigma^{\rm vT}$ (design prior); median $|{\rm error}|/\sigma^{\rm vT}$ ÷ 0.674; worst error. The widths of the rank-4 rehearsal truth are recorded as the in-model reference; widths at a truth outside the model are not defined.
- $D$(estimate) and $\Lambda$ against the rehearsal. At 2Q a rank violation *raised* $\Lambda$ (1.26 against 0.97 $n_{\rm id}$).
- The incoherent weight per gate of the estimate (7.5) against the truth's $1-\mu_1$.
- In B, the gauge-invariant state and effect eigenvalues of the estimate against the truth, and the deviance excess per sequence length (VALIDITY 7.2.4).

**Reading.**
- **Both pass** (≥ 95 % within $\delta$, coverage of $\pm1.96\sigma^{\rm vT}$ not far below the rehearsal's 97 %; the 2Q rank-16 truth lowered the coverage of the LAN interval from 95–97 % to 92–93 %): the device error bars hold with the rank-4 model as planned, up to the extra spread that the 1.5× margin is meant to cover.
- **A passes, B fails:** the cost comes from the state and POVM rank. The cheap fix is to fit the device data with state and POVM rank 5, adding $2\cdot16\cdot5-25-1-111 = 23$ (state) and $1904-1536 = 368$ (POVM) parameters [Derived here, with the counting of VALIDITY 8: $2\cdot16\cdot16\,r - 256 - 16r^2$ for the POVM]. That is well inside what $N = 2300$ identifies. It would need a refit of B at rank 5 to confirm, which the same script can do once the model ranks are an option.
- **A fails:** the gate rank is too small for a four-qubit layer. This is a larger change (the Kraus rank sets $n_{\rm id}$), to discuss before Stage 5.

**Cost.** One fit time each, about 1.6–2 h on 2 cores of Baldur (7.6); A and B run together on 4 cores. The full-rank truth costs nothing extra: its gauge fixing took 15 s locally. A one-iteration smoke test on a design of 200 circuits ran both modes end to end.

#### Results (2026-12-06)

[Numerical: Baldur, 2026-12-05 (fits of 1.60 h and 1.65 h, 2 cores each, 9 outer iterations, stopped on the tolerance); notebook [`../rehearsal_4q.ipynb`](../rehearsal_4q.ipynb) Figures 7–8 and the tables below them; the per-length deviances, the outcome probabilities of the shortest circuits and the first-order slope check are scripts on the same files, numbers quoted here.]

| | fit d0, rank-4 truth | fit d1, rank-4 truth | A: gates rank 16 | B: gates, state, POVM full rank |
|---|---|---|---|---|
| elements within $\delta$ | 100 % | 100 % | 100 % | 100 % |
| coverage of $\pm1.96\sigma^{\rm vT}$ (design prior) | 97.2 % | 96.9 % | 97.1 % | **95.6 %** |
| median $\lvert e\rvert/\sigma$ ÷ 0.674; rms $\lvert e\rvert/\sigma$ | 0.835; 0.883 | 0.833; 0.888 | 0.814; 0.873 | 0.852; **0.947** |
| elements beyond 3σ | 1688 | 2216 | 1941 | **3270** |
| worst $\lvert e\rvert$ | $6.8\times10^{-3}$ | $7.6\times10^{-3}$ | $6.3\times10^{-3}$ | $7.9\times10^{-3}$ |
| $\Lambda/n_{\rm id}$; $D$(estimate) | 0.478; 27 032 | 0.469; 26 913 | 0.496; 26 946 | 0.494; 27 242 |
| shared error with fit d1, $\sqrt{\operatorname{mean}(e\,e_{\rm d1})}$ | $3.3\times10^{-4}$ | — | $2.1\times10^{-4}$ | $3.0\times10^{-4}$ |
| incoherent weight estimate/truth: one-qubit mean; CZ–CZ | 1.41; 0.97 | 1.43; 0.85 | 1.45; 0.92 | 1.51; 1.04 |

![Tests A and B](figures/4q_rehearsal_rank_tests.png)

*(a) Share of elements with $|{\rm error}|>t$ for the four fits, against the vT prediction of the design prior (dashed). (b) rms error per gate over the rms predicted width. (c) Incoherent weight $1-\mu_1$ of the estimate over the truth's, per gate.*

**Test A (gates of Kraus rank 16): no measurable cost.**
- Every row of the table is within the spread of the two rank-4 fits. Per gate, the errors are 0.89–1.01× the predicted width, as for the rank-4 fits (0.87–1.03×; Fig. 7b).
- The fit absorbs the gate weight beyond rank 4 ($3.5\times10^{-3}$ per one-qubit gate, $1.04\times10^{-2}$ for CZ–CZ) completely, as at 2Q (TRANSFERABILITY 3.3–3.4).
- The systematic error of 7.5 is still there and unchanged: incoherent weight 1.45× on the one-qubit gates; part shared with the independent fit d1, $2.1\times10^{-4}$. So it does not come from the model being exact, and it is not amplified by a rank violation. This matches 2Q, where "the systematic error is the same with and without violation" (TRANSFERABILITY 3.4, item 2).

**Test B (also a full-rank state and POVM): a modest cost, inside the margin.**
- The errors of the one-qubit gates widen by about 7 %: rms 0.947σ instead of 0.873–0.888σ; per gate 1.00–1.11× instead of 0.87–1.03× (Fig. 7b). CZ–CZ is not affected (0.92×).
- Coverage of the 95 % interval drops to 95.6 %, and the elements beyond 3σ double from the rehearsal's level (3270 against 1688–2216). The tail of Fig. 7a stays on the prediction up to $5\times10^{-3}$ and ends at $7.9\times10^{-3}$, 79 % of $\delta$.
- With one dataset this is spread plus bias together. At 2Q the rank violation added spread (+15–25 %), not bias; here the shared part with fit d1 ($3.0\times10^{-4}$) is the rehearsal's, so the procedure's own systematic error is unchanged.
- **The measurement absorbs its missing rank.** The effect $E_{0000}$ of the truth has eigenvalues 0.853, 0.077, 0.031, 0.018, **0.014**, 0.003; the rank-4 estimate has 0.845, 0.085, 0.040, 0.027. The dropped $1.7\times10^{-2}$ went into the three kept small eigenvalues (Fig. 8c). The confusion matrix $\langle i|E_o|i\rangle$ is off by $2.6\times10^{-3}$ rms (rank-4 fits: $2.2$–$2.3\times10^{-3}$).
- **Where the data see it:** only in the empty circuit. Its 16 predicted outcome probabilities are 2.0 standard deviations from the truth's (rms; rank-4 fits 0.35). Already at length 1–2 the estimate predicts the truth's probabilities as well as the rank-4 fits do (0.34–0.38 sd rms). One circuit of 2300 does not show in the total.
- **The deviance does not flag it.** $D$(estimate) of B is 210–330 above the rank-4 fits, against a spread of about $\sqrt{2(15N-n_{\rm id})}\approx185$ for one dataset [Derived here: the $\chi^2$ standard deviation]. Per sequence length, the deviance at the estimate shows no growth with depth in any of the four fits (notebook script output). $\Lambda/n_{\rm id}$ rises slightly with a rank violation (0.49–0.50 against 0.47–0.48), the direction seen at 2Q (TRANSFERABILITY 3.4, item 4).

**Reading against the criteria set before the run:** both pass. The device error bars hold with the rank-4/4/4 model, and the extra spread from a full-rank state and measurement, about 7 %, is well inside the 1.5× margin. Fitting the device with state and POVM rank 5 is therefore not needed for $\delta$. It would matter only for reporting the measurement itself, and see the state below.

#### The estimated state is pure in every fit

![The estimated state](figures/4q_rehearsal_state.png)

*(a) The three small eigenvalues of the state: truth (rank-4 truth with its LAN widths at $m_{\rm run}$ from the Fisher evaluation; grey diamonds: the product state of test B) and the four estimates, all at zero. (b) Deviance when the estimated state is mixed with the most favourable orthogonal state, $\rho_t=(1-t)\rho+t|v\rangle\langle v|$, gates and POVM fixed. (c) Eigenvalues of $E_{0000}$, truth and estimate, rehearsal (fit d0) and test B.*

This holds for the checkpoint-2 fits too; the state was not part of the checkpoint-2 report.

- **What is seen.** In all four fits the state's eigenvalues 2–4 are $10^{-20}$–$10^{-18}$, i.e. zero; the start had $1.1\times10^{-3}$, $6\times10^{-4}$, $4\times10^{-4}$. The truth has $1.31$, $0.87$, $0.46\times10^{-2}$ (B: $1.75$, $1.29$, $0.44\times10^{-2}$). The Fisher evaluation at the truth resolves them at 8.8, 5.6 and 2.9σ (σ = $1.5$–$1.6\times10^{-3}$ at $m_{\rm run}$; design report: "state and effect rates at 1.2–21σ"). So an estimate at zero is 3–9σ from where the theory says it should be. By VALIDITY 4.4, a maximum-likelihood estimate of a rate resolved at $u$ standard deviations is zero with probability $\Phi(-u)$: $7\times10^{-19}$, $1\times10^{-8}$ and $2\times10^{-3}$ for $u$ = 8.8, 5.6 and 2.9 [Derived here from VALIDITY 4.4, item 1]. All three at zero in four fits out of four is therefore not a property of the maximum-likelihood estimator; it points to the optimizer.
- **It does not change the predictions.** The estimate's outcome probabilities match the truth's to 0.29–0.44 standard deviations rms at every length checked (0, 1, 2, 40), as close as the sampling allows. The state's impurity has moved into the measurement: in the rank-4 fits the small eigenvalues of $E_{0000}$ are 0.058, 0.037, 0.024 against the truth's 0.058, 0.031, 0.020. The state infidelity $1-\langle0000|\rho|0000\rangle$ comes out 0.010 (truth 0.036), and 0.0004 in B. This is why the gate elements and all four criteria are unaffected.
- **The estimate is not a maximum along the state** [Derived here]. Mixing in a state $|v\rangle$ orthogonal to the estimate stays inside the model. The deviance is linear in $\rho$ through $p$, so $dD/dt|_{t=0} = \operatorname{tr}(G(|v\rangle\langle v|-\rho))$ with $G = \partial D/\partial\rho$. For the most favourable $v$ the slope is −7400 to −11 000 in all four fits, checked by finite differences to 0.05 %. At a maximum on the boundary of the model it would have to be ≥ 0.
  - The gain is small, because the curvature is large: the best mixing is $t\approx0.001$–$0.0015$ and gains 4–7 deviance units (Fig. 8b). Mixing in the truth's $1.3\times10^{-2}$, with the estimate's measurement fixed, costs hundreds of units. The estimated measurement is tuned to a pure state.
  - Whether a *joint* move of state and measurement towards the truth gains more is not tested. The Fisher resolution of the state's rates suggests a gain of the order of the squared distances, $8.8^2+5.6^2+2.9^2\approx117$ units [Inferred, under local asymptotic normality], about 1 % of the shortfall of $\Lambda$ in 7.3.
- **Mechanism: an optimizer trap, now understood** (2026-12-06, [STATE_COLLAPSE.md](STATE_COLLAPSE.md)). It is not specific to 4Q: cold fits at 1Q and 2Q, and the February 2026 4Q device fit, show it too. The POVM block runs first and, while the gates are still far off, absorbs the whole preparation-and-measurement error; the state block that follows then finds a large positive slope toward a pure state, and a Newton step in the root $B$ puts the small eigenvalues at zero within one block. With the block order reversed, the POVM collapses instead (STATE_COLLAPSE 3.3). At a rank-deficient $B$ the gradient and Hessian-vector products keep the kernel of $B$, so no later step can restore the rank, even when the slope turns negative (STATE_COLLAPSE 3). The earlier reading here, the positivity fold of VALIDITY 4.4, was half of it: the fold makes zero a stationary point, the invariant set makes it a trap.

**Consequences.**
- For the device: the gate elements and their error bars are not affected, at least to the extent that the four fits here are representative.
- Widths evaluated at the device estimate (R2, R3) meet a collapsed state: at an amplitude of zero the Fisher information drops that direction (VALIDITY 4.4, P1). The evaluation point has to be the estimate with a small perturbation of the state, as VALIDITY recommends.
- The device fit's state and measurement cannot be reported separately (R4) as they stand. The state infidelity would be underestimated about 3.6×, and the readout error overestimated correspondingly. What can be reported is gauge- and split-independent: the outcome probabilities of the empty circuit, or the combined preparation-and-measurement error.

**Open, to decide** (revised 2026-12-06). The options listed here first (accept; one fit from a mixed state; a slope check after every fit) are superseded by STATE_COLLAPSE.md: a start from a mixed state does not help (STATE_COLLAPSE 4), and two remedies reach the best maximum at 2Q (STATE_COLLAPSE 6): holding both SPAM operators fixed for the first outer iterations ("freeze"), which avoids the collapse and also works at the T3 settings, and injecting the missing directions once the slope turns negative ("restore"). The decisions, including a 4Q check of freeze on Baldur before the device fit, are listed in STATE_COLLAPSE 7.

**What the trap means for this checkpoint** (2026-12-06, STATE_COLLAPSE 6.6–7).
- The design scan (checkpoint 1) is not affected: it uses no fit.
- All the numbers of checkpoint 2 and of tests A and B come from fits with the trap.
- At 2Q, the trap leaves the error statistics of the gate elements unchanged, so criteria 3–4 are expected to hold.
- These must be re-measured with freeze, by re-running d0, d1, A and B:
  - $\Lambda$ and the iteration count;
  - the fit time behind D1;
  - the one-qubit systematic error of 7.5;
  - test B's widening;
  - the state.
- Freeze with $k = 1$ is the default of `device_fit.fit` since 2026-12-07. The re-run is prepared: `playground/baldur/stage3_rehearsal.sh freeze` (outputs with the suffix `_fz1`).
- SPAM-only iterations after the stop do not fix the state-measurement split (STATE_COLLAPSE 6.7). For R4, see STATE_COLLAPSE 7, item 2.
- The split is weakly determined in any GST: moving depolarizing noise between state and measurement is a gauge freedom for unital gates, the "SPAM gauge group" of Nielsen et al. (2021). It changes the gate PTM elements by at most about 0.05σ, and the entanglement infidelity not at all (STATE_COLLAPSE 6.8).
- **Done 2026-12-07: the re-run is analysed in 7.10.**

### 7.10 The four fits again, with freeze

[Numerical: Baldur, 2026-12-07 from 02:01, scripts of commit 21e564e, `playground/baldur/stage3_rehearsal.sh freeze`: the four fits at the same time, 2 cores each (cores 0–1 d0, 2–3 d1, 4–5 A, 6–7 B; logs `logs/*_fz1.log`); outputs `data/rehearsal_4q/2026-12-03_provisional/fits/*_fz1.{json,npz}`; figures and tables from [`../rehearsal_4q_freeze.ipynb`](../rehearsal_4q_freeze.ipynb), read-only.] Each fit uses the same dataset, start (perturbed target, seed 42), T3 rule and design as its twin in 7.2 and 7.9. The only change is freeze with $k = 1$: in the first outer iteration the POVM and state blocks return their input and the stopping rules are suspended, so only the gates are fitted (`device_fit.fit(freeze_outer=1)`, STATE_COLLAPSE 6.5). Every comparison below is paired: the same data fitted without and with freeze.

#### Answers in brief

- **Freeze removes the trap at 4Q.**
  - Every fit ends with a mixed state, of rank 3 or 4.
  - No mixing that the rank-4 model allows lowers the deviance: the most negative slope is 0 to −4, against −7400 to −11 000 without freeze.
  - One frozen iteration is enough.
- **Nothing on the gate elements changes.**
  - All four criteria, coverage, tails, the shared error with d1, and test B's 7 % widening come out within the paired differences of a few tenths of a percent.
  - Freeze moves single elements by a median of 0.13–0.16σ.
  - **The one-qubit systematic error of 7.5 remains: 1.42–1.48×.** So the trap does not cause it.
- **The deviance gain is small:** 15–36 units, 0.1–0.2 % of $n_{\rm id}$. $\Lambda/n_{\rm id}$ stays at 0.47–0.50. The trap is not the shortfall of 7.3.
- **The SPAM split is still not the truth's, and now errs to the clean side on both sides.**
  - The state's λ₂ and λ₃ are 3.8–4.2σ below the truth's, and λ₄ is zero (2.9σ).
  - The POVM readout error is 7–10 % below the truth's.
  - The empty-circuit probabilities, which do not depend on the split, are as good as without freeze.
- **The cost of a fit rises:** 10–14 outer iterations (instead of 9) of up to about 14.5 min (instead of about 11), so 2.1–3.0 h.
  - The extra time per iteration is in the state block, which takes 4.4–5.0 min for a mixed state against 1.2–1.6 min for a pure one.
  - D1 still holds: $B = 50$ on 4 workers × 2 cores takes 28–39 h, plus the device fit.

#### The criteria, paired

| | d0 | | d1 | | A: gates rank 16 | | B: also state, POVM full rank | |
|---|---|---|---|---|---|---|---|---|
| | no freeze | **freeze** | no freeze | **freeze** | no freeze | **freeze** | no freeze | **freeze** |
| outer iterations (all stopped on the tolerance) | 9 | 11 | 9 | 10 | 9 | 11 | 9 | 14 |
| fit time | 1.64 h | 2.33 h | 1.94 h | 2.13 h | 1.60 h | 2.36 h | 1.64 h | 2.98 h |
| $D$(estimate) | 27 031.6 | 27 016.5 | 26 912.8 | 26 876.7 | 26 946.1 | 26 930.9 | 27 242.1 | 27 205.8 |
| $\Lambda/n_{\rm id}$ | 0.478 | 0.479 | 0.469 | 0.471 | 0.496 | 0.497 | 0.494 | 0.497 |
| within $\delta$ | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| coverage of $\pm1.96\sigma^{\rm vT}$ | 97.20 % | 97.22 % | 96.93 % | 96.91 % | 97.07 % | 97.15 % | 95.60 % | 95.72 % |
| median $\lvert e\rvert/\sigma$ ÷ 0.674 | 0.835 | 0.837 | 0.833 | 0.825 | 0.814 | 0.805 | 0.852 | 0.840 |
| rms $\lvert e\rvert/\sigma$ | 0.883 | 0.884 | 0.888 | 0.885 | 0.873 | 0.865 | 0.947 | 0.936 |
| elements beyond 3σ | 1688 | 1795 | 2216 | 2042 | 1941 | 1830 | 3270 | 3067 |
| worst $\lvert e\rvert$ ($10^{-3}$) | 6.81 | 7.14 | 7.65 | 7.42 | 6.33 | 6.07 | 7.85 | 7.89 |
| shared error with d1 of the same variant ($10^{-4}$) | 3.32 | 3.39 | — | — | 2.09 | 2.23 | 3.04 | 2.89 |
| incoherent weight estimate/truth: one-qubit mean; CZ–CZ | 1.41; 0.97 | 1.42; 0.97 | 1.43; 0.85 | 1.42; 0.87 | 1.45; 0.92 | 1.43; 0.92 | 1.51; 1.04 | 1.48; 1.02 |

$\sigma$: the vT width of the design prior, the pre-registered prediction. Peak memory 5.7 GB in every fit.

#### Convergence

![Convergence with and without freeze](figures/4q_freeze_convergence.png)

*$D$(estimate) − $D$(truth) at the end of every block against the outer iteration; dashed: without freeze, solid: with freeze; grey band: the frozen iteration (only the Kraus block runs). Dotted: $-n_{\rm id}$.*

- **The first, gate-only block climbs 87 % of the deviance of the whole fit** (B: 92 %): from $3.59\times10^5$ above the truth to $3.8\times10^4$ (B: from $2.44\times10^5$ to $1.3\times10^4$). At 2Q it was 98 % (STATE_COLLAPSE 6.5, item 6). [Derived from the trajectory table of the notebook: (start − after the first block)/(start − end).]
- **Freeze lags, then ends lower.** After outer iteration 2 the freeze fits are still $2.0$–$2.3\times10^3$ above the truth (d0, A), while the fits without freeze are already about $4\times10^3$ below it. At equal iteration counts they stay behind throughout. They pass their twin's final deviance at iteration 9 (d1), 11 (d0, A) and 13 (B), stop one iteration later or at once, and end 15–36 units lower.
- **The gain is too small to explain the shortfall of $\Lambda$** (7.3, $0.52\,n_{\rm id}\approx9000$ units). This agrees with the estimate in 7.9, at most about 117 units from the state.

#### The state, and the split between state and measurement

![The state with and without freeze](figures/4q_freeze_state.png)

*(a) The state's small eigenvalues: truth (grey), without freeze (open, all zero), with freeze (filled). (b) Deviance when the state is mixed with the best vector $v$ the rank-4 model allows, $\rho_t = (1-t)\rho + t|v\rangle\langle v|$, gates and POVM fixed. (c) State impurity $1-\lambda_1$ against the POVM readout error (sum of the small eigenvalues of the 16 effects); arrows from the fit without freeze to the fit with freeze.*

| | truth | d0 | d1 | A | truth B | B |
|---|---|---|---|---|---|---|
| state λ₂, λ₃, λ₄ ($10^{-3}$), freeze | 13.1, 8.7, 4.6 | 6.9, 2.1, 0 | 7.4, 2.6, 0.05 | 7.3, 2.1, 0 | 17.5, 12.9, 4.4 | 13.3, 9.8, 1.2 |
| distance below the truth in LAN widths (σ = 1.49, 1.56, 1.61 ×10⁻³) | | 4.1, 4.2, 2.9 | 3.8, 3.9, 2.8 | 3.9, 4.2, 2.9 | | |
| most negative allowed slope: no freeze; freeze | | −8535; −0.1 | −11 014; −4.4 | −8453; −0.0 | | −7396; −1.1 |
| POVM readout error: no freeze; freeze | 1.738 | 1.751; 1.606 | 1.727; 1.565 | 1.730; 1.596 | 2.354 | 2.313; 2.049 |
| empty circuit, largest $\lvert p - p_{\rm truth}\rvert$: no freeze; freeze | | 0.0085; 0.0088 | 0.0108; 0.0110 | 0.0119; 0.0110 | | 0.0202; 0.0180 |

"Allowed": any $v$ if the state has rank below 4 (eigenvalues above $10^{-8}$), a $v$ in its support if it has rank 4; the mixture then stays in the model. LAN widths: at the truth and $m_{\rm run}$, from the Fisher evaluation of 7.2. The state eigenvalues are invariant under the unitary gauge, the only gauge the fit and the gauge fixing use, so they can be compared with the truth's without gauge fixing.

- **The trap is gone.** Without freeze the state is pure, and mixing lowers $D$ by 4–7 units at $t\approx0.001$ (Fig. b, dashed). With freeze, the best allowed slope is 0 to −4. Along $t$ the deviance only rises (Fig. b, solid), so the state is at its maximum for the gates and POVM of the fit.
  - In d0 and A, λ₄ is $3$–$6\times10^{-10}$: the state sits on the boundary of the model. The slope of −0.1 shows that the data do not ask for more weight there, so nothing is lost.
- **The split is still off, and both SPAM operators are too clean.**
  - λ₂ and λ₃ are about half and a quarter of the truth's: 3.8–4.2 LAN widths too low in all three rank-4 fits.
  - The readout error is also 7–10 % below the truth's.
  - Freeze moved the split in the direction of the depolarizing gauge move of STATE_COLLAPSE 6.8: more impurity in the state, less in the measurement (Fig. c). But it moved past the truth's readout error before reaching the truth's state.
  - Three fits sharing the same offset make it systematic, not sampling.
- **Two readings, not separated by these fits.** [Inferred]
  - (i) **T3 stops before the split settles.** At 2Q with freeze, the readout error at the T3 stop is 25 % below its value at the maximum and is still moving (STATE_COLLAPSE 6.6–6.7). The 4Q fits stop after 10–14 iterations; at 2Q the split needed 19–35.
  - (ii) **A bias of the estimator along a weakly determined direction.**
  - A tight-rule fit of d0 would tell them apart: about 60 iterations × 14.5 min ≈ 14 h on 2 cores of Baldur.
- **The quantities that do not depend on the split are unaffected.** The predicted probabilities of the empty circuit are as close to the truth's with freeze as without (table, last row).

#### The gate elements

![Gate elements with and without freeze](figures/4q_freeze_gates.png)

*(a) Share of elements with $|e|>t$: freeze (solid), no freeze (dashed), prediction (vT, design prior). (b) $|e_{\rm freeze}-e_{\rm no\,freeze}|/\sigma^{\rm vT}$, how far freeze moved each element. (c) Incoherent weight $1-\mu_1$ per gate, estimate over truth.*

- **Freeze moves the elements, but not their statistics.**
  - Median distance between the two estimates: 0.13–0.16σ. 99th percentile 0.75–0.90σ; largest 1.7–2.3σ; 0.14–0.56 % of the elements move by more than 1σ.
  - CZ–CZ moves a little more than the one-qubit gates (median 0.19–0.25σ against 0.13–0.15σ).
  - This is the size seen at 2Q between the T3 stop and the best maximum (median 0.13σ, 99th percentile 0.83σ, STATE_COLLAPSE 6.6, item 2). Coverage, tails and the shared error with d1 stay within a few tenths of a percent (table).
- **The one-qubit systematic error of 7.5 is not a product of the trap.**
  - Incoherent weight on the one-qubit gates: 1.42, 1.42, 1.43 and 1.48× with freeze, against 1.41, 1.43, 1.45 and 1.51× without.
  - The per-gate pattern is the same (Fig. c): Rx QB4 1.13× and Ry QB5 1.73× in d0 in both variants.
  - So the explanation of 7.5 (the bias of a squared norm) and the deferred diagnostics of 7.8 stand as they were.
- **Test B's widening stays:** rms 0.936σ against 0.865–0.885σ for the other three fits with freeze.

#### Time, and the bootstrap budget D1

![Time per iteration](figures/4q_freeze_timing.png)

*Wall time per outer iteration. Without freeze: two fits at a time (d0 on 2 cores, d1 on 4; A and B on 2 each). With freeze: four at a time on 2 cores each, the layout D1 chose for the bootstrap.*

| min per block, mean of the fitted blocks | POVM | Kraus | state | per outer iteration, after the first |
|---|---|---|---|---|
| d0 without freeze (2 at a time) | 1.2 | 7.8 | 1.8 | 10.7 |
| d0 with freeze (4 at a time) | 1.0 | 7.8 | 3.9 | 13.6 |
| B with freeze (4 at a time) | 1.2 | 7.8 | 3.8 | 13.5 |

- **The state block takes about 3× longer for a mixed state.** From iteration 4 on (B: from iteration 6), it takes 4.4–5.0 min, against 1.2–1.6 min for the collapsed state of the fits without freeze in the same iterations. The record does not count inner trust-region steps, so the cause is not established. [Inferred] A collapsed state leaves fewer directions to optimize.
- **Four fits at once cost little.** In the later iterations the Kraus block takes 8.6 min, against 8.0 min with two fits at a time: 7 %, inside the 20 % assumed in 7.7. After the other three fits finished, B's iterations dropped from 14.3–14.7 to 13.7 min.
- **D1 still holds: $B = 50$ on 4 workers × 2 cores.**
  - 13 rounds of 2.1–3.0 h take 28–39 h, plus the device fit (2–3 h): 30–42 h, inside the 48 h of the rule.
  - If the device fit runs to the cap of 20 iterations: 3.7 + 19 × 14.5 min ≈ 4.7 h per fit. That leaves 10 rounds in 48 h, so $B = 40$ instead of the 44 of 7.7's caveat.
  - $B$ is still set after the device fit, from its measured time.

#### What this changes

- **D3 stands.** The device fit uses `device_fit.fit` with freeze $k = 1$ (the default) and the T3 rule unchanged.
- **D1 stands** as above.
- **R4.** As before, report the split-independent SPAM quantities: the outcome probabilities of the empty circuit, or the combined SPAM error. A separate state and readout error at T3 would be off by about 4σ in the state, in the direction of a too clean state. Options for separate values are in STATE_COLLAPSE 7, item 2.
- **R6** (bias of the one-qubit incoherent weight) stays in the device analysis, with the same motivation as before.

**Next:** Stage 4 (unchanged from 7.7). Decide on the tight-rule fit of d0 (14 h, Baldur) only if separate state and measurement errors are wanted for the device report.

### 7.11 Results of the two diagnostic fits (2026-12-08)

[Numerical: Baldur, 2026-12-08, commit 01abf37, `stage3_rehearsal.sh diagnostic`, 2 cores each: test 1 4.42 h (cap of 20 iterations), test 2 3.19 h (15 iterations, relative rule); notebook [`../diagnostic_fits_4q.ipynb`](../diagnostic_fits_4q.ipynb), figures `4q_diagnostic_*`.] The design of the tests is in 7.8. The references are `d0_T3_fz1` and `d1_T3_fz1` (7.10).

**Answers in brief.**
1. **Not the optimizer.** Without sampling noise the one-qubit incoherent weight ends at 1.01× the truth's, and is at 1.05× at the iteration where a sampled fit would have stopped (iteration 10, the matched stop of 7.8). The optimizer leaves 11 % of the 0.42 excess.
2. **Not the squared-norm bias of 7.5.** At 4× the shots the excess falls to $0.56\pm0.05$ of its value, i.e. as $m^{-0.42\pm0.07}$: consistent with $1/\sqrt m$ (1.1 standard deviations away), not with $1/m$ (6 standard deviations away).
3. **What it is, empirically: about $2\sigma$ per one-qubit gate**, with $\sigma$ the LAN width of the small Choi eigenvalues at the truth, the same at both shot levels.
4. **No design within the $10^6$-shot budget removes it** (Figure 5 below). It has to be corrected by the bootstrap (R6) and stated in the report.

![Test 1](figures/4q_diagnostic_test1.png)

*Figure 1. (a) Mean one-qubit incoherent weight over the truth's after every outer iteration. (b) Decrease of the reducible cost $R$ per outer iteration against the stopping thresholds; the exact fit's own threshold falls with $R$, so it runs to the cap.*

- **Both diagnostic fits follow the same path for two iterations** (1.66, then about 1.8), then part. The exact fit falls towards 1 (1.048 at the matched stop, 1.011 at the cap).
- **The fit at 4× the shots levels off at 1.23** over its last five iterations (1.24 → 1.232), while the exact fit is still falling at the same iterations (1.06 → 1.02). The plateau is a stationary point of the sampled likelihood, in line with the scan of 7.5 (Fig. 5c).
- **A tighter stopping rule would not help.** At the cap the exact fit's errors are 0.1–0.2σ (median $|e| = 1.2\times10^{-4}$, worst $1.3\times10^{-3}$).

![Test 2](figures/4q_diagnostic_test2.png)

*Figure 2. (a) Excess incoherent weight per gate at $m = 430$ (two datasets) and $m = 1720$, with the $m = 430$ mean scaled by 1/2 and 1/4. (b) The one-qubit mean on logarithmic axes, one standard deviation error bars.*

| | $m = 430$ (d0, d1) | $m = 1720$ | ratio | exponent $\alpha$ (shift $\propto m^{-\alpha}$) |
|---|---|---|---|---|
| one-qubit excess incoherent weight, mean per gate | $2.00\times10^{-3}$ | $1.12\times10^{-3}$ | $0.56\pm0.05$ | $0.42\pm0.07$ |
| one-qubit extra survival decay, mean per gate | $2.14\times10^{-3}$ | $1.16\times10^{-3}$ | 0.54 | 0.44 |
| excess without the optimizer part of test 1 | $1.78\times10^{-3}$ | $1.00\times10^{-3}$ | 0.56 | 0.41 |

- **How the uncertainty was estimated** [Inferred]: the spread of one dataset comes from the two at $m = 430$ ($\overline{(e_{\rm d0}-e_{\rm d1})^2}/2$ per gate). This assumes independent gates and a spread that scales as $1/\sqrt m$; only one dataset exists at $m = 1720$.
- **The hypothesis of 7.5 is refuted in its $1/m$ form.** The derivation there assumed zero-mean noise in the Kraus operators. A maximum-likelihood estimate need not have that.

![In units of the predicted width](figures/4q_diagnostic_sigma_units.png)

*Figure 3. (a) Every small Choi eigenvalue $\mu_2,\mu_3,\mu_4$ of every one-qubit gate: estimate minus truth in units of its LAN width $\sigma$ against its resolution $u = \mu/\sigma$. Black: the bias of a lone rate at its boundary, $\sigma[\phi(u)-u\Phi(-u)]$ (the estimate $\max(X,0)$ of $X\sim\mathcal N(r,\sigma^2)$, report appendix "Why LAN overstates the error of unresolved rates"). (b) The sum per gate, one-qubit gates and CZ–CZ.*

| mean excess in units of $\sigma$ | $\mu_2$ | $\mu_3$ | $\mu_4$ | sum | mean $u$ |
|---|---|---|---|---|---|
| one-qubit, $m = 430$, d0 / d1 | 0.97 / 1.12 | 0.69 / 0.58 | 0.28 / 0.27 | 1.94 / 1.96 | 1.57 |
| one-qubit, $m = 1720$ | 1.08 | 0.75 | 0.36 | 2.18 | 3.14 |
| CZ–CZ, $m = 430$, d0 / d1 | 0.01 / −0.55 | −0.41 / −0.67 | −0.07 / −0.53 | −0.47 / −1.75 | 4.58 |
| CZ–CZ, $m = 1720$ | −1.74 | −1.02 | −0.37 | −3.13 | 9.17 |

- **About $2\sigma$ of incoherent weight per one-qubit gate, independent of the resolution between $u\approx1.5$ and 3.**
  - The split $1.0 : 0.7 : 0.3$ partly reflects sorting: the three small eigenvalues lie within about $1\sigma$ of each other. Their sum does not depend on the sorting.
  - A lone rate at its boundary gives 10 to 2000 times less ($0.03\sigma$ at $u = 1.5$, $0.0004\sigma$ at $u = 3$), and its bias falls steeply with $u$; the data do not fall.
- **An empirical rule.** $\Delta w/w \approx \sum_k b_k\sigma_k/\sum_k\mu_k\approx(2/3)/\bar u$, with $b = (1.05, 0.67, 0.30)$ pooled over the three sampled fits.
  - It predicts 1.433× and 1.216×; the fits gave 1.42× and 1.23×.
  - It is established only for the one-qubit gates at $\bar u\in[1.5, 3]$.
- **Mechanism: open** [Inferred, not tested]. It is not the boundary of one small rate. A candidate is an effect of the rank-4, completely positive model as a whole:
  - the fit can turn the small Kraus operators towards directions outside the truth's support, to absorb sampling noise there;
  - positivity lets it absorb only the part that adds weight;
  - when the small eigenvalues are not well above the noise, this is not a small perturbation, and its size scales with the noise amplitude, $\propto1/\sqrt m$.
- **CZ–CZ, resolved at $u\approx4.6$–9, is not inflated but deflated.** The deficit is −0.4 to −1.8$\times10^{-3}$ in the three sampled fits and 0 with exact data. Its scaling cannot be read from one dataset at $m = 1720$. Still open, as in 7.5.
- **$\Lambda/n_{\rm id}$ rises from 0.47–0.48 to 0.62 at 4× the shots,** towards the value of about 1 of local asymptotic normality. The shortfall of 7.3 shrinks with the resolution.

![Error bars](figures/4q_diagnostic_error_bars.png)

*Figure 4. Errors over the pre-registered van Trees width: all other elements (grey) and the one-qubit survival entries, decay-signed (coloured). At $m = 1720$ the width is the one at $m = 430$ divided by 2, a lower bound of the van Trees width there (its prior term does not scale with $m$).*

| coverage of $\pm1.96\sigma^{\rm vT}$ | d0 | d1 | 4× shots | exact |
|---|---|---|---|---|
| one-qubit survival entries (2040) | 23.6 % | 5.5 % | 8.9 % | 100 % |
| CZ–CZ survival entries (255) | 96.9 % | 60.0 % | 12.5 % | 100 % |
| all other elements (585 225) | 97.5 % | 97.2 % | 91.9 % (lower bound) | 100 % |
| mean decay-signed $z$, one-qubit survival entries | 3.25 | 3.32 | 3.56 | 0.08 |

- **Every element is within δ in every fit** (worst $7.4\times10^{-3}$). The pre-registered error bars do not hold on the one-qubit survival entries: they are shifted by 3.3–3.6σ, and the shift does not shrink in units of σ with more shots.
- **The same holds for everything derived from them on the device:** one-qubit incoherent weight and infidelity, unless corrected.

![Design](figures/4q_diagnostic_design.png)

*Figure 5. (a) Mean resolution $\bar u$ of the one-qubit small eigenvalues for every design evaluated in Stage 2, at its full-budget shots per circuit, for the priors ×1, ×2, ×4; shaded: the range where the rule is established. (b) The one-qubit ratio the rule predicts (hollow: extrapolated), with the two observed values.*

- **The calibrated device level (×1) sits below the tested range.** At the chosen design (2300, 40) it has $\bar u\approx1.0$; the rule, extrapolated, predicts 1.65×.
- **Within the fixed total of $10^6$ shots, more circuits and longer sequences resolve the rates better than more shots per circuit.** More shots per circuit help on their own (test 2), but under the cap they cost circuits. Why: 7.13.
  - At ×2, $\bar u$ is 0.8, 1.2, 1.5 for N = 1400, 1750, 2300 at $L = 40$.
  - $\bar u$ is 1.5 → 1.8 from $L = 40$ to 64 at N = 2300.
  - The best evaluated design (2300, 64) predicts 1.37× instead of 1.44× at ×2. It was not recommended at 6.9 because of its fit time: 6.3 h per fit at the cap of 20 iterations, $B = 30$. At the measured 10–14 iterations it would be about 3.4–4.8 h [Inferred: 1.6 times the 2.1–3.0 h of 7.10].
  - Designs beyond N = 2300 were not evaluated.
  - **Caveat (7.13):** at two qubits the same $\bar u$ gives no such bias, so a larger $\bar u$ at another design is not proof of a smaller bias.
- **Removing the bias by design is far outside the budget.** CZ–CZ is not inflated from $u\approx4$ (*but deflated by about 3σ at $u\approx10$, 7.17*). For the one-qubit gates to reach that at the chosen design takes about 9× the shots per circuit: $8.7\times10^6$ shots at ×2 and $1.9\times10^7$ at ×1, against the cap of $10^6$.
- **The design pipeline already flagged the rates as unresolved.** Its $m_{\rm rate}$ ($u\ge2$ for all small eigenvalues) is 945 at ×2 and 2082 at ×1 for the chosen design, against $m = 430$. The selection used the van Trees widths of the elements instead (6.9, `selection.json`).

#### What this changes

- **7.5's explanation is replaced** by the empirical description above. The report's Section 6, item 3 ("finite-sample bias of a squared norm") needs the same change.
- **D3 stands; the design is not changed for this.**
- **R6 is the remedy, and becomes required, not optional.**
  - **Why the bootstrap should reproduce it** [Inferred; refuted in 7.14, it captures 63 %]: the replicates start from the estimate, whose one-qubit eigenvalues sit at $u\approx2.2$, inside the tested range. A bias of a fixed number of σ there would be the same in the replicates.
  - **What to report:** the one-qubit incoherent weights and infidelities both uncorrected and bias-corrected, and the one-qubit survival-entry error bars with the bias stated.
- **Possible next simulations** (for discussion; each about 2.5 h on 2 Baldur cores):
  1. a bootstrap check of R6: 2–4 replicates from the d0 estimate, comparing replicate mean − estimate with estimate − truth (prepared: 7.12);
  2. a ×1 truth (the device level, $\bar u\approx1.0$; 7.13);
  3. design evaluations beyond N = 2300, which need no fits (proposed: 7.13).

### 7.12 Plan: the bootstrap check of the bias correction (prepared 2026-12-08; results in 7.14)

**Question.** On the device there is no truth. R6 measures the bias with the parametric bootstrap: bootstrap bias $b^* = \overline{\theta^*} - \hat\theta$ (replicate mean minus estimate), corrected estimate $\tilde\theta = \hat\theta - b^* = 2\hat\theta - \overline{\theta^*}$ [Source: Efron and Tibshirani 1993, Sec. 10.6, as cited in the report]. This works only if the bias at the estimate equals the bias at the truth. The rehearsal has a truth, so it can test this.

**Design.**
- 4 replicates: 2 simulated from the estimate of `d0_T3_fz1`, 2 from `d1_T3_fz1`; sampling seeds $5000 + 100k + r$ (dataset $k$, replicate $r$).
- Each replicate is fitted exactly like its source: perturbed-target start, T3 rule, freeze 1, $m = 430$.
- 2 cores each, all 8 cores: this is the device bootstrap layout of D1 (4 workers × 2 cores). It also measures the fit time with 4 fits at once, which D1 assumed to be up to 20 % slower [Inferred at 7.7].
- Code: `35_rehearsal_4q.py bootstrap`, launcher `stage3_rehearsal.sh bootcheck`, analysis `46_bootstrap_check_4q.py` (figure `4q_bootstrap_check.png`). Commands in [`../../baldur/README.md`](../../baldur/README.md).
- Smoke-tested on the laptop with the fit replaced by a stub (simulation, gauge fixing, outputs and analysis; no fit).
- Time: one fit time with contention, about 2.5–3.5 h [Inferred]. Memory: about 23 GB in total.

**Why 2 replicates per source suffice for the question.** [Numerical: `fits/d*_T3_fz1.npz`.] The one-qubit mean excess is $1.998\times10^{-3}$ (d0) and $2.011\times10^{-3}$ (d1). From the per-gate differences, one dataset's one-qubit mean has a standard deviation of about $1.6\times10^{-4}$ (assuming independent gates). The mean of 2 replicates is then known to about $1.1\times10^{-4}$, i.e. ±0.02 in the ratio to the truth's weight ($4.8\times10^{-3}$). Combined with the source's own noise, the corrected ratio is known to about ±0.04 per source. Per-element bias and per-element spreads need more replicates; they are not the goal here.

**Pre-registered expectation** (written before the run).
- **Bootstrap excess on the one-qubit gates: $2.0\times10^{-3}$ per gate**, the actual excess. Two readings of 7.11 give the same number:
  - as a fixed number of σ: about $2\sigma$ per gate, and σ at the estimate is assumed close to σ at the truth;
  - as the relative rule $(2/3)/\bar u$: at the estimate $\bar u\approx1.42\times1.57\approx2.2$, so $0.30\,w(\hat\theta) = 0.30\times6.8\times10^{-3} = 2.0\times10^{-3}$.
- **Outcome classes** for the corrected one-qubit ratio $\tilde w/w_{\rm truth}$, per source:
  - works: within $1.00\pm0.10$ for both sources (about 2.5 standard deviations);
  - partial: the bootstrap captures 50–90 % of the actual excess;
  - fails: it captures less than 50 %. R6 would then need another correction, for example the simulated bias at the ×1 and ×2 priors.
- Also read: the error-bar coverage of the one-qubit survival entries after correction (before: 23.6 % and 5.5 %); the replicates' $\Lambda/n_{\rm id}$ against the data's 0.48 (does the bootstrap reproduce the shortfall of 7.3?); the replicates' deviance against the data's (the reference of the goodness-of-fit test).

### 7.13 Why more circuits resolve the rates better, a two-qubit check of the 2σ rule, and proposed design evaluations (2026-12-08)

The plan that follows from 7.11–7.13, and why the design criterion passed (2300, 40) although the one-qubit incoherent weight is biased: [ONE_QUBIT_BIAS_PLAN.md](ONE_QUBIT_BIAS_PLAN.md).

[Numerical: `scripts/47_design_rate_resolution_4q.py` on the 12 Stage-2 evaluations; the two-qubit check from the refits of [`../noise_mismatch_2q.ipynb`](../noise_mismatch_2q.ipynb) (`data/ptm_refits/default_*`, truths and widths in `data/noise_mismatch/fisher_*_n42_*`), no new fit.]

**Answers in brief.**
1. **More shots per circuit do help** (test 2: 1.42 → 1.23 at 4× the shots). Under the cap of $10^6$ shots, however, more shots per circuit means fewer circuits, and fewer circuits lose more information on the one-qubit rates than the extra shots bring.
2. **The 2σ rule does not hold at two qubits.** At $u\approx2$–4, where it held at four qubits, the two-qubit refits show no inflation. So $\bar u$ alone does not set the bias, and the extrapolation to the ×1 device level (1.65×) is uncertain in both directions.
3. **A ×1 truth has never been fitted at four qubits.** Every four-qubit fit so far used the ×2 truth.
4. **Proposed:** design evaluations at N = 3500 and 4600 (about 40 min on Baldur, no fits), to see whether the information per circuit keeps rising beyond N = 2300.

![Resolution of the one-qubit rates per design](figures/4q_design_rate_resolution.png)

*(a) One-shot information per circuit on the one-qubit small Choi eigenvalues against N. (b) Mean one-qubit resolution $\bar u$ at the full budget against $N L_{\max}$, about proportional to the fit time; shaded: the range where the 2σ rule was measured.*

#### Why more circuits help at a fixed total

[Derived here.] The LAN width of a small eigenvalue falls exactly as $1/\sqrt m$, $\sigma(m) = \sigma_1/\sqrt m$. Let $I = 1/\sigma_1^2$ be the information from one shot of every circuit. Then $u^2 = \mu^2 m I$, and at a fixed total $M = Nm$:

$$u^2 = \mu^2\, M\, \frac{I(N, L_{\max})}{N}.$$

So the split between circuits and shots matters only through $I/N$, the information per circuit. If $I$ grew in proportion to $N$, the split would not matter. It grows much faster:

| one-shot information per circuit, one-qubit eigenvalues | N = 1400 | 1750 | 2300 |
|---|---|---|---|
| ×1, $L_{\max} = 40$ | 0.36 | 0.96 | 1.72 |
| ×2, $L_{\max} = 40$ | 0.23 | 0.56 | 0.95 |

- From N = 1750 to 2300 (×1.31), the information per circuit rises ×1.7–1.8. So $I$ grows about as $N^3$ in this range.
- **Why** [Inferred, consistent with 6.3–6.4]: σ is the marginal width of the eigenvalue after all 17 376 identifiable parameters are estimated jointly. Near $N_{\rm id} = 1159$, many directions are nearly degenerate with the rates, and the Fisher information spent on separating them is lost to the rates. New circuits lift these near-degeneracies: the smallest relative Fisher eigenvalue rises 14× from N = 1400 to 2300 at ×2 (1.0e-6 → 1.4e-5). More shots multiply the whole Fisher matrix by $m$ and leave the degeneracies as they are.
- **Depth** helps for a different reason: incoherent errors accumulate along the sequence. At N = 2300, ×2: 0.55, 0.95, 1.34 for $L_{\max}$ = 24, 40, 64, up to the useful depth $L^*\approx68$ (3.4).
- **Limit.** Far above $N_{\rm id}$ the near-degeneracies are gone, $I/N$ levels off, and then the split no longer matters. Where that happens is not known; the evaluations below measure it.

#### The 2σ rule at two qubits

The 2Q noise-mismatch refits are fits of known truths at six noise strengths, 10 datasets each (TRANSFERABILITY 3.2; gate set 2QXYICZ, Kraus rank 4, "default" T3-like settings, no freeze). Their truths store the small Choi eigenvalues and their one-shot LAN widths, computed the same way as at four qubits. The excess is in units of $\sum_k\sigma_k$ per gate; at four qubits the rule $\sum_k b_k\sigma_k$ gives about 0.67 in these units.

| design ($N$, $m$, $L_{\max}$; $N/N_{\rm id}$) | truth $s$ | mean $u$ per gate | $w$(estimate) / $w$(truth), 6 gates (± 1 standard error of the mean of 10) | excess / $\sum_k\sigma_k$ | rule prediction |
|---|---|---|---|---|---|
| (400, 150, 32; 1.92) | 0.025 | 0.02–0.03 | 0.52–1.31 (±0.18–0.40) | −0.01 to 0.01 | 22–40 |
| | 0.05 | 0.06–0.11 | 0.64–1.50 (±0.13–0.27) | −0.03 to 0.05 | 7–12 |
| | 0.1 | 0.19–0.35 | 0.99–1.32 (±0.06–0.13) | 0.00 to 0.09 | 2.9–4.4 |
| (600, 2200, 28; 2.88) | 0.15 | 2.0–4.1 | 1.00–1.04 (±0.01–0.04) | 0.00 to 0.12 | 1.16–1.33 |
| | 0.3 | 4.8–9.6 | 0.96–1.06 (±0.01–0.02) | −0.24 to 0.30 | 1.07–1.14 |
| | 0.6 | 5.5–10.7 | 0.97–1.03 (±0.01–0.02) | −0.21 to 0.24 | 1.06–1.12 |
| **4Q, one-qubit gates** (2300, 430, 40; 1.99) | ×2 | 1.57 | **1.42** | **0.65** | 1.43 |

- **At the same resolution, no inflation at two qubits.** At $u\approx2$–4 (truth 0.15) the two-qubit gates come out at 1.00–1.04 of the truth, against 1.16–1.33 by the rule.
- **Nor at the same distance from the identifiability threshold.** The design at 0.05 has $N/N_{\rm id} = 1.92$, as the four-qubit design (1.99). Its rates are unresolved, and the estimates scatter around the truth without a systematic excess.
- **So $\bar u$ is not the whole story.** What differs is the dimension: a four-qubit gate is a 16-dimensional channel, and each of its three small Kraus operators has 256 entries, against 16 at two qubits. This fits the candidate mechanism of 7.11 (the fit turns the small Kraus operators towards directions outside the truth's support, and positivity keeps only the part that adds weight) [Inferred, not tested]. The two-qubit refits also differ in gate set, optimizer settings and freeze.
- **Consequences.**
  - The rule stays an empirical description of the four-qubit one-qubit gates at (2300, 40), $\bar u\in[1.5, 3.2]$.
  - At the ×1 device level ($\bar u\approx1.0$) the bias may be larger or smaller than the extrapolated 1.65×.
  - A design with a larger $\bar u$ is not proof of a smaller bias: only a fit at that design shows it.
  - The bootstrap check (7.12) stays well-posed: its replicates come from estimates at $\bar u\approx2.2$, inside the measured range, at the same design.

#### The ×1 truth

- **At four qubits, every fit used the ×2 truth** (seed 42): d0, d1, tests A and B, their freeze refits, and both diagnostic fits (Section 4, Stage 3; 7.9–7.11). The ×1 prior entered only the design evaluations, as Fisher widths.
- **At two qubits, truths below the design noise were fitted** (the table above, and TRANSFERABILITY 3.2), without one-qubit inflation, but that does not transfer, as shown above.
- **The device may sit at either level**: ×1 is its calibration, and the two-qubit device had 1–3.7 times the ×1 incoherent weight (3.4). The 1.65× extrapolated for ×1 is therefore the case that matters most, and it is the least tested.
- **What a ×1 fit would need** (not prepared): the ×1 prior with seed 42 in the rehearsal folder (`34_device_design_4q.py prior --scale 1`, 10–20 min), the widths at that truth (one evaluation, 30 min), and an option of script 35 to fit a truth at another scale. Then 2 datasets on 4 cores: one fit time, about 2–3 h.

#### Proposed design evaluations (for decision; none run)

At the full budget $m = \lfloor 10^6/N\rfloor$, rounded down to a multiple of 10, each at ×1 and ×2, through the existing step `stage2_design.sh round2` (commands in [`../../baldur/README.md`](../../baldur/README.md)). Each evaluation takes about 30–45 min and 7 GB on 2 cores; 4 run at once.

| wave | design | $m$ | jobs of ≤ 100 circuits | $N L_{\max}$ / chosen | fit time at 10–14 iterations [Inferred: ∝ $N L_{\max}$] | B = 50 on 4 workers |
|---|---|---|---|---|---|---|
| 1 | (3500, 40) | 280 | 35 | 1.52 | 3.2–4.6 h | 42–60 h |
| 1 | (4600, 40) | 210 | 46 | 2.00 | 4.2–6.0 h | 55–78 h |
| 2, if 1 shows a gain | (4600, 24) | 210 | 46 | 1.20 | 2.5–3.6 h | 33–47 h |
| 2, if 1 shows a gain | (6900, 24) | 140 | 69 | 1.80 | 3.8–5.4 h | 49–70 h |
| chosen | (2300, 40) | 430 | 23 | 1 | 2.1–3.0 h (measured) | 28–39 h |

- **Wave 1 asks one question:** does the information per circuit keep rising beyond N = 2300 at fixed depth? If it levels off, more circuits buy nothing, and wave 2 is not needed.
- **Wave 2 looks for the cheapest fit** that reaches a given $\bar u$. Short sequences on many circuits keep $N L_{\max}$, and with it the fit and the bootstrap, near the 48-hour rule.
- **Read from each evaluation** (script 47): $\bar u$ and the information per circuit; also the worst van Trees and LAN errors, the conditioning, and the rare outcomes, which grow as $m$ falls.
- **Do not run `select`** afterwards: it would rewrite `selection.json`, the record of D2.
- **A design change would also need:** a confirming rehearsal fit at the new design (the caveat above), the device cost of 1.5–3 times the jobs, and a re-decision of D1 and D2.

### 7.14 Results of the bootstrap check (2026-12-08)

[Numerical: Baldur, 2026-12-08, `stage3_rehearsal.sh bootcheck`, 4 replicates at once on 2 cores each, data in commit 4911c3c; script 46 and notebook [`../bootstrap_check_4q.ipynb`](../bootstrap_check_4q.ipynb), figures `4q_bootstrap_*`.] The plan and the pre-registered expectation are in 7.12. Script 46 now uses the pre-registered van Trees widths at the design prior, as 7.11 does; before, it used the widths at the rehearsal truth (d1 coverage 6.4 % instead of 5.5 %).

**Answers in brief.**
1. **Pre-registered verdict: partial.** The plain correction $\tilde w = 2\hat w-\overline{w^*}$ captures 63 % of the one-qubit bias for both sources (bootstrap excess $1.26$ and $1.27\times10^{-3}$, against $2.00$ and $2.01\times10^{-3}$). The corrected one-qubit mean is 1.16 times the truth, against 1.42 uncorrected and the target $1.00\pm0.10$.
2. **Why: the bias depends on the source.** It shrinks as the source's one-qubit incoherent weight grows. The replicates start from the inflated estimate, so they see less bias.
3. **A slope-aware correction gives 0.97 on the one-qubit mean** (post hoc, not pre-registered).
4. **Single one-qubit gates stay uncertain by 25–30 %** with either correction.

![Pre-registered check](figures/4q_bootstrap_check.png)

*Figure 1. (a) Bootstrap excess against actual excess per gate. (b) Incoherent weight over the truth's per gate, before and after the plain correction. (c) Decay-signed errors of the one-qubit survival entries in units of the van Trees width, before and after.*

| | d0 | d1 |
|---|---|---|
| share of the one-qubit excess captured | 0.63 | 0.63 |
| one-qubit ratio: uncorrected → plain | 1.42 → 1.16 | 1.42 → 1.16 |
| one-qubit ratio, slope-aware: pooled $s$ / own $s$ | 0.98 / 0.94 | 0.97 / 1.04 |
| coverage of the one-qubit survival entries: uncorrected → plain → slope-aware | 23.6 → 61 → 69 % | 5.5 → 77 → 88 % |
| coverage of all other elements: uncorrected → plain | 97.5 → 94.1 % | 97.2 → 93.7 % |

![Operating point](figures/4q_bootstrap_operating_point.png)

*Figure 2. (a) Excess incoherent weight per one-qubit gate against the incoherent weight of the data's source: truth → estimate (grey, actual) and estimate → replicates (blue, bootstrap); line fitted to the blue points only. (b) The same in units of the LAN width at the truth, against the source's mean resolution.*

- **The bias is a falling function of the source's weight.**
  - A line fitted to the 16 bootstrap points alone, with no truth used, has slope $s=-0.41\pm0.12$.
  - Extended to the truth's mean weight, it predicts $2.08\pm0.26\times10^{-3}$. The actual mean is $2.00\pm0.11\times10^{-3}$.
  - The scatter about the line, $0.34\times10^{-3}$, is about the replicate noise of a mean of two, $0.41\times10^{-3}$.
- **The share captured is $1+s$** [Derived here, notebook Section 3]. With $\mathbb E[\hat w\mid w]=w+b(w)$ and $b(w)=a+s\,w$: $b(\hat w)=a+s\,w+s\,b(w)=(1+s)\,b(w)$. Here $1+s=0.59\pm0.12$, and 0.63 was measured.
- **The 2σ rule of 7.11 does not carry over to another operating point.**
  - More shots raise $u$ from 1.6 to 3.1 and leave the bias at about 2σ.
  - A larger source weight raises $u$ from 1.6 to 2.2 and lowers the bias to 1.2σ.
  - So the assumption behind R6 in 7.11 ("a bias of a fixed number of σ would be the same in the replicates") is refuted.
- **Slope-aware correction** [Derived here]: $\tilde w_{\rm slope}=\hat w-b^*/(1+s)$, the plain correction divided by $1+s$.
  - On the device, $s$ comes from the same replicates: the eight one-qubit gates' estimates spread enough to fit it.
  - The uncertainty of the slope alone gives ±0.09 on the corrected mean ratio here, with $R=2$.
  - At the element level it overshoots slightly: the mean decay-signed shift is −0.2σ.
  - Correct only the one-qubit survival entries. The other elements are not biased, and correcting them only adds replicate noise.

![Per gate](figures/4q_bootstrap_per_gate.png)

*Figure 3. (a) Actual excess per one-qubit gate in the two rehearsal datasets. (b) Corrected incoherent weight over the truth's per gate, plain (grey) and slope-aware (blue); shaded: the expected statistical spread of the slope-aware value with $R=2$.*

- **Part of the bias is specific to each gate**, and the bootstrap does not reproduce it.
  - The actual excess of d0 and d1 correlates at 0.72 over the eight gates: Rx QB4 about $0.9\times10^{-3}$, Ry QB5 about $3.2\times10^{-3}$ in both.
  - The LAN widths are equal within 7 % across the gates, so they do not explain it.
  - The bootstrap excess correlates at −0.23 between the sources; it is ordered by the estimate's weight instead.
- **What it costs per gate.**
  - The plain correction scatters by 23 % about its mean, against 13 % expected from the noise; about 19 % is gate-specific bias.
  - The slope-aware correction ranges from −50 % to +40 %.
  - On the device ($B=50$), the statistical error per gate after the slope-aware correction would be about 16 %: the dataset's own noise, $0.46\times10^{-3}$ per gate, divided by $1+s$. The one-qubit mean is better determined, about 6 % [16 %/$\sqrt8$, gates assumed independent].
- **Everything else checks out.**
  - The replicates' deviance (26 571–26 952) and $\Lambda/n_{\rm id}$ (0.48–0.49) match the data's (26 877–27 017, 0.47–0.48).
  - The unbiased elements stay calibrated in the replicates (median $|z|/0.674$ = 0.93).
  - The bootstrap sees no CZ–CZ bias ($-0.19$, $+0.14\times10^{-3}$). The CZ–CZ deficit of d1 ($-1.8\times10^{-3}$, about 3 single-fit standard deviations of $0.6\times10^{-3}$) is still open, as in 7.11.
- **D1 timing.** 2.67–3.00 h per replicate with four at once, 27 % longer per iteration than the sources with the same layout (cause unknown). $B=50$ in 13 rounds takes about 35–39 h plus the device fit, inside the 48 h rule. Peak memory 5.5–5.6 GB per fit.

#### What this changes

- **R6 is revised** (proposal; to be decided at checkpoint 1 of [ONE_QUBIT_BIAS_PLAN.md](ONE_QUBIT_BIAS_PLAN.md)).
  - Report the one-qubit mean incoherent weight and infidelity three ways: uncorrected, plain-corrected and slope-corrected.
  - Report per-gate one-qubit incoherent numbers with a stated systematic uncertainty of about 25–30 %, not as bias-corrected values.
  - Correct only the one-qubit survival entries at the element level.
- **The slope-aware correction is a candidate, not validated.** It was found after looking at this data, and at ×1 it must extrapolate further (truth weight $2.4\times10^{-3}$, below every bootstrap point here). Steps 3–4 of the plan (the ×1 rehearsal and its bootstrap) are the test; pre-register it with the device's own slope before running them.
- **Unchanged:** the per-element δ results, D3, D1, the freeze, and the combined SPAM error.

### 7.15 Results of the design evaluations with more circuits (2026-12-09)

[Numerical: Baldur, 2026-12-08, `stage2_design.sh round2` with `ROUND2_N="3500 4600" ROUND2_L=40`, 34–36 min and 7.1 GB per evaluation; summaries in commit 5c465b4, arrays fetched 2026-12-09; script 47 and notebook [`../design_wave1_4q.ipynb`](../design_wave1_4q.ipynb), figures `4q_design_rate_resolution.png`, `4q_design_wave1_bias.png`.] Fisher predictions only, no fit. Proposed in 7.13; step 1 of [ONE_QUBIT_BIAS_PLAN.md](ONE_QUBIT_BIAS_PLAN.md).

| design, prior | $m$ | $N L_{\max}$ / chosen | info per circuit | one-qubit $\bar u$ | rule ratio | 1.96 vT worst / median | share $mp<5$ | $B = 50$ |
|---|---|---|---|---|---|---|---|---|
| (2300, 40) ×2 | 430 | 1.00 | 0.95 | 1.54 | 1.44 | 4.3 / 2.4 $\times10^{-3}$ | 6 % | 27–39 h |
| (3500, 40) ×2 | 280 | 1.52 | 1.45 | 1.90 | 1.36 | 4.2 / 2.4 $\times10^{-3}$ | 22 % | 42–59 h |
| (4600, 40) ×2 | 210 | 2.00 | 1.74 | 2.06 | 1.33 | 4.2 / 2.4 $\times10^{-3}$ | 38 % | 55–78 h |
| (2300, 40) ×1 | 430 | 1.00 | 1.72 | 1.04 | 1.65* | 3.6 / 1.6 $\times10^{-3}$ | 33 % | |
| (3500, 40) ×1 | 280 | 1.52 | 2.79 | 1.32 | 1.51* | 3.4 / 1.6 $\times10^{-3}$ | 47 % | |
| (4600, 40) ×1 | 210 | 2.00 | 3.47 | 1.46 | 1.46* | 3.4 / 1.6 $\times10^{-3}$ | 50 % | |

*Rule ratio: the empirical $1+\sum_kb_k\sigma_k/\sum_k\mu_k$ of 7.11; asterisk: $\bar u$ outside the range where it was measured. $B = 50$: 13 rounds of the measured 2.1–3.0 h scaled with $N L_{\max}$ [Inferred].*

![Rate resolution](figures/4q_design_rate_resolution.png)

![Predicted bias](figures/4q_design_wave1_bias.png)

*(a) The one-qubit ratio the rule predicts for every design, with the measured fits of 7.11 (stars) and the 10 % target. (b) Total shots each design would need for $\bar u = 6.7$, where the rule gives 10 %.*

- **More circuits keep helping, with diminishing returns.** The local exponent of the information per circuit in $N$ falls from about 4 (1400 → 1750) to 0.7 (3500 → 4600) at ×2, and $\bar u\propto N^{a/2}$ [Derived here]. From 3500 to 4600, $\bar u$ rises by only 9 % (×2) and 11 % (×1). (4600, 40) resolves the one-qubit rates like (2300, 40) at 1.8 (×2) to 2.0 (×1) times the shots.
- **Per unit of fit time, more circuits and longer sequences are about equal:** (3500, 40) gives $\bar u = 1.90$ at 1.52× the fit time, (2300, 64) 1.84 at 1.60×. Shorter sequences lose: (2300, 24) gives 1.18. The second wave of 7.13 ($L_{\max} = 24$) is not proposed [Inferred from this one comparison].
- **The one-qubit bias would shrink only a little,** if it behaves as it did when the shots changed: 1.44 → 1.36 → 1.33 at ×2, 1.65 → 1.51 → 1.46 at ×1. A 10 % residual needs $\bar u\approx6.7$: about $10^7$ shots (×2) and $2\times10^7$ (×1) even at (4600, 40). If the bias stays at about 2σ, the error bars would still cover only about 48 %. Whether it does at another design is untested (7.13, 7.14).
- **Nothing else improves.** The element widths that set δ barely change (worst $4.3\to4.2\times10^{-3}$, median $2.4\times10^{-3}$ throughout at ×2). Costs grow: 1.5–2× the fit time, $B = 50$ beyond the 48 h rule, 35 and 46 device jobs instead of 23, and 22–50 % of outcomes with an expected count below 5.

**Decision proposed: keep (2300, 40).** Option B of ONE_QUBIT_BIAS_PLAN.md is closed for the one-qubit bias: the best design buys about twice the shots in resolution, for twice the fit time and device jobs, and still misses the target by an order of magnitude. A confirming fit at (3500, 40) would show whether the bias stays at about 2σ there. That would be useful to know, but it cannot reopen the option, so it does not hold up the device run.

### 7.16 Plan: the one-qubit bias at larger shot budgets (prepared 2026-12-09; part 1 in 7.17)

**Question.** The total of $10^6$ shots can be raised if that removes the bias. By how much, and at which design? The Fisher information gives the resolution at any budget exactly (LAN widths scale as $1/\sqrt m$), but the bias has been measured only up to $m = 1720$ at (2300, 40). There it fell as $m^{-0.42\pm0.07}$ and stayed at about $2\sigma$ (7.11).

**Fits** (rehearsal truth ×2 seed 42, dataset 0, freeze 1, T3; launcher `stage3_rehearsal.sh budgetsetup`, `budget`; commands in [`../../baldur/README.md`](../../baldur/README.md)):

| fit | shots per circuit | total | mean one-qubit $u$ at the truth |
|---|---|---|---|
| (2300, 40) `d0_T3_m5x_fz1` | 2150 | $4.9\times10^6$ | 3.5 |
| (2300, 40) `d0_T3_m10x_fz1` | 4300 | $9.9\times10^6$ | 5.0 |
| (3500, 40) `d0_T3_m10x_fz1` in `rehearsal_4q/2026-12-09_N3500_L40` | 2800 | $9.8\times10^6$ | about 6.0 (design prior) |

- **Code.** `35_rehearsal_4q.py setup --design N L --copy-truth-from <rehearsal>`: a rehearsal at a design other than the selected one, with the truth and $\tau_0$ copied after checking that the settings and the seed agree. Analysis: script 48, figure `4q_budget_bias.png`.
- **Smoke-tested on the laptop** with the fit replaced by a stub returning the truth: setup, simulation at $N = 3500$, $m = 2800$ (20 s, 1.7 GB), saving, and script 48. Script 48 reproduces the numbers of 7.11 for the existing fits.
- **Cost.** One run of all four jobs on the 8 cores, about 3.5–6.5 h; about 27 GB [Inferred]. *Too low for the fits at 10× (7.17): the 5× fit took 3.77 h, and the 10× fits need about 4.3–4.8 h and 6–7.5 h.*
- **One dataset each suffices for the mean ratio.** Its statistical error is about ±0.01 at these shots [Inferred: the per-gate spread $0.46\times10^{-3}$ at $m = 430$, scaled by the LAN width, over $\sqrt8$]. *At 5× it is ±0.015 (7.17).*

**Pre-registered expectation** (written before the run).

| fit | rule of 7.11 | measured scaling, $\alpha$ 0.35–0.49 |
|---|---|---|
| (2300, 40), $m$ 2150 | 1.19 | 1.19–1.24 |
| (2300, 40), $m$ 4300 | 1.14 | 1.14–1.19 |
| (3500, 40), $m$ 2800 | 1.11 (design-prior widths) | — |

- **Bias in units of the LAN width:** about 2 if the rule holds. The fits reach mean $u$ of 3.5–6, where CZ–CZ was never inflated. A value well below 1 would mean the bias does not stay at $2\sigma$ once the rates are resolved.
- **Reading of the two fits at about $10^7$:**
  - *shots work:* ratio ≤ 1.10 and excess below 1σ. A ten-fold budget removes the bias, error bars included.
  - *rule holds:* ratio within 0.03 of the rule and excess about 2σ. The relative bias falls to 11–14 %, but the one-qubit error bars stay off at any budget, so the bootstrap correction stays needed.
  - *worse:* ratio above the measured-scaling band. A larger budget helps less than predicted.
- **Limits.** These fits are on the ×2 truth only. At ×1 the rule predicts 1.16 at $10^7$ for (3500, 40), and that needs the truth-scale code of step 3 to test.

### 7.17 Results of the budget scan, part 1: the fit at 5× the shots (2026-12-09; corrected by 7.18)

[Numerical: Baldur, 2026-12-09, commit 04bf87e, `stage3_rehearsal.sh budget`, 2 cores per job; notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb), script 48, figures `4q_budget_bias.png` and `4q_budget_trajectory.png`.] The plan and the pre-registered reading are in 7.16.

**What ran.**

| job | outcome |
|---|---|
| widths at the truth for (3500, 40) | done in 31 min, 7.1 GB |
| (2300, 40) at $m = 2150$ (5×), $4.9\times10^6$ shots | done in 3.77 h, 17 outer iterations, 5.7 GB |
| (2300, 40) at $m = 4300$ and (3500, 40) at $m = 2800$, both about $10^7$ | **killed** by Baldur's reboot at 06:14 (kernel update), after 4.3 h, no output |

The two fits that decide the reading of 7.16 still have to run: `stage3_rehearsal.sh budget10x`. Expect about 4.3–4.8 h at (2300, 40) and 6–7.5 h at (3500, 40), on 2 cores each, with the cap at 20 iterations [Inferred: 17–20 iterations of about 860 s, 1.5 times that per iteration at 3500 circuits]. The 3.5–6.5 h of 7.16 was too low.

**Answers in brief.**
1. **The ratio is as predicted: $1.222\pm0.015$** against the rule's 1.193 and the measured-scaling band 1.19–1.24. It lies inside the band, 1.9 standard errors above the rule.
2. **The bias does not shrink in units of σ.** The excess per one-qubit gate, summed over $\mu_2..\mu_4$, is $2.32\pm0.16\,\sigma$ at $\bar u = 3.5$, beyond the range of 7.11. Over the shot levels it went 1.95 → 2.18 → 2.32. The rise from $m = 430$, $0.36\pm0.19\,\sigma$, is 1.9 standard errors: suggestive, not established.
3. **CZ–CZ, resolved at $u\approx10$, is $3.0\pm0.9\,\sigma$ below the truth** (ratio 0.90), as at 4×. Its survival entries are covered 12.5–20 % of the time. So a large $u$ does not mean an unbiased rate at four qubits.
4. **Both shifts are real:** they are gauge-invariant (Pauli transfer matrix eigenvalues) and are plateaus of the sampled likelihood, not an early stop. *(7.18: whether the plateau is the likelihood's maximum is untested.)*
5. **Consequence:** more shots shrink the one-qubit bias relative to the weight, about as $1/\sqrt m$, but not relative to the error bar. With the excess held at 2.3σ, $10^7$ shots give 1.16 at (2300, 40) and 1.13 at (3500, 40) [Inferred].

![Budget scan](figures/4q_budget_bias.png)

*Figure 1. (a) Mean one-qubit ratio against the total number of shots: the pre-registered rule at each design (dashed, widths at the truth), the measured-scaling band (grey) and the fits, one standard error. (b) Excess per gate in units of the LAN width against the mean resolution: one-qubit mean (blue) and CZ–CZ (orange); shaded, the range where the rule was measured. (c) Coverage of the one-qubit (blue) and CZ–CZ (orange) survival entries within ±1.96 van Trees widths.*

| | $m = 430$ (d0, d1) | $m = 1720$ | $m = 2150$ |
|---|---|---|---|
| one-qubit ratio | 1.419, 1.420 (±0.033 each) | 1.232 ± 0.016 | **1.222 ± 0.015** |
| pre-registered rule; measured-scaling band | 1.431 | 1.215; 1.21–1.26 | 1.193; 1.19–1.24 |
| one-qubit excess, $\mu_2 : \mu_3 : \mu_4$ (σ) | 0.97 : 0.69 : 0.28, 1.12 : 0.58 : 0.27 | 1.08 : 0.75 : 0.36 | 1.17 : 0.81 : 0.34 |
| one-qubit excess, sum (σ), mean $\bar u$ | 1.94, 1.96 (±0.16), 1.57 | 2.18, 3.14 | **2.32**, 3.51 |
| CZ–CZ ratio; excess (σ, ±0.9), mean $u$ | 0.966, 0.873; −0.47, −1.75; 4.58 | 0.886; −3.13; 9.17 | 0.903; **−3.00**; 10.25 |
| coverage: one-qubit survival (2040), CZ–CZ survival (255), other | 23.6, 5.5; 96.9, 60.0; 97.5, 97.2 % | 8.9; 12.5; 91.9 % | 11.0; 20.0; 89.9 % |
| mean decay-signed shift of the one-qubit survival entries ($\sigma^{\rm vT}$) | 3.25, 3.32 | 3.56 | 3.82 |

- **Statistical errors** [Inferred]:
  - One standard error comes from the spread of the two datasets at $m = 430$, $0.45\sigma$ per gate, taken as constant in units of σ, over $\sqrt8$ gates assumed independent.
  - CZ–CZ has only the one pair, hence ±0.9σ.
  - The two datasets at $m = 430$ agree far better than ±0.033, to 0.001, so the one-qubit errors may be conservative.
- **The four sampled datasets are independent** although d0 uses sampling seed 0 at every shot level. The correlation of their sampling noise, frequency minus exact probability, is $|r|\le0.01$ for every pair.
- **All three small eigenvalues of a one-qubit gate move up together,** split about like the rule's $1.05 : 0.67 : 0.30$.
  - Seven of the eight gates are above $1.5\sigma$; the lowest is $1.0\sigma$.
  - A lone rate at its boundary would give less than $0.001\sigma$ at $u = 3.5$ (7.11).
- **The gate-to-gate pattern of 7.14 does not repeat.** *(Withdrawn in 7.18: over all fits the median correlation is 0.46; the 4×/5× pair is the outlier.)* The per-gate excess of the 4× and 5× fits correlates at $-0.2$ over the 8 gates, against $+0.7$ between d0 and d1 at $m = 430$.
  - Eight gates give a standard error of about 0.35, so this is a weak indication.
  - If it holds, the per-gate pattern at $m = 430$ is partly noise and only the mean is systematic [Inferred].
- **Gauge-invariant.** The decay $1-\overline{|\lambda|}$ from the eigenvalues $\lambda$ of each gate's Pauli transfer matrix gives the same ratios as the Choi weight to 0.002: 1.223 (one-qubit) and 0.903 (CZ–CZ) at 5×.

![Trajectory](figures/4q_budget_trajectory.png)

*Figure 2. Incoherent weight over the truth's after every outer iteration: (a) one-qubit mean, (b) CZ–CZ, for exact data (grey dashed) and sampled data at 4× and 5× (blue).*

- **Not the optimizer.**
  - At 5× the one-qubit ratio is 1.221–1.222 and CZ–CZ 0.903 over the last four iterations. At the same iterations the exact-data fit still moves (1.019 → 1.013; 0.996 → 0.998).
  - Its residual at iteration 16, 0.017, bounds the optimizer's share at about 8 % of the 5× excess.
  - At 4×, CZ–CZ still drifts by about −0.001 per iteration, away from the truth.

**Projections to $10^7$ shots** [Inferred: the rule's form, $1+\sum_k b_k\sigma_k/\sum_k\mu_k$ averaged over the one-qubit gates, with $b$ rescaled to the summed excess given, and widths at the truth for both designs; it assumes a constant number of σ beyond $\bar u = 3.5$]:

| summed excess | (2300, 40), $m$ 4300 | (3500, 40), $m$ 2800 | ratio 1.10 at (2300, 40) | ratio 1.10 at (3500, 40) |
|---|---|---|---|---|
| 2.02σ, rule (pre-registered) | 1.136 | 1.110 | $m$ 7980, $1.8\times10^7$ | $m$ 3390, $1.2\times10^7$ |
| 2.32σ, measured at 5× | **1.156** | **1.126** | $m$ 10 500, $2.4\times10^7$ (over the cap of $10^4$) | $m$ 4460, $1.6\times10^7$ |
| 2.48σ, measured + 1 s.e. | 1.167 | 1.135 | $m$ 12 000, $2.8\times10^7$ | $m$ 5090, $1.8\times10^7$ |

- **How to read the two pending fits:**
  - near the rule's numbers: the excess stopped growing;
  - near 1.16 / 1.13: it holds at about 2.3σ;
  - well below, with the excess under 1σ: the "shots work" reading of 7.16 after all.
- **The error bars do not recover with the shots** under either of the first two. A shift of $b$ standard deviations leaves a ±1.96σ interval covering $\Phi(1.96-b)-\Phi(-1.96-b)$, 37 % at $b = 2.3$. The one-qubit survival entries, shifted by 3.6–3.8 van Trees widths, are covered 9–11 %.
- **(3500, 40) at the truth** gives the same rule ratio as the design prior: 1.110 against 1.11. Its $m_{\rm rate}$ is 426, and $\bar u = 6.1$ at $m = 2800$.
- **Does the bootstrap see the CZ–CZ shift? Not decidable from the existing replicates.**
  - The four replicates of 7.14, at $m = 430$, sit $-0.03\pm0.45\,\sigma$ from their sources on CZ–CZ, against $-1.1\pm0.6\,\sigma$ for the sources from the truth. The difference is 1.4 standard errors.
  - The deflation is clear only at 4–5× the shots. Testing it would need replicates there, about 4 h each on 2 cores [Inferred]; not proposed.

#### What this changes

- **7.11's statement that CZ–CZ "is not inflated from $u\approx4$" was true but misleading.** CZ–CZ is deflated by about 3σ at $u\approx10$. A target resolution is therefore no design criterion for honest error bars on the incoherent rates. This adds to the false alarms of $m_{\rm rate}$ at two qubits (ONE_QUBIT_BIAS_PLAN 3).
- **For the error generators** (7.14: Hamiltonian rates unbiased, stochastic rates inflated):
  - A larger budget brings the one-qubit stochastic totals to within about 13–16 % at $10^7$.
  - Their error bars stay off by about 2σ, and the CZ–CZ stochastic rates are biased low by a similar number of σ.
  - The budget alone cannot guarantee honest error bars; the correction (R6, slope-aware) or a model change is still needed.
- **Decision pending:** relaunch the two 10× fits (`budget10x`, about 7.5 h for both), or stop the budget scan here. The 5× point already says that more shots do not fix the error bars. *(Relaunched and done: 7.18. The projection to (3500, 40), 1.126, was wrong: 1.167.)*

### 7.18 Results of the budget scan, part 2: about $10^7$ shots (2026-12-10)

[Numerical: Baldur, 2026-12-09 12:25–17:36, commit 054192c, `stage3_rehearsal.sh budget10x`, 2 cores each; notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb) (parts 1 and 2), script 48, figures `4q_budget_bias.png`, `4q_budget_scaling.png`, `4q_budget_trajectory.png`.]

| fit | shots | time, iterations, memory |
|---|---|---|
| (2300, 40) `d0_T3_m10x_fz1` | $m$ 4300, $9.9\times10^6$ | 4.55 h, **cap of 20** (on a plateau, Fig. 3), 5.7 GB |
| (3500, 40) `d0_T3_m10x_fz1` | $m$ 2800, $9.8\times10^6$ | 5.16 h, 16 (tolerance), 8.0 GB |

**Answers in brief.**
1. **At $10^7$ shots the one-qubit ratio is 1.16–1.17 at both designs:** $1.164\pm0.010$ at (2300, 40), $1.167\pm0.008$ at (3500, 40).
   - The pre-registered readings of 7.16: "rule holds" at (2300, 40), only just (0.028 above the rule's 1.136, band ±0.03).
   - **"worse" at (3500, 40):** 7 standard errors above the rule's 1.110.
2. **The total number of shots sets the bias, not the design or the resolution.** All six sampled fits follow ratio $-\,1 = (0.42\pm0.02)\,(M/10^6)^{-0.40\pm0.03}$, with $\chi^2 = 0.28$ for 4 degrees of freedom.
   - The (2300, 40) fits alone predict 1.165 at the (3500, 40) total, and the measurement is 1.167.
   - So the empirical rule of 7.11, a fixed number of σ, is refuted across designs. More circuits shrink σ but not the bias, and the excess in σ grows: 2.40 at $\bar u = 5.0$, 3.06 at $\bar u = 6.1$.
   - Slope $-1/2$ is 3.3 standard errors away: the bias shrinks more slowly than the statistical error.
3. **A ratio of 1.10 needs about $3.5\times10^7$ shots at any design.** That is $m\approx15\,000$ at (2300, 40), over the cap of $10^4$, and $m\approx9900$ at (3500, 40).
4. **CZ–CZ is $0.902\pm0.011$ at every fit from $m = 1720$ on, at both designs.** That is $-4.2\sigma$ and $-5.1\sigma$ at $10^7$.
   - The fitted exponent of its deficit is $-0.10\pm0.19$; a deficit shrinking as $1/\sqrt M$ is 2.1 standard errors away.
   - With exact data it is 0.999.
5. **The other entries lose their error bars too.**
   - Their errors shrink as $m^{-0.39}$ (one-qubit) and $m^{-0.27}$ (CZ–CZ) instead of $m^{-1/2}$.
   - Coverage within ±1.96 van Trees widths falls from 97 % to 84 %. That figure is a lower bound, because the width is scaled as $1/\sqrt m$.
   - **Corrected in 7.26: they keep their error bars.** The exact median van Trees width shrinks only as $m^{-0.27}$ from 430 to 4300 shots (1.23 → 0.66 $\times10^{-3}$ at (2300, 40), ×2, from the stored shot grid), because its prior part does not grow with $m$. Errors shrinking as $m^{-0.39}$ and $m^{-0.27}$ therefore keep pace with it. With grid-calibrated widths the coverage is 98.4 % (rms z 0.80, as at $10^6$).
6. **The SPAM error** (gauge-invariant: the empty circuit's error probability $1-\mathrm{tr}(E_{0000}\rho)$, truth 0.172) **is 2.5–3.3 % low at $10^7$,** and 3.5–6.4 % low at $10^6$. It is 0.995 with exact data.

![Budget scan](figures/4q_budget_bias.png)

*Figure 1 (script 48). (a) Mean one-qubit ratio against the total shots: the pre-registered rule per design (dashed), the measured-scaling band of 7.11 (grey), the fits with one standard error; (3500, 40) drawn 15 % to the right. (b) Excess per gate in units of σ against the mean resolution: one-qubit mean and CZ–CZ (orange). (c) Coverage of the one-qubit and CZ–CZ survival entries.*

![Scaling](figures/4q_budget_scaling.png)

*Figure 2. (a) One-qubit ratio − 1 against the total shots, log–log: the weighted power law through all six sampled fits (black) and slope −1/2 from the same start (grey dashed). (b) CZ–CZ ratio: flat at 0.90 from $m = 1720$ on. (c) Root mean square of error / LAN width at $m$ for the entries other than the survival entries, constant for pure sampling noise. The LAN element widths are about 2.5 times the van Trees widths, so only the trend counts.*

| | $m$ 430 (d0, d1) | 1720 | 2150 | 4300 | (3500, 40) $m$ 2800 |
|---|---|---|---|---|---|
| one-qubit ratio | 1.419, 1.420 | 1.232 | 1.222 | **1.164** | **1.167** |
| one-qubit excess (σ), mean $\bar u$ | 1.94, 1.96; 1.57 | 2.18; 3.14 | 2.32; 3.51 | 2.40; 4.96 | **3.06**; 6.13 |
| CZ–CZ ratio; excess (σ) | 0.966, 0.873; −0.47, −1.75 | 0.886; −3.13 | 0.903; −3.00 | 0.903; −4.21 | 0.905; −5.06 |
| coverage: one-qubit survival; CZ–CZ survival; other | 23.6, 5.5; 96.9, 60.0; 97.5, 97.2 % | 8.9; 12.5; 91.9 % | 11.0; 20.0; 89.9 % | 19.2; 6.3; 83.7 % | 8.3; 7.8; 83.7 % |
| SPAM error ratio | 0.949, 0.936 | 0.965 | 0.967 | 0.975 | 0.967 |
| $\Lambda/n_{\rm id}$ | 0.48, 0.47 | 0.62 | 0.64 | 0.74 | 0.77 |

- **Gauge-invariant.** The decay from the eigenvalues of each gate's Pauli transfer matrix repeats the Choi ratios to 0.005 (1.164 and 1.168; CZ–CZ 0.903 and 0.905).
- **There is a gate-specific part after all.** Over all 15 pairs of sampled fits, the per-gate excess correlates at a median of 0.46 (standard error about 0.35 per pair). Only the 5× fit is an outlier. 7.17 read "no pattern" from the 4×/5× pair alone, the least representative one.

![Trajectory](figures/4q_budget_trajectory.png)

*Figure 3. Incoherent weight over the truth's after every outer iteration: (a) one-qubit mean, (b) CZ–CZ. Exact data (grey dashed); (2300, 40) at 4×, 5×, 10× (blue, light to dark); (3500, 40) at 10× (green).*

- **Every sampled fit ends on a plateau.**
  - The capped (2300, 40) fit wanders between 1.158 and 1.164 over its last five iterations, without a trend.
  - The (3500, 40) fit stopped on the tolerance.
  - CZ–CZ is still drifting slightly down at (3500, 40), away from the truth.

#### Is it the optimizer after all?

7.11 concluded "not the optimizer" from the exact-data fit, which reaches the truth. That excludes an early *stop*. It does not exclude that sampled fits end at a stationary point that is not the maximum of the likelihood: without noise, the truth is the maximum and the landscape is different.

Four observations fit that explanation [Inferred, not tested]:
- the one-qubit excess and the errors of the other entries shrink as about $M^{-0.4}$;
- CZ–CZ and the SPAM error sit at a nearly constant fraction below the truth;
- $\Lambda/n_{\rm id}$ stays at 0.74–0.77. That is 4000–4500 deviance units short of the LAN expectation of about 1 (2Q, truth inside the model: 0.97, TRANSFERABILITY 3.4).
- 7.3 left this open at $m = 430$; at 2Q, cold starts ended 7–160 nats below the best maximum (OPTIMIZATION 7).

They fit a genuine finite-sample property of the rank-4 completely positive estimator equally well.

**The test that separates them: a fit started from the truth, on the same data.** Never run at four qubits (VALIDITY 8.2). *Prepared: 7.19. Result (7.20): the estimator.*
- If it ends at a lower deviance than the cold-start estimate, with ratios near 1, the bias is an optimizer artefact and the remedy is in the optimizer.
- If it returns to about 1.16 and 0.90 at the same deviance, it is the estimator.
- Cost:
  - code: a start option for script 35's fit mode, about 30 min, smoke-tested without a fit;
  - runs: the d0 data at $m = 430$ (about 2.5 h) and at 10× (about 4.5 h), together on 4 cores of Baldur.

#### What this changes

- **The budget is not the remedy for the one-qubit incoherent numbers.**
  - $10^7$ shots, at either design, give 16–17 % too much weight, with coverage of 8–19 %.
  - 1.10 needs about $3.5\times10^7$.
  - For the error generators (7.14): the one-qubit stochastic totals stay about 16 % high and the CZ–CZ ones about 10 % low. Neither is covered by its error bars, and the Hamiltonian rates were unbiased at $m = 430$.
- **The design does not matter for the bias at a fixed total; only $M$ does.** This confirms option B's closure (7.15) on stronger grounds.
- **7.17 needs two corrections:**
  - its projection for (3500, 40), 1.126, was wrong (1.167 measured);
  - its "no gate pattern" reading is withdrawn.
- **The empirical rule of 7.11 is replaced by the power law in $M$,** within one design and across the two tested. Its form at ×1 is untested.
- **Open** (closed by 7.20: the estimator's): whether the shifts are the optimizer's (the truth-start test) or the estimator's. If they are the optimizer's, every bias study so far (7.11–7.18) and the bootstrap correction of 7.14 describe the optimizer, not the statistics.

### 7.19 Plan: the truth-start test (prepared 2026-12-10; results in 7.20)

**Question** (7.18): do the cold-start fits reach the maximum of the likelihood? Every sampled fit so far ends on a plateau with:
- the one-qubit incoherent weight high;
- CZ–CZ about 10 % low;
- the SPAM error a few percent low;
- $\Lambda/n_{\rm id}$ = 0.47–0.77 instead of about 1.

Either the plateau is short of the maximum (the optimizer's bias), or the maximum is biased (the estimator's). 7.11's exact-data fit cannot tell, because without noise the truth is the maximum.

**Test.** Each of three cold-start fits is repeated on the same data with the same settings (T3, freeze 1, the same stopping rule), started from the rank-4 truth instead of the perturbed target:

| cold start | truth start | data |
|---|---|---|
| `d0_T3_fz1` | `d0_T3_ts_fz1` | (2300, 40), $m$ 430, dataset 0 |
| `d1_T3_fz1` | `d1_T3_ts_fz1` | (2300, 40), $m$ 430, dataset 1 |
| `d0_T3_m10x_fz1` | `d0_T3_m10x_ts_fz1` | (2300, 40), $m$ 4300, dataset 0 |

- Dataset 1 replicates the $m = 430$ case on cores that would otherwise stay free.
- Script 49 checks that each pair was fitted to identical frequencies, and that the truth start's initial deviance equals the truth's.
- With freeze 1, the first outer iteration holds the state and POVM at the truth's while the gates move.

**Pre-registered reading per pair** (script 49 docstring). $\Delta D = D(\text{truth start}) - D(\text{cold start})$ at the two end points; threshold $0.02\,n_{\rm id}\approx350$ deviance units.

| reading | condition | meaning |
|---|---|---|
| optimizer | $\Delta D < -350$, and the truth start keeps less than half of the cold start's one-qubit excess | the cold starts stop short of the maximum; most of the bias is the optimizer's |
| estimator | $\lvert\Delta D\rvert\le350$, and the one-qubit ratios agree within a quarter of the cold excess | both starts end at the same biased point, the maximum |
| cold start better | $\Delta D > +350$ | the biased point is the likelier one; the truth start stays near the truth (estimator's bias, and the optimizer does not leave the truth's neighbourhood) |
| mixed | anything else | |

- **Why 0.02 $n_{\rm id}$** [Inferred]:
  - It is small against the cold starts' shortfall of 0.23–0.53 $n_{\rm id}$ from the LAN expectation.
  - It is well above the stopping rule's resolution, about 26 deviance units per outer iteration (7.8).
- **What follows.**
  - *optimizer*: the biases of 7.11–7.18, and the bootstrap correction of 7.14, describe the optimizer. The next step is the optimizer (start, settings), not a statistical correction or a larger budget.
  - *estimator*: the biases are statistical. The plan continues with the slope-aware correction and the ×1 steps (ONE_QUBIT_BIAS_PLAN 8–11).

**Code and checks.**
- `35_rehearsal_4q.py fit --start truth`:
  - refused with `--exact` or a truth outside the model;
  - checks that the truth has the start's shapes;
  - stores the Kraus trajectory;
  - writes `start` to the JSON.
- Launcher step `stage3_rehearsal.sh truthstart`. Analysis: script 49, figure `4q_truth_start.png`.
- Smoke-tested on the laptop, with no optimization run:
  - the fit, with the optimizer replaced by a stub that asserts its initial point equals the truth (21 s at (3500, 40));
  - both refusals;
  - script 49 on three fake truth-start fits built to give each of the readings optimizer, estimator and cold start better, which it returned.
- Launcher dry run checked.

**Cost.** One run of the three fits on 6 cores of Baldur, at most about 4.7 h (the cap of 20 iterations); about 18 GB [Inferred]. Commands in [`../../baldur/README.md`](../../baldur/README.md).

### 7.20 Results of the truth-start test (2026-12-10)

[Numerical: Baldur, 2026-12-10 13:04–16:31, commit c240961, `stage3_rehearsal.sh truthstart`, 2 cores each; script 49, figure `4q_truth_start.png`; per-iteration numbers, convergence tail and per-gate pattern in the notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb), part 3.]

| truth-start fit | time, iterations, memory | cold start (7.10, 7.18) |
|---|---|---|
| `d0_T3_ts_fz1`, $m$ 430 | 1.56 h, 7 (tolerance), 5.7 GB | 2.33 h, 11 |
| `d1_T3_ts_fz1`, $m$ 430 | 1.57 h, 7 (tolerance), 5.7 GB | 2.13 h, 10 |
| `d0_T3_m10x_ts_fz1`, $m$ 4300 | 3.45 h, 15 (tolerance), 5.7 GB | 4.55 h, cap of 20 |

Script 49's checks pass: each pair was fitted to identical frequencies, and each truth start's initial deviance equals the truth's (within $10^{-7}$ deviance units).

**Answers in brief.**
1. **The pre-registered reading is "estimator" for all three pairs.** The cold-start fits reach the maximum of the likelihood; the biases of 7.11–7.18 are the estimator's, not the optimizer's.
   - $\Delta D = D(\text{truth start}) - D(\text{cold})$ = 0, +14 and −111, against the threshold of ±348.
   - The one-qubit ratios agree to 0.016, 0.016 and 0.003, against the allowed quarter of the cold excess (0.10, 0.10, 0.04).
   - **Caveat (added after review, 2026-12-10): the ΔD criterion cannot see the bias.**
     - Under LAN the whole shift of the small Choi eigenvalues is worth only 14–15 deviance units at $m = 430$ and 27–28 at $m = 4300$ (the sum of $(\text{excess}/\sigma)^2$ over the one-qubit and CZ–CZ eigenvalues, treated as independent) [Inferred: LAN].
     - That is far below the threshold of 348, and about one outer iteration of the T3 stopping rule's resolution: it stops when an iteration gains less than $10^{-3}$ of the reducible cost, here 22–27 deviance units.
     - So the reading rests on the ratios and on the direction of the drift at the stop (item 3), not on ΔD.
2. **Started at the truth, the fit leaves it and walks to the cold start's end point.**
   - The deviance falls by 8320, 8166 and 12 936 units.
   - The two end points of a pair are 0.23, 0.22 and 0.75 van Trees widths apart (root mean square over all elements of the Pauli transfer matrices, PTMs). Each is 0.88, 0.88 and 1.45 widths from the truth.
   - The per-gate one-qubit ratios of the two starts correlate at 0.997, 0.988 and 0.956. The gate-specific pattern of 7.18 belongs to the data, not to the start.
3. **The two starts end close together, but they do not bracket the maximum** (corrected after review, 2026-12-10).
   - The cold start comes down from above and the truth start climbs from below (Fig. 1b). They end 0.016 apart at $m = 430$, half the standard error of ±0.033 (script 48), and 0.003 apart at $m = 4300$ (±0.010).
   - At $m = 4300$, where both trajectories are stored, both still drift the same way at the stop, away from the truth. Over their last six iterations:
     - the one-qubit ratio rises by 0.0012 (cold) and 0.0016 (truth start) per iteration;
     - CZ–CZ falls by 0.0006 and 0.0010 per iteration.
   - At $m = 430$ the truth start still rises by 0.013 per iteration at the stop; the cold starts stored no trajectory.
   - So the maximum lies a little further from the truth than both end points [Inferred from the drift]: a longer run would most likely raise the one-qubit bias and deepen the CZ–CZ deficit slightly, not remove them.
   - CZ–CZ (0.956 against 0.966, 0.862 against 0.873, 0.903 against 0.903) and the SPAM error ratio (0.954 against 0.949, 0.947 against 0.936, 0.974 against 0.975) agree as closely.
4. **The one-qubit excess comes from the gates alone.** With freeze 1, outer iteration 0 moves only the gates, and the truth start's state and POVM (positive operator-valued measure) stay exactly at the truth.
   - After that one block the one-qubit ratio is already 1.34, 1.30 and 1.12: 84, 74 and 72 % of the final excess (Fig. 1b, shaded).
   - The deviance has made 68, 69 and 66 % of its total gain by then.
   - So the one-qubit excess does not need a trade with state preparation and measurement (SPAM).
5. **CZ–CZ behaves differently.** After iteration 0, with SPAM at the truth, it is at 1.09, 0.97 and 0.98. It drops to its final 0.86–0.96 only in iteration 1, the first in which the state and POVM move (Fig. 1c).
   - The SPAM error ends a few percent low at the same time.
   - Both fit noise moving from CZ–CZ and SPAM to elsewhere once SPAM is free [Inferred, not tested; the gates keep moving too, so iteration 1 does not isolate SPAM].
6. **The shortfall of $\Lambda/n_{\rm id}$ belongs to the maximum too.** The truth starts end at 0.479, 0.470 and 0.744, like the cold starts.
   - If the last two deviance decrements of each fit continue geometrically, the fits have 29–38 units left at $m = 430$ and 150 at $m = 4300$, that is 0.002 and 0.009 $n_{\rm id}$.
   - The shortfall from the LAN (local asymptotic normality) expectation of about $n_{\rm id}$ is about 9100 and 4400 units.
   - So the estimator is not yet in its asymptotic regime at these budgets [Inferred: the geometric tail is an assumption; the last decrements fell by factors 0.55–0.87 per iteration].

![Truth start](figures/4q_truth_start.png)

*Figure 1 (script 49). Cold start (dashed) and truth start (solid) on the same data: d0 at $m = 430$ (blue), d1 at $m = 430$ (orange), d0 at $m = 4300$ (green). (a) Deviance relative to the truth after every block, symmetric log scale; dotted: $-n_{\rm id}$, where the maximum would lie under LAN. (b) Mean one-qubit ratio after every outer iteration. Only the $m = 4300$ cold start stored its trajectory; the other two cold starts appear as their end values (diamonds). (c) The same for CZ–CZ. Shaded: outer iteration 0, in which only the gates move.*

#### What this changes

- **The open question of 7.18 is closed: it is the estimator.** Every bias number of 7.11–7.18 describes the statistics of the rank-4, completely positive maximum-likelihood estimator at these budgets. This holds for the one-qubit excess and its $M^{-0.40}$ law, the CZ–CZ deficit, the SPAM error and the loss of coverage.
  - The bootstrap of 7.14 resamples the right thing: it calibrates the estimator, not an optimizer artefact.
  - A better optimizer, start or setting cannot remove the bias. Only a statistical correction, a different estimator or more data can.
- **The optimizer is sound at four qubits for these fits.** The cold start finds the same maximum as a start at the truth, from the other side; it needs 1.3–1.6 times the iterations of the truth start.
  - This extends 7.11's "not the optimizer" from the early stop to the end point.
  - The T3 stopping rule cannot resolve the bias by the deviance (item 1). The drift at the stop points away from the truth, but only a fit with a stricter rule shows where it ends. Prepared, with the depth test: 7.21.
  - It holds for this truth and these settings (T3, freeze 1), not in general.
- **Mechanism, narrowed** [Inferred, not tested]. The one-qubit excess appears with SPAM held at the truth, so it is a property of the gate model given the data. That fits the candidate of 7.11: the small Kraus operators turn towards directions outside the truth's support, and positivity keeps only the part that adds weight.
  - The CZ–CZ deficit and the low SPAM error appear only once SPAM is free.
  - Neither is tested.
- **The plan continues on the estimator branch of 7.19:** the slope-aware correction and the ×1 steps (ONE_QUBIT_BIAS_PLAN 8–12). The depth test and the ×4/×1 truth-scale test, pinned for this result, are now worth deciding (ONE_QUBIT_BIAS_PLAN 12).

### 7.21 Plan: the depth test and the stopping-rule check (prepared 2026-12-10; results in 7.22)

Two questions remain before the one-qubit bias is treated as the estimator's at this budget (7.20):
1. **Depth.** Does the maximum sequence length change the bias at a fixed budget? Depth is the one design axis not yet tested, and the only open item that could still change how the device data are taken.
2. **Stopping rule.** At four qubits T3 stops when an outer iteration gains less than about 27 deviance units, while under LAN the whole bias is worth only 14–28 (7.20). Does a 10× stricter rule move the end points?

**Fits** (launcher steps `depth` and `strict`; analysis script 50, figure `4q_depth_stopping.png`). All use dataset 0, 430 shots per circuit ($10^6$ shots), freeze 1, and store the Kraus operators after every Kraus block.

| step | fit | design, rule, start | output | expected time [Inferred], memory |
|---|---|---|---|---|
| `depth` | `depth_L24` | (2300, 24), T3, cold | `rehearsal_4q/2026-12-10_N2300_L24/fits/d0_T3_fz1` | 1.5–2.5 h (cap), 3.8 GB (probe) |
| `depth` | `depth_L64` | (2300, 64), T3, cold | `rehearsal_4q/2026-12-10_N2300_L64/fits/d0_T3_fz1` | 3.5–6.3 h (cap), 8.7 GB (probe) |
| `strict` | `strict_d0_cold` | (2300, 40), strict, cold | `.../2026-12-03_provisional/fits/d0_strict_fz1` | 3–5 h, up to 8.5 h (cap 40), 6 GB |
| `strict` | `strict_d0_ts` | (2300, 40), strict, truth start | `.../fits/d0_strict_ts_fz1` | 2.5–4 h, up to 8.5 h, 6 GB |

- The `depth` step first sets up each folder: `35 setup --design 2300 24|64 --copy-truth-from` the rehearsal folder. It uses the same truth and the design run's sequences for that depth.
- The settings `strict` (`device_fit.OPTIMIZER_SETTINGS`) are T3 with relative precision $10^{-4}$ instead of $10^{-3}$ and a cap of 40 instead of 20. The absolute rule stays at 1 nat of estimated remaining decrease. At four qubits that is about 2.7 deviance units per iteration instead of 27. It is not the `tight` rule.
- The strict fits use the same data as `d0_T3_fz1` and `d0_T3_ts_fz1` (script 50 checks this).
- The two steps fit on Baldur's 8 cores together (about 25 GB of the 70 GB available). `depth` goes first; `strict` can start beside it with `FIRST_CORE=4`.

**Pre-registered predictions and readings** (script 50 docstring).

*Depth.* Predictions at $m = 430$, from the widths at the design prior:

| $L_{\max}$ | 24 | 40 | 64 |
|---|---|---|---|
| 7.11 rule (bias ∝ 1/u) | 1.572 | 1.436 | 1.365 |
| total shots alone (7.18) | 1.42 | 1.42 | 1.42 |
| one-qubit mean resolution $\bar u$ | 1.18 | 1.55 | 1.85 |
| one standard error of one fit's ratio [Inferred: d0/d1 spread at $L_{\max} = 40$ scaled with the widths] | 0.044 | 0.033 | 0.028 |

- **Per fit**, compared with the mean of d0 and d1 at $L_{\max} = 40$ (1.4195): "same" within 2 standard errors of the difference, about ±0.10 at 24 and ±0.07 at 64; otherwise "higher" or "lower".
- **Overall reading:**

| reading | condition | meaning |
|---|---|---|
| depth does not matter | both "same" | the total shots set the bias along depth too |
| deeper helps | $L_{\max} = 64$ "lower" | a deeper design reduces the bias; weigh it against its cost (1.6× fit time, longer circuits) |
| deeper hurts | $L_{\max} = 64$ "higher" | |
| resolution sets it | $L_{\max} = 24$ "higher", 64 "same" | the shallow design is worse, as the 7.11 rule says |
| mixed | anything else | |

- At $L_{\max} = 24$ the two predictions are about 3 standard errors apart. At $L_{\max} = 64$ they are only about 1.5 apart, so that fit tests "deeper helps" against "no effect", not the rule.

*Stopping rule.* With T3 the two starts end at 1.419 (cold) and 1.403 (truth start), both still drifting up.

| reading | condition | meaning |
|---|---|---|
| not the stopping rule | both strict end points ≥ 1.38 and within 0.03 of each other | a stricter rule does not reduce the bias (it may raise it slightly) |
| the stopping rule | both strict end points < 1.30 | the T3 end points were short of the maximum in the weight direction; 7.11–7.20 must be revisited |
| mixed | anything else | |

This refines the condition first written in ONE_QUBIT_BIAS_PLAN 12 ("within ±0.03 of 1.41"): a strict end point above 1.44 now also counts as "not the stopping rule", because the T3 drift points upward.

**Code and checks.**
- `device_fit.OPTIMIZER_SETTINGS["strict"]`.
- `35_rehearsal_4q.py fit --keep-trajectory`. Any setting other than T3 also stores the trajectory.
- `48_budget_bias_4q.py`: `eigenvalue_widths` and `analyse_fit` take the maximum length (default 40, output unchanged).
- Script 50.
- Launcher steps `depth` and `strict`.
- Smoke-tested on the laptop, with no optimization run:
  - both setups in a scratch folder;
  - the four fits with the optimizer replaced by a stub that checks the start (perturbed target or truth) and records the settings, freeze and trajectory flag. Labels, settings, trajectory storage, and identical data with `d0_T3_fz1` were all as intended.
  - script 50 on fabricated fits for three cases, which returned "depth does not matter" with "not the stopping rule", "deeper helps" with "the stopping rule", and "mixed" with "mixed".
- Launcher dry runs checked, including the refusal with too few cores.

### 7.22 Results of the depth test and the stopping-rule check (2026-12-11)

[Numerical: Baldur, 2026-12-10/11, launcher steps `depth` (cores 0–3) and `strict` (cores 4–7), 2 cores per fit, data in commit 3a888a8; script 50, figure `4q_depth_stopping.png`. The pre-registered readings are in 7.21. The power law in $L_{\max}$, panels (b), (d), (f) and the second table below were added after the runs (post hoc).]

| fit | design, rule, start | time, outer iterations (stop), memory |
|---|---|---|
| `N2300_L24/fits/d0_T3_fz1` | (2300, 24), T3, cold | 1.63 h, 12 (tolerance), 3.8 GB |
| `N2300_L64/fits/d0_T3_fz1` | (2300, 64), T3, cold | 3.29 h, 10 (tolerance), 8.7 GB |
| `d0_strict_fz1` | (2300, 40), strict, cold | 3.93 h, 18 (tolerance $10^{-4}$), 5.7 GB |
| `d0_strict_ts_fz1` | (2300, 40), strict, truth start | 3.26 h, 14 (tolerance $10^{-4}$), 5.7 GB |

Checks: the depth folders hold the rehearsal truth exactly (state, measurement and gates); the strict fits used the frequencies of `d0_T3_fz1` (script 50). No fit reached its cap.

**Answers in brief.**
1. **Depth: "deeper helps", and far more than either prediction.** At $10^6$ shots, 430 per circuit:

| $L_{\max}$ | 24 | 40 (d0, d1) | 64 |
|---|---|---|---|
| one-qubit ratio (± one standard error) | **1.815 ± 0.044** | 1.419, 1.420 (± 0.033) | **1.241 ± 0.028** |
| difference from depth 40, in standard errors of the difference | +8.1 | | −5.0 |
| pre-registered: 7.11 rule / total shots alone | 1.572 / 1.42 | 1.431 / 1.42 | 1.365 / 1.42 |
| one-qubit mean resolution $\bar u$ (widths at the design prior; depth 40 at the truth) | 1.18 | 1.57 | 1.85 |
| one-qubit excess per gate, in LAN widths σ | 2.87 | 1.94, 1.96 | 1.33 |
| coverage of the one-qubit survival elements (target 95 %) | 0.0 % | 23.6 %, 5.5 % | 57.3 % |
| CZ–CZ ratio (excess in σ) | 1.149 (+1.5) | 0.966 (−0.5), 0.873 (−1.8) | 0.861 (−2.2) |

   - Both pre-registered predictions are refuted. The "total shots alone" law of 7.18 (1.42 at every depth) misses by 8 and 5 standard errors. The 7.11 rule (bias ∝ 1/u) gets the direction right but misses by 5.5 and 4.4.
   - **The excess falls as $L_{\max}^{-1.27}$** (pairwise −1.30 from 24 to 40, −1.18 from 40 to 64; Fig. 1b). The LAN widths fall only as $L_{\max}^{-0.46}$ (from $\bar u$), so the excess in σ falls too, as $L_{\max}^{-0.78}$. [Post hoc; three depths, one dataset each at 24 and 64.]
   - **Depth 64 at $10^6$ shots matches depth 40 at $4\times10^6$.** The existing fit `d0_T3_m4x_fz1` at (2300, 40) gives 1.232 (CZ–CZ 0.886) against 1.241 (CZ–CZ 0.861) here. The shot law of 7.18, $(M/10^6)^{-0.40}$, gives the same: $(0.241/0.4195)^{-1/0.40} = 4.0$ times the shots.
   - Combined [Inferred: the product form is not tested; depth was varied only at $M = 10^6$, and $M$ only at depth 40]: ratio $-\,1 \approx 0.42\,(M/10^6)^{-0.40}\,(L_{\max}/40)^{-1.27}$. In this form a factor in $L_{\max}$ is worth that factor to the power 3.2 in shots.
2. **Every one-qubit gate moves the same way** (Fig. 1f). At depth 24 all eight lie above their depth-40 value; at depth 64 six of eight lie below.
   - The gate-specific pattern does not carry across depth. The per-gate ratios correlate at −0.25 to +0.20 between depths, against 0.76 between d0 and d1 on the same circuits. So the pattern belongs to the circuit set rather than to the gates [Inferred]. **Corrected in 7.24 item 7:** at $10^7$ the pattern repeats on a different circuit set (correlation 0.92), and d0/d1 at depth 64 correlate at only 0.22, so it belongs to the gates.
3. **CZ–CZ is not helped by depth.** It goes from 15 % high at depth 24 to 14 % low at depth 64. The step from 40 to 64 is about one standard error of the CZ–CZ excess (0.9 σ, from the d0/d1 spread); the step from 24 to 40 is about 2.4.
   - The incoherent weight summed over all nine gates follows the one-qubit gates: 1.63, 1.29/1.27 and 1.14 times the truth's.
   - The SPAM (state preparation and measurement) error ratio is 0.873, 0.949/0.936 and 0.927: low at every depth, lowest at 24.
4. **$\Lambda/n_{\rm id}$ does not depend on depth:** 0.482, 0.479/0.471 and 0.487. It rose with shots (0.62 at 4×, 7.11). So the shortfall of $\Lambda$ is not tied to the one-qubit bias [Inferred].
5. **The depth fits are converged well enough for this reading** (Fig. 1d). Both come down from above, as the cold start at depth 40 does.
   - Depth 24: the last three steps of the one-qubit ratio are −0.009, −0.009 and −0.003 per iteration; the deviance decrements 40, 32 and 17 units.
   - Depth 64: −0.008, −0.007 and +0.001; decrements 65, 37 and 23.
   - At depth 40 the stricter rule moved the cold end point by only +0.002 (item 6). A geometric continuation of the last steps leaves at most about 0.02 at either depth [Inferred], against effects of +0.40 and −0.18.
6. **Stopping rule: "not the stopping rule".** The two strict end points are 1.421 (cold) and 1.418 (truth start), 0.003 apart.

| settings, start | one-qubit | CZ–CZ | SPAM | deviance $D$ | $\Lambda/n_{\rm id}$ | time, iterations |
|---|---|---|---|---|---|---|
| T3, cold | 1.419 | 0.966 | 0.949 | 27 016.5 | 0.479 | 2.33 h, 11 |
| T3, truth start | 1.403 | 0.956 | 0.954 | 27 016.8 | 0.479 | 1.56 h, 7 |
| strict, cold | 1.421 | 0.966 | 0.950 | 26 971.2 | 0.481 | 3.93 h, 18 |
| strict, truth start | 1.418 | 0.964 | 0.952 | 26 974.6 | 0.481 | 3.26 h, 14 |

   - The strict rule gains 45 and 42 deviance units over T3. The geometric tail left at its stop is 9–11 units.
   - It moves the one-qubit ratio by +0.002 (cold) and +0.016 (truth start), and closes the gap between the starts from 0.016 to 0.003.
   - The strict fits repeat the T3 fits exactly up to the T3 stop (same one-qubit ratio and deviance at that iteration), so their trajectories show what the extra iterations add.
   - So the maximum's one-qubit ratio is 1.42 at (2300, 40), $10^6$ shots. The T3 cold start had already reached it; the T3 truth start was 0.016 short, half a standard error.
   - 7.20 inferred from the drift that the maximum lies a little further from the truth. That holds for the one-qubit ratio (+0.002, +0.016). It does not hold for CZ–CZ at $m = 430$: the cold end point stays at 0.966, and the truth start rises from 0.956 to 0.964.

![Depth test and stopping-rule check](figures/4q_depth_stopping.png)

*Figure 1 (script 50). (a) Mean one-qubit ratio against the maximum sequence length at 2300 circuits and $10^6$ shots, one standard error; dashed: the 7.11 rule; dotted: total shots alone (7.18). (b) The excess, ratio − 1, on log axes, with the weighted power law (depth 40: mean of d0 and d1) and the rule. (c) CZ–CZ ratio. (d) One-qubit ratio after every outer iteration of the depth fits; depth 40 from the strict cold fit, which repeats the T3 fit up to its stop (diamond). (e) The stopping-rule check: T3 (grey, hidden under strict where they coincide) and strict (blue), cold start (dashed) and truth start (solid). (f) Every one-qubit gate at every depth; depth 40 the mean of d0 and d1. Panels (b), (d) and (f) are post hoc.*

#### What this changes

- **Depth is the strongest lever on the one-qubit bias found so far.** The "total shots alone" law of 7.18 holds only at a fixed depth. The rule of 7.11 is refuted along depth as well.
  - Going from depth 40 to 64 halves the one-qubit excess (0.42 → 0.24) at the same $10^6$ shots and the same number of circuits.
  - The same gain in shots would need about $4\times10^6$ shots, 4 times the device time for the shots.
- **It does not give honest error bars on its own.** At depth 64 the excess is still 1.3 σ, the coverage of the one-qubit survival elements 57 %, and CZ–CZ 2.2 σ low. A correction such as R6, or the slope-aware correction of 7.14, is still needed at any tested depth.
- **The choice of design D2 (6.9) is worth reopening.** (2300, 64) was "not recommended" for its fit time (6.3 h projected at the cap, so a bootstrap of only $B = 30$ within 48 h) and for 16 % less error than (2300, 40). Measured now:
  - the fit took 3.29 h in 10 iterations (1.4–1.5 times the depth-40 fits of 2.1–2.3 h) and 8.7 GB;
  - so a bootstrap of $B = 50$ on 4 workers would take about 13 rounds of 3.3–4.3 h, 43–56 h [Inferred: replicate fits took up to 1.3 times the original fit in 7.14];
  - leakage at depth 64 remains a model risk (risk table, Section 5): it is outside the model, and the tests with truths outside the model (7.9) ran at depth 40 only;
  - circuit duration on the device has not been checked.
- **Deeper still is untested.** The power law would give 1.14 at depth 96 and 1.10 at 128 [Inferred: extrapolated, and the depth rule of 3.4 puts the most informative depth at about 68 for the ×2 prior]. Fisher widths at those depths have not been computed.
- **The stopping rule stays T3** for the device fits and the bootstrap. The strict rule costs 1.7–2.1 times the fit time for +0.002 at the cold start. Every T3 cold-start number of 7.11–7.20 stands.
- **Mechanism** [Inferred, not tested]: depth shrinks the bias faster than it shrinks the LAN widths. So the bias is not set by the LAN widths of the small eigenvalues, as 7.18 already found across designs. Longer sequences may constrain each gate's total incoherent weight more directly than its individual Kraus directions.

### 7.23 Plan: depth and shots together, and whether CZ–CZ gets worse with depth (prepared 2026-12-12; results in 7.24)

**New constraint (2026-12-12).** The user and their coauthor raised the device budget from $10^6$ to slightly above $10^7$ shots. At 2300 circuits that is about 4300–4350 shots per circuit, within the limit of $10^4$.

**Questions.**
1. **Does the depth gain of 7.22 survive at about $10^7$ shots?** At depth 40, $10^7$ shots give 1.164 (7.18); depth 64 gave 1.241 at $10^6$. If the two laws multiply, depth 64 at $10^7$ gives 1.096 [Inferred: the product form is untested].
2. **Does CZ–CZ get worse with depth, because it is the noisiest gate?** The hypothesis is the user's: the deep circuits that carry information on CZ–CZ might decay too far.
3. **Does a second dataset at depth 64 confirm the depth effect** (option A of ONE_QUBIT_BIAS_PLAN 13)?

**Background: CZ–CZ across all fits so far** [Numerical: scratch analysis on the fits of 7.10–7.22, script 48's `analyse_fit`]. Ratio $w(\text{estimate})/w(\text{truth})$, truth $w = 14.2\times10^{-3}$; excess in LAN widths σ; coverage of its survival elements within ±1.96 van Trees widths (target 95 %).

| fit | total shots $M$ | CZ–CZ ratio | CZ–CZ excess in σ | CZ–CZ resolution $\bar u$ | CZ–CZ coverage |
|---|---|---|---|---|---|
| (2300, 40) d0, d1 | $1.0\times10^6$ | 0.966, 0.873 | −0.5, −1.8 | 4.6 | 97 %, 60 % |
| (2300, 40) 4×, 5× | $4.0, 4.9\times10^6$ | 0.886, 0.903 | −3.1, −3.0 | 9.2, 10.3 | 13 %, 20 % |
| (2300, 40) 10× | $9.9\times10^6$ | 0.903 | −4.2 | 14.5 | 6 % |
| (3500, 40) 10× | $9.8\times10^6$ | 0.905 | −5.1 | 17.6 | 8 % |
| (2300, 24) | $1.0\times10^6$ | 1.149 | +1.5 | 3.4 | 50 % |
| (2300, 64) | $1.0\times10^6$ | 0.861 | −2.2 | 5.3 | 47 % |
| (2300, 40), exact probabilities | — | 0.999 | | | |

- **In ratio, CZ–CZ does not get worse with shots.** It stays about 10 % low from $10^6$ to $10^7$, an absolute deficit of $1.4$–$1.6\times10^{-3}$ at every shot level from 4× up.
- **Relative to its error bar it does get worse.** The error bar shrinks as $M^{-1/2}$, the deficit does not. So the excess grows from about −1 σ to −4 and −5 σ, and the coverage falls from 60–97 % to 6–8 %. More shots make the CZ–CZ estimate more precise, but not more honest.
- **With depth, the ratio falls from 1.15 (depth 24) to 0.92 (40, mean of d0 and d1) and 0.86 (64).** The step 24 → 40 is about 2.4 standard errors. The step 40 → 64 is within one standard error: the scatter of one fit at $10^6$ is about 0.066 (d0 against d1 at depth 40).
- **It is not an identifiability or information problem.**
  - With exact probabilities the fit recovers CZ–CZ (0.999).
  - CZ–CZ is the best-resolved gate. Its small eigenvalues are about three times the one-qubit gates', so $\bar u$ = 4.6 against 1.6 at $10^6$.
  - Its resolution still rises with depth at the same pace as the one-qubit gates': at the ×2 prior, 3.29 → 4.39 → 5.17 against 1.18 → 1.54 → 1.84 for depth 24 → 40 → 64. This is the design point's own prior, so it differs slightly from the truth-based 3.37/4.58/5.30 of 7.22.
  - So up to depth 64 there is no sign that the deep circuits starve CZ–CZ of information. The heuristic of 3.4 gives $L^*\approx28$ for CZ–CZ alone, but that applies to sequences of CZ–CZ only. A random sequence of length $L$ holds about $L/9$ CZ–CZ layers, so its decay is set by the average rate, $L^*\approx68$ at ×2 [Inferred].
- **A competing explanation** (7.20, item 5): the deficit appears only once the state and POVM (positive operator-valued measure) move, and the SPAM (state preparation and measurement) error also ends 2–13 % low in every sampled fit (0.873–0.975 of the truth's). That fits a trade of noise between CZ–CZ and SPAM [Inferred, not tested].
  - Depth could act through this trade as well. A design spreads its 2300 circuits evenly over lengths 0 to $L_{\max}$, about 36 per length at depth 64 and 18 at 128. So deeper designs have fewer of the short circuits that pin down SPAM [Inferred].

**Runs** (launcher steps `depth64` of `stage3_rehearsal.sh` on cores 0–3 and `deep` of `stage2_design.sh` on cores 4–7; analysis script 51, figure `4q_depth_and_shots.png`):

| step | job | what | output | time, memory [Inferred] |
|---|---|---|---|---|
| `depth64` | `depth64_d1` | (2300, 64), dataset 1, 430 per circuit ($10^6$), T3, cold, freeze 1, trajectory | `2026-12-10_N2300_L64/fits/d1_T3_fz1` | 3.3 h, 8.7 GB (as d0) |
| `depth64` | `depth64_m10x` | (2300, 64), dataset 0, 4300 per circuit ($9.9\times10^6$), same settings | `.../fits/d0_T3_m10x_fz1` | 5.5–7 h (cap 20 at about 1270 s per iteration: depth 64 at 1184 s, plus the 7 % that 10× added at depth 40), 8.7 GB |
| `deep` | 4 points | Fisher design evaluations (2300, 96) and (2300, 128), priors ×1 and ×2, 1 core each | `design_4q/2026-12-03_provisional/points/N2300_L{96,128}_x{1,2}` | 30–60 min, about 7 GB each (24–64: 28–32 min and 7.1 GB on 2 cores, nearly independent of depth) |

- **Why more shots per circuit, not more circuits:**
  - At depth 40 and about $10^7$ shots, 2300 and 3500 circuits gave the same one-qubit ratio (1.164, 1.167) and CZ–CZ ratio (0.903, 0.905), 7.18.
  - More circuits cost 1.5 times the fit time and more device jobs, and they narrowed the error bars without reducing the bias: one-qubit coverage 8 % against 19 %.
  - Shot factor 10 (4300 per circuit) matches the depth-40 fit `d0_T3_m10x_fz1` exactly. "Slightly above $10^7$" (4350 per circuit) differs by 1 % in $M$, 0.4 % in the excess.
- **T3, cap 20, kept for comparison with the depth-40 10× fit**, which also stopped at the cap. The trajectory is stored, so the drift at the stop is visible. No other setting is changed (the stricter rule of 7.22 moved the cold end point by 0.002).
- All jobs together need about 46 GB of the 70 GB available [Inferred: 2 × 8.7 + 4 × 7.1].

**Pre-registered predictions and readings** (script 51 docstring; E = one standard error, scaled by script 48 from the d0/d1 spread at depth 40).

*A, replication at $10^6$*: d1 at depth 64 against the depth-40 mean 1.4195, with script 50's rule: "depth effect confirmed" if lower by more than 2 E of the difference (about 0.07); "not confirmed" if within; "contradicted" if higher.

*10× at depth 64, one-qubit*: product form 1.096 (prediction error about 0.011, fit error about 0.009; together 0.014).

| reading | one-qubit ratio |
|---|---|
| better than combined | < 1.068 |
| shots and depth combine | 1.068–1.124 |
| depth gain shrinks with shots | 1.124–1.146 |
| depth gain lost at $10^7$ | ≥ 1.146 (within 2 E of the depth-40 value 1.164) |

*10× at depth 64, CZ–CZ (question 2)*: against the depth-40 mean at about $10^7$, 0.904. The error of one fit is about 0.021 [Inferred: 0.066 at $10^6$ scaled by $\sqrt{1/10}$; the two fits at $10^7$ differ by only 0.002], 0.026 for the difference.

| reading | CZ–CZ ratio |
|---|---|
| CZ worse at depth | < 0.852 |
| CZ unchanged by depth | 0.852–0.956 |
| CZ better at depth | > 0.956 |

*B, information against depth (question 2, the mechanism)*. The mean resolution $\bar u$ of the one-qubit and CZ–CZ small eigenvalues at depths 24–128, each point at its own prior. The peak depth of a gate class is the smallest depth whose $\bar u$ lies within 2 % of its largest.
- **"CZ saturates first":** at ×2, CZ–CZ peaks at a smaller depth than the one-qubit gates. This supports the hypothesis in its information form.
- **"No earlier CZ saturation":** otherwise.

**Not prepared, proposed to test the competing explanation:** a fit with SPAM held at the truth.
- What: start at the truth with `--freeze-outer 20` (freezing holds the state and POVM and suspends the stopping rule, so the gates are fitted for 20 iterations with SPAM exact), on the data of `d0_T3_m10x_fz1` at (2300, 40), where the CZ–CZ scatter is small.
- Cost: no new code; about 3–4.5 h on 2 cores [Inferred].
- Reading: CZ–CZ within about ±0.04 of 1.0 would point to the trade with SPAM; about 0.90 would point to the gate model itself.
- It cannot be used on the device, where SPAM is unknown: it is a diagnostic of the mechanism only.

**Code and checks.**
- Script 51 (new).
- Launcher steps `depth64` (stage 3) and `deep` (stage 2).
- No change to the fit code.
- Smoke-tested on the laptop, with no optimization or design evaluation run:
  - the two fits with the optimizer replaced by a stub, in a scratch copy of the depth-64 folder: labels `d1_T3_fz1` and `d0_T3_m10x_fz1`, dataset, 4300 shots per circuit, stored trajectory, and data different from d0's;
  - script 51's readings on synthetic numbers at both sides of every band edge, and end to end on fabricated fits and design points;
  - circuit generation at depth 96 and 128;
  - both launchers' dry runs, including the refusal of `depth64` with too few cores.

### 7.24 Results of depth and shots together (2026-12-13)

[Numerical: Baldur, 2026-12-12/13, launcher steps `depth64` (cores 0–3) and `deep` (cores 4–7), data in commit 014d7e3; script 51, figure `4q_depth_and_shots.png`. The readings are those pre-registered in 7.23. The SPAM and $\Lambda$ table, the drift at the cap, the per-gate correlations and panel (d)'s depth-40 curve were added after the runs (post hoc).]

**Correction (2026-12-13, 7.26).** All coverages at 4×, 5× and 10× the shots in this section and in 7.17–7.23 used van Trees widths at 430 shots per circuit scaled by $1/\sqrt{F}$. That scaling makes them too narrow: at 4300 shots the exact median van Trees width is 1.66–1.70 times the scaled one. With the better widths of 7.26, the one-qubit survival coverage at $10^7$ is about 78 % at depth 64 and 58 % at depth 40 (scaled: 41 % and 19 %), and CZ–CZ's about 28 % and 31 % (scaled: 10 % and 6 %). Every ratio, every excess in LAN widths σ, and every reading stand.

| run | what | time, iterations (stop), memory |
|---|---|---|
| `N2300_L64/fits/d1_T3_fz1` (A) | (2300, 64), dataset 1, $10^6$ shots | 3.25 h, 10 (tolerance), 8.9 GB |
| `N2300_L64/fits/d0_T3_m10x_fz1` | (2300, 64), dataset 0, 4300 per circuit, $9.9\times10^6$ shots | 6.92 h, 20 (cap), 8.7 GB; about 1300 s per iteration (planned 1270) |
| `points/N2300_L{96,128}_x{1,2}` (B) | Fisher design evaluations | 52–54 min each on 1 core, 6.9 GB |

**Answers in brief.** All three pre-registered readings came out on the expected side, none near an edge:

| question | reading | measured | band or reference |
|---|---|---|---|
| A: second dataset at depth 64, $10^6$ | **depth effect confirmed** | 1.242 ± 0.028 (d0: 1.241); −0.177 ± 0.036 from the depth-40 mean, 4.9 E | lower by more than 2 E |
| 10×, one-qubit | **shots and depth combine** | **1.101 ± 0.009** | 1.068–1.124; product form 1.096; depth 40 at the same shots 1.164 |
| 10×, CZ–CZ | **CZ unchanged by depth** | **0.906** | 0.852–0.956; depth 40 at about $10^7$: 0.903, 0.905 |
| B: does CZ–CZ's information peak first? | **no earlier CZ saturation** | peak depth 128 for both classes | CZ–CZ peak smaller than one-qubit |

1. **Depth 64 at about $10^7$ shots gives the smallest one-qubit bias so far: 1.101** (Fig. 1a). The product form $\text{ratio}-1 \approx 0.42\,(M/10^6)^{-0.40}\,(L_{\max}/40)^{-1.27}$ of 7.22 predicted 1.096. It was untested, and is now confirmed at this one point, within 0.4 of the combined error (0.014).
   - Depth reduces the excess by the same factor at both shot levels: 0.101/0.164 = 0.62 at $10^7$, against 0.24/0.42 = 0.58 at $10^6$ (error of each about ±0.07).
   - **The error bars become more honest with depth, not only smaller.** At $10^7$ the one-qubit excess is 1.75 σ at depth 64 against 2.40 σ at depth 40; the coverage of the one-qubit survival elements is 41 % against 19 % (target 95 %).
2. **A confirms the depth effect at $10^6$.** d0 and d1 at depth 64 agree almost exactly: 1.241 and 1.242, CZ–CZ 0.861 and 0.867, coverage 57 % and 50 %.
3. **CZ–CZ does not get worse with depth** (Fig. 1b). This answers the user's question of 2026-12-12: no, not at depth 40 → 64.
   - At about $10^7$, three fits at two depths and two designs give 0.903, 0.905 and 0.906, a spread of 0.003. The pre-registered error of one fit was 0.021, so the data are tighter than the band assumed.
   - At $10^6$ the mean falls from 0.92 (depth 40: 0.966, 0.873) to 0.864 (depth 64: 0.861, 0.867). That is about 1.2 pooled standard errors (pooled per-fit spread 0.047), so it is not significant. The $10^7$ fits show no depth effect at all.
   - So CZ–CZ's estimate tends to about 0.90 of the truth at depth 40 and 64 alike. What stays depth-independent is a deficit of about $1.4\times10^{-3}$ in $w$. Relative to the shrinking error bar it is −4.7 σ at depth 64 (−4.2 at depth 40), with coverage 10 % (6 %).
4. **Information on CZ–CZ does not saturate first** (B; Fig. 1c). Mean resolution $\bar u$ at 430 shots per circuit, each point at its own prior:

| $L_{\max}$ | 24 | 40 | 64 | 96 | 128 |
|---|---|---|---|---|---|
| one-qubit, ×2 | 1.18 | 1.54 | 1.84 | 2.03 | 2.08 |
| CZ–CZ, ×2 | 3.29 | 4.39 | 5.17 | 5.68 | 5.82 |
| one-qubit, ×1 | 0.78 | 1.04 | 1.27 | 1.46 | 1.55 |
| CZ–CZ, ×1 | 2.17 | 2.95 | 3.57 | 4.09 | 4.32 |

   - Both classes rise at the same relative pace at every step. At ×2: +10 % from 64 to 96 for both, then +2.5 % from 96 to 128 for both. At ×1: +15 % and +6 % for both.
   - By the 2 % rule both peak at 128; depth 96 lies only 2.4 % below. **Both saturate together, at about 96–128 at ×2,** and still rise at 128 at ×1.
   - The depth rule of 3.4 placed the most informative depth at about 68 (×2). The measured saturation is later, at about 100 or more. Its value for CZ–CZ alone (28) does not apply to random sequences, as 7.23 argued [Inferred from the table: CZ–CZ follows the one-qubit curve].
   - The information grows much more slowly than the bias falls. From 40 to 64, $\bar u$ rose by 18–20 % while the one-qubit excess fell by 42 % ($10^6$) and 38 % ($10^7$). So these resolutions cannot predict the bias at depth 96 or 128.
5. **The capped 10× fit is close to converged, with a small slow drift** (Fig. 1d). Its ratios zigzag between iterations, so the drift is measured on means over pairs of iterations, over the last eight iterations:
   - CZ–CZ falls by −0.0027, −0.0020 and −0.0016 per pair. A geometric continuation leaves −0.006, to about 0.900 [Inferred]. At depth 40 the same estimate leaves −0.001. Either way it stays inside "unchanged by depth".
   - The one-qubit ratio rises by +0.0010, +0.0018 and +0.0022 per pair, and the steps are not shrinking, so no remainder can be estimated.
     - At that rate, another 20 iterations would add about +0.02, to 1.12, still inside "combine" (upper edge 1.124) [Inferred: linear continuation].
     - The depth-40 10× fit drifts the same way (+0.0007, +0.0013), and both stopped at the same cap, so the comparison is like for like.
   - The direction agrees with 7.20 and 7.22: the maximum lies slightly further from the truth than the T3 stop.
6. **SPAM and $\Lambda$** (post hoc):

| fit | SPAM error ratio | $\Lambda/n_{\rm id}$ |
|---|---|---|
| (2300, 40) d0, d1, $10^6$ | 0.949, 0.936 | 0.479, 0.471 |
| (2300, 40) 4×, 5×, 10× | 0.965, 0.967, 0.975 | 0.624, 0.644, 0.738 |
| (3500, 40) 10× | 0.967 | 0.772 |
| (2300, 64) d0, d1, $10^6$ | 0.927, 0.913 | 0.487, 0.485 |
| (2300, 64) 10× | 0.982 | 0.758 |

   - $\Lambda/n_{\rm id}$ depends on the shots, not the depth, at $10^7$ as at $10^6$ (7.22 item 4).
   - With 10× the shots, SPAM comes closer to the truth (0.98), but CZ–CZ stays 10 % low. At depth 64, though, CZ–CZ also rose from 0.864 to 0.906 while SPAM rose from 0.92 to 0.98. So these numbers neither confirm nor rule out the trade with SPAM of 7.23; the SPAM-held fit proposed there would.
7. **The per-gate pattern belongs to the gates, not to the circuit set: a correction of 7.22 item 2** (post hoc).
   - At about $10^7$ the per-gate one-qubit ratios at depth 40 and depth 64 correlate at **0.92**, on different circuit sets. Rx QB2 and Ry QB1 have the largest excess at both depths: 1.246 and 1.303 at depth 40, 1.144 and 1.218 at depth 64.
   - At $10^6$ the pattern is mostly noise. d0 and d1 at depth 64 correlate at only 0.22, so the 0.76 at depth 40 that 7.22 used was largely chance with eight gates.
   - The per-gate excess correlates only weakly with the truth's own weight (−0.5 and −0.4; eight gates). So the pattern is a property of the truth's gates beyond their total incoherent weight [Inferred].

![Depth and shots together](figures/4q_depth_and_shots.png)

*Figure 1 (script 51).*
- *(a) Mean one-qubit ratio against total shots at depth 40 (light) and 64 (dark), one standard error. Dashed: the shot law $(M/10^6)^{-0.40}$ through each depth's $10^6$ point. Hollow star: the pre-registered product form for depth 64 at 10×. Square: (3500, 40).*
- *(b) CZ–CZ ratio. Grey band: "CZ unchanged by depth". The three points at $10^7$ overlap.*
- *(c) Mean resolution $\bar u$ against depth, one-qubit (blue) and CZ–CZ (orange), at the ×2 (solid) and ×1 (dashed) priors. Dotted lines: the depth rule of 3.4.*
- *(d) One-qubit (blue) and CZ–CZ (orange) ratios after every outer iteration: A (dashed), depth 64 at 10× (solid), depth 40 at 10× (dotted, post hoc).*

#### What this changes

- **The user's hypothesis, that CZ–CZ suffers at depth because it is the noisiest gate, is not supported** in either form tested:
  - its estimate is the same at depth 40 and 64 at $10^7$;
  - its information keeps pace with the one-qubit gates up to 128.
  
  The CZ–CZ deficit of about 10 % is independent of depth and shots from $4\times10^6$ up. With exact probabilities it is recovered (0.999), so it comes from the estimator on noisy data. The trade with SPAM remains the open explanation [Inferred, not tested].
- **Candidate device design: (2300, 64) at 4300 shots per circuit**, about $9.9\times10^6$ shots. Against (2300, 40) at the same shots, it gives:

  | | (2300, 64) | (2300, 40) |
  |---|---|---|
  | one-qubit ratio | 1.10 | 1.16 |
  | one-qubit coverage | 41 % | 19 % |
  | CZ–CZ | 0.906 | 0.903 |
  | fit time | 6.9 h | 4.6 h |
  | memory | 8.7 GB | 5.7 GB |

  Not decided. Open costs:
  - a bootstrap of $B = 50$ on 4 workers would take about 13 rounds of 7–9 h, 90–120 h [Inferred: replicate fits up to 1.3 times the original, 7.14];
  - leakage and circuit duration at depth 64 are unchecked (7.22).
- **A bias correction is still required at any tested setting:**
  - CZ–CZ coverage is 10 % and its excess −4.7 σ;
  - the one-qubit coverage is 41 %.
  
  The slope-aware correction of 7.14 was calibrated at (2300, 40), $10^6$, and would need re-checking at the new operating point.
- **Deeper than 64 is open.**
  - Information saturates at about 96–128 (×2).
  - The bias fell faster than the information grew up to 64. Extrapolating the power law gives 1.06 at depth 96 and 1.04 at 128 at $10^7$ [Inferred: extrapolated beyond the measured depths, into the range where $\bar u$ flattens].
  - A fit at (2300, 96) would take about 1900–2000 s per iteration, 10–11 h at the cap, and 12–13 GB [Inferred: per-iteration time and memory grow about linearly with $L_{\max}$ from 24 to 64].

### 7.25 What the Fisher information says about deeper designs (2026-12-13)

[Numerical: the design points (2300, $L_{\max}$) at ×1 and ×2: depths 24–64 from round 1 (2026-12-04), 96 and 128 from launcher step `deep` (2026-12-12, commit 014d7e3). Script 53, figure `4q_deep_design.png`; notebook [`../design_wave1_4q.ipynb`](../design_wave1_4q.ipynb), part 2. Fisher predictions only, no fit. Reading B of 7.23 is in 7.24 item 4; everything else here is post hoc.]

Widths are 95 % half-widths $1.96\sigma$ in units of $10^{-3}$, against $\delta = 10$. At 430 shots per circuit they are per element. At 4300 they come from the stored shot grid, which holds the exact worst and median van Trees width at every $m$.

| $L_{\max}$ (×2) | worst vT, 430 | median vT, 430 | worst vT, 4300 | median vT, 4300 | $m_{\rm LAN}/m$ at 430 | $\bar u$ one-qubit / CZ–CZ | $\lambda_{\min}/\lambda_{\max}$ | outcomes $mp<5$ at 430 | evaluation |
|---|---|---|---|---|---|---|---|---|---|
| 24 | 5.77 | 2.76 | 2.37 | 1.50 | 1.27 | 1.18 / 3.29 | 7.4e-6 | 10.1 % | 0.51 h, 2 cores |
| 40 | 4.30 | 2.41 | 1.81 | 1.29 | 0.67 | 1.54 / 4.39 | 1.4e-5 | 6.2 % | 0.47 h |
| 64 | 3.61 | 2.21 | 1.54 | 1.16 | 0.45 | 1.84 / 5.17 | 1.9e-5 | 4.0 % | 0.53 h |
| 96 | 3.24 | 2.09 | 1.40 | 1.09 | 0.35 | 2.03 / 5.68 | 2.3e-5 | 2.6 % | 0.87 h, 1 core |
| 128 | 3.10 | 2.04 | 1.36 | 1.05 | 0.33 | 2.08 / 5.82 | 2.4e-5 | 2.0 % | 0.89 h, 1 core |

At ×1 the worst width at 4300 is 1.90, 1.35, 1.11, 0.96 and 0.89; the share of outcomes with $mp<5$ at 430 is 43, 33, 22, 15 and 11 %. Peak memory is 6.9–7.1 GB at every depth.

1. **The target $\delta$ is not binding at any depth.** At $10^6$ shots the worst element is 3.1–5.8, at $10^7$ 1.4–2.4: 4 to 7 times below $\delta$.
2. **Every Fisher quantity shows the same diminishing returns** (Fig. 1d). Per step 24 → 40 → 64 → 96 → 128 at ×2:
   - the worst element width at 4300 shrinks by 24, 15, 9 and 3 %;
   - the data-only (LAN) median width of the survival entries shrinks by 22, 15, 8.5 and 2.5 % (one-qubit; CZ–CZ alike);
   - $\bar u$ rises by 31, 19, 10 and 3 %.

   So at ×2 the information saturates at about 96–128. At ×1 it still gains 6–8 % from 96 to 128, consistent with $L^*\approx136$ from the depth rule of 3.4. At ×2 that rule predicted 68; the measured saturation is later.
3. **The survival entries' van Trees widths are set by the prior** (Fig. 1b). These are the entries with target ±1, which carry the decay and the bias.
   - At depth 64, ×2, 430 shots: median vT 1.24 (one-qubit) and 1.82 (CZ–CZ), against LAN 4.97 and 5.15. The data alone constrain them about 3–4 times less well than the van Trees width says.
   - Their vT widths barely change with depth (−3 %, −3 %, −1 %, 0 % per step for the one-qubit entries), while their LAN widths shrink like everything else.
   - The other entries lean on the prior less: median vT 2.31 against LAN 5.74.
   - This is where the bias sits (7.24, 7.26). A plausible link is that the likelihood anchors these entries least, so a small pull moves them most [Inferred, not tested].
4. **The worst element relies less on the prior with depth:** $m_{\rm LAN}/m$ falls from 1.27 to 0.33 at 430 shots, and is 0.03–0.13 at 4300. Conditioning improves 3× from depth 24 to 128, and rare outcomes fall from 10 % to 2 % (×2).
5. **What it means for a fit deeper than 64.**
   - The Fisher gains from 64 to 96 are about 9–10 %, and from 96 to 128 under 3 %.
   - Up to 64, the bias fell faster than any width: from 40 to 64 the excess fell by about 40 % while $\bar u$ rose 19 % (7.24 item 4). The Fisher information therefore cannot predict the bias at 96.
   - The power law extrapolates to 1.06 at depth 96 [Inferred]. A fit there would cost about 10–11 h at the cap and 12–13 GB [Inferred: linear in $L_{\max}$ from 24–64].
   - Leakage and circuit duration grow with depth and are outside the model (Section 5).

![Deeper designs](figures/4q_deep_design.png)

*Figure 1 (script 53).*
- *(a) Worst (thick) and median (thin) $1.96\sigma_{\rm vT}$ of the 587 520 PTM elements against $L_{\max}$, at 430 (light) and 4300 (dark) shots per circuit, priors ×2 (solid) and ×1 (dashed); $\delta = 10$ is off the scale.*
- *(b) Median width by kind of entry at 430 shots, ×2: van Trees (solid) and LAN (dashed).*
- *(c) Prior reliance $m_{\rm LAN}/m$ of the worst element.*
- *(d) Gain per step in $L_{\max}$ at ×2: worst element width at 4300, LAN median of the survival entries, and the rise of $\bar u$.*

### 7.26 Is (2300, 64) at 4300 shots per circuit enough for all nine gates? PTM elements and error generators (2026-12-13)

[Numerical: the six fits of 7.10, 7.18, 7.22 and 7.24 at (2300, 40) and (2300, 64), $10^6$ (d0, d1) and $9.9\times10^6$ shots (d0). Script 52, figure `4q_element_accuracy.png`; notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb), part 5. All post hoc; no fit is run.]

**The question (user, 2026-12-13):** would (2300, 64) at 4300 shots per circuit give the PTM elements of all nine gates, and the error generators derived from them, within the error we expect? Would a bias correction help? "Within the error we expect" is checked at three levels:
1. the design target $\delta$;
2. calibrated error bars, meaning 95 % of the errors within $1.96\sigma_{\rm vT}$, for the survival entries and the other entries separately;
3. the error generators.

**Widths at $10^7$ shots.** The fits at 10× had been scored with the van Trees widths at 430 shots scaled by $1/\sqrt{10}$ (scripts 35 and 48). That is too narrow: the prior part of the van Trees precision does not grow with $m$.
- The stored shot grid gives the exact median and worst width at 4300: 1.66–1.70 times the scaled ones (Section 0 defines both widths).
- Per element, script 52 splits the precision at 430 into a data part $m/\sigma_{{\rm LAN},1}^2$ (exact scaling) and a remainder held fixed [Inferred: a diagonal approximation]. This runs about 25 % wider than the grid at 4300, both at the median and at the worst element, so it brackets the truth from above.
- **Central widths:** the per-element approximation, rescaled to the grid median.
- The check: with the central widths, the unbiased non-survival entries come out exactly as calibrated as at $10^6$ (rms z 0.80 against 0.83–0.86).
- The exact per-element widths at 4300 would need two design evaluations with $m_{\rm run} = 4300$, about 1 h on Baldur (proposed below).

**Answers in brief.**

| fit | within $\delta$ | worst / median error ($10^{-3}$) | coverage: one-qubit survival | CZ–CZ survival | other entries |
|---|---|---|---|---|---|
| (2300, 40) $10^6$, d0 / d1 | 100 % | 7.1–7.4 / 0.57–0.58 | 24 / 6 % | 97 / 60 % | 97.5 % |
| (2300, 64) $10^6$, d0 / d1 | 100 % | 5.5–6.2 / 0.52 | 57 / 50 % | 47 / 48 % | 97.8 % |
| (2300, 40) $10^7$ | 100 % | 3.7 / 0.32 | 58 % (19–74) | 31 % (6–51) | 98.4 % (84–99.7) |
| **(2300, 64) $10^7$** | **100 %** | **3.1 / 0.29** | **78 % (41–89)** | **28 % (10–45)** | **98.4 % (85–99.7)** |

*Coverage within $1.96\sigma_{\rm vT}$, target 95 %. At $10^7$: central widths, with the range from the scaled (lower) to the per-element (upper) widths in brackets. There are 2040 one-qubit and 255 CZ–CZ survival entries, and 585 225 others.*

1. **Against $\delta$: yes, for all nine gates, with room.** Every one of the 587 520 elements is within $10^{-2}$ in every fit. At depth 64 and $10^7$, the worst error is $3.05\times10^{-3}$ (a CZ–CZ survival entry) and the median $0.29\times10^{-3}$.
2. **Error bars: honest for 99.6 % of the elements, not for the decay.**
   - The 585 225 non-survival entries are calibrated, slightly conservatively: rms z 0.80, coverage 98.4 %. This holds at both depths and both shot levels.
   - The survival entries are shifted uniformly within each gate class (Fig. 1b). At depth 64 and $10^7$:
     - one-qubit: +1.22 σ towards more decay, coverage 78 %;
     - CZ–CZ: −2.57 σ towards less decay, coverage 28 %.
   - From depth 40 to 64 the one-qubit shift falls by a third (+1.83 σ → +1.22 σ); CZ–CZ's does not change (−2.48 σ → −2.57 σ).
3. **Error generators: the coherent part is fine; the Pauli decay rates carry the bias** [Derived here, numerically checked].
   - The targets are Clifford, so every target PTM $R_t$ is a signed permutation (checked: orthogonal, entries in {0, ±1}).
   - With $R = R_t(I+E)$, the generator is $L = \log(R_t^\top R) = E + O(E^2)$. So to first order the error of $L$ is $R_t^\top\,\delta R$, and every generator element's error is one PTM element's error, with a sign. The second-order term is 5 % of the generator errors in rms.
   - The diagonal $(R_t^\top R)_{PP} = s_P R_{\pi(P),P}$ is exactly a survival entry. So:
     - the Pauli decay rates $\gamma_P = -L_{PP}$ inherit the survival entries' errors and shift;
     - the off-diagonal generator elements, which hold the coherent (Hamiltonian) and correlated errors, inherit the calibrated other entries.
   - At depth 64 and $10^7$, the total decay $-\operatorname{tr}L$ of the estimate over the truth is:
     - one-qubit gates 1.03–1.22, mean **1.10**: Rx QB1 1.09, Rx QB2 1.15, Rx QB4 1.03, Rx QB5 1.04, Ry QB1 1.22, Ry QB2 1.07, Ry QB4 1.08, Ry QB5 1.16;
     - CZ–CZ **0.906**.

     Within a gate the per-Pauli rates move together: the median relative error equals the mean within 0.015 for every gate.
   - Entanglement infidelity $1-\operatorname{tr}(R_t^\top R)/d^2$, estimate over truth: one-qubit 1.02–1.17 (mean 1.08), CZ–CZ 0.93.
     - The infidelity is biased less than the decay, because part of the truth's infidelity is coherent and unbiased. To second order, $1-\operatorname{tr}(e^L)/d^2 = -\operatorname{tr}L/d^2 - \operatorname{tr}(L^2)/(2d^2)$, and an antisymmetric (coherent) part adds $+\lVert A\rVert_F^2/(2d^2)$.
     - Truth: infidelity $6.2\times10^{-3}$ against $-\operatorname{tr}L/d^2 = 4.85\times10^{-3}$ for the one-qubit gates.
4. **Would a bias correction help? Yes in principle, and only two numbers are needed. It works for the one-qubit gates, but nothing known yet estimates the CZ–CZ number** (Fig. 1d).
   - **Oracle test** (uses the truth: an upper limit). Subtracting one shift for all one-qubit survival entries, and one for CZ–CZ, raises the coverage at depth 64 and $10^7$ from 78 % to 95.7 % (one-qubit) and from 28 % to 94.1 % (CZ–CZ). One shift per gate gives 99.7 % for the one-qubit gates.
     - At $10^6$ and depth 40, one shift per class gave only 76 % (d0), because the per-gate scatter was large then.
     - So at $10^7$ the bias is essentially two numbers.
   - **One-qubit:** the bootstrap of 7.14 captured 63 % of the shift. The slope-aware correction recovered the one-qubit mean (0.97, post hoc), at (2300, 40) and $10^6$. It is untested at $10^7$ and depth 64.
   - **CZ–CZ:** the bootstrap at 430 shots saw no CZ–CZ shift (7.14). At 10× it was not tested (7.17). There is no estimator of this shift yet, and its mechanism is open (the trade with SPAM, 7.23).
   - **Without a correction,** the survival entries' widths would need to be inflated by 1.49 (one-qubit) and 2.13 (CZ–CZ) at depth 64 and $10^7$ to reach 95 %. These factors are measured against the rehearsal truth; quoting them on the device assumes the device behaves like the rehearsal [Inferred].

![Element accuracy](figures/4q_element_accuracy.png)

*Figure 1 (script 52).*
- *(a) Coverage by kind of entry for every fit (pairs at $10^6$: d0, d1). Whiskers at $10^7$: from the scaled to the per-element widths.*
- *(b) Depth 64, $10^7$: errors in units of the central van Trees widths; survival entries signed so that + means extra decay.*
- *(c) Total Pauli decay $-\operatorname{tr}L$ per gate, estimate over truth (d0 fits).*
- *(d) Survival-entry coverage at depth 64, $10^7$, after subtracting the true mean shift once per class or once per gate.*

#### What this changes

- **The answer to "is (2300, 64) at 4300 enough":**
  - For the PTM elements against $\delta$, yes, for all nine gates, with a margin of 3 (worst error) to 30 (median).
  - For honest error bars on 99.6 % of the elements and on the coherent part of the error generators, yes.
  - For the decay rates (stochastic part, infidelities), no: the one-qubit ones are 10 % high and CZ–CZ's 9 % low, outside their error bars.
- **Every 10× coverage reported since 7.17 was too pessimistic** (corrected in 7.24). The conclusions about ratios and excesses stand.
- **A correction needs only one shift per gate class at $10^7$**, which makes it simpler than 7.14 assumed. The CZ–CZ shift has no estimator yet.
- **Proposed, not prepared:**
  1. **Exact van Trees widths at 4300** for (2300, 40) and (2300, 64), ×2: about 1 h on Baldur, 7 GB each. This needs a small option in script 34 (shots per circuit for the widths, instead of the run's budget). It replaces the central estimate.
  2. **A bootstrap at the new operating point** (prepared 2026-12-15: 7.27) to test whether it sees the two shifts. Four replicates of the depth-64 10× fit on 2 cores each would take about 7–9 h [Inferred]. This decides whether a correction can be estimated from data alone, for CZ–CZ in particular.
  3. **The SPAM-held fit of 7.23** (about 4.5 h): the mechanism of the CZ–CZ shift.

### 7.27 Plan: the bootstrap at the new operating point, (2300, 64) at $10^7$ shots (prepared 2026-12-15; results in 7.28)

**Question (7.26).** At (2300, 64) with 4300 shots per circuit, the survival entries carry one shift per gate class:
- one-qubit gates: $+0.495\times10^{-3}$ per entry (+1.22 σ, more decay), incoherent weight 1.10 × the truth;
- CZ–CZ: $-1.303\times10^{-3}$ (−2.57 σ, less decay), 0.906 × the truth.

Subtracting the true shifts restores coverage, but on the device there is no truth. Does the parametric bootstrap at this operating point measure the two shifts from the data alone?
- At (2300, 40) and $10^6$ it captured 63 % of the one-qubit shift and none of CZ–CZ's (7.14).
- Since 7.20, the shifts are known to be the estimator's, so the bootstrap resamples the right thing.
- The same replicates are the start of the 20 bootstrap replicates of this fit planned for the experimental side.

**Design.**
- Source: `N2300_L64/fits/d0_T3_m10x_fz1` (dataset 0, $m = 4300$, $9.9\times10^6$ shots; 20 iterations, cap).
- Replicates: data simulated from its estimate at 4300 shots per circuit. Each is fitted exactly like the source: perturbed-target start, T3, freeze 1, cap 20, Kraus trajectory kept.
- Sampling seeds $95\,000 + r$, from the rule $5000 + 10\,000\,(F-1) + 100k + r$ with $F = 10$ and $k = 0$. These are apart from every seed used so far; the seeds of 7.12 are unchanged.
- **First batch: $r = 0$–3**, 2 cores each on all 8 cores (the D1 layout). The later batches $r = 4$–7, 8–11, 12–15 and 16–19 complete the 20, one launcher command each.
- **Code:**
  - `35_rehearsal_4q.py bootstrap` now accepts sources fitted at $F$ times the shots. Its new option `--keep-trajectory` stores the Kraus trajectory.
  - n_id is read from the design run when the rehearsal folder has no points of its own. The depth-test folders have none: without this fallback the mode would have failed after the fit.
  - Launcher step `stage3_rehearsal.sh boot64`; analysis script 54 (figure `4q_bootstrap_depth64.png`). Commands in [`../../baldur/README.md`](../../baldur/README.md).
- **Smoke test on the laptop, no optimization run.** The fit was replaced by a stub that checks its inputs (start, $m$ = 4300, T3, freeze 1, trajectory flag) and returns the source estimate with a small random perturbation. With it:
  - three replicates ran through simulation, gauge fixing and outputs, with seeds 95 000–95 002, n_id 17 376 and the trajectory stored;
  - a rerun skips an existing replicate;
  - script 54 ran on the result, reproducing the data's Λ/n_id = 0.758 (script 51: 0.74–0.77) and the source's drift at the cap (+0.0012 and −0.0010 per iteration, 7.20).
  - The fake outputs were deleted.
- **Cost** [Inferred]: 7–9 h per batch of four, 8.7 GB each (35 GB in all).
  - The source took 6.92 h on 2 cores with all 8 cores busy.
  - In 7.14 the replicates took 27 % longer per iteration than their sources.
  - All 20 replicates: 35–45 h in five batches.

**Why four replicates suffice for the question** [Inferred: noise scaled from 7.14].
- **Noise per gate.** In 7.14 one replicate's per-gate excess of the incoherent weight scattered by about $0.46$–$0.58\times10^{-3}$ at (2300, 40) and $10^6$. Scaled by $1/\sqrt{10}$ for the shots (exact for LAN) and by 0.85 for the depth (the LAN median of the survival entries, 7.25), that gives $0.12$–$0.16\times10^{-3}$ per gate and replicate.
- **One-qubit share.** The mean of 8 gates and 4 replicates is known to about $0.025\times10^{-3}$, that is ±0.05 against the actual excess of $0.483\times10^{-3}$. The source's own noise adds about ±0.1: one dataset, which more replicates do not reduce.
- **CZ–CZ share.** The single-fit noise of 7.14, $0.6\times10^{-3}$, scales to $0.16\times10^{-3}$. Against $-1.33\times10^{-3}$ this gives ±0.06 from 4 replicates and ±0.12 from the source.
- **Slope.** The one-qubit estimate's weights spread by $0.285\times10^{-3}$ over the 8 gates, so with 4 replicates the slope is known to about ±0.1 (7.14: ±0.12).
- **What 20 replicates add:**
  - the replicate parts shrink by $\sqrt5$;
  - per-element bootstrap standard deviations become usable, with 19 degrees of freedom: ±16 % relative, and the 97.5 % quantile of Student's t is 2.09 instead of 1.96;
  - the source-noise part stays. Only a second source (dataset 1 at $10^7$, about 7 h) would reduce it.

**Pre-registered readings** (script 54's docstring, written before any replicate exists). The share is S = bootstrap shift / actual shift, on the mean decay-signed error of the survival entries of each class.

| reading | classes | expectation |
|---|---|---|
| R1 one-qubit share $S_1$ | works ≥ 0.9; partial 0.5–0.9; fails < 0.5 | **partial, about 0.6** (the $1+s = 0.59\pm0.12$ of 7.14, if the mechanism carries over) |
| R2 CZ–CZ share $S_2$ | seen ≥ 0.5; partly seen 0.25–0.5; not seen < 0.25 | **not seen** (7.14), low confidence: at $10^6$ the CZ–CZ shift was not stable between datasets (0.97, 0.87); at $10^7$ it is (about 0.90) |
| R3 survival coverage after the plain class correction | usable ≥ 90 % per class | one-qubit usable (about 92 %), CZ–CZ not (about 27 %) |
| R4 bootstrap widths against the actual scatter | within ±20 % | within (7.14: 0.93 on the unbiased elements) |

What a share implies, from the source's own errors (survival coverage one-qubit / CZ–CZ; mean decay total over the truth):

| S | 0 | 0.25 | 0.5 | 0.6 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| coverage (%) | 77.5 / 27.5 | 84.9 / 50.6 | 90.7 / 73.3 | 92.5 / 81.2 | 93.7 / 88.6 | 95.4 / 94.5 | 95.4 / 94.1 |
| decay total, one-qubit mean / CZ–CZ | 1.102 / 0.906 | 1.076 / 0.929 | 1.051 / 0.952 | 1.040 / 0.961 | 1.025 / 0.975 | 1.010 / 0.988 | 0.999 / 0.997 |

Even at S = 1 the one-qubit gates keep their gate-specific part: decay totals 0.92–1.11 per gate (7.26).

Post hoc, not pre-registered:
- the slope $s$ and the slope-aware share $S_1/(1+s)$;
- the error generators after the correction;
- the replicates' deviance and Λ/n_id against the data's;
- their drift at the cap and their fit times.

**What follows.**
- **R1 partial or works, and R2 seen:** the bootstrap corrects both classes at this operating point. The device plan uses it, slope-aware for the one-qubit gates if R1 is partial.
- **R2 not seen:** the CZ–CZ shift needs another route: the mechanism (the SPAM-held fit of 7.23), or a systematic term taken from the rehearsal (inflation 2.13, 7.26).
- **R1 fails:** the 7.14 correction does not carry over to $10^7$. The one-qubit decay is then reported with a rehearsal-based systematic.
- **Either way,** after this checkpoint the remaining 16 replicates run for the experimental side.

### 7.28 Results of the bootstrap at (2300, 64) and $10^7$ shots (2026-12-16; updated 2026-12-17)

**Runs.** First batch of 7.27: replicates $r = 0$–3 of `N2300_L64/fits/d0_T3_m10x_fz1`, Baldur 2026-12-15/16, launcher step `boot64`, data in commit c1c830b.
- Each fit took 7.44–7.53 h on 2 cores, 20 outer iterations (the cap), 8.6–8.7 GB. The prediction was 7–9 h.
- **The replicates behave like the source:**
  - deviance 21 602–21 880 against the data's 21 330;
  - $\Lambda/n_{\rm id}$ 0.73–0.74 against 0.758 (here Λ is the source's deviance minus the replicate estimate's);
  - drift at the cap at most +0.0007 per iteration in the one-qubit weight ratio, smaller than the source's +0.0012.
- **Analysis:** `scripts/54_bootstrap_depth64_4q.py`; all numbers below are from its output. Terms: the share S, the slope $s$ and the plain and slope-aware corrections are defined in its docstring and in 7.27.
- **Uncertainties:** "±" after a share is the replicate part only. The source's own noise adds about ±0.1 (one-qubit) and ±0.12 (CZ–CZ) [Inferred, 7.27].

![Bootstrap at depth 64 and 1e7 shots](figures/4q_bootstrap_depth64.png)

*Figure (script 54, `4q_bootstrap_depth64.png`).*
- *(a) Bootstrap excess of the incoherent weight per gate against the actual excess.*
- *(b) Total Pauli decay $-\operatorname{tr}L$ per gate over the truth's, before and after the corrections.*
- *(c) Decay-signed errors of the survival entries in units of σ (the central van Trees width at 4300 shots), before and after the plain class correction; dotted: ±1.96.*
- *(d) Incoherent weight after every outer iteration: the source over the truth (thick), the replicates over the source (dashed).*

**Pre-registered readings.**

| reading | result | expected | |
|---|---|---|---|
| R1 one-qubit share $S_1$ | **0.72 ± 0.02: partial** | partial, about 0.6 | as expected, a little higher |
| R2 CZ–CZ share $S_2$ | **0.59 ± 0.02: seen** | not seen (low confidence) | **surprise**; within about one source-noise unit of the 0.5 edge |
| R3 survival coverage after the plain class correction | **one-qubit 93.7 %: usable; CZ–CZ 80.0 %: not usable** | 92 % / 27 % | one-qubit as expected; CZ–CZ as the lookup table of 7.27 predicts for $S = 0.6$ (81.2 %) |
| R4 bootstrap widths within ±20 % of the actual scatter | **survival: no** (0.64 against 0.97, one-qubit; 0.75 against 1.06, CZ–CZ); **other entries: yes** (0.72 against 0.80) | within | **fails** on the survival entries; explained below |

- **R1 and R2:**
  - The bootstrap sees both shifts at $10^7$: +0.358 against +0.495 (one-qubit) and −0.774 against −1.303 (CZ–CZ), in units of $10^{-3}$ per survival entry.
  - At $10^6$ (7.14) it saw none of CZ–CZ's.
  - The four replicates agree closely: one-qubit 0.33–0.37, CZ–CZ −0.72 to −0.83.
- **Post hoc, the slope.** $s = -0.17\pm0.13$, against $-0.41\pm0.12$ in 7.14: the bias falls less steeply with the source's weight than at $10^6$. The slope-aware one-qubit share is 0.87, with survival coverage 95.1 %.
- **Post hoc, error generators.** Total Pauli decay over the truth's:

  | | one-qubit mean | per gate (one-qubit) | CZ–CZ |
  |---|---|---|---|
  | uncorrected | 1.102 | 1.03–1.22 | 0.906 |
  | plain class correction | 1.028 | 0.95–1.14 | 0.960 |
  | slope-aware (one-qubit) | 1.013 | 0.94–1.13 | 0.960 |

  Entanglement infidelity, one-qubit mean / CZ–CZ: 1.079 / 0.928 before the plain correction and 1.022 / 0.971 after. The class correction fixes the means. It does not fix the spread between gates, which the bootstrap does not reproduce (next point).
- **Post hoc, per gate.** The per-gate shifts of the survival entries vary much more in the source than in the bootstrap.
  - Between-gate standard deviation (SD): $0.317\times10^{-3}$ in the source. One replicate's noise per gate is $0.158\times10^{-3}$, inside 7.27's prediction of 0.12–0.16.
  - Over the one-qubit gates the actual and bootstrap shifts correlate at −0.21. Ry QB1, for example, is +1.05 actual and +0.25 bootstrap.
  - So the source's per-gate pattern is mostly systematic: $\sqrt{0.317^2-0.158^2} = 0.275\times10^{-3}$ per gate [Derived]. It repeats across depths (correlation 0.92, 7.24), but whether it belongs to the gates or to the design draw is open (update of 2026-12-17 below).

**Why R4 fails: the errors have a systematic part that the bootstrap cannot see** (post hoc).

![Noise and systematic parts](figures/4q_bootstrap_depth64_noise.png)

*Figure (script 54, `4q_bootstrap_depth64_noise.png`).*
- *(a) Root mean square (rms) error over σ per class, with survival entries taken about their per-gate mean. Shown: the source's scatter, split into a systematic part (shared with independent fits) and a noise part, next to the bootstrap width taken within gate.*
- *(b) Coverage after the plain class correction, with van Trees widths and with the class-pooled bootstrap widths.*

- **Within a gate the bootstrap matches the source.** About its per-gate mean, the source's one-qubit survival scatter is 0.65σ, against 0.64σ for the bootstrap. Finer means change little: 0.63σ with one mean per gate and per qubit support of the Pauli.
  - So the gap in R4, 0.97 against 0.64, is the per-gate shifts.
  - CZ–CZ is a single gate, so this does not apply to it.
- **The element errors repeat across independent datasets.** The independent fits are depth 40 at $10^7$ shots, at (2300, 40) and (3500, 40): other circuits, the same truth. The depth-64 errors over σ correlate with theirs element by element:
  - +0.41 on the one-qubit survival entries (about the per-gate mean);
  - +0.36 to +0.44 on CZ–CZ's;
  - +0.22 to +0.24 on the 585 225 other entries.

  For pure noise these would be 0 ± 0.02 and 0 ± 0.001. A one-off check against the depth-40 fit started at the truth (7.20; not in script 54) gives the same, 0.40 and 0.23. So this part comes neither from the start nor from the circuits.
- **Split of the variance** [Derived: the systematic part is the covariance with an independent fit; noise² = total² − covariance. This assumes the systematic part is the same at depth 40 and 64, and the bias fell with depth (7.24), so the split is approximate]. Units of σ:

  | class | source scatter | systematic | noise | bootstrap width |
  |---|---|---|---|---|
  | one-qubit survival, within gate | 0.65 | 0.42 | 0.49 | 0.50 |
  | CZ–CZ survival, within gate | 1.06 | 0.62–0.71 | 0.79–0.85 | 0.74 |
  | other entries | 0.80 | 0.39–0.41 | 0.69–0.70 | 0.72 |

  **The bootstrap width equals the noise part:** within 3 % on the one-qubit survival and other entries, and 7–13 % narrow on CZ–CZ. The systematic part is about 0.4σ on every element, about 25 % of the variance of the other entries. The one-qubit survival entries carry in addition the per-gate shifts and the class shift.
- **Not model misspecification.** The truth has Kraus rank 4, as the model does (weight beyond rank 4 about $10^{-17}$, `truth_rank_report` in the fit's JSON).
- **Mechanism: open.** By its behaviour the systematic part is the estimator's: it is the same from the truth start, as the decay shift was in 7.20. It depends on the truth, and so the bootstrap reproduces it only in part. The bootstrap's truth is the estimate, whose small eigenvalues and decay are already shifted [Inferred, hypothesis].
- **A per-element bias correction makes it worse.** The basic bootstrap interval is centred at $2\hat\theta - \overline{\theta^*}$. Subtracting the per-element bootstrap bias raises the rms error from 0.80 to 1.16 (other entries), from 0.65 to 1.04 (one-qubit survival) and from 1.06 to 1.48 (CZ–CZ). As 7.14 recommended, correct only the class shifts and centre the intervals at the estimate. *This corrects the suggestion of the basic interval as the bias-corrected interval for the PTM error bars.*

**What this means for the error bars of the experimental side** (2026-12-16; the recommendation is superseded below).
- **Bootstrap SDs are honest for the noise, not for the total error.** As error bars, with ±1.96 × the class-pooled bootstrap width after the plain class correction, they cover 92.3 % (other entries), 78.4 % (one-qubit survival) and 63.9 % (CZ–CZ survival). With per-element SDs of only 4 replicates: 82.5 %, 69.9 % and 57.6 %.
- **The van Trees widths** cover 98.4 %, 93.7 % and 80.0 %. They are wider than the noise (0.70σ on the other entries is the noise), and that is what makes them honest here, not a model of the bias.
- **Options** (decide together):
  1. Bootstrap SDs times class factors calibrated in this rehearsal [Derived: source scatter / bootstrap width]:
     - 1.11 on the other entries (0.80/0.72);
     - 1.52 on one-qubit survival after the class correction (0.97/0.64);
     - 1.41 on CZ–CZ survival (1.06/0.75), which still leaves 41 % of the CZ–CZ shift, about 1.05σ [Derived: 0.41 × 2.57].

     These factors rest on the rehearsal truth.
  2. Van Trees widths at 4300 shots per circuit. They also rest on a model, the design prior, and the exact ones are not yet computed (7.26, open item).
  3. Both: the bootstrap SD for the noise, and the larger of the two as the error bar.
- **Recommendation (2026-12-16, superseded on 2026-12-17).** Run the remaining 16 replicates: the noise part and the class shifts are what the bootstrap measures well, and the experimental side needs the 20. Report the PTM error bars as option 1 or 3, centred at the estimate with the class correction on the survival entries. A second source at depth 64, dataset 1 at $10^7$ (about 7 h), would do two things:
  - halve the source-noise part of the shares;
  - measure the systematic part on the same circuits, without the depth assumption of the split above.

**Update 2026-12-17: what the bias does to the reported quantities, and an error bar that includes it** (post hoc; script 54, third figure and the tables after it).

![Infidelity per gate and error-bar recipes](figures/4q_bootstrap_depth64_fidelity.png)

*Figure (script 54, `4q_bootstrap_depth64_fidelity.png`).*
- *(a) Entanglement infidelity per gate over the truth's, with ±1.96-width error bars: the estimate with the bootstrap SD (grey), the estimate with the bootstrap RMSE about the estimate (blue), and the class-corrected estimate with the same RMSE (green).*
- *(b) (centre − truth) / width for the four recipes of script 54's docstring; shaded ±1.96.*

**The fidelity inherits the decay bias.**
- For Clifford targets $R_t$ is a signed permutation, so $F_e = \operatorname{tr}(R_t^\top R)/d^2 = (1 + \sum_P s_P R_{\pi(P),P})/d^2$ is a function of the survival entries only [Derived]. The coherent part also lowers the survival entries, but it does not enter the decay rates. So the infidelity is less biased than the decay total.
- Entanglement infidelity per gate, $10^{-3}$, R = 4 (z = (centre − truth) / width):

  | gate | truth | estimate | est / truth | corrected / truth | bootstrap SD | bootstrap RMSE | z, SD | z, RMSE | z, corrected RMSE |
  |---|---|---|---|---|---|---|---|---|---|
  | Rx QB1 | 6.175 | 6.595 | 1.068 | 1.010 | 0.112 | 0.556 | +3.7 | +0.8 | +0.1 |
  | Rx QB2 | 6.190 | 6.860 | 1.108 | 1.051 | 0.161 | 0.453 | +4.1 | +1.5 | +0.7 |
  | Rx QB4 | 6.269 | 6.365 | 1.015 | 0.959 | 0.267 | 0.446 | +0.4 | +0.2 | −0.6 |
  | Rx QB5 | 6.248 | 6.442 | 1.031 | 0.974 | 0.091 | 0.382 | +2.1 | +0.5 | −0.4 |
  | Ry QB1 | 6.273 | 7.315 | 1.166 | 1.109 | 0.158 | 0.280 | +6.6 | +3.7 | +2.4 |
  | Ry QB2 | 6.352 | 6.715 | 1.057 | 1.001 | 0.120 | 0.275 | +3.0 | +1.3 | +0.0 |
  | Ry QB4 | 6.309 | 6.689 | 1.060 | 1.004 | 0.059 | 0.256 | +6.5 | +1.5 | +0.1 |
  | Ry QB5 | 6.148 | 6.927 | 1.127 | 1.069 | 0.194 | 0.404 | +4.0 | +1.9 | +1.0 |
  | CZ–CZ | 17.914 | 16.616 | 0.928 | 0.971 | 0.054 | 0.772 | −24.1 | −1.7 | −0.7 |

- **In average gate fidelity**, $1 - \tfrac{d}{d+1}(1-F_e)$, the errors are at most about 0.1 percentage points: Ry QB1 99.31 % against 99.41 %, CZ–CZ 98.44 % against 98.31 % [Derived from the table].
- **Against the bootstrap SD they are 0.4–6.6 SD** (one-qubit) **and 24 SD** (CZ–CZ).
- **The ranking of the one-qubit gates is mostly bias.** The true infidelities lie within 3 % of each other (6.15–6.35); the estimates spread by 15 % (6.37–7.32). Ry QB1 looks the worst and is mid-pack.
- **The class correction is one number per class.**
  - For the one-qubit gates it removes the shared part: the rms per-gate infidelity error falls from 9.2 % to 5.2 %. The gate-specific part stays, and the bootstrap does not see it.
  - For CZ–CZ, a class of one gate, it is a per-gate correction, but it recovers only 59 % of the shift.
- **Total Pauli decay** behaves the same (script 54's table): 1.03–1.22 × the truth for the one-qubit gates, z with the SD +0.5 to +7.7.
- **Individual Pauli decay rates.**
  - Median relative error per gate: +2.5 % to +21.6 % (one-qubit) and −9.4 % (CZ–CZ), against bootstrap relative SDs of 2.9–6.8 %.
  - The rates of a gate move together with its shift. Within 1.96 × the gate's pooled relative RMSE: 94–100 % of the 255 rates for six one-qubit gates, 80 % for Ry QB5, 18 % for Ry QB1 and 78 % for CZ–CZ. Within 1.96 SD: 4–100 %.
- **The error generator off the diagonal is honest.** The rms error is 0.95 times the replicates' rms deviation for the coherent (antisymmetric) part and 0.97 for the incoherent off-diagonal (symmetric) part.

**An error bar that includes the bias: the bootstrap RMSE about the estimate.**
- **The recipe.** $\mathrm{RMSE}^2 = \tfrac1R\sum_r(\theta^*_r-\hat\theta)^2$ is the bootstrap estimate of the mean squared error, variance plus bias². It measures the spread of the replicates about the estimate, not about their own mean.
- **It looks honest on this dataset.**
  - Per-gate infidelity: 8 of 9 gates within 1.96 RMSE, both uncorrected and class-corrected; Ry QB1 is at +3.7 and +2.4. The SD recipe gives 1 of 9.
  - Elements, with class-pooled RMSE widths: 86.3 / 83.9 / 95.8 % (one-qubit survival / CZ–CZ survival / other) without the class correction, and 97.2 / 98.8 / 95.8 % with it. The SD gives 78.4 / 63.9 / 92.3 % even with the correction.
- **Why it can work** [Inferred]: the bootstrap gets the size of the bias about right, but not its direction per gate.
- **Preliminary:**
  - R = 4, so each per-gate RMSE is uncertain by about ±35 % [Derived: $1/\sqrt{2R}$];
  - one truth and one dataset;
  - the recipe was found after seeing the data.

  It needs a validation on new truths before it is used (plan: 7.29, after the decision).

**Correction to 7.24 (2026-12-17): the per-gate pattern may belong to the design draw, not the gates.**
- **Every fit so far shares the truth and design seed 0.** At N = 2300, depths 40 and 64 draw similar per-gate counts from the same random stream. So the correlation of 0.92 between them does not show that the pattern belongs to the gates.
- **Between-gate SD of the one-qubit infidelity ratio at about $10^7$:**
  - 0.059 at (2300, 40) and 0.051 at (2300, 64);
  - 0.023 at (3500, 40), about the noise of one gate's infidelity ($0.158/6.2\approx0.025$ [Derived]).

  The (3500, 40) pattern correlates +0.60 with the depth-64 one.
- **Gate occurrences.** In all three designs, the per-gate ratio anti-correlates with how often the gate occurs in the circuits: −0.74, −0.94 and −0.94 over eight gates each. Yet the counts differ by only 1–2 %.
- **The replicates, which use the same circuits, do not follow the counts** (+0.18). That argues against the design alone.
- **Not separable here.** With one truth and one design seed, the pattern could be the truth's, the seed-0 draw's, or an interaction. A refit with another design seed, or another truth, separates them.
- **Spectrum.** The truth's three small Choi eigenvalues are nearly equal in every one-qubit gate (1.36–1.93 × $10^{-3}$), and the estimate's excess is spread over all three. So no single eigenvalue near zero carries the bias. This weakens the picture of eigenvalues barely above zero (ONE_QUBIT_BIAS_PLAN.md) as the source of the per-gate pattern.

**What follows (2026-12-17, to decide together).**
- **The bootstrap SD error bars are not to be sent as they are.** They understate the error of the fidelities and decay rates by factors of 2–25.
- **The remaining 16 replicates are on hold.** They only pay off as part of a validation of the RMSE recipe, and that must run at the final design.
- **Two tracks are proposed** (details to be pre-registered in 7.29):
  - **B, reduce the bias.** Four fits that run together on Baldur in about 11 h: the SPAM-held fit (CZ–CZ), a refit with another design seed (design or gates?), a second truth, and depth 96 (the one-qubit shift).
  - **V, validate the RMSE recipe** at the final design: new truths, each with its own bootstrap, and coverage counted over the gates of all truths.
- **Options 1–3 above remain fallbacks.**
- **Continued in [UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md](UNDERSTANDING_AND_ADDRESSING_THE_BIAS_4Q.md)** (2026-12-18). It replaces the planned 7.29 and holds the avenues, their pre-registered readings, the decisions and the results.

## 8. Checkpoint 3: device

*To be filled at checkpoint 3.*
