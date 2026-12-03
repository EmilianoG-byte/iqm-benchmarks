# Transferability of a Fisher-information design: does a design made at a prior guess hold for the device?

Companion to [PTM_PRECISION.md](PTM_PRECISION.md), [VALIDITY.md](VALIDITY.md) and [OPTIMIZATION.md](OPTIMIZATION.md), written 2026-11-26 with Copilot; Section 3.6 (the test on IQM Garnet) and the revised recipe of Section 4 added 2026-11-30. It collects the tests of one question:

> The design $(N, m, L_{\max})$ is chosen with the Fisher information at a *prior guess* of the gate set. The device is not that guess. Which differences between prior and device leave the design valid, which do not, and can the Fisher information predict which is which without fitting?

**Provenance convention** as in the other files: **[Numerical: notebook]** our computation; **[Derived here]**.

---

## Contents

0. [Terms](#0-terms)
1. [Answers in brief](#1-answers-in-brief)
2. [Why some things transfer and others do not](#2-why-some-things-transfer-and-others-do-not)
3. [Tests and results](#3-tests-and-results)
4. [Recipe for a real device](#4-recipe-for-a-real-device)
5. [What is not tested](#5-what-is-not-tested)
6. [Files](#6-files)

---

## 0. Terms

| Term | Meaning |
|---|---|
| prior guess | the gate set the design is computed at; in the tests the target followed by random noise of Kraus rank 4 (`get_random_noisy_kraus_tensors_for_gate_set`), noise seed 7 |
| truth | the gate set that generates the simulated data; noise seed 42 unless stated |
| noise strength $s$ | `noise_strength` of that generator. It scales coherent errors and SPAM roughly linearly and the incoherent weight $1-\mu_1\approx0.25\,s^2$ (PTM_PRECISION 5.2) |
| regime A / B | bias cap $3\max_g(1-\mu_{1,g})$ below / above $\delta/2$ (pipeline). In A the design is set by the van Trees (vT) width, in B by the LAN width and the rate resolution |
| holds | at least 95% of the (element, dataset) pairs of the refits within $\delta = 10^{-2}$ |
| $w$ | Choi weight beyond Kraus rank 4 per gate: the part of the truth the model cannot represent |
| pseudo-truth $\theta^\dagger$, bias $b$ | the rank-4 gate set the fit converges to as $m\to\infty$, and $b = R(\theta^\dagger) - R(\text{truth})$ per PTM element (VALIDITY 4.7) |
| target / warm start | the fit's initial point: the perturbed target (what a real experiment uses) / the truth or pseudo-truth displaced by one statistical width (OPTIMIZATION.md) |
| rough prior (3.6) | the target followed by the random noise above (seed 7), with one noise strength per gate, state and POVM tuned by bisection so that each has the infidelity derived from four calibration numbers per qubit (`device_prior.py`). Nominal / high: infidelities ×1 / ×2 |
| RB | randomized benchmarking, the source of the calibration gate errors |
| $s_f$ (3.6) | standard deviation of PTM element $f$ over a parametric bootstrap: datasets simulated from the device estimate with the same circuits and shots, each refitted exactly like the device data |
| device estimate | the maximum-likelihood fit of the device data; in 3.6 it plays the role of the truth for the bootstrap |

---

## 1. Answers in brief

1. **The design transfers across what GST is for, and not across what sets the noise scale.** Changing the noise structure at fixed strength (another seed) changed the required shots by a factor 0.74–1.01 and not the best $(L_{\max}, N)$. Changing the strength or the regime changes the required shots by orders of magnitude ([Section 2](#2-why-some-things-transfer-and-others-do-not)).
2. **Noise strength: the window is lopsided.** Both tested designs hold for every less noisy truth (down to $s_{\rm design}/24$) and fail for noisier ones beyond a factor of about 1.4 (design at 0.3) to 3–4 (design at 0.05). The Fisher information predicts this window without fitting, through the vT width with $\tau = 2\tau_0$ *of the assumed noise* ([3.2](#32-noise-strength)).
3. **The pipeline's rate criterion raises false alarms under mismatch.** Unresolved incoherent rates make LAN conservative, not wrong; they are needed for calibrated LAN intervals, not to reach $\delta$ ([3.2](#32-noise-strength)).
4. **Kraus rank of the truth, noise 0.05: irrelevant.** Truths of rank 2, 8 and 16 behave like rank 4. The bias is at most about $(1$–$2)\,w\le6\times10^{-4}$, ten times below the statistical error, and the deviance does not see it ([3.3](#33-kraus-rank-of-the-truth-noise-005)).
5. **Kraus rank of the truth, noise 0.3: the design still holds, at a modest price.** Even with a weight beyond rank 4 of up to $1.3\times10^{-2}$ per gate, above $\delta$, 98.9–99.9% of the pairs are within $\delta$. The violation widens the error distribution by about 15–25% (coverage of the LAN interval 97% → 93%) instead of adding a bias. The pseudo-truth's bias overstates the systematic error by a factor 2–3, and the deviance does not detect the violation; it even comes out lower ([3.4](#34-kraus-rank-of-the-truth-noise-03)).
6. **The optimizer is part of the procedure.** At noise-0.3-like designs the fit from the target ends at a worse local maximum (errors up to about 3σ per element). The aggregate T3 numbers barely change, so design validation with target starts is sound, but quantities that need the maximum-likelihood estimate itself (bias, deviance) need warm starts in simulation and several starts on real data ([3.5](#35-the-optimizer)).
7. **On a real device (IQM Garnet, one and two qubits) the recipe worked from four calibration numbers per qubit.** A rough prior that matches only the infidelities from calibration (gate errors, readout assignment error, initialization error), designed at twice those infidelities with a 1.5× margin, gave designs that reached $\delta$: bootstrap pairs within $\delta$ 99.89% (1Q) and 99.86% (2Q), against the pre-registered vT predictions 99.84% and 99.86%. The vT width predicted the spread to about 20%; the LAN width overstated it 5–19×. The device's incoherent weight was 1–3.7× the nominal prior, so the doubled prior and the margin were not superfluous. At 2Q the deviance detects a model violation (z = 2.6) that the design survives ([3.6](#36-real-device-iqm-garnet)).

---

## 2. Why some things transfer and others do not

[Derived here, from PTM_PRECISION 3.3–3.5 and VALIDITY 4.4, 4.7]

The Fisher information splits into strong directions (coherent errors and SPAM) and weak ones (the incoherent rates).

- **Strong directions** carry information set mainly by the target gate set and the sequence design. Their size barely depends on the noise details. This is why a different noise seed, at the same strength, gives almost the same design.
- **Weak directions** depend on the incoherent part, which sets three things:
  - the bias cap and with it the regime, through the worst gate's $1-\mu_1$;
  - the van Trees width, through $\tau_0\propto$ the total incoherent weight;
  - the useful depth, through decoherence over $L_{\max}$ (optimum near $L\approx1/(2r)$).

  A factor 2 in $s$ is a factor 4 in incoherent weight, so these move fast with the noise scale.
- **A truth outside the model** converges to a pseudo-truth instead of the truth, so in principle it adds a bias that no design removes (VALIDITY 4.7). In the tests it acted mostly as extra spread instead: the misfit flattens the likelihood along weakly determined directions, which widens the distribution of the estimate (sandwich covariance) and leaves the pseudo-truth itself poorly determined (3.4). The rank-4 Fisher information sees neither effect.

So a design needs the *scale* of the noise per gate (incoherent infidelity, SPAM, depth limit) and, for model violation, the weight beyond the model rank. It does not need the noise itself.

---

## 3. Tests and results

### 3.1 Noise structure at fixed strength

[Numerical: [`../ptm_design_pipeline_2q.ipynb`](../ptm_design_pipeline_2q.ipynb), T4] Prior noise seed 7 against truth seed 42, both noise strengths: $m_{\rm design}$ at the prior is 0.74–1.01 times its value at the truth, and the best $(L_{\max}, N)$ is the same. Design seeds change the worst element's LAN width by 1.04–1.26 (PTM_PRECISION 5.1).

### 3.2 Noise strength

[Numerical: [`../noise_mismatch_2q.ipynb`](../noise_mismatch_2q.ipynb)] Two fixed designs (the T3 designs of the pipeline), truths with $s$ from 0.0125 to 0.6; Fisher predictions at all, refits at $s_{\rm design}/2$ and $2s_{\rm design}$.

| pairs within $\delta$ (refits) | $s_{\rm design}/2$ | $s_{\rm design}$ | $2s_{\rm design}$ |
|---|---|---|---|
| design at 0.05 ($L_{\max}=32$, $N=400$, $m=150$) | 99.5% | 99.1% | 98.5% |
| design at 0.3 ($L_{\max}=28$, $N=600$, $m=2200$) | 100% | 99.7% | **64.8%** |

- **Less noise:** the LAN width hardly changes (strong directions), and the vT width shrinks with $\tau_0\propto s$.
- **More noise:** both widths grow, fast once decoherence over $L_{\max}$ removes information. The design at 0.3 is already near its useful depth, so its window is the narrowest.
- **Prediction without fitting:** the vT fraction within $\delta$ ($\tau = 2\tau_0$ of the truth) matched the refits within 0.4 percentage points where the design holds and within 3 where it fails (67.5% predicted, 64.8% observed). Median rmse/$\sigma^{\rm vT}$ 0.75–1.08 across a factor 24 in $s$ and both regimes.
- **$\tau$ must follow the assumed noise:** with the prior's $\tau$, the vT width is too wide at $s_{\rm design}/2$ and too narrow (coverage 87–88%) at $2s_{\rm design}$.
- **False alarms of the rate criterion:** the pipeline rule asked for 300× (design 0.05 at $s = 0.1$) and 2.8× (design 0.3 at $s = 0.15$) more shots; the refits reached 98.5% and 100%.
- **Robust shots** for an uncertainty of a factor 2 in $s$ (vT): 1.33× the design's $m$ for the design at 0.05, 10.5× for the design at 0.3.

### 3.3 Kraus rank of the truth, noise 0.05

[Numerical: [`../model_violation_rank_2q.ipynb`](../model_violation_rank_2q.ipynb)] Design and fit with Kraus rank 4; truths of rank $k = 2, 4, 8, 16$ with the same coherent error and incoherent weight per gate (`controlled_rank_gate_set`). Design $L_{\max}=32$, $N=400$, $m=150$, plus $m=600$ for $k=4, 16$.

| | $k=2$ | $k=4$ | $k=8$ | $k=16$ | $k=4$, $m=600$ | $k=16$, $m=600$ |
|---|---|---|---|---|---|---|
| pairs within $\delta$ (design: 0.996 / 1.000) | 0.990 | 0.990 | 0.992 | 0.992 | 1.000 | 1.000 |
| median rmse/$\sigma^{\rm vT}$ | 1.02 | 0.99 | 0.97 | 0.99 | 0.87 | 0.88 |

- $w\le3.6\times10^{-4}$. The fit compensates the missing rank almost completely: KL from $0.13$ (truncated truth) to $4\times10^{-5}$ (pseudo-truth).
- Bias at most $6\times10^{-4}$, about $(1$–$2)\,w$, ten times below the statistical error; an upper bound only, because two pseudo-truth starts disagreed by as much (correlation 0.31).
- Undetectable: predicted excess deviance 0.01–0.05 against a spread of 30–50.
- $k=2$ (truth at a singular point of the model) behaves like $k=4$.

### 3.4 Kraus rank of the truth, noise 0.3

[Numerical: [`../model_violation_rank_2q_noise0.3.ipynb`](../model_violation_rank_2q_noise0.3.ipynb)] As 3.3, at the noise-0.3 design ($L_{\max}=28$, $N=600$, $m=2200$, regime B), with two optimizer arms on the same datasets: target start (the pipeline) and warm start (the maximum-likelihood estimate, OPTIMIZATION.md).

| | $k=2$ | $k=4$ | $k=8$ | $k=16$ |
|---|---|---|---|---|
| max $w$ per gate | 0 | 0 | $8.2\times10^{-3}$ | $1.3\times10^{-2}$ |
| pairs within $\delta$, target (design: 0.996) | 1.000 | 0.996 | 0.994 | 0.989 |
| pairs within $\delta$, warm | — | 0.999 | — | 0.994 |
| median rmse/$\sigma^{\rm LAN}$, warm (target) | — (0.65) | 0.87 (0.90) | — (0.99) | 1.02 (1.01) |
| coverage of $\pm1.96\sigma^{\rm LAN}$, warm (target) | — (99%) | 97% (95%) | — (93%) | 93% (92%) |
| median spread over datasets / $\sigma^{\rm LAN}$, warm (target) | — (0.54) | 0.79 (0.79) | — (0.91) | 0.98 (0.94) |
| rms systematic error, warm (target) | — ($1.5\times10^{-3}$) | $1.4$ ($1.9$) $\times10^{-3}$ | — ($1.6\times10^{-3}$) | $1.2$ ($1.8$) $\times10^{-3}$ |

1. **The design holds for every truth rank.** Truncating the truth to rank 4 would move elements by up to $1.5\times10^{-2}$; the fit absorbs most of it (KL 4.6 → 0.018 for $k=16$).
2. **The violation adds spread, not bias.** The systematic error is the same with and without violation (the estimator's own finite-sample bias, about 0.4σ rms); the spread over datasets grows from 0.79σ to 0.98σ. This is the sandwich covariance of VALIDITY 4.7: the misfit flattens the likelihood along weakly determined directions (consequence 2), so the estimate varies more than $F^{-1}$ says.
3. **The pseudo-truth is ill-defined, and the estimator does not follow it.** Two pseudo-truth fits of the $k=16$ truth reached the same KL (0.4 deviance units apart at $m=2200$) but uncorrelated biases (correlation 0.09; differences up to 5.5σ). The refits' mean errors regress on either bias with slope 0.09–0.18 instead of 1, and coverage does not drop for elements with large $|b|$. The size of $b$ from one fit (rms $3\times10^{-3}$, max $\approx\delta$, $(0.6$–$1.5)\,w$ per gate) is an upper bound, 2–3 times the realized systematic error. The KL itself is robust: $D(\theta^\dagger)-D(\text{truth})$ averages 72 against $2m\,$KL = 80 ($k=16$).
4. **The deviance does not detect the violation.** The rank-4 fit gains more likelihood on rank-16 data than on rank-4 data ($\Lambda$ around $\theta^\dagger$ = 1.26 against 0.97 $n_{\rm id}$), so its deviance is lower than the rank-4 reference, by 118 ± 27. A goodness-of-fit test against a reference simulated from the estimate would not flag it.
5. **$k=2$** (truth on the boundary of the model) gives conservative intervals (rmse/σ 0.65), as in regime A.
6. **Optimizer:** the target start ends 21–25 nats below the warm one on every dataset, with elements up to 4.7σ away; the aggregates agree, the worst element does not ($2.3$ against $1.4\times10^{-2}$).
7. **Not run:** warm starts for $k=8$ and $4\times$ shots ($m=8800$) for $k=16$ and its anchor, which would confirm point 2 (spread halves with $m$; a bias would not). Commands in the notebook's conclusions.

### 3.5 The optimizer

[Numerical: [`../warm_start_2q.ipynb`](../warm_start_2q.ipynb); OPTIMIZATION.md 7]

- At the noise-0.3 design every target-start fit ended 7–160 nats below the best maximum found from warm starts, while its local certificate looked converged. Per element the error was up to 3.2σ (median 0.26σ).
- The aggregate T3 numbers barely change (rmse/$\sigma^{\rm LAN}$ 0.81 → 0.79, pairs within $\delta$ 99.7% → 99.9%); the worst element improves from $1.87$ to $1.44\times10^{-2}$.
- So for design validation the target start, which is what a real experiment uses, gives the right answer at 3.6× lower cost. For the bias of a wrong model and for deviances the warm start is needed.

### 3.6 Real device (IQM Garnet)

[Numerical: [`../device_transferability_1q.ipynb`](../device_transferability_1q.ipynb), [`../device_transferability_2q.ipynb`](../device_transferability_2q.ipynb); scripts 31–33] The recipe of Section 4, run once per system on Garnet on 2026-11-30 (calibration set `3dc26f68-137a-464b-9fb4-e835859d472a`, pinned for all jobs). There is no truth on a device, so the check is a parametric bootstrap of the device estimate (VALIDITY 7.2).

**Setup.**
- **Calibration inputs** (per qubit, Resonance API keys): prx gate error = 1 − `fidelity_1qb_gates_averaged`; CZ error = 1 − `cz_gate_fidelity`; assignment error `metrics.ssro.measure.assignment_error` (the `measure` gate that qiskit's measurement uses, not `measure_fidelity`); initialization error `characterization.model.init_error:herald=measure:measure=measure_fidelity` (the `measure=measure` variant has no QB1 entry). $T_1$, $T_2$, QNDness, the two-qubit Clifford error and gate durations are not used.
- **Target infidelities** [Derived here, `device_prior.py` docstring]: from $F_{\rm avg} = (dF_e+1)/(d+1)$ (Horodecki et al. 1999; Nielsen 2002; from memory, not checked), $r_{\rm avg} = \tfrac{d}{d+1}(1-F_e)$, so a one-qubit channel embedded in two qubits has $r_{\rm avg,2Q} = \tfrac65 r_{\rm avg,1Q}$. 1Q: every gate (Idle, Rx, Ry) gets $r_{\rm prx}$. 2Q: the five one-qubit slots get $\tfrac65(r_{\rm prx,0}+r_{\rm prx,1})$ (the spectator idles), CZ gets $r_{\rm cz}$. State and POVM: $1-\prod_q(1-\epsilon_q)$ and $1-\prod_q(1-e_q)$.
- **Rough prior** (Section 0) with the model's Kraus rank $d$: 2 at 1Q (at the full rank 4 the non-unitary gauge is an exact symmetry and no unitary-gauge-fixed element is estimable), 4 at 2Q. A detailed $T_1$/$T_2$ prior was avoided on purpose: it would be circular, and relaxation creates near-gauge directions that make some unitary-gauge-fixed elements need about $10^8$ shots (`depth_check_2q.ipynb`).
- **Design** ([`scripts/31_device_design.py`](scripts/31_device_design.py)): scan at the high prior; $m_{\rm design} = 1.5\,m_{\rm vT}$ ($\tau=2\tau_0$), checked at the nominal prior; budget $Nm\le10^6$, $m\le10^4$; the smallest feasible $N$, then the smallest $m$. `design.json` with the predictions was written before submission.
- **Run** ([`scripts/32_device_submit.py`](scripts/32_device_submit.py)): Idle = prx with angle $10^{-9}$ on every active qubit (qiskit-iqm 15.6 cannot send a delay and drops `id`), a barrier after every gate, transpilation at optimization level 0 with a fixed layout, circuit order shuffled.
- **Fit and check** ([`scripts/33_device_fit_bootstrap.py`](scripts/33_device_fit_bootstrap.py)): one fit from the perturbed target (Kraus operators, state and POVM all perturbed), T3 optimizer settings; bootstrap of 100 (1Q) and 50 (2Q) replicates refitted the same way; errors measured from the estimate.

| | 1Q (QB1) | 2Q (QB1–QB2) |
|---|---|---|
| design $L_{\max}$, $N$, $m$ (total shots) | 64, 60, 500 ($3\times10^4$) | 48, 300, 350 ($1.05\times10^5$) |
| regime at the high prior | A | B |
| pairs within $\delta$: pre-registered (vT, high prior) → bootstrap | 99.84% → **99.89%** (4 of 3600 outside) | 99.86% → **99.86%** (103 of 72 000 outside) |
| elements with $1.96\,s_f\le\delta$ | 36 of 36 | 1440 of 1440 |
| worst element $1.96\,\sigma$: predicted → bootstrap | $8.18\to8.17\times10^{-3}$ | $8.32\to8.46\times10^{-3}$ |
| median $s_f/\sigma^{\rm vT}$: high prior, nominal prior, estimate | 0.83, 1.08, 0.82 | 0.81, 1.08, 0.84 |
| median $s_f/\sigma^{\rm LAN}$ at the estimate (LAN fraction within $\delta$) | 0.05 (44%) | 0.22 (73%) |
| design rule at the estimate | same $L_{\max}$, $N$; $m_{\rm design}$ 473 (481) | same $L_{\max}$, $N$; $m_{\rm design}$ 339 (341) |
| $m_{\rm vT}$(high prior)/$m_{\rm vT}$(estimate) over the scan grid | 0.72–1.02 | 0.84–1.04 |
| deviance: data vs bootstrap | 51.5 vs 40.1 ± 8.0 (z = 1.4) | 775 vs 683 ± 35 (**z = 2.6**, no replicate above) |

**Figures** (from the notebooks; blue dashed = pre-registered vT prediction at the high prior, orange dotted = LAN prediction, aqua dash-dot = vT at the device estimate, black = device result; grey line = $\delta$).

*Fraction of (element, replicate) pairs with |error| within a tolerance $t$, for every $t$.* The pre-registered vT curve lies on the device curve at every tolerance, also in the tail (right panels, log scale); the LAN curve is far off. Top 1Q, bottom 2Q.

![Fraction of errors within a tolerance, 1Q](figures/device_1q_coverage.png)

![Fraction of errors within a tolerance, 2Q](figures/device_2q_coverage.png)

*The design curve at the chosen design: width of the worst element against shots per circuit.* $m_{\rm vT}$ is where the blue curve crosses $\delta$; the run used $1.5\,m_{\rm vT}$; the diamond is the device's worst element, on the predicted curve. Top 1Q, bottom 2Q.

![Design curve, 1Q](figures/device_1q_design_curve.png)

![Design curve, 2Q](figures/device_2q_design_curve.png)

*Design transfer: shots required by the prior against shots required by the device estimate, for every design of the scan.* All designs (15 of 15 at 1Q, 24 of 24 at 2Q) lie below the 1.5× line, i.e. inside what the margin covers; the run design (diamond) is on the diagonal. Top 1Q, bottom 2Q.

![Design transfer, 1Q](figures/device_1q_transfer.png)

![Design transfer, 2Q](figures/device_2q_transfer.png)

1. **The design reached $\delta$ in both systems, and the Fisher information predicted by how much.** The pre-registered fraction and worst width match the bootstrap to within 0.05 percentage points and 2%. This is the first test with a truth that is not in the random-noise family the design was tuned on.
2. **vT predicts, LAN is conservative.** As in 3.2, the incoherent rates are not resolved at these designs and the LAN width overstates the spread 5–19×. vT with $\tau = 2\tau_0$ of the prior is within about 20% (median), per element between 0.45 and 1.05 of the prediction at 1Q.
3. **Calibration underestimates the incoherent noise and overestimates SPAM.** GST's incoherent weight $1-\mu_1$ per gate is 1.1–3.7× the nominal prior at 1Q and 1.0–3.1× at 2Q; for Rx and Ry at 1Q and for the Idle, Rx on QB2 and Ry on QB1 at 2Q it exceeds even the high prior. The gauge-fixed Rx/Ry infidelities at 1Q are about 2× the RB prx error. The SPAM infidelity (state + POVM) is half the calibration value in both runs ($6.6$ vs $12.8\times10^{-3}$; $1.9$ vs $3.9\times10^{-2}$).
4. **Both safety factors mattered somewhere.** At the chosen designs the estimate needs $m_{\rm vT}$ 1.25× (1Q) and 1.36× (2Q) the nominal prior's and 0.98–0.99× the high prior's, so either the doubled prior or the 1.5× margin alone would have sufficed there. Over the whole grid the estimate needs up to 1.4× the high prior's $m_{\rm vT}$ (ratio 0.72), so the doubled prior alone is not conservative everywhere; with the margin it was.
5. **At 2Q the deviance detects a model violation, and the design survives it.** The data misfit the rank-4 Markovian model by about 13% in deviance. In 3.4 a violation of the Kraus rank *lowered* the deviance, so this excess suggests other effects (leakage, crosstalk, drift); they are not resolved here. The bootstrap cannot see the extra spread (3.4: +15–25%). Inflating the bootstrap spread by $\sqrt{775/683}=1.065$ (VALIDITY 7.2) leaves 99.8% of pairs within $\delta$; by 1.25, 99.3% of pairs and 98.5% of elements.
6. **One start and the T3 stopping rule were enough.** A refit of the 2Q data with a tight stopping rule (0.02 nat, 60 outer iterations) gained 0.4 nats and moved every element by at most $1.9\times10^{-4}$ (0.19 vT widths); on simulated 1Q data the two rules gave the same errors against the truth. Other starts were not tried, so a different local maximum (3.5) is not excluded. The certificate of VALIDITY 4.6 (1.7 and 42 nats remaining) is not meaningful here: it measures in LAN widths, which are far too wide.
7. **The depths were not too deep.** Under the 2Q prior the spread between circuits stays about 9× the shot noise at every length up to 48, and gate noise moves the outcome distributions by only 0.03–0.04 more (total variation distance) at length 48 than at length 8, far from the fully mixed limit. The 1Q fit at depth 64 shows no excess deviance.

**Caveats.** One run per system, one calibration set, two qubits of one device. The bootstrap is model-based and measures errors from the estimate, not from a truth. The estimator's finite-sample bias reaches $1.4\times10^{-3}$ (1Q) and $2.3\times10^{-3}$ (2Q), up to about 1.5 $s_f$, below $\delta$.

---

## 4. Recipe for a real device

Revised 2026-11-30 after the device test (3.6), which ran items 1–3, 5 and 6 as written here.

1. **Prior.** A rough prior is enough: the target followed by random noise, with one noise strength per gate, state and POVM matched to the infidelity derived from four calibration numbers per qubit (gate error from RB, CZ error, readout assignment error of the measure implementation the circuits use, initialization error; `device_prior.py`). Do not build a detailed $T_1$/$T_2$ model: it is not needed (3.6) and its relaxation structure creates near-gauge directions (`depth_check_2q.ipynb`). Kraus rank $d$ (2 for one qubit, 4 for two).
2. **Bracket the noise.** Design at twice the calibration infidelities. On Garnet the device's incoherent weight was 1–3.7× the nominal prior (3.6); designs hold for every less noisy truth (3.2), so err on the noisy side.
3. **Criterion.** $1.96\max_f\sigma_f^{\rm vT}\le\delta$ with $\tau = 2\tau_0$ of the prior, also checked at the nominal prior; $m = 1.5\,m_{\rm vT}$. The LAN width and the rate criterion are the conservative ends, not the decision (3.2, 3.6). Under a shot budget, take the smallest feasible $N$ (more shots per circuit, fewer circuits). Write the design and its predictions down before running.
4. **Model rank.** In simulation a Kraus rank too low did not break the design up to a weight $w\approx1.3\times10^{-2}>\delta$ beyond the model rank (3.3, 3.4); it widened the error distribution by about 15–25%, which the 1.5× margin covers. A pseudo-truth fit (script 28) gives an upper bound on the bias, 2–3 times the realized one. Do not rely on the deviance to choose the model rank (3.4), but do compare it with the bootstrap deviances: on the device it flagged a violation at 2Q (3.6), and inflating the bootstrap spread by $\sqrt{D_{\rm data}/\bar D_{\rm boot}}$ to 1.25 shows whether $\delta$ survives.
5. **Optimizer.** A single fit from the perturbed target (Kraus operators, state and POVM perturbed) with the T3 stopping rule was enough on the device (3.6). In simulation at noise 0.3 target starts ended at worse local maxima (3.5); if the estimate itself matters (bias, deviance), refit with a tight stopping rule and compare. The certificate of VALIDITY 4.6 is not meaningful when the LAN widths are far too wide.
6. **After the fit.** Parametric bootstrap and a goodness-of-fit test calibrated by simulation (VALIDITY 7.2): the bootstrap pairs within $\delta$ are the test of the design.

---

## 5. What is not tested

- **Per-gate heterogeneity and structured noise in simulation:** in all simulated truths every gate has about the same incoherent weight, and the noise is a random channel (no amplitude damping, dephasing, over-rotations, ZZ crosstalk or readout asymmetry). The device test (3.6) covers one instance of real, structured, heterogeneous noise (GST incoherent weight $3.8\times10^{-3}$ for CZ against $0.9$–$3.1\times10^{-3}$ for the one-qubit gates), not a controlled variation of it.
- **Mismatch in one component only,** e.g. the right coherent error but a worse $T_1$: `noise_strength` scales everything together.
- **Drift, leakage and non-Markovian noise** (VALIDITY 6). On the device they are present but not separated: the 2Q deviance excess (3.6) is not attributed to any of them.
- **Statistics:** one noise seed per strength, one design seed, 10 refits per case (each rmse ±24%). Device: one run per system, one calibration set, one qubit and one pair; no repeated runs, so drift between runs and the spread from model violation are not measured directly.
- **More qubits:** the 4Q pipeline (matrix-free Fisher, scripts 20 and 27) has not been run with a rough prior. The plan of the four-qubit device run, and its results as they come in, are in [FOUR_QUBIT_DEVICE.md](FOUR_QUBIT_DEVICE.md).

---

## 6. Files

| File | What it tests |
|---|---|
| [`../ptm_design_pipeline_2q.ipynb`](../ptm_design_pipeline_2q.ipynb) | the design pipeline; T4 (noise seed) |
| [`../noise_mismatch_2q.ipynb`](../noise_mismatch_2q.ipynb) | noise strength |
| [`../model_violation_rank_2q.ipynb`](../model_violation_rank_2q.ipynb) | Kraus rank of the truth at noise 0.05 |
| [`../model_violation_rank_2q_noise0.3.ipynb`](../model_violation_rank_2q_noise0.3.ipynb) | Kraus rank of the truth at noise 0.3, with target and warm starts |
| [`../warm_start_2q.ipynb`](../warm_start_2q.ipynb), [OPTIMIZATION.md](OPTIMIZATION.md) | the optimizer |
| [`scripts/28_pseudo_truth_fit.py`](scripts/28_pseudo_truth_fit.py) | pseudo-truth of a truth outside the model |
| [`scripts/30_run_model_violation_noise0.3.sh`](scripts/30_run_model_violation_noise0.3.sh) | the runs of the noise-0.3 model-violation notebook |
| [`../device_transferability_1q.ipynb`](../device_transferability_1q.ipynb), [`../device_transferability_2q.ipynb`](../device_transferability_2q.ipynb) | the device test of 3.6 (read-only analysis) |
| [`scripts/device_prior.py`](scripts/device_prior.py) | calibration snapshot (fetch, key mapping) and the rough prior; `python device_prior.py selfcheck` checks the 6/5 rule and the bisection |
| [`scripts/31_device_design.py`](scripts/31_device_design.py), [`scripts/device_design.py`](scripts/device_design.py) | design scan, budget rule and pre-registered predictions (`design.json`) |
| [`scripts/32_device_submit.py`](scripts/32_device_submit.py), [`scripts/device_run.py`](scripts/device_run.py) | circuits, local check, submission and retrieval on an IQM backend (token from `IQM_TOKEN`) |
| [`scripts/33_device_fit_bootstrap.py`](scripts/33_device_fit_bootstrap.py) | fit, parametric bootstrap, results R1–R5 and the design at the estimate |
| `data/device/2026-11-30_garnet_QB1/`, `data/device/2026-11-30_garnet_QB1_QB2/` | calibration, design, counts, estimate, bootstrap replicates and analysis of the two runs |
