# Transferability of a Fisher-information design: does a design made at a prior guess hold for the device?

Companion to [PTM_PRECISION.md](PTM_PRECISION.md), [VALIDITY.md](VALIDITY.md) and [OPTIMIZATION.md](OPTIMIZATION.md), written 2026-11-26 with Copilot. It collects the tests of one question:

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

---

## 1. Answers in brief

1. **The design transfers across what GST is for, and not across what sets the noise scale.** Changing the noise structure at fixed strength (another seed) changed the required shots by a factor 0.74–1.01 and not the best $(L_{\max}, N)$. Changing the strength or the regime changes the required shots by orders of magnitude ([Section 2](#2-why-some-things-transfer-and-others-do-not)).
2. **Noise strength: the window is lopsided.** Both tested designs hold for every less noisy truth (down to $s_{\rm design}/24$) and fail for noisier ones beyond a factor of about 1.4 (design at 0.3) to 3–4 (design at 0.05). The Fisher information predicts this window without fitting, through the vT width with $\tau = 2\tau_0$ *of the assumed noise* ([3.2](#32-noise-strength)).
3. **The pipeline's rate criterion raises false alarms under mismatch.** Unresolved incoherent rates make LAN conservative, not wrong; they are needed for calibrated LAN intervals, not to reach $\delta$ ([3.2](#32-noise-strength)).
4. **Kraus rank of the truth, noise 0.05: irrelevant.** Truths of rank 2, 8 and 16 behave like rank 4. The bias is at most about $(1$–$2)\,w\le6\times10^{-4}$, ten times below the statistical error, and the deviance does not see it ([3.3](#33-kraus-rank-of-the-truth-noise-005)).
5. **Kraus rank of the truth, noise 0.3: the design still holds, at a modest price.** Even with a weight beyond rank 4 of up to $1.3\times10^{-2}$ per gate, above $\delta$, 98.9–99.9% of the pairs are within $\delta$. The violation widens the error distribution by about 15–25% (coverage of the LAN interval 97% → 93%) instead of adding a bias. The pseudo-truth's bias overstates the systematic error by a factor 2–3, and the deviance does not detect the violation; it even comes out lower ([3.4](#34-kraus-rank-of-the-truth-noise-03)).
6. **The optimizer is part of the procedure.** At noise-0.3-like designs the fit from the target ends at a worse local maximum (errors up to about 3σ per element). The aggregate T3 numbers barely change, so design validation with target starts is sound, but quantities that need the maximum-likelihood estimate itself (bias, deviance) need warm starts in simulation and several starts on real data ([3.5](#35-the-optimizer)).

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

---

## 4. Recipe for a real device

1. **Prior.** Build a rank-4 prior from calibration data, per gate: incoherent infidelity from $T_1$, $T_2$ and gate durations, coherent error from RB or interleaved RB minus the decoherence limit, readout error as the POVM (`ptm_design.fake_backend_gate_set` does most of this). Better: a pilot GST estimate.
2. **Bracket the noise.** Use an ensemble of priors spanning the plausible range of the incoherent infidelity (Section 3.2 shows this is what matters), and design at the upper end. In the tested family a design that holds at the noisiest prior holds for every less noisy one.
3. **Criterion.** $1.96\max_f\sigma_f^{\rm vT}\le\delta$ with $\tau = 2\tau_0$ of each prior, checked over the ensemble; the LAN width as the conservative end. Keep a margin of about 1.5× in $m$ for the worst element.
4. **Model rank.** Estimate the Choi weight beyond the model's rank, $w$, e.g. from a full-rank decoherence model of the prior. In the tested family the rank did not break the design up to $w\approx1.3\times10^{-2}>\delta$ (3.3, 3.4); it widened the error distribution by about 15–25%, which the 1.5× margin in $m$ covers. A pseudo-truth fit (script 28) gives an upper bound on the bias, 2–3 times the realized one. Do not rely on the deviance to choose the model rank.
5. **Optimizer.** On data, fit from several starts and keep the lowest cost; check the certificate of VALIDITY 4.6.
6. **After the fit.** Parametric bootstrap and a goodness-of-fit test calibrated by simulation (VALIDITY 7.2).

---

## 5. What is not tested

- **Per-gate heterogeneity:** in all truths every gate has about the same incoherent weight. On devices the CZ is often ten times worse.
- **Structured noise:** amplitude damping and dephasing, coherent over-rotations, ZZ crosstalk, readout asymmetry. The truth families here are random channels.
- **Mismatch in one component only,** e.g. the right coherent error but a worse $T_1$: `noise_strength` scales everything together.
- **Drift, leakage and non-Markovian noise** (VALIDITY 6).
- **Statistics:** one noise seed per strength, one design seed, 10 refits per case (each rmse ±24%).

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
