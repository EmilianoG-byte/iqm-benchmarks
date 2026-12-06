# Optimization for the refit tests: cold starts, warm starts and how to check a fit

Companion to [PTM_PRECISION.md](PTM_PRECISION.md) and [VALIDITY.md](VALIDITY.md), written 2026-11-25 with Copilot. It answers one question for the simulation studies of this folder (T3, noise mismatch, model violation):

> The refit tests ask how the maximum-likelihood estimate is distributed. When the optimizer does not reach that estimate, how can we still measure its distribution, and how do we know we did?

Numerical results: notebook [`../warm_start_2q.ipynb`](../warm_start_2q.ipynb). **Provenance convention** as in the other files: **[Source: …]** literature, marked **(checked)** if compared with the text; **[Derived here]**; **[Numerical: …]**.

---

## Contents

0. [Terms and symbols](#0-terms-and-symbols)
1. [Answers in brief](#1-answers-in-brief)
2. [Why cold starts fail at the noise-0.3 design](#2-why-cold-starts-fail-at-the-noise-03-design)
3. [Why a warm start is legitimate](#3-why-a-warm-start-is-legitimate)
4. [The risk of a warm start, and the displaced start that removes it](#4-the-risk-of-a-warm-start-and-the-displaced-start-that-removes-it)
5. [How to check a fit](#5-how-to-check-a-fit)
6. [What a warm start does not test](#6-what-a-warm-start-does-not-test)
7. [Results](#7-results)
8. [Files](#8-files)

---

## 0. Terms and symbols

| Term | Meaning |
|---|---|
| $\ell(\theta)$ | log-likelihood $\sum_{c,i}m f_{ci}\log p_{ci}(\theta)$ of one dataset; the optimizer minimizes the cost $-\ell$ |
| $\hat\theta$ | maximum-likelihood estimate: the global maximizer of $\ell$ on the model, for one dataset |
| $\tilde\theta$ | the point the optimizer returns |
| center $\theta_0$ | where $\hat\theta$ is expected: the truth if it is inside the model, otherwise the pseudo-truth $\theta^\dagger$ (VALIDITY 4.7) |
| cold start | the perturbed target of script 07 (`get_initial_gate_set_for_optimization`), the start a real experiment would use |
| warm start | $\theta_0$ displaced along the tangent space by a random step $\xi$ and retracted onto the model (`ptm_design.perturbed_initial_gate_set`) |
| oracle start | $\theta_0$ itself ($\xi = 0$) |
| $c$ | size of the displacement in statistical widths |
| $\tau$ | cap of the displacement along directions the data do not resolve |
| $F = m\sum_k\lambda_kv_kv_k^\top$ | Fisher information at $\theta_0$ on the tangent space; $\lambda_k$ per shot (README 4.5) |
| $e_k$ | Fisher coordinate of a gate set relative to $\theta_0$: $\sqrt m\,u_k^\top\operatorname{diag}(p_0)^{-1/2}(p - p_0)$ (script 09). To first order $e_k = \sqrt{m\lambda_k}\,v_k\cdot(z - z_0)$, the displacement along $v_k$ in statistical widths. It uses only probabilities, so it is invariant under the gauge and under mixing of Kraus operators |
| $q_k$ | fraction of the initial error along $v_k$ that the optimizer leaves (Section 4.1) |

---

## 1. Answers in brief

1. **Why cold fits do not converge at the noise-0.3 design.** The per-shot Fisher eigenvalues span almost 7 decades (condition number $8\times10^6$), and the trust-region steps use truncated conjugate gradients with 10 iterations. Along the weakest directions such steps make little progress per iteration, and from the target the optimizer has to climb about $1.5\times10^5$ nats ([Section 2](#2-why-cold-starts-fail-at-the-noise-03-design)). In addition, **every cold fit stopped below the best maximum found for its dataset**: 7–160 nats lower, while its local certificate already looked converged ([Section 7](#7-results)).
2. **A warm start is legitimate in a simulation study.** $\hat\theta$ is defined by the likelihood alone, not by the start. From a start near $\theta_0$, only about $\frac12(c^2n + \Lambda)$ nats are left to climb, inside the region where the likelihood is close to quadratic and trust-region steps converge fast ([Section 3](#3-why-a-warm-start-is-legitimate)).
3. **Do not start at $\theta_0$ itself.** If the optimizer stalls along a direction, an oracle start leaves the estimate at the truth there, and the errors look smaller than they are. A start displaced by one statistical width ($c = 1$) removes the bias towards the truth. Its variance along a direction is exact if the optimizer converges or does not move, and at worst half the right value in between ([Section 4.2](#42-displaced-start-variance-of-the-returned-point)).
4. **The displacement must stay where the likelihood is quadratic.** Along unresolved directions one statistical width is larger than the model, and second-order effects of many such steps add up in the probabilities. The cap $\tau$ is therefore calibrated: the largest value for which the starts' Fisher coordinates match the intended ones within 10% ([Section 4.3](#43-the-cap-staying-in-the-quadratic-region)). At the noise-0.3 design this gives $\tau = \tau_0/8$.
5. **Check every fit** with the certificate of VALIDITY 4.6 (likelihood still to be gained, and the shift still to come of every element in LAN widths), and compare final costs across starts. Only the comparison finds other local maxima ([Section 5](#5-how-to-check-a-fit)).

---

## 2. Why cold starts fail at the noise-0.3 design

**Conditioning.** [Numerical: `../warm_start_2q.ipynb`] At the noise-0.3 truth and the design $L_{\max} = 28$, $N = 600$, the per-shot Fisher eigenvalues range from $1.7\times10^{-4}$ to $1.5\times10^3$: a condition number $\kappa\approx8\times10^6$. At the noise-0.05 design, where cold fits converge, the weakest directions are unresolved, and the estimate leaves them at the positivity boundary instead of optimizing along them (README 5.5).

**What that does to the optimizer.** [Source: Nocedal & Wright, *Numerical Optimization*, 2nd ed., Springer (2006), Ch. 5 (convergence of conjugate gradients in terms of the condition number) and Ch. 7 (truncated conjugate gradients in trust-region methods) (not checked)] On a quadratic, conjugate gradients reduce the error in the $F$-norm by at least a factor $2\big((\sqrt\kappa - 1)/(\sqrt\kappa + 1)\big)^j$ after $j$ iterations. With $\sqrt\kappa\approx3\times10^3$ this bound needs thousands of iterations. The optimizer of script 07 gives each trust-region step 10 conjugate-gradient iterations, 5 steps per operator block and outer iteration, and alternates between the Kraus, POVM and state blocks. The bound is pessimistic when the spectrum is clustered, which it is here. But the trend is the observed one: progress along the weakest directions is slow.

**How far it has to go.** From the cold start the likelihood still to gain is about $1.5\times10^5$ nats ([Section 7](#7-results)), most of it outside the region where the likelihood is close to quadratic. Twenty outer iterations end a median of 22 nats below the best maximum, and the certificate gives shifts still to come of 1.5–2.9 LAN widths for the worst element.

---

## 3. Why a warm start is legitimate

[Derived here]

1. **The estimate does not depend on the start.** $\hat\theta = \arg\max_\theta\ell(\theta)$ for the given dataset. The start decides only whether, and how fast, the optimizer reaches it. A refit test needs $\hat\theta$, so any start that reaches it is fine.
2. **Where $\hat\theta$ lies is known in a simulation.** Under local asymptotic normality, $\hat\theta - \theta_0$ is Gaussian with covariance $F^+$ (VALIDITY 4.3), so it lies within a few statistical widths of $\theta_0$ along every resolved direction.
3. **Near $\hat\theta$ the likelihood is quadratic,** $\ell(\hat\theta) - \ell(\theta)\approx\frac12(\theta - \hat\theta)^\top F(\theta - \hat\theta)$ (the observed information is close to $F$ there, VALIDITY 4.1). From a start $\theta_0 + \xi$, with $\xi$ independent of the data, the likelihood still to climb is
   $$
   \mathbb E\big[\ell(\hat\theta) - \ell(\theta_0 + \xi)\big]\approx\tfrac12\,\mathbb E\big[\xi^\top F\xi\big] + \tfrac12\,\mathbb E\big[(\hat\theta - \theta_0)^\top F(\hat\theta - \theta_0)\big] = \tfrac12\Big(\sum_k\mathbb E[e_k(\xi)^2] + \Lambda\Big),
   $$
   where the cross term vanishes because $\xi$ has mean zero. $\Lambda$ is the likelihood-ratio statistic, $n_{\rm id} = 624$ in the asymptotic regime and $0.88\,n_{\rm id}$ measured at this design (T3). For the displacement of Section 4.3 the first sum is $c^2\sum_k m\lambda_k/(m\lambda_k + \tau^{-2})$. With $c = 1$ this is a few hundred nats, against about $1.5\times10^5$ from the cold start.
4. **Trust-region methods converge fast there.** In the quadratic region a Newton-type step with an accurate enough inner solve converges locally superlinearly [Source: Nocedal & Wright (2006), Ch. 4 and 7 (not checked)]. What limits it here is the inner solve along the weakest directions, so a warm start helps, but it does not remove the conditioning. The certificate (Section 5) measures what is left.

---

## 4. The risk of a warm start, and the displaced start that removes it

### 4.1 A model of early stopping

[Derived here; a model, not a theorem] Write the returned point along Fisher direction $k$ as
$$
\tilde z_k = \hat z_k + q_k\,(z^{\rm start}_k - \hat z_k),\qquad q_k\in[0, 1],
$$
with $q_k\approx0$ for directions the optimizer has converged along and $q_k\approx1$ for directions it has not moved along. For a linear iteration on a quadratic (gradient descent with fixed steps, Richardson iteration) this holds exactly, with $q_k$ a polynomial in $\lambda_k$ fixed by the method. For conjugate gradients the polynomial depends on the starting error itself, so the model is an idealization.

### 4.2 Displaced start: variance of the returned point

Let $\theta_0$ be the truth, $\delta = \hat z - z_0$ the error of the exact estimate (variance $\sigma_k^2 = 1/(m\lambda_k)$ along $v_k$), and $\xi_k$ the displacement of the start, independent of the data, with mean zero and variance $s_k^2$.

- **Oracle start** ($\xi = 0$): $\tilde z_k - z_{0,k} = (1 - q_k)\,\delta_k$, with variance $(1 - q_k)^2\sigma_k^2$. Where the optimizer stalls, the returned point stays at the truth. **The errors look smaller than they are**, and a design would look better than it is.
- **Displaced start** ($\xi\ne0$): $\tilde z_k - z_{0,k} = (1 - q_k)\,\delta_k + q_k\,\xi_k$. The mean is zero: no bias towards the truth. The variance is
  $$
  (1 - q_k)^2\sigma_k^2 + q_k^2s_k^2 .
  $$
  With $s_k = c\,\sigma_k$ this is $\big[(1 - q_k)^2 + c^2q_k^2\big]\sigma_k^2$:
  - $c = 1$ gives exactly $\sigma_k^2$ both for $q_k = 0$ (converged) and $q_k = 1$ (not moved), and at worst $\frac12\sigma_k^2$ at $q_k = \frac12$;
  - no finite $c$ gives at least $\sigma_k^2$ for all $q_k$: that would need $c^2\ge2/q_k - 1$, which diverges as $q_k\to0$.

  So the displaced start removes the systematic optimism of the oracle start, but not the need to check convergence (Section 5).

In Fisher coordinates the prediction reads $\mathbb E[e_k^2] = (1 - q_k)^2 + c^2q_k^2$ for the displaced start and $(1 - q_k)^2$ for the oracle. The notebook compares these blocks of directions with the converged reference (Section 4 of the notebook).

### 4.3 The cap: staying in the quadratic region

Along directions the data do not resolve, $\sigma_k = 1/\sqrt{m\lambda_k}$ exceeds the size of the model (at the noise-0.3 design, up to 1.6 in units where a Kraus operator has norm about 1). The displacement is therefore capped at $c\,\tau$:
$$
s_k = \frac{c}{\sqrt{m\lambda_k + \tau^{-2}}} .
$$

**Choosing $\tau$.** [Derived here; Numerical: `../warm_start_2q.ipynb`] Section 3 needs the start inside the quadratic region. A first guess, the prior width $2\tau_0$ of the van Trees bound, is far outside it. At the noise-0.3 design about 80 directions are capped, and their displacements are comparable to the small Kraus amplitudes (0.12–0.23). A Kraus operator enters the probabilities quadratically, $K\rho K^\dagger$. So a displacement $\delta$ changes the probabilities at second order by $\delta\rho\delta^\dagger$, which has the same sign for all such directions. These second-order changes add up, and the measured Fisher coordinates of the strong directions come out 8 times larger than intended. The likelihood drops by about 4000 nats instead of 290.

The criterion uses the estimate itself. $\hat\theta$ is within shot noise of the data, i.e. its Fisher coordinates satisfy $\sum_ke_k(\hat\theta)^2\approx\Lambda$. A start farther away in probability space is somewhere no estimate is. `ptm_design.calibrate_warm_start_cap` therefore halves $\tau$, starting from $2\tau_0$, until the measured rms Fisher coordinates of a few starts match the intended ones within 10% in every block of directions.

| design | $\tau_0$ | calibrated $\tau$ | rms $e_k$ measured / intended, strongest block, at $2\tau_0$ → calibrated |
|---|---|---|---|
| noise 0.3, $L_{\max} = 28$, $N = 600$, $m = 2200$ | $3.3\times10^{-2}$ | $4.1\times10^{-3} = \tau_0/8$ | 8.5 → 1.01 |
| noise 0.05, $L_{\max} = 32$, $N = 400$, $m = 150$ | $5.5\times10^{-3}$ | $3.4\times10^{-4} = \tau_0/16$ | 4.8 → 1.00 (the weakest block binds: 6.3 → 1.07) |

**Price.** Directions with $m\lambda_k\tau^2 < 1$ are displaced by less than their statistical width. If the optimizer stalls along them, the oracle shrinkage of Section 4.2 returns there, to the extent of the cap. The notebook measures it with $e_k^2$ per block of directions.

---

## 5. How to check a fit

1. **Certificate** (VALIDITY 4.6; `ptm_design.optimizer_shift_certificate`). At the returned point, with $g$ the Riemannian gradient of $\ell$ and $F$ the Fisher information there:
   - the remaining gain $\frac12g^\top F^+g$ (nats);
   - for every gauge-fixed PTM element, $|\mathbf d_f^\top F^+g|/\sigma_f$, the shift still to come in LAN widths. Well below 1 certifies the fit for that element.

   It is local. It cannot see a better maximum elsewhere, and where the estimate has near-zero Fisher eigenvalues (collapsed rates at noise 0.05) $F^+$ amplifies tiny gradients and the numbers mean nothing.
2. **Final cost across starts.** Fit the same dataset from two or more starts and compare $-\ell$. A fit with a small remaining gain but a higher cost than another fit of the same dataset is at a different, worse local maximum. This is the only one of these checks that tests assumption E1 (VALIDITY 3).
3. **Fisher coordinates per block** of directions (Section 4.2), against the converged reference: below 1 where the optimizer stalled from an oracle start, above 1 where optimizer error is added.
4. **The stopping criteria are not a check.** `absolute_tolerance` is an extrapolated estimate of the remaining decrease (VALIDITY 4.6), and at the noise-0.3 design no fit met any criterion, including fits whose certificate is excellent.

---

## 6. What a warm start does not test

- **Finding the right basin from a start an experiment can use (E1).** On a device there is no $\theta_0$. The warm start answers the statistical question of the refit tests; whether a real fit finds $\hat\theta$ is a separate, optimizer question. The cold-start arms of the notebook keep measuring it. Options for real data: several cold starts and the lowest cost; a start from a cheaper estimate, e.g. a fit at short depth, or one with fewer Kraus operators used to initialize the full one; better inner solves (more conjugate-gradient iterations or preconditioning by the Fisher information).
- **The conditioning.** A warm start shortens the path; it does not make the weakest directions easier. The certificate shows what remains.
- **A truth outside the model.** The center is then the pseudo-truth of script 28, itself the result of a long fit, whose precision limits the warm start (model-violation notebook).

---

## 7. Results

[Numerical: [`../warm_start_2q.ipynb`](../warm_start_2q.ipynb), run of 2026-11-25; noise-0.3 truth (seed 42), design $L_{\max} = 28$, $N = 600$, $m = 2200$; 10 datasets; warm and oracle fits with 60 outer iterations, 0.02 nat, relative precision $10^{-6}$.]

| arm | final cost above the best (median; max) | remaining gain (median) | worst shift still to come / $\sigma^{\rm LAN}$ (median) | at the best maximum | time per fit |
|---|---|---|---|---|---|
| cold, default (20 outer iterations, 1 nat) | 22; 31 nat | 11 nat | 2.3 | 0 of 10 | ~85 s |
| cold, converged (60 outer iterations, $10^{-4}$ nat) | 11; 163 nat | 0.13 nat | 0.24 | 0 of 10 | — |
| cold, tight (as warm; 2 datasets) | 7.1; 7.6 nat | 0.05 nat | 0.16 | 0 of 2 | ~350 s |
| oracle ($c = 0$) | 0; 0.05 nat | 0.01 nat | 0.06 | 10 of 10 | ~290 s |
| warm ($c = 1$, $\tau = \tau_0/8$) | 0.004; 0.05 nat | 0.03 nat | 0.07 | 10 of 10 | ~310 s |

1. **Cold starts stop at a worse maximum, not only slowly.** The longer cold fits are locally converged by the certificate (0.05–0.13 nat left nearby, worst shift 0.16–0.24σ), yet 6–160 nats below the maximum the warm and oracle fits find. The cold tight and cold converged runs end at the same cost to the millinat on both datasets they share, so this is where the cold path leads, not a matter of iterations. Distance from the best estimate: median 0.17σ, maximum 2.3σ (cold converged) and 3.2σ (cold default).
   - *Added 2026-12-06:* in 9 of the 10 cold converged fits the estimated state is pure, while the oracle and warm fits keep $\lambda_2\approx6.5$–$12\times10^{-3}$: the cold path collapses the state in its first outer iteration and cannot restore its rank afterwards. Holding both SPAM operators fixed for the first outer iterations ("freeze") avoids the collapse, and a cold fit with freeze, or with the injection step "restore", reaches the best maximum. See [STATE_COLLAPSE.md](STATE_COLLAPSE.md) Sections 3, 5 and 6.
2. **Warm and oracle starts find the best maximum on every dataset**, and agree with each other to a median of $0.006\sigma$ (maximum $0.18\sigma$). The likelihood to climb from the warm start was 362 nats, against 372 predicted by Section 3 (from the cold start: $1.5\times10^5$).
3. **No shrinkage towards the start.** The Fisher coordinates per block of directions are the same for all arms, including the cold ones that started $1.5\times10^5$ nats away. The values below 1 along the weak directions (0.36–0.9) are therefore a property of the estimator (README 5.5), not of the start. The worst case of Section 4.2 did not occur, because from a nearby start the optimizer converges along all directions ($q_k\approx0$).
4. **The T3 conclusions survive, with less optimizer noise.**
   - rmse/$\sigma^{\rm LAN}$ 0.81 (cold default) and 0.79 (warm);
   - coverage of $\pm1.96\sigma^{\rm vT}$ 95.3% and 96.4%;
   - pairs within $\delta$ 99.7% and 99.9%;
   - $\Lambda/n_{\rm id}$ 0.89 and 0.95 (Wilks: 1).
   - The worst element falls from $1.87$ to $1.44\times10^{-2}$: part of the worst-element excess of T3 was optimizer error. The rest, $1.4\delta$, remains.
5. **Control at noise 0.05, where the cold fits converge.** Warm fits take 5 outer iterations (26 s), reach the best cost on every dataset (the cold default on 6 of 10, at most 1.2 nat below), and agree with the cold estimates to a median of $0.002\sigma$ (maximum $0.03\sigma$). The statistics are identical.
6. **Warm starts are not faster at noise 0.3**: about 55 outer iterations and 5 min per fit, because the conditioning remains (Section 2). They are better: they reach the maximum the test is about.

**Consequences.**
- Refit tests at noise-0.3-like designs should use warm starts: `--init truth`, or `--init file` with the pseudo-truth when the truth is outside the model.
- On real data the cold start is the problem. At this noise level assumption E1 fails from the target: fits from the perturbed target end at a worse maximum, with elements up to 3σ off. Real fits need several starts or a better initialization (Section 6), and the cost comparison of Section 5 to choose among them.

---

## 8. Files

| File | What it does |
|---|---|
| [`scripts/ptm_design.py`](scripts/ptm_design.py) | `retract_to_model`, `perturbed_initial_gate_set`, `calibrate_warm_start_cap`, `log_likelihood`, `fisher_coordinates`, `optimizer_shift_certificate` |
| [`scripts/17_ptm_refit_runner.py`](scripts/17_ptm_refit_runner.py) | `--init truth` or `--init file --init-file <npz>` with `--init-scale c`: warm starts with the calibrated cap; saves the initial point, time and cost history |
| [`scripts/29_run_warm_start.sh`](scripts/29_run_warm_start.sh) | the refits of the notebook (chains `warm`, `oracle`, `controls`) |
| [`../warm_start_2q.ipynb`](../warm_start_2q.ipynb) | cold, oracle and warm fits of the same datasets: cost, certificate, agreement, T3 statistics, Fisher coordinates per block |
