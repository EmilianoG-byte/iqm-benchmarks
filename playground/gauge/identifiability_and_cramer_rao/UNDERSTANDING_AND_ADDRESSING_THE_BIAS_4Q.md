# Understanding and addressing the bias at four qubits

*Started 2026-12-18 as a checkpoint after the bootstrap at (2300, 64) and $10^7$ shots.*

This document continues [FOUR_QUBIT_DEVICE.md](FOUR_QUBIT_DEVICE.md) Section 7.28 and [ONE_QUBIT_BIAS_PLAN.md](ONE_QUBIT_BIAS_PLAN.md). It holds:
- the plan for understanding and reducing the bias of the four-qubit estimates;
- the plan for making the reported error bars include that bias;
- the results of these plans, as new sections at the end.

The planned Section 7.29 of FOUR_QUBIT_DEVICE.md moves here.

**Contents.**
1. [Where we stand](#1-where-we-stand)
2. [Design criteria in the reported quantities](#2-design-criteria-in-the-reported-quantities)
3. [The avenues at a glance](#3-the-avenues-at-a-glance)
4. [First batch: A1–A3, the cause of the bias](#4-first-batch-a1a3-the-cause-of-the-bias)
5. [First batch: D1–D2, widths of the reported quantities](#5-first-batch-d1d2-widths-of-the-reported-quantities)
6. [Deferred and conditional avenues](#6-deferred-and-conditional-avenues)
7. [Decisions](#7-decisions)
8. [Preparation checklist](#8-preparation-checklist)
9. [Results](#9-results)

**Terms.**
- **PTM**: Pauli transfer matrix, 256 × 256 per gate. **Survival entries**: the 255 entries per gate where the target PTM is ±1; they carry the decay.
- **Gauge-fixed elements**: PTM elements after bringing the gate set into the gauge closest to the target (`device_fit.gauge_fixed_elements`). There are 587 520 non-constant ones: 9 gates × rows 1–255 × 256 columns.
- **SPAM**: state preparation and measurement. **POVM**: positive operator-valued measure, the measurement model.
- **Error generator** $L = \log(R_t^\top R)$ of a gate with PTM $R$ and target $R_t$. **Pauli decay rate** $\gamma_P = -L_{PP}$.
- **Entanglement infidelity** $1 - F_e$, with $F_e = \operatorname{tr}(R_t^\top R)/d^2$ and $d = 16$.
- **Incoherent weight**: the weight of a gate's small Kraus operators, $\sum_{k\ge1}\lVert K_k\rVert^2/d$. **Weight ratio**: estimate over truth. This is the bias metric used since FOUR_QUBIT_DEVICE 7.11, stored per fit under `systematic` in the fit's JSON.
- **MLE**: maximum-likelihood estimate.
- **vT**: van Trees width, $\sqrt{d_f^\top(mF_1 + I/\tau^2)^{-1}d_f}$. It includes the design prior of width τ.
- **LAN**: local asymptotic normality. The LAN width, $\sqrt{d_f^\top F^+ d_f}$, uses the data alone.
- **SD**: standard deviation. **RMSE**: root-mean-square error. The bootstrap RMSE about the estimate is $\sqrt{\tfrac1R\sum_r(\theta^*_r-\hat\theta)^2}$.
- **N**: number of circuits. **$L_{\max}$**: maximal sequence length ("depth"). **m**: shots per circuit. **M**: total shots. **R**: number of bootstrap replicates.
- **D**: deviance, $2\sum n\log(n/m\hat p)$ over all circuits and outcomes. **$n_{\rm id}$** = 17 376: number of identifiable parameters. **Λ** = D(truth) − D(fit): how much more likely the fit is than the truth. Wilks' theorem: for a regular model at its maximum, Λ is χ² with $n_{\rm id}$ degrees of freedom, so $\Lambda/n_{\rm id}\approx1\pm0.011$.
- **k** (A1): scale of the rehearsal truth's incoherent part. k = 1 is the rehearsal truth; the device's calibration level is about k = 0.5.
- **×1, ×2**: design priors with 1 and 2 times the device's calibration infidelities. The rehearsal truth is the ×2 prior drawn with noise seed 42; the design priors use noise seed 7.
- **Evidence tags**: [Derived] (computed here, steps given), [Inferred] (reasoned, not measured), [Numerical] (measured).

---

## 1. Where we stand

### 1.1 The operating point

- **Design:** (N, $L_{\max}$) = (2300, 64), design seed 0.
- **Shots:** m = 4300 per circuit, M ≈ $9.9\times10^6$ in total.
- **Truth:** the ×2 truth, noise seed 42.
- **Fit:** T3 settings, freeze 1. Source fit `d0_T3_m10x_fz1` with 4 bootstrap replicates (FOUR_QUBIT_DEVICE 7.28).

### 1.2 Accuracy meets the design target; the error bars do not include the bias

**The design target is met.** The target was every gauge-fixed PTM element within δ = $10^{-2}$ of the truth, at 95 %.
- The check is $|\hat R - R|\le\delta$, element by element, on both gate sets gauge-fixed to the target (`35_rehearsal_4q.py`, fit mode, `fraction_within_delta`).
- At the operating point all 587 520 elements pass. The worst error is $3.05\times10^{-3}$ and the median $0.29\times10^{-3}$ [Numerical, fit JSON; 7.26].

**But δ is coarse for what we report.** The quantities of interest are themselves about δ or smaller:

| quantity | size | bias at the operating point |
|---|---|---|
| decay-signed shift per survival entry, one-qubit | — | +0.50 × $10^{-3}$ (7.28: +0.495) |
| decay-signed shift per survival entry, CZ–CZ | — | −1.30 × $10^{-3}$ (7.28: −1.303) |
| entanglement infidelity, one-qubit | 6.15–6.35 × $10^{-3}$ | +1.5 % to +17 % per gate |
| entanglement infidelity, CZ–CZ | 17.9 × $10^{-3}$ | −7 % |
| incoherent weight ratio, one-qubit mean / CZ–CZ | — | 1.101 / 0.906 |

**Why sums of elements expose the bias** [Derived].
- For Clifford targets $R_t$ is a signed permutation, $P\mapsto s_P\,\pi(P)$. So $1-F_e = \tfrac1{256}\sum_{P\ne I}(1-s_P R_{\pi(P),P})$: the infidelity is the mean of the 255 survival entries' deficits.
- A bias $b$ shared by the entries shifts the infidelity by $\tfrac{255}{256}b\approx b$.
- Independent noise of SD σ per entry gives an infidelity SD of $\sqrt{255}\,\sigma/256\approx\sigma/16$.
- So a bias of about 1σ per element becomes about 16 SDs in the infidelity. Observed: CZ–CZ at z = −24 with the bootstrap SD, one-qubit gates at +0.4 to +6.6 (7.28).

**The bootstrap SD is honest for the noise only.**
- Within a gate, the bootstrap width matches the noise part of the error: 0.50σ against 0.49σ (one-qubit survival) and 0.72σ against 0.69–0.70σ (other entries) (7.28).
- The errors also carry a systematic part of about 0.4σ per element that repeats across independent datasets of the same truth (correlations +0.22 to +0.44; 7.28). The bootstrap does not see it.

**The bootstrap RMSE about the estimate looks honest, but is preliminary.**
- It covers 8 of 9 per-gate infidelities within 1.96 widths; the bootstrap SD covers 1 of 9.
- With class-pooled widths it covers the elements at 84–96 % without the class correction, and 96–99 % with it.
- It rests on R = 4 (each per-gate width uncertain by about ±35 % [Derived: $1/\sqrt{2R}$]), one truth and one dataset, and it was found after seeing the data (7.28).

**For coauthors, in one line:** every element is accurate to the design target. The fidelities and decay rates are biased by up to 17 %, and error bars from the bootstrap SD understate their error by factors of 2–25.

### 1.3 What is known about the bias

1. **It is the estimator's, not the optimizer's.**
   - Started at the truth, the fit walks to the same biased maximum (ΔD = 0, +14, −111 deviance units).
   - The per-gate pattern of the two starts correlates at 0.96–0.997 (7.20).
2. **The one-qubit excess appears with SPAM held at the truth.** After the first block, in which only the gates move, it is already at 72–84 % of its final size (7.20 item 4).
3. **The CZ–CZ deficit appears only once SPAM moves.** With SPAM at the truth CZ–CZ is at 1.09, 0.97 and 0.98; it drops to 0.86–0.96 in the first iteration in which the state and POVM move. This is not tested further (7.20 item 5).
4. **It falls with the total shots.** Ratio − 1 = $(0.42\pm0.02)(M/10^6)^{-0.40\pm0.03}$ at depth 40, for either design (7.18).
5. **It falls with depth, faster than the information grows.**
   - The one-qubit ratio is 1.82, 1.42 and 1.24 at $L_{\max}$ = 24, 40 and 64, at $10^6$ shots (7.22).
   - From depth 40 to 64 the excess fell 43 % while $\bar u$ rose 19 % (7.25). $\bar u$ is the mean of the small Choi eigenvalues over their widths.
   - CZ–CZ is not helped by depth (0.906 against 0.903; 7.24).
6. **More shots alone cannot fix it within the budget.** From 1.10 at $10^7$, the $M^{-0.40}$ law needs $10^7\times2^{1/0.40}=5.7\times10^7$ shots for 1.05 [Derived]. The device budget is about $10^7$.
7. **It is not a function of $\bar u$ alone.**
   - A bias depending only on $\bar u\propto\sqrt M$ would need bias $\propto \bar u^{-0.8}$ to give the shot law.
   - That law predicts a 13 % smaller excess from depth 40 to 64 [Derived: $1.19^{-0.8}=0.87$], against 43 % observed.
   - At two qubits, truths at six noise strengths showed no inflation at $\bar u\approx2$–4 (7.13).
8. **No single eigenvalue near zero carries it.** Each one-qubit gate's three small Choi eigenvalues are nearly equal (1.36–1.93 × $10^{-3}$), and the excess is spread over all three (7.28).
9. **Each gate has its own offset.**
   - The between-gate SD of the one-qubit infidelity ratio is 0.051 at (2300, 64), against about 0.025 for one gate's noise (7.28).
   - The offsets anti-correlate with how often each gate occurs in the seed-0 circuits (−0.74, −0.94, −0.94 in three designs), although the counts differ by only 1–2 %.
   - The bootstrap replicates, on the same circuits, do not follow the counts (+0.18) (7.28).
10. **The model is not misspecified.** The truth has Kraus rank 4, as the model does (7.28).

### 1.4 Open questions

| question | why it matters | avenue |
|---|---|---|
| Does the bias scale with the incoherent noise, or stay at a fixed absolute size? | It decides how the rehearsal carries over to the device. The device's calibration level has about half the truth's incoherent noise. | A1 |
| Do the per-gate offsets belong to the gates or to the design draw? | If they come from the draw, a balanced design can remove them. | A2 |
| Is the CZ–CZ deficit a trade with SPAM? | If so, more SPAM information or a SPAM constraint can fix it. | A3 |
| Does the one-qubit bias keep falling beyond depth 64? | It decides whether to go deeper, if the hardware allows. | A4 (deferred, Section 6) |
| What do the Fisher predictions say about the noise of the infidelity and of single decay rates? | It decides whether a criterion in these quantities can guide the design. | D1, D2 |
| Can the RMSE recipe be trusted? | Error bars that include the bias are needed whatever B achieves. | C |

---

## 2. Design criteria in the reported quantities

**Any differentiable quantity has a width on the dense route.**
- `fisher_dense.quantity_widths` gives the vT and LAN widths of any quantity from its tangent gradient, once $F_1$ is decomposed.
- The four-qubit designs all used this route (`device_design_dense.py`, script 34).

**The infidelity criterion is a linear functional** [Derived]. From 1.2, $1-F_e$ is a fixed linear combination of gauge-fixed PTM elements. Its gradient is the signed sum of 255 survival-element gradients divided by 256. Equivalently, it is `fisher_matrix_free.entanglement_infidelity` through `quantity_gradient` with the gauge context. The two give a cross-check.

**Relative precision is possible for quantities bounded away from zero.**
- The criterion is $1.96\,\sigma(f)\le\varepsilon\,f_0$, with ε the relative tolerance and $f_0$ the quantity's size under the prior.
- It fits infidelities and Pauli decay rates. To first order $\gamma_P\approx1-s_P R_{\pi(P),P}$, since $L\approx R_t^\top R-I$ near the target.
- It does not fit off-diagonal PTM entries or the off-diagonal error generator, which are near zero. They keep an absolute δ.
- **The gain in robustness:** an absolute δ cannot see that a cleaner device needs a finer measurement, and a relative target can. The priors match only the infidelity scale (rough priors), so $f_0$ should be taken at the smallest plausible level (×1).

**Three limits, to keep in view.**
1. **Precision criteria control the noise, not the bias.**
   - The CZ–CZ infidelity's bootstrap SD is $0.054\times10^{-3}$ against a bias of $1.30\times10^{-3}$ (7.28).
   - A criterion on the infidelity's noise would most likely be met already. Such a criterion helps only through the design changes it induces, for example balancing the gates if A2 points to the draw.
2. **The survival entries' vT widths are set by the prior.**
   - At depth 64, ×2 and 430 shots, the median 1.96σ is 1.24 × $10^{-3}$ (vT) against 4.97 × $10^{-3}$ (LAN) for the one-qubit survival entries.
   - Their vT widths barely change with depth, while their LAN widths shrink (7.25 item 3).
   - A vT-based criterion on decay rates or infidelities would therefore barely respond to the design. D1 and D2 report LAN and vT widths side by side, and the criterion should use the LAN width (or a weaker prior) [Inferred].
3. **We cannot yet design against the bias itself.**
   - In a regular model the MLE's first-order bias is of order $1/M$. The second-order expansion of the score gives $\hat\theta-\theta = I^{-1}U + O_p(1/M)$, whose first term has mean zero, so the mean error is $O(1/M)$. This is the standard Cox–Snell result.
   - Ours falls as $M^{-0.40}$ (1.3 item 4), so the asymptotic formula does not describe it. A bias criterion needs the mechanism first.

---

## 3. The avenues at a glance

| ID | avenue | question it answers | cost | status (2026-12-21) |
|---|---|---|---|---|
| **A1** | truths with the incoherent part ×0.5 and ×2 | proportional or floor bias? | 2 fits, about 7.5 h each, 2 cores, 8.7 GB | **done: floor** (9.1) |
| **A2** | refit with design seed 1, same truth | per-gate pattern: gates or draw? | 1 fit, about 7.5 h | **done: mixed**; post hoc mostly noise (9.1) |
| **A3** | SPAM held at the truth for the whole fit | is the CZ–CZ deficit a SPAM trade? | 1 fit, about 7.5 h, no new fit code | **done: not a SPAM trade** (9.1) |
| **A4** | depth 96 | does the one-qubit bias keep falling? | 1 fit, about 10–11 h, 12–13 GB [Inferred, 7.25] | **deferred**: hardware check of the depth (Section 7) |
| **D1** | per-gate infidelity widths, dense route, (2300, 64) | noise of the infidelity per gate; can the prediction replace the bootstrap SD? | 3 evaluations, about 20–30 min and 7 GB each | **done**: LAN 1.8× the bootstrap SD (9.1) |
| **D2** | relative widths of single Pauli decay rates, first order | what a relative target would ask of the design | seconds, from stored design files | **done**: no design meets 10 % or 20 % (9.1) |
| B1 | balanced design: per-gate criterion or equal gate counts | removes the per-gate offsets | new design + 1 fit | if A2 says "draw" |
| B2 | deeper design | lowers the one-qubit shift | new design + 1 fit | if A4 runs and the bias falls |
| B3 | SPAM-side remedy: more SPAM information, or a SPAM constraint | removes the CZ–CZ deficit | design and/or fit change | if A3 says "SPAM trade" |
| B4 | different estimator (prior, regularization) | last resort | open | not planned |
| **C** | validate the RMSE recipe at (2300, 64): new datasets of the ×2 truth and of a ×1 truth | can the error bars be trusted? | 27 fits (about 2.2 days), then x + y at ×1 (52 in all for x + y = 25) | **prepared 2026-12-29**; runs before B (Section 7) |

**Running order.** A1, A2 and A3 make exactly four fits: one wave on Baldur's 8 cores, about 7.5 h and about 35 GB in total [Derived from the boot64 wave: 7.44–7.53 h and 8.6–8.7 GB per fit]. D1 and D2 run on Baldur first (about 30 min, 6 + 1 cores), since the wave fills the cores. Commands: [`../../baldur/README.md`](../../baldur/README.md), section "The cause of the bias and the widths of the reported quantities".

---

## 4. First batch: A1–A3, the cause of the bias

### A1. Truths with the incoherent part scaled by ×0.5 and ×2

**Question.** Is the bias a fixed fraction of the incoherent weight, or a fixed absolute excess?

**Rationale.**
- Every four-qubit fit so far used the same ×2 truth. We varied the information (shots, depth, circuits), never the size of the incoherent noise. The ×1 truth has never been fitted (7.13).
- The device's calibration level (×1) has about half the truth's incoherent noise, and the two-qubit device had 1–3.7 times the ×1 incoherent weight (FOUR_QUBIT_DEVICE 3.4). The ×0.5 end is therefore the case that matters most.
- A1 changes one thing at a time: the eigenvalue sizes, at fixed design, shots, coherent errors and SPAM. It cannot by itself prove that small eigenvalues cause the bias.

**Construction** (new option `35 setup --incoherent-scale k`, applied to the copied ×2 truth). For each gate:
1. Take the canonical Kraus operators from the Choi eigendecomposition: the dominant $K_0$ and the small $K_1$–$K_3$.
2. Scale the small ones: $K_i\to\sqrt k\,K_i$ for $i\ge1$.
3. Rebuild $K_0$ from its polar decomposition $K_0 = U_0|K_0|$ as $K_0\to U_0\sqrt{I-k\sum_{i\ge1}K_i^\dagger K_i}$.

This keeps the channel trace-preserving and of rank 4, and keeps the unitary factor $U_0$. It requires $k\sum_{i\ge1}K_i^\dagger K_i\le I$, which holds easily at weights of $10^{-3}$–$10^{-2}$. SPAM is unchanged.

**Checks before any fit** (setup prints them; it writes nothing if one fails, and the fit mode refuses such a folder):
- incoherent weight per gate = k × the original, to $10^{-6}$ relative;
- trace preservation to $10^{-12}$;
- the small Choi eigenvalues scale by k, to $10^{-3}$ relative;
- ~~the coherent part, the antisymmetric part of $L$, changes by less than 1 % of its norm per gate~~ — revised 2026-12-18, before any run (accepted by the user, Section 7):
  - the unitary factor $U_0$ is unchanged, to $10^{-10}$;
  - the change of the antisymmetric part $A$ of $L$ is the part the small Kraus operators carry themselves, $(k-1)\,\mathrm{antisym}(R_t^	op R_{
m small})$, up to at most 15 % of the change.

**Why the 1 % check was revised** [Numerical, prototype on the ×2 truth, 2026-12-18].
- The small Kraus operators have an antisymmetric PTM part of their own: $|\mathrm{antisym}(R_t^	op R_{
m small})|$ is 3.1–4.2 % of $|A|$ for the one-qubit gates and 5.9 % for CZ–CZ. Scaling them by k changes $A$ by $(k-1)$ times that.
- Measured change of $A$: 1.6–2.1 % (one-qubit) and 3.0 % (CZ–CZ) at ×0.5; 3.2–4.2 % and 6.2 % at ×2. The predicted part explains it to 4–9 %; the rest is second order.
- $U_0$ itself changes by $2	imes10^{-15}$. So no construction that scales the incoherent operators can pass the 1 % check; the check measured the incoherent part, not the coherent one.

**Checks of the two truths** [Numerical, `35 setup` on the laptop, scratch folders, 2026-12-18]:

| check | tolerance | ×0.5 | ×2 |
|---|---|---|---|
| incoherent weight / (k × original) − 1 | $10^{-6}$ | $1.2	imes10^{-8}$ | $4.9	imes10^{-8}$ |
| trace preservation | $10^{-12}$ | $4.7	imes10^{-15}$ | $3.1	imes10^{-15}$ |
| small Choi eigenvalues / (k × original) − 1 | $10^{-3}$ | $2.5	imes10^{-8}$ | $1.1	imes10^{-7}$ |
| change of $U_0$ | $10^{-10}$ | $1.7	imes10^{-15}$ | $1.5	imes10^{-15}$ |
| unexplained share of the change of $A$ | 0.15 | 0.072 | 0.085 |

The incoherent weights go from 4.6–5.1 × $10^{-3}$ (one-qubit) and 14.2 × $10^{-3}$ (CZ–CZ) to half and twice that.

**Runs.**
- Two new rehearsal folders, `2026-12-18_N2300_L64_inc0.5` and `…_inc2`, at the operating point (launcher step `biassetup`).
- Same design (seed 0) and same dataset seed (d0), at 4300 shots: `fit --dataset 0 --shot-factor 10`.
- Using the same dataset seed gives common random numbers, which may reduce the noise of the comparison [Inferred].

**Pre-registered readings.**
- **Primary:** the one-qubit mean weight ratio, against 1.101 at ×1 of the current truth.
- Pictures [Inferred from 1.101; the noise of a class mean is about ±0.01, from 0.025 per gate over 8 gates]:

  | picture | ×0.5 | ×2 | meaning for the device |
  |---|---|---|---|
  | proportional: a fixed fraction | about 1.10 | about 1.10 | about 10 % at any noise level |
  | floor: a fixed absolute excess | about 1.20 | about 1.05 | worse on a cleaner device |
  | steeper than a floor (driven by $\bar u$) | well above 1.20 | below 1.05 | much worse on a cleaner device |

- **Decision rule at ×0.5,** the more discriminating end:
  - ≤ 1.13: proportional;
  - 1.17–1.25: floor;
  - \> 1.25: steeper;
  - 1.13–1.17: between, and ×2 decides.
- **Secondary:** CZ–CZ weight ratio, against 0.906, read with the same pictures for its deficit; per-gate infidelity ratios; Pauli decay rates.

**What each outcome changes.**
- **Proportional:** the rehearsal's relative biases carry over to the device. A relative error statement, together with the C track, is enough.
- **Floor or steeper:** the device's bias would be about twice the rehearsal's or more. Reducing it (B) becomes necessary before the device run. A relative-precision criterion on the small Choi eigenvalues, dropped in Section 2, comes back into consideration.

### A2. Refit with design seed 1, same truth

**Question.** Do the per-gate offsets belong to the gates, or to the seed-0 draw of circuits?

**Rationale.**
- Every fit so far shares the truth and design seed 0. The 0.92 correlation across depths (7.24) therefore does not separate gates from draw (correction of 2026-12-17, 7.28).
- The offsets anti-correlate with the gate counts, but the replicates do not follow the counts (1.3 item 9).
- At (3500, 40) the between-gate SD falls to the noise level (0.023), yet its pattern correlates +0.60 with depth 64.

**Construction.**
- A new option `35 setup --design-seed s` that overrides the design seed of the design run.
- New folder `2026-12-18_N2300_L64_seed3` (seed from the pre-check below), with the truth copied from the depth-64 folder. τ₀ is copied too; it enters only the widths used in the analysis.
- The fit compares with stored element widths only if they were computed at the folder's own design seed. So the seed-3 fit's JSON has no `predictions`; the readings do not use them.

**Pre-check, before choosing the seed** (seconds, no fit). The per-gate counts of the new draw must not be ordered like seed 0's. If |corr(counts seed 1, counts seed 0)| ≥ 0.3 over the eight one-qubit gates, try seed 2, and so on. The seed is chosen from the design only, never from fitted data.

**Pre-check result** [Numerical, `56_bias_causes_4q.py seeds`, 2026-12-18; `data/rehearsal_4q/2026-12-18_design_seed_check.json`]:

| design seed | correlation with seed 0's one-qubit counts | |
|---|---|---|
| 1 | +0.57 | rejected |
| 2 | −0.58 | rejected |
| 3 | +0.14 | **chosen** |

The counts are 8366–8615 per gate for seed 0 (one-qubit spread 1.1 %) and 8422–8629 for seed 3.

**Run.** `fit --dataset 0 --shot-factor 10` at the operating point.

**Pre-registered readings,** over the eight one-qubit gates:
- $r_{\rm gates}$: the correlation of the seed-3 per-gate infidelity ratios with seed 0's at depth 64.
- $r_{\rm counts}$: their correlation with the seed-3 gate counts.
- $s$: the between-gate SD of the seed-3 ratios.
- **Expectation if the pattern fully belongs to the gates:** $r_{\rm gates}\approx0.75$ [Derived: the systematic part $\sqrt{0.051^2-0.025^2}=0.044$ over the total $0.051$, squared, is 0.75: what a repeat with the same noise would show on average].

| outcome | rule | what it changes |
|---|---|---|
| gates | $r_{\rm gates}\ge0.5$ and $r_{\rm counts}>-0.3$ | B1 is not a remedy; the per-gate offsets must be covered by the error bars (C) |
| draw | $r_{\rm gates}\le0.2$ and ($r_{\rm counts}\le-0.5$ or $s\le0.035$) | B1 (balanced design) is worth building |
| mixed | anything else | the pattern has both parts; decide B1 on the size of $s$ |

**Caveat.** The counts differ by only 1–2 % between gates, so a design mechanism would be surprisingly sensitive. A "draw" outcome calls for a check that the effect is not a coincidence of the two draws, for example a third seed [Inferred].

### A3. SPAM held at the truth for the whole fit

**Question.** Is the CZ–CZ deficit a trade between the CZ–CZ gate and SPAM?

**Rationale.** In the truth-start test (7.20 item 5), CZ–CZ stayed at 0.97–1.09 while SPAM was at the truth. It dropped to 0.86–0.96 in the first iteration in which the state and POVM moved, while the SPAM error ended a few percent low. That test froze SPAM for one iteration only.

**Run.**
- `fit --dataset 0 --shot-factor 10 --start truth --freeze-outer 20` in the depth-64 folder, as fit `d0_T3_m10x_ts_fz20`.
- Same frequencies as the source. With the cap at 20 outer iterations and stopping suspended while SPAM is frozen, SPAM stays at the truth for the whole fit.
- No new fit code.

**Pre-registered readings.**
- **Primary:** the CZ–CZ weight ratio, against 0.906 in the source.
  - **≥ 0.97: SPAM trade.** Two thirds or more of the deficit disappears, and 0.97 is where CZ–CZ sat with SPAM at the truth in 7.20.
  - **≤ 0.93: not a SPAM trade.** The deficit comes from the gate model itself.
  - **Between: partial.**
- **Secondary:**
  - The one-qubit mean ratio. It should stay at about 1.10, since 7.20 item 4 showed the one-qubit excess with SPAM at the truth. A drop below 1.05 would mean SPAM matters for the one-qubit gates too.
  - The deviance cost of holding SPAM. It is recorded but not used as a criterion: the bias is worth only tens of deviance units (7.20 caveat).

**What each outcome changes.**
- **SPAM trade:** B3 is the lever. But holding SPAM at the truth is an oracle that the device does not have. The remedy must come from the design (more SPAM information) or a SPAM model constrained by independent data.
- **Not a SPAM trade:** the CZ–CZ deficit stays an open estimator question, and the C track must cover it.

---

## 5. First batch: D1–D2, widths of the reported quantities

### D1. Per-gate infidelity widths on the dense route

**Question.**
- How large is the noise of each gate's infidelity, from the full Fisher information?
- Can this prediction stand in for the bootstrap SD of the noise?
- Do the per-gate widths follow the per-gate bias pattern?

**What is computed.**
- At (2300, 64), seed 0, for three gate sets: the ×1 and ×2 design priors (seed 7; what a design criterion would use) and the rehearsal truth (seed 42; for the comparison with the bootstrap).
- For each gate set: $F_1$, its eigendecomposition, and the infidelity gradients by both routes (Section 2). Then the vT and LAN widths at m = 430 and 4300.
- Also the total Pauli decay $-\operatorname{tr}L$. Its gradient is the exact one, $d(-\operatorname{tr}L)/dR_{ij} = -[(R_t^\top R)^{-1}R_t^\top]_{ji}$ [Derived: $d\operatorname{tr}\log M = \operatorname{tr}(M^{-1}dM)$], not the first-order form. Both cost the same, and the first-order form is 8–12 % off here (below).

**Laptop test of the gradients** [Numerical, ×2 truth, 2026-12-18; no Fisher eigendecomposition]:
- The two infidelity routes agree to $3\times10^{-14}$ relative per gate, so the widths will agree to the same order.
- The $-\operatorname{tr}L$ coefficients agree with central finite differences to $10^{-8}$.
- $-\operatorname{tr}L$ is only 0.75–0.81 × $256\,(1-F_e)$, and its gradient 0.88–0.92 × the first-order one. Coherent errors raise the infidelity at second order but leave $\operatorname{tr}L$ unchanged. So "$\gamma_P\approx 1-s_PR_{\pi(P),P}$" (Section 2) holds for the decay only up to about 10 %. D2 uses that form, so its widths carry this error.

**Cost.** The stored evaluation at (2300, 64) ×1 took 32 min and 7.1 GB on 2 Baldur cores. Without the 12 min of element widths, one evaluation is about 20 min [Numerical: `points/N2300_L64_x1.json`, `seconds`].
- **Baldur:** three in parallel on 6 cores, about 25 min and 21 GB.
- **Laptop:** one after another, about 1–1.5 h [Inferred].

**Pre-registered readings.**
1. **Cross-check of the two gradient routes:** widths agree to $10^{-6}$ relative.
2. **Prediction against the bootstrap,** at the rehearsal truth and 4300 shots.
   - If the survival entries were independent, the infidelity SD would be about $0.05\times10^{-3}$ [Derived: one-qubit LAN median $1.96\sigma=4.97\times10^{-3}$ at 430 shots (7.25), so $\sigma\approx0.80\times10^{-3}$ at 4300, divided by 16].
   - The bootstrap SDs are $0.054\times10^{-3}$ for CZ–CZ and 0.06–0.27 × $10^{-3}$ for the one-qubit gates (R = 4, ±35 %).
   - **Agreement:** the LAN width within the bootstrap SD's ±35 % for at least 7 of 9 gates. Then the Fisher prediction can stand in for the noise part of the error bar.
3. **Per-gate balance.**
   - The spread of the one-qubit infidelity widths across gates.
   - Their correlation with the per-gate bias pattern of 7.28.
   - If the widths differ by less than 5 % while the biases differ by 15 %, information balance does not explain the offsets, and B1 stays a remedy only if A2 points to the draw.
4. **Relative widths** $1.96\sigma/(1-F_e)$ per gate and prior. A few percent is expected for the one-qubit gates [Inferred from item 2]. This shows whether an infidelity criterion would be binding at all.

### D2. Relative widths of single Pauli decay rates, first order

**Question.**
- How precisely does each design resolve single decay rates, relative to their size?
- Which design would a relative target choose?

**What is computed** (no new Fisher evaluation). To first order $\sigma(\gamma_P)=\sigma(R_{\pi(P),P})$. That is the width of one survival entry, stored per element in every design file `data/design_4q/2026-12-03_provisional/points/*.npz`.
- vT: `element_van_trees_at_run`, scaled to other m as in `52_element_accuracy_4q.widths_at`.
- LAN: `element_lan_sigma_one_shot`.
- $\gamma_P$: from each prior's error generator.
- Designs: (2300, $L_{\max}$) for $L_{\max}$ = 24, 40, 64, 96 and 128, and (1400–4600, 40), at ×1 and ×2.

**Cost.** About 35 s (laptop test run 2026-12-18, output in `data/design_4q/2026-12-03_provisional/reported_widths/` and `figures/4q_decay_rate_widths.png`; the readings wait for the checkpoint after the Baldur runs). The Baldur run (step `biasd2`) reads the same files and gives the same numbers.

**Implementation choices** (not fixed by the plan):
- Shots: 10 × each design's $m_{\rm run}$, the $10^7$ budget (4300 at N = 2300).
- "The 90th percentile of single rates" is taken per gate, and a design passes ε if its worst gate does.
- vT at other m: the central version of `52_element_accuracy_4q.widths_at`, now with the design's own $m_{\rm run}$.

**Pre-registered readings.**
1. **Per gate and design:** the median and 90th percentile of $1.96\sigma(\gamma_P)/\gamma_P$, LAN and vT, at 4300 shots.
2. **Rough expectation** [Derived].
   - The mean $\gamma_P$ equals the infidelity to first order: about $6.2\times10^{-3}$ (one-qubit) and $18\times10^{-3}$ (CZ–CZ).
   - With a LAN σ of about $0.8\times10^{-3}$ per survival entry at 4300 shots, a rate of average size is resolved to about 13 % (one-qubit) and 4–5 % (CZ–CZ), at 1σ.
   - Rates well below the mean are resolved much worse.
   - The bootstrap's relative SDs were 2.9–6.8 % (7.28). How the two compare is a reading in itself.
3. **The design a relative target would choose:** for ε = 10 % and 20 % on the 90th percentile of single rates, the cheapest design on the existing grid. Does it go deeper than 64?
4. **Prior reliance:** vT against LAN per design. Large gaps would confirm limit 2 of Section 2 for the decay rates.

**What D1 and D2 change together.**
- Whether criteria in the infidelity and the decay rates are binding at the current design.
- Whether they would pick a different design.
- Whether the Fisher prediction can replace the bootstrap SD for the noise part of the error bars.

None of this addresses the bias directly (Section 2, limit 1).

---

## 6. Deferred and conditional avenues

### A4. Depth 96 (deferred)

- **Question:** does the one-qubit bias keep falling beyond depth 64? Up to 64 it fell as $L_{\max}^{-1.27}$; the power law extrapolates to 1.06 at 96 [Inferred, 7.25]. CZ–CZ is not expected to change (7.24).
- **Why deferred (decision 2026-12-18):** a coworker will first check on hardware whether circuits this deep still give a usable signal under realistic noise. Leakage, circuit duration and noise outside the model all grow with depth (7.25 item 5; FOUR_QUBIT_DEVICE Section 5). If depth 96 is too deep on hardware, A4 and B2 are moot.
- **If the hardware check also puts depth 64 in doubt,** the operating point moves to a shallower depth.
  - The mechanism conclusions of A1–A3 should carry over, since they concern the estimator [Inferred].
  - Their numbers, and the C track, would be redone at the new depth.
- **Cost when run:** 1 fit, about 10–11 h at the cap and 12–13 GB [Inferred: linear in $L_{\max}$; 7.25].

### B. Reducing the bias (conditional on A)

| | remedy | condition | what it needs |
|---|---|---|---|
| B1 | balanced design: equal gate counts, or a per-gate infidelity criterion (D1) in the selection | A2: "draw" | a design option, a new design, 1 fit |
| B2 | deeper design | A4 run, bias falling, hardware allows | a design evaluation, 1 fit |
| B3 | SPAM-side remedy: more SPAM information in the design, or SPAM constrained by independent data | A3: "SPAM trade" | design or fit change, 1 fit |
| B4 | different estimator (prior, regularization) | only if B1–B3 fail | open; makes results depend on the prior |
| — | more shots | not viable | $5.7\times10^7$ for 1.05 (1.3 item 6) |

**Note on per-gate corrections.** A correction after the fit cannot fix single gates. Telling each gate's offset apart takes the information the data lack, as the bootstrap's failure per gate shows (7.28). A per-element bootstrap bias correction made the errors worse (rms 0.80 → 1.16; 7.28).

### C. Validating the RMSE recipe (before B, at (2300, 64): decision of 2026-12-28)

**Why it is needed regardless of B.** Even if B removes most of the bias, only a validation can tell how much is left and whether the error bars cover it.

**Pre-registered before the analysis** (to write before the results of steps 1–2 are looked at):
- the recipe: centre, width, multiplier (× 1.96 or a t-type value for finite R), R;
- the quantities: per-gate infidelity and total decay, incoherent weight and coherent part, Pauli rates grouped by qubit and weight, elements, diamond distances;
- the pass criteria.

**Design of the validation (revised 2026-12-29; the plan of 2026-12-18 is below it).**
- **Many datasets of few truths.**
  - The plan of 2026-12-18 asked for different truths, because it took the per-gate offsets to belong to the truth or to the draw of circuits.
  - A2 (9.1) showed that they follow the dataset. The correlation of the per-gate offsets is +0.97 for the same dataset, +0.27 for the same dataset seed on another truth, and −0.01 for other circuits on the same truth. They are noise of the single dataset, about ±4.5 % per gate.
  - What stays fixed is the class shift: the one-qubit infidelity reads +8–9 % high at design seeds 0 and 3.
  - New datasets of the same truth are therefore independent cases. Together they give the distribution of estimate − truth: its mean is the bias and its spread the statistical uncertainty, the two things the error bar must cover.
- **Dataset seeds, not design seeds.**
  - The hardware runs the circuits of design seed 0, so its error bars are claims over shot noise at those circuits.
  - At fixed circuits, one bootstrap width per truth serves all its datasets, so each new dataset costs one fit. A new design seed would need a width of its own (a source fit and replicates).
  - A2 found the class shift equal at design seeds 0 and 3. The A2 fit (design seed 3) can be scored against the design-0 width at no cost.
- **Two truths, for the noise level.**
  - A1 found a floor: the relative bias grows as the noise falls. A recipe validated only at ×2 could be optimistic for the device.
  - The truths are the current one (×2, noise seed 42) and the same seed at ×1, which has the calibration infidelities, the same noise directions and a smaller size (`35 setup --truth-scale 1`).
  - One noise structure only. A second seed at a single scale would add one anecdotal structure, confounded with the scale [Inferred].
- **No shared shot noise between the truths.**
  - The ×2 datasets are k = 1–10 (sampling seeds 1001–1010). The ×1 source is k = 20 and its datasets k = 21 onward (seeds 1020 onward). A1's +0.27 shows that the same dataset seed on another truth correlates the offsets.
  - The replicate seeds, 5000 + 10000 (F − 1) + 100 k + r, are apart from all of these: for F = 10, 95 000 + 100 k + r.
- **One width per truth.**
  - Each dataset is scored against the bootstrap width of its truth's source fit (R = 20 at ×2). On hardware the width comes from the dataset's own replicates.
  - The shortcut holds if the width barely changes between datasets. The check is the LAN widths at each dataset's estimate, with no fit [to do].
- **Finite R.** The RMSE width from R replicates is uncertain by about $1/\sqrt{2R}$: ±16 % at R = 20, ±20 % at R = 12. The multiplier must allow for it (pre-registration).
- **Enough cases.**
  - With 10 datasets, each truth gives 80 one-qubit cases (8 gates × 10). For example, the rule "at most 7 outside" [Derived: binomial, n = 80]:
    - fails a truly 95 % recipe with probability 0.047;
    - passes an 85 % recipe with probability 0.073;
    - passes a 90 % recipe with probability 0.45.
  - The plan of 2026-12-18 had 40 cases and passed an 85 % recipe with probability 0.263.
  - The direct readings are sharper than the count: each gate's bias is known to ±SD/√10 ≈ 0.3 SD, and the spread across datasets can be compared with the bootstrap SD.
  - CZ–CZ gets 10 cases per truth, enough only for a gross failure.

**Plan and order (2026-12-29)** [Derived: 4 fits per wave of about 7.5 h; Baldur queue `stage3_rehearsal.sh cqueue`, README section "The validation of the error bars"]:

| order | what | fits | when |
|---|---|---|---|
| 1 | ×2: replicates r4–r19 of `d0_T3_m10x_fz1` (R = 20) | 16 | queued first |
| 2 | ×2: datasets k = 1–10 | 10 | right after 1 |
| — | ×1: the truth (about 10–20 min) and the source fit k = 20 | 1 | in the free slots of the last wave of 2 |
| 3 | ×1: x replicates of the source | x | after 1–2; x decided then |
| 4 | ×1: y datasets k = 21 … 20 + y | y | after 1–2; y decided then |

- **Time:**
  - Steps 1–2 and the ×1 source: 27 fits, 7 waves, about 52 h, about 2.2 days.
  - With x + y = 25, the total is 52 fits, about 4 days.
- **Step 2 does not wait for step 1.** The new datasets are fitted exactly like the source fit. Nothing in the replicates changes how they run; only their analysis waits for the pre-registration.
- **The ×1 source runs early** to measure the fit time at ×1, which x and y depend on.

**The plan of 2026-12-18 (superseded on 2026-12-29).**
- It asked for different truths, not more datasets of one truth: 5 truths (seed 43 as the first new one) gave 40 one-qubit cases.
- **(a)** finish the current truth to R = 20 (16 fits), then 4 new truths with a source and R = 8 each (36 fits): 52 fits, about 4 days.
- **(b)** R = 20 everywhere: 100 fits, about 8 days.

---

## 7. Decisions

| date | decision | by |
|---|---|---|
| 2026-12-17 | The bootstrap SD error bars are not sent as they are. The remaining 16 replicates of the depth-64 bootstrap are on hold until the C track (7.28). | together |
| 2026-12-18 | This document replaces the planned 7.29. Results of the plan go in Section 9. | user |
| 2026-12-18 | Prepare A1, A2, A3, D1 and D2 now. | user |
| 2026-12-18 | A4 (depth 96) waits until a coworker confirms on hardware whether that depth still gives a usable signal under realistic noise. | user |
| 2026-12-18 | D1 and D2 run on Baldur, before the wave of four fits. | user |
| 2026-12-18 | A2 uses design seed 3 (pre-check: seeds 1 and 2 have count correlations +0.57 and −0.58). | rule of Section 4 |
| 2026-12-18 | A1: the 1 % check on the antisymmetric part of $L$ is replaced by "$U_0$ unchanged" and "the change is the small operators' own part" (Section 4, A1). The coherent part of $L$ changes by 1.6–6.2 %, through the incoherent operators' own antisymmetric part; accepted. | user |
| 2026-12-18 | Order on Baldur: D1 and D2 first, then `biassetup` and the four fits. | user |
| 2026-12-28 | C runs first, before B, at the current design (2300, 64) and estimator. The hardware run (about 1 h of QPU time) comes after. If B or A4 later changes the estimator or the design, C is redone. | user |
| 2026-12-29 | C revised (Section 6, C): two truths, noise seed 42 at ×2 and at ×1, and new dataset seeds at design seed 0 instead of new truths (A2: the per-gate offsets follow the dataset). Order: the 16 remaining replicates of the ×2 source, then 10 new ×2 datasets, then x replicates and y datasets at ×1, with x and y decided after the first two. The 16 replicates are no longer on hold (row of 2026-12-17). | user; seed 42 at ×1 proposed by Claude |
| open | C: x and y (×1 replicates and datasets), after steps 1–2. The pre-registration (recipe, quantities, pass rule), before their analysis. | — |

---

## 8. Preparation checklist

Prepared 2026-12-18. Part is in commit 6ec9a41 (made during the preparation); the launcher, README, script 57, the `widths_at` change and the later edits of this document are not yet committed. No fit and no Fisher evaluation has run.

- [x] `35 setup --incoherent-scale k`: `ptm_design.scale_incoherent_part` and `35_rehearsal_4q.incoherent_scale_checks` (checks as revised in A1). Smoke test on the laptop into scratch folders, both scales pass.
- [x] `35 setup --design-seed s`: overrides `design_seed` in `run.json` and the selection; the truth copy ignores the design seed; `tau0_note` records which seed τ₀ belongs to.
- [x] A2 pre-check: `56_bias_causes_4q.py seeds`; seed 3 chosen (A2).
- [x] Launcher steps in `playground/baldur/stage3_rehearsal.sh`: `biassetup`, `bias` (the four fits, `MAX_CORES=8`), `biasd1`, `biasd2`; dry runs checked. Commands in the Baldur README.
- [x] D2: `57_reported_quantity_widths_4q.py d2`; test run on the laptop.
- [x] D1: `device_design_dense.ptm_combination_gradients`, `reported_quantity_gradients`, `infidelity_gradients_matrix_free`; runner `57 … d1 --gate-set x1|x2|truth`, report `57 … d1-report`. Gradients tested at four qubits on the laptop; runner and report tested with a stand-in spectrum.
- [x] Analysis of A1–A3: `56_bias_causes_4q.py analyse` (tables, readings, figure `figures/4q_bias_causes.png`); tested on the source fit, and the readings code with the source in place of the missing fits.
- [x] Revised A1 check accepted (Section 7).
- [x] Commit, push, then run on Baldur: D1 and D2 first, then the four fits (ran 2026-12-18 to 12-19; results in 9.1).

**C, prepared 2026-12-29** (not yet committed; nothing has run):
- [x] `35 setup --truth-scale s`: run.json records `truth_scale`; the fit and bootstrap modes read `priors/x<s>.npz` (`truth_path`); x2 folders are unchanged. Tested in a scratch folder: the run.json differs from the depth-64 folder's only in `truth_scale`.
- [x] `playground/baldur/queue.sh`: keeps MAX_CORES / 2 jobs running, skips finished outputs, lets a job wait for a required file, picks up appended jobs. Tested on the laptop with stand-in jobs.
- [x] Launcher steps `cx1setup` and `cqueue` (groups `cboot`, `cdata`, `cx1truth`, `cx1source`, `cx1boot`, `cx1data`); dry runs checked. Commands in the Baldur README.
- [ ] Pre-registration of C (above), before the analysis of steps 1–2.
- [ ] Check of the ×1 truth once built: per-gate infidelity against the calibration, incoherent and coherent shares.
- [ ] Analysis script for C.

---

## 9. Results

### 9.1 First batch: A1–A3 and D1–D2 (runs 2026-12-18 to 12-19 on Baldur, analysed 2026-12-21)

**What ran.**
- D1: 3 evaluations, 18–19 min and 5.3 GB each.
- D2: 1 min.
- The four fits: 4.5–7.2 h and 8.5–8.7 GB each. All ran to the cap of 20 outer iterations except A1 ×0.5, which stopped on the tolerance after 18.

**Scripts and data.**
- Readings: `56_bias_causes_4q.py analyse` and `57_reported_quantity_widths_4q.py d1-report`, with the rules exactly as pre-registered.
- Post-hoc checks: `56_bias_causes_4q.py checkpoint`, saved in `data/rehearsal_4q/2026-12-21_bias_checkpoint.json`.

**In one paragraph.**
- The one-qubit bias behaves mostly as a floor: its absolute size barely grows with the noise (exponent 0.34). On the device, at about half the rehearsal truth's incoherent noise, it would therefore be about 1.7× the rehearsal's in relative terms.
- The CZ–CZ deficit is not a SPAM trade.
- The per-gate pattern does not belong to the gates. Post hoc, it looks like the noise of the one dataset. The noise per gate is about the size of the LAN width, 1.8× the bootstrap SD.
- Single Pauli decay rates cannot meet a relative target of 10 % or 20 % within $10^7$ shots, on any design of the grid. Per-gate infidelities can: about 9–12 % at 1.96 σ.
- Post hoc: Λ stays at 0.47–0.88 $n_{\rm id}$ in every rehearsal fit and rises with shots and noise. The fits are therefore not in the regime where the asymptotic formulas hold. This may be the common cause.

![A1-A3 readings](figures/4q_bias_causes.png)

*Figure (script 56, `analyse`).*
- *(a) A1: one-qubit mean and CZ–CZ weight ratio against k, with the two pre-registered pictures.*
- *(b) A2: per-gate infidelity ratio at design seed 3 against seed 0.*
- *(c) A3: weight ratio per gate, with SPAM fitted (source) and held at the truth.*

#### A1: floor (pre-registered reading)

| k | one-qubit mean weight ratio | proportional picture | floor picture | one-qubit mean infidelity ratio | CZ–CZ weight ratio | CZ–CZ infidelity ratio |
|---|---|---|---|---|---|---|
| 0.5 | **1.173** | 1.101 | 1.203 | 1.104 | 0.879 | 0.921 |
| 1 (source) | 1.101 | — | — | 1.079 | 0.906 | 0.928 |
| 2 | **1.064** | 1.101 | 1.051 | 1.058 | 0.925 | 0.936 |

**The verdict is "floor"** [Numerical]: 1.173 at ×0.5 lies in the band 1.17–1.25.
- The margin is thin. The noise of a class mean is ±0.013–0.019 [Derived: between-gate SD 0.037–0.055 / √8], not the ±0.01 assumed in Section 4, so 1.173 is also compatible with "between".
- ×2 settles it. 1.064 is 0.013 from the floor picture and 0.037 from the proportional one.

**In absolute terms** (post hoc, figure below, panel a). The decay-signed shift per survival entry, in $10^{-3}$, at k = 0.5, 1 and 2:
- **One-qubit:** +0.400, +0.495, +0.642. It grows as $k^{0.34}$ (floor: $k^0$, proportional: $k^1$). The relative excess falls as $k^{-0.72}$.
- **CZ–CZ:** −0.86, −1.30, −2.08, as $k^{0.63}$. This lies between the two pictures. CZ–CZ's deficit is closer to proportional than the one-qubit excess.

**What this changes (pre-registered).**
- The device's bias would be larger than the rehearsal's in relative terms:
  - one-qubit: about +17 % in weight and +10 % in infidelity;
  - CZ–CZ: −12 % in weight and −8 % in infidelity.
- Reducing the bias (B) becomes necessary before the device run.
- A relative-precision criterion on the small Choi eigenvalues comes back into consideration.

#### A2: mixed (pre-registered reading); post hoc, mostly noise

- **Seed 3 against seed 0:**
  - $r_{\rm gates} = -0.01$, against 0.75 expected if the pattern belonged to the gates;
  - $r_{\rm counts} = -0.23$;
  - $s = 0.045$ (seed 0: 0.051).
- **Rule:** neither "gates" ($r_{\rm gates}\ge0.5$) nor "draw" ($r_{\rm counts}\le-0.5$ or $s\le0.035$), so **mixed**. The plan's rule for "mixed" says to decide B1 on the size of $s$. It equals seed 0's.
- **The class means agree:** one-qubit weight ratio 1.119 at seed 3 against 1.101, and infidelity ratio 1.092 against 1.079, both within the ±0.018 noise of a class mean. **The class shift belongs to the estimator, not to the draw.**
- **The count mechanism is not confirmed.** At seed 0 the offsets anti-correlated with the gate counts (−0.74 to −0.94, 1.3 item 9). At seed 3 the correlation is −0.23. With eight gates whose counts differ by 1–2 %, the seed-0 correlation was most likely chance.
- **Post hoc: the expectation of 0.75 assumed a noise of 0.025 per gate (the bootstrap's).**
  - D1 below puts the noise at 0.044–0.048 relative.
  - With that noise, a pattern fully owned by the gates would give only $r_{\rm gates}\approx0.26$ [Derived: $(0.051^2-0.044^2)/0.051^2$]. So the observed −0.01 is what noise alone gives.
- **The pattern follows the dataset** [Numerical, checkpoint (d); correlations over the 8 one-qubit gates, each ±0.38 for pure noise]:

  | pair of fits | what differs | correlation of the per-gate infidelity ratios |
  |---|---|---|
  | source and A3 | same data, SPAM held | +0.97 |
  | source and A1 ×0.5 / ×2 | same design and dataset seed, other truth | +0.27 / +0.28 |
  | source and A2 seed 3 | other circuits, same truth | −0.01 |

  The between-gate SD scales with the noise level: 0.055 at ×0.5, 0.043–0.051 at ×1 and 0.037 at ×2.
- **Not explained:** the +0.92 between depths 40 and 64 at $10^7$ shots (7.24). Both share design seed 0 and dataset seed 0; whether the shot noise is shared through the random streams was not checked.

**What this changes.** B1, a balanced design, is not supported [Inferred]. The per-gate offsets behave as noise of the single dataset, about ±4.5 % per gate at 1σ. The error bars must cover them (C). Neither the gates nor the circuits explain them.

#### A3: not a SPAM trade (pre-registered reading)

- **CZ–CZ weight ratio 0.909** with SPAM held at the truth for all 20 iterations, against 0.906 in the source. That is ≤ 0.93, so **not a SPAM trade**. The deficit comes from the gate model itself.
  - State and POVM stayed exactly at the truth (largest change 0).
  - The fit used the same frequencies as the source.
- **One-qubit mean 1.079**, against 1.101: the excess stays, as expected (above 1.05).
- **Deviance cost of holding SPAM: +1180** (recorded, not a criterion).
- The per-gate pattern is the source's (correlation +0.97): it comes from the data, not from SPAM.

**What this changes.** B3 is dropped. In the 7.20 truth-start test, CZ–CZ dropped in the first iteration in which SPAM moved. Here it reaches the same deficit without SPAM ever moving. So the timing in 7.20 was a coincidence of the path, not the cause [Inferred].

#### D1: widths of the per-gate infidelity

![Checkpoint cross-checks](figures/4q_bias_checkpoint.png)

*Figure (script 56, `checkpoint`; panels (a) and (c) are post hoc).*
- *(a) A1 in absolute terms: |shift per survival entry| against k on log–log axes. The lines through k = 1 show the floor (dotted) and proportional (dashed) pictures.*
- *(b) D1: per-gate SD of $1-F_e$ at the truth and 4300 shots. Shown: LAN, vT, and the bootstrap SD (R = 4) with its 95 % χ² interval. The dashed line is the one-qubit SD per run from the two design seeds.*
- *(c) Λ / $n_{\rm id}$ of every rehearsal fit with the truth inside the model and SPAM fitted, against the shots per circuit. The line at 1 is Wilks' value.*

**Readings (pre-registered).**
1. **Cross-check:** the two gradient routes agree to $1.8\times10^{-15}$ in the widths and $2.7\times10^{-14}$ in the gradients, against a tolerance of $10^{-6}$. All three evaluations have full rank (17 376).
2. **LAN against the bootstrap: no agreement.** Only 1 of 9 gates is within ±35 %. LAN is 0.27–0.28 × $10^{-3}$ for every gate; the bootstrap gives 0.05–0.27 × $10^{-3}$.
3. **Balance:** the one-qubit LAN widths differ by 5.6–8.5 % (max/min; SD/mean 2.2–2.6 %). They correlate +0.20 to +0.42 with the bias pattern. The rule (widths < 5 % apart) does not formally apply. Either way, nearly equal widths cannot explain offsets of 1.5–17 %.
4. **Relative widths** $1.96\sigma/(1-F_e)$ at 4300 shots:

   | gate set | one-qubit LAN | one-qubit vT | CZ–CZ LAN | CZ–CZ vT |
   |---|---|---|---|---|
   | ×1 prior | 0.118–0.128 | 0.073–0.077 | 0.044 | 0.030 |
   | ×2 prior | 0.083–0.090 | 0.060–0.064 | 0.031 | 0.024 |
   | truth | 0.083–0.090 | 0.060–0.064 | 0.030 | 0.023 |

   - Not "a few percent" as Section 5 expected. That expectation assumed independent survival entries.
   - The LAN SD is 5.6 times the independent-entries value of $0.05\times10^{-3}$. Under LAN, the survival entries' errors therefore correlate at about 0.12 on average [Derived: $5.6^2 = 1 + 254\bar\rho$].
   - An ε = 10 % criterion on the per-gate infidelity (LAN) would bind at ×1 (12–13 %) and be met at ×2.
   - The total decay $-\operatorname{tr}L/256$ has the infidelity's LAN width to within 0.3–2 %. Relative to its value it is about 1.3 times as wide, since $-\operatorname{tr}L/256 \approx 0.78\,(1-F_e)$.

**Post hoc: the rule had little power, and the pooled comparison says LAN is wider than the bootstrap** [Derived and Numerical, checkpoint (b)].
- **Power:** even if LAN were exact, a sample SD from R = 4 lands in the ±35 % band with probability 0.58 [Derived: $3s^2/\sigma^2\sim\chi^2_3$]. Seven of nine gates in the band then has probability 0.20. *The rule was under-powered (my design of 2026-12-18); "no agreement" alone says little.*
- **Pooled over the 8 one-qubit gates (24 degrees of freedom):**
  - the bootstrap SD is $0.158\times10^{-3}$, 95 % interval [0.123, 0.219];
  - LAN is $0.268$–$0.283\times10^{-3}$, outside that interval, at 1.76 times the bootstrap;
  - vT, 0.19–0.21, lies between the two.
- **Between independent experiments, LAN fits.**
  - Seed 0 and seed 3 differ per gate by an SD that gives $0.300\times10^{-3}$ per run, 95 % interval [0.198, 0.610] [Derived: SD of the differences of the ratios / √2 × mean infidelity]. That is 0.048 relative, against LAN's 0.044.
  - This scatter includes whatever differs between draws. It is one pair of runs and 8 gates, so it is a hint, not a validation.
- **Reading** [Inferred]:
  - The bootstrap SD understates the per-gate noise of the infidelity by about 1.8×.
  - LAN is a candidate for the noise part of per-gate error bars.
  - Why the bootstrap is narrower is open. Its replicates share the start, the cap and the design, and its truth is the estimate.

#### D2: single Pauli decay rates cannot carry a relative target

![Decay-rate widths](figures/4q_decay_rate_widths.png)

*Figure (script 57, `d2`): the 90th percentile over Pauli rates of $1.96\sigma(\gamma_P)/\gamma_P$, worst gate, at 10 × $m_{\rm run}$. (a) Against depth at N = 2300. (b) Against N at depth 40. Both at the ×1 prior.*

1. **Per gate at (2300, 64), 4300 shots, LAN:**
   - one-qubit: median 0.45–0.49 and 90th percentile 0.48–0.51 at ×1; 0.32–0.34 and 0.33–0.35 at ×2;
   - CZ–CZ: 0.17 / 0.18 at ×1 and 0.12 / 0.12 at ×2.
   - The rates are nearly uniform in these priors. The 90th percentile is only about 5 % above the median, and no rate is below $10^{-3}$.
2. **Mean rates** are 2.40 / 7.00 × $10^{-3}$ (one-qubit / CZ–CZ) at ×1 and 4.81 / 14.06 at ×2.
   - That is 0.78 × the infidelity, as D1's $-\operatorname{tr}L$ check gives, not 1.0 as Section 5 assumed.
   - With that correction, Section 5's expectation (about 33 % at 1.96σ, ×2) matches the measured 0.34.
3. **The design a relative target would choose: none.**
   - No design on the grid meets ε = 10 % or 20 % on LAN at either prior.
   - The LAN curve flattens with depth: 0.41 at (2300, 128), ×1.
   - On vT, ε = 20 % is met only by (1400, 40), at 0.177. That is the prior speaking: vT stays at 0.17–0.21 for every design.
4. **Prior reliance:** vT / LAN is 0.14–0.60. This confirms limit 2 of Section 2 for the decay rates.

**What D1 and D2 change together** [Inferred].
- Relative criteria are possible for the per-gate infidelities (about 9–13 % at 1.96σ), not for single decay rates (33–51 %).
- An infidelity criterion at ε = 10 % would bind at ×1 and not at ×2. It would not move the design far from (2300, 64).
- None of this addresses the bias (Section 2, limit 1). At ×0.5 the one-qubit infidelity bias of +10 % is as large as the 1.96σ width.

#### Post hoc: Λ / $n_{\rm id}$ in every rehearsal fit

[Numerical, checkpoint (c): every stored fit with the truth inside the model and SPAM fitted.]

| shots per circuit | fits | Λ / $n_{\rm id}$ |
|---|---|---|
| 430 | 11 fits: depths 24, 40, 64; datasets 0 and 1; target and truth starts; T3 and the 10× stricter rule; all stopped on the tolerance | 0.47–0.49 |
| 1720 / 2150 | (2300, 40), dataset 0 | 0.62 / 0.64 |
| 2800 | (3500, 40) | 0.77 |
| 4300, k = 1 | (2300, 40) and (2300, 64); design seeds 0 and 3 | 0.74–0.77 |
| 4300, k = 0.5 / 2 | A1 | 0.63 / 0.88 |

- **Comparison:** Wilks' value is 1 ± 0.011. The bootstrap replicates at (2300, 64) give 0.73–0.74 (their truth is the source estimate).
- **This bears on the question 7.3 left open.** 7.3 found Λ = 0.48 $n_{\rm id}$ and named two explanations: a maximum on another path, or Λ ≈ $n_{\rm id}$ not holding here.
  - Λ / $n_{\rm id}$ is the same across starts, stopping rules, depths and datasets.
  - It rises smoothly with the shots and with the size of the incoherent noise.
  - Both point to the second explanation: the model is not locally quadratic at this information level [Inferred].
- **A candidate mechanism** [Inferred, hypothesis]:
  - In the rank-4 Kraus model, the directions that move the small Kraus operators carry Fisher information proportional to the small Choi eigenvalues.
  - When those eigenvalues are only a few widths from zero, such directions contribute less than 1 each to Λ.
  - The same non-regularity would explain four observations: a bias set by the noise rather than by the eigenvalues (A1: floor); its fall as $M^{-0.40}$ rather than $1/M$ (1.3 item 4); LAN widths wider than the actual scatter (D1); and Λ rising with m and k.
- **A cheap test, no fits:** Λ / $n_{\rm id}$ against $\bar u$ (the small eigenvalues over their widths, 7.25) for the fits above. A single curve would support the mechanism. Done below.

#### Post hoc: Λ / $n_{\rm id}$ against $\bar u$ (2026-12-21)

![Lambda against resolution](figures/4q_lambda_against_resolution.png)

*Figure (script 56, `resolution`). Λ / $n_{\rm id}$ of the same 20 fits as above. (a) Against the one-qubit $\bar u$ at each fit's shots. (b) Against the total shots M.*
- *Filled markers: widths evaluated at the truth. Hollow: widths from a design-prior stand-in, as follows.*
  - *k = 1 at depths 24 and 64: the ×2 prior. Where both exist, at (2300, 40) and (3500, 40), it gives $\bar u$ within 2–4 % of the truth's.*
  - *k = 0.5: the ×1 prior.*
  - *k = 2: the ×4 prior at depth 40, carried to depth 64 with the ×2 prior's depth factor. That factor predicts the ×1 prior's $\bar u$ at depth 64 to 3 %.*
  - *The seed-3 fit uses seed 0's point.*

[Numerical: `data/rehearsal_4q/2026-12-21_lambda_against_resolution.json`; $\bar u = \overline{\mu_k/\sigma_k}$ over the 8 one-qubit gates and $\mu_2$–$\mu_4$, with $\sigma_k$ the LAN width at the fit's m, as in script 48.]

| fits | $\bar u$ | Λ / $n_{\rm id}$ |
|---|---|---|
| depths 24 / 40 / 64 at 430 shots (11 fits) | 1.18 / 1.57 / 1.84 | 0.48 / 0.47–0.48 / 0.49 |
| (2300, 40) at m = 1720, 2150, 4300 | 3.14, 3.51, 4.96 | 0.62, 0.64, 0.74 |
| (2300, 64) at m = 4300, k = 0.5 / 1 / 2 | 4.02 / 5.81 / 7.67 | 0.63 / 0.76–0.77 / 0.88 |
| (3500, 40) at m = 2800 | 6.13 | 0.77 |

**Within one design, shots and noise size act alike through $\bar u$** [Numerical].
- At (2300, 40), raising the shots moves Λ / $n_{\rm id}$ along a line of slope 0.065 per unit of $\bar u$.
- At (2300, 64), raising the noise size from k = 0.5 to 2 at fixed shots moves it with slope 0.069.
- All three depth-64 points lie 0.04–0.05 below the depth-40 line: −0.052, −0.039 and −0.040 at k = 0.5, 1 and 2.
- So the noise scan is the shot scan, shifted. This is the behaviour the non-regularity hypothesis predicts: what matters is how far the small eigenvalues are from zero in units of their widths, not how that distance was reached.
- The A1 points use stand-in widths. They have the same offset as the depth-64 point at k = 1, whose widths are good to 2–4 %, so the stand-ins do not seem to distort them [Inferred].

**Across designs, $\bar u$ is not the whole story.**
- At 430 shots, depths 24 to 64 raise $\bar u$ from 1.18 to 1.84 with no change in Λ / $n_{\rm id}$ (0.47–0.49). At 4300 shots, depth 64 sits 0.04 below depth 40 at equal $\bar u$.
- Two readings fit this. Λ / $n_{\rm id}$ may flatten below $\bar u\approx2$. Or the resolution that depth buys counts less for regularity than the resolution that shots buy. These data cannot tell the two apart.
- **A tension worth keeping:** for the bias itself, depth helped *more* than $\bar u$ predicted (1.3 item 5). Here it helps less.

**Rank correlation over all 20 fits:** Spearman 0.91 with $\bar u$ against 0.86 with M. $\bar u$ separates the three noise sizes at $M = 10^7$, which M cannot.

**Reading** [Inferred]: the test partly supports the mechanism. The distance of the small eigenvalues from zero, in units of their widths, controls Λ / $n_{\rm id}$ within a design, and so plausibly the non-regularity. It is not a single curve across designs.

#### Checkpoint: to decide together

1. **Reducing the bias (B) is needed** (A1: floor). B1 is not supported (A2) and B3 is dropped (A3). What remains:
   - B2, deeper, which waits on the hardware check of A4;
   - B4, a different estimator, which moves up from "last resort".
   - The non-regularity hypothesis suggests B4 options that target the small eigenvalues, for example a parametrization in which the incoherent part enters linearly [Inferred].
2. **Test the non-regularity hypothesis first:** Λ / $n_{\rm id}$ against $\bar u$, on the laptop, no fits. *Done 2026-12-21 (above): partial support. Within a design, shots and noise size act alike through $\bar u$; across designs they do not.*
3. **Error bars:** take LAN as the candidate noise part of the per-gate infidelity error bars, instead of the bootstrap SD, and validate it in C.
4. **Design criteria:** drop the relative target on single decay rates. Keep δ on the elements and consider ε on the per-gate infidelity (LAN).
