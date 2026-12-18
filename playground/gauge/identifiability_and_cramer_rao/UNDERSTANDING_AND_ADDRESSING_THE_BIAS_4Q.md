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

| ID | avenue | question it answers | cost | status (2026-12-18) |
|---|---|---|---|---|
| **A1** | truths with the incoherent part ×0.5 and ×2 | proportional or floor bias? | 2 fits, about 7.5 h each, 2 cores, 8.7 GB | **prepare** |
| **A2** | refit with design seed 1, same truth | per-gate pattern: gates or draw? | 1 fit, about 7.5 h | **prepare** |
| **A3** | SPAM held at the truth for the whole fit | is the CZ–CZ deficit a SPAM trade? | 1 fit, about 7.5 h, no new fit code | **prepare** |
| **A4** | depth 96 | does the one-qubit bias keep falling? | 1 fit, about 10–11 h, 12–13 GB [Inferred, 7.25] | **deferred**: hardware check of the depth (Section 7) |
| **D1** | per-gate infidelity widths, dense route, (2300, 64) | noise of the infidelity per gate; can the prediction replace the bootstrap SD? | 3 evaluations, about 20–30 min and 7 GB each | **prepare** |
| **D2** | relative widths of single Pauli decay rates, first order | what a relative target would ask of the design | seconds, from stored design files | **prepare** |
| B1 | balanced design: per-gate criterion or equal gate counts | removes the per-gate offsets | new design + 1 fit | if A2 says "draw" |
| B2 | deeper design | lowers the one-qubit shift | new design + 1 fit | if A4 runs and the bias falls |
| B3 | SPAM-side remedy: more SPAM information, or a SPAM constraint | removes the CZ–CZ deficit | design and/or fit change | if A3 says "SPAM trade" |
| B4 | different estimator (prior, regularization) | last resort | open | not planned |
| **C** | validate the RMSE recipe at the final design | can the error bars be trusted? | 52 fits (about 4 days) or 100 (about 8 days) on Baldur | after B; R to decide |

**Running order.** A1, A2 and A3 make exactly four fits: one wave on Baldur's 8 cores, about 7.5 h and about 35 GB in total [Derived from the boot64 wave: 7.44–7.53 h and 8.6–8.7 GB per fit]. D2 runs on the laptop. D1 runs before or after the wave, since the wave fills the cores.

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

**Checks before any fit** (setup prints them; the fit does not start if one fails):
- incoherent weight per gate = k × the original, to $10^{-6}$ relative;
- trace preservation to $10^{-12}$;
- the coherent part, the antisymmetric part of $L$, changes by less than 1 % of its norm per gate;
- the small Choi eigenvalues scale by about k.

**Runs.**
- Two new rehearsal folders, `…_N2300_L64_inc0.5` and `…_inc2`, at the operating point.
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
- New folder `…_N2300_L64_seed1`, with the truth copied from the depth-64 folder. τ₀ is copied too; it enters only the widths used in the analysis.

**Pre-check, before choosing the seed** (seconds, no fit). The per-gate counts of the new draw must not be ordered like seed 0's. If |corr(counts seed 1, counts seed 0)| ≥ 0.3 over the eight one-qubit gates, try seed 2, and so on. The seed is chosen from the design only, never from fitted data.

**Run.** `fit --dataset 0 --shot-factor 10` at the operating point.

**Pre-registered readings,** over the eight one-qubit gates:
- $r_{\rm gates}$: the correlation of the seed-1 per-gate infidelity ratios with seed 0's at depth 64.
- $r_{\rm counts}$: their correlation with the seed-1 gate counts.
- $s$: the between-gate SD of the seed-1 ratios.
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
- Also the total Pauli decay $-\operatorname{tr}L$, with the gradient from the first-order form.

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

**Cost.** Seconds to minutes on the laptop.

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

### C. Validating the RMSE recipe (after B, at the final design)

**Why it is needed regardless of B.** Even if B removes most of the bias, only a validation can tell how much is left and whether the error bars cover it.

**Pre-registered before it runs:**
- the recipe: centre, width, × 1.96, R;
- the quantities: per-gate infidelity and total decay, Pauli rates, elements, the coherent part;
- the pass criteria.

**Design of the validation.**
- **Different truths, not more datasets of one truth.** The per-gate offsets are tied to the truth (or the draw), so more datasets of the same truth retest the same nine offsets. The second random truth (seed 43) is the first source.
- **Enough gates to count.** Five truths give 40 one-qubit cases. The criterion "at most 4 outside ±1.96" [Derived: binomial, n = 40]:
  - fails a truly 95 % recipe with probability 0.048;
  - passes an 80 % recipe with probability 0.076;
  - passes an 85 % recipe with probability 0.263, so it cannot tell 95 % from 85 %.

  CZ–CZ gets five cases, enough to catch only a gross failure.
- **Enough replicates.** The per-gate RMSE is uncertain by about $1/\sqrt{2R}$: ±35 % at R = 4, ±16 % at R = 20.

**Options** [Derived: 4 fits per 7.5 h wave].
- **(a) Cheaper:** finish the current truth to R = 20 (16 fits), which also measures how coverage depends on R by subsampling. Then 4 new truths with a source and R = 8 each (36 fits). Total 52 fits, about 4 days.
- **(b)** R = 20 everywhere: 100 fits, about 8 days.

---

## 7. Decisions

| date | decision | by |
|---|---|---|
| 2026-12-17 | The bootstrap SD error bars are not sent as they are. The remaining 16 replicates of the depth-64 bootstrap are on hold until the C track (7.28). | together |
| 2026-12-18 | This document replaces the planned 7.29. Results of the plan go in Section 9. | user |
| 2026-12-18 | Prepare A1, A2, A3, D1 and D2 now. | user |
| 2026-12-18 | A4 (depth 96) waits until a coworker confirms on hardware whether that depth still gives a usable signal under realistic noise. | user |
| open | Where D1 runs: Baldur (about 25 min, 6 cores) or the laptop (about 1–1.5 h, 7 GB). | — |
| open | C: option (a), R = 8 per new truth, or (b), R = 20. | — |

---

## 8. Preparation checklist

Nothing below has run yet. Each item is ticked with the commit that adds it.

- [ ] `35 setup --incoherent-scale k`: construction of A1 with its four checks, plus a smoke test on the laptop (no fit).
- [ ] `35 setup --design-seed s`: override of the design seed, the selection record and the truth copy.
- [ ] A2 pre-check: per-gate counts of seeds 1, 2, … against seed 0, and the chosen seed recorded here.
- [ ] Launcher step for the four fits (A1 ×0.5, A1 ×2, A2, A3) on Baldur, with `MAX_CORES=8`.
- [ ] D2 script on the stored design files.
- [ ] D1: infidelity and total-decay gradients added to the dense evaluation step (`device_design_dense`), with a runner for the three gate sets.
- [ ] Analysis script for the readings of A1–A3, printing every number of the pre-registered tables.

---

## 9. Results

*To be filled as the runs come back.*
