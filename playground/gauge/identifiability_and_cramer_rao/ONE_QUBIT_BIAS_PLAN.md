# The one-qubit incoherent bias at four qubits: what the design certifies, what it misses, and the plan

Written 2026-12-08 with Claude, after the diagnostic fits ([FOUR_QUBIT_DEVICE.md](FOUR_QUBIT_DEVICE.md) 7.11) and the two-qubit check (7.13). It answers three questions:

1. Why did the design criterion pass (2300, 40), when the simulated fits then got the one-qubit incoherent error wrong by 40 %? Is the criterion measuring the wrong thing?
2. Why does the ×1 truth matter so much?
3. What is the plan now?

**Provenance** as in the other files: **[Derived here]**, **[Inferred]** (reasoned, not tested), **[Numerical: …]**; section numbers refer to FOUR_QUBIT_DEVICE.md unless stated.

**Terms.**
- PTM: Pauli transfer matrix.
- Element: one of its 587 520 non-trivial entries over the nine gates.
- δ = 10⁻²: the target per element, as a 95 % half-width.
- Survival elements: the entries where the target maps a Pauli to ± a Pauli (255 per gate).
- Incoherent weight $w = 1-\mu_1$: the Choi weight outside the largest eigenvalue. Its three "small" eigenvalues $\mu_2,\mu_3,\mu_4$ are the incoherent rates of the rank-4 model.
- σ: the local asymptotic normality (LAN, data-only) width of such an eigenvalue. Resolution $u = \mu/\sigma$: how many widths the rate sits above zero.
- ×1, ×2: truths or priors at 1 or 2 times the calibration infidelities.
- R6: the item of the device analysis that removes this bias with the bootstrap, $\tilde\theta = 2\hat\theta - \overline{\theta^*}$ (estimate minus [replicate mean − estimate]).

---

## 1. In brief

- **The design criterion was met, and it is still met.** It asks every PTM element to be within δ, and in every simulated fit every element was. The one-qubit bias moves elements by at most 5.6 × 10⁻³, inside δ.
- **The criterion does not cover what went wrong.**
  - It is a statement about the spread of single elements. The bias is a small shift with the same sign on all 255 survival elements of a gate.
  - Summed into the incoherent weight of a one-qubit gate, that shift is 40 % of the weight, about 4 statistical errors of it.
  - The criterion is not wrong. It is incomplete for one use of the data: **one-qubit incoherent errors and infidelities, for example to compare with randomized benchmarking.**
- **"Not resolving the one-qubit gates" means one thing.** The three small Choi eigenvalues of each one-qubit gate sit only 1.0 (×1) to 1.5 (×2) widths above zero at (2300, 40). Coherent errors, CZ–CZ and the combined state-preparation-and-measurement error are fine.
- **×1 matters because the bootstrap correction is most likely to fail there, and the device may be there.**
  - At ×1 the rates are least resolved, below the range where the bias was measured.
  - The bootstrap replicates start from the inflated estimate, which sits inside that range.
  - If the bias depends on $u$ between the two, the correction is off.
- **The plan:** first a decision of yours (step 0). Then four simulation steps on Baldur, about 10 h of machine time, with two checkpoints.
  - **Only the design evaluations can change how the device data are taken.** Everything else changes only the analysis.
  - The device run is therefore blocked only by the design question, and only if you want to keep a design change open.

---

## 2. What the design criterion certifies, and why it is still met

**The criterion** (Section 3.6, report Section 3): $1.96\max_f\sigma^{\rm vT}_f(m_{\rm run}) \le \delta$ over all elements $f$, with a margin of 1.5 in shots, at the ×2 prior. $\sigma^{\rm vT}$ is the van Trees width, a Fisher-information error bar with a prior.

**In the rehearsal it held** [Numerical: 7.4, 7.10, 7.11]:
- 100 % of the elements within δ in all fits; worst error 7.1–7.4 × 10⁻³;
- the error distribution matches the prediction: median |error|/σ is 0.83 of the Gaussian value, and the coverage of ±1.96σ is about 97 % on 585 225 of the 587 520 elements;
- the one-qubit bias moves single elements by at most 5.6 × 10⁻³ (56 % of δ), so it stays inside δ.

So the design does what it was certified for. The criterion has not failed.

## 3. What the criterion cannot see, and where that hurts

![Error bars of the one-qubit survival elements](figures/4q_diagnostic_error_bars.png)

*Errors over the pre-registered van Trees width (7.11, Figure 4). Grey: all other elements, covered as predicted. Coloured: the 2040 one-qubit survival elements, shifted by 3.3–3.6 widths.*

1. **Bias.** The van Trees width is a bound on the spread of the estimate around the truth, averaged over the prior. It contains no term for a systematic shift of the estimator (report Section 8, "Bias"). A design check built on Fisher information alone cannot detect a bias; only fits of simulated data can (the rehearsal, Stage 3).
2. **Derived quantities add up small same-sign shifts.**
   - The incoherent weight of a one-qubit gate is about $4.8\times10^{-3}$ (×2 truth). The fits add $2.0\times10^{-3}$ to it: 40 %.
   - The statistical error of one gate's weight from one dataset is about $4.6\times10^{-4}$ [Numerical: from the differences between d0 and d1, 7.12]. The bias is about **4 statistical errors**.
   - The same shift spread over 255 survival elements is under $10^{-2}$ each.
   - The report already warned of this (Section 5, "Accuracy per element does not imply unbiased derived numbers") and proposed targets for derived numbers. We did not adopt one.
3. **The error bars of a small subset.** The 2040 one-qubit survival elements carry the bias, so their ±1.96σ intervals contain the truth in only 5.5–24 % of the fits. Every element is still within δ.

**The pipeline had a warning sign.** Its rate criterion $m_{\rm rate}$ asks for $u\ge2$ on every small eigenvalue. For (2300, 40) it asked for 945 shots per circuit at ×2 and 2082 at ×1, against 430 [Numerical: 7.11].
- We did not use it for the selection, because at two qubits it raised false alarms: it asked for 2.8–300 times more shots where the refits were fine (TRANSFERABILITY 3.2).
- The two-qubit check of 7.13 is consistent with that: at two qubits unresolved rates caused no bias; at four qubits they do.
- So the rate criterion is not a reliable predictor in either direction [Inferred].

**Answer to "is our criterion assessing the wrong metric?"** No. It assesses the metric we set, correctly. The set of metrics was incomplete:
- it had no target for derived quantities such as the one-qubit incoherent weight;
- it cannot see bias by construction.

Lessons for the recipe (TRANSFERABILITY §4):
1. Set targets for the derived quantities the device report will quote, for example the incoherent weight per gate to a stated relative accuracy.
2. Treat the rehearsal fits as the only check of bias, and compare derived quantities there, not only elements.
3. At four qubits, treat poorly resolved rates ($u\lesssim2$) as a warning that needs a rehearsal fit.

## 4. What "not resolving the one-qubit gates" means precisely

| quantity | status at (2300, 40) |
|---|---|
| every PTM element (coherent and incoherent parts) | within δ, error bars calibrated, except the survival elements below |
| CZ–CZ, including its incoherent weight | resolved ($u\approx3$–4.4 at the design priors), no inflation |
| combined SPAM error (state preparation and measurement) | fine; the split between state and measurement is a gauge freedom (7.9) |
| **small Choi eigenvalues of the 8 one-qubit gates** | **$u\approx1.0$ (×1), 1.5 (×2)**: their sum, the incoherent weight, is biased up by about 2σ per gate |
| derived from them | one-qubit incoherent infidelity, decay of the one-qubit survival elements and their error bars |

## 5. Why the ×1 truth matters

1. **The device may sit there.** ×1 is the calibration level. The two-qubit device had 1–3.7 times the ×1 incoherent weight (3.4), so both ×1 and ×2 are plausible.
2. **There the bias is least known.**
   - At ×1 the one-qubit rates are resolved to $u\approx1.0$, below the range $u\in[1.5, 3.2]$ where the bias was measured.
   - The empirical rule extrapolates to 65 % (one-qubit weight $2.4\times10^{-3}$ at the ×1 prior, so an excess of about $1.6\times10^{-3}$).
   - At two qubits unresolved rates gave no excess at all (7.13). Neither is a measurement at four qubits.
3. **The correction R6 is most likely to fail there.** This is the main reason. The bootstrap simulates its replicates from the estimate, not from the truth.
   - At ×2: truth at $u\approx1.6$, estimate at $u\approx2.2$. Both lie in the range where the bias is a constant number of σ, so the bootstrap should see the same bias. The bootstrap check (step 2) tests this. *(Step 2, 2026-12-08: it does not; the bootstrap sees 63 % of the bias even at ×2. Section 8.)*
   - At ×1: truth at $u\approx1.0$, estimate at $u\approx1.7$ [Inferred: 1.65 × 1.04, using the extrapolated bias]. One lies outside the measured range, one inside. If the bias in σ units differs between $u = 1.0$ and 1.7, the bootstrap measures the wrong bias, and the corrected numbers are wrong.
4. **The element criterion is not at stake at ×1** [Inferred]. If the bias stays about 2σ per gate, it is smaller in absolute terms at ×1: σ is about 0.75 times its ×2 value ($\sigma\approx\mu/u$: half the rate, 1.04 instead of 1.57 widths). The design already predicts smaller element errors at ×1 (worst $3.6\times10^{-3}$ against $4.3\times10^{-3}$).

So "most important" means **most important for the one-qubit incoherent numbers and their correction**. It is not about the design certification, which ×1 does not threaten.

---

## 6. The options

| option | what | cost | status |
|---|---|---|---|
| **A. Keep the design, correct the bias** | device run at (2300, 40); report one-qubit incoherent weights and infidelities uncorrected and bootstrap-corrected | none extra on the device; the bootstrap was planned anyway | **recommended**, if the correction is validated at ×2 and ×1 (steps 2–4) |
| B. Change the design to resolve the rates better within 10⁶ shots | more circuits or longer sequences (7.13) | evaluations 40 min; then a confirming rehearsal fit; fit and bootstrap 1.2–2 times longer; 1.5–3 times the device jobs; re-decide D1, D2 | fallback; gain unknown, because the bias is not set by $u$ alone (7.13) |
| C. More shots | about 9 times the shots per circuit for the one-qubit rates to be as resolved as CZ–CZ | $8.7\times10^6$ (×2) to $1.9\times10^7$ (×1) shots, against the cap of $10^6$ | ruled out; re-tested 2026-12-09/10 with a larger budget (sections 10–11): $10^7$ gives 1.16–1.17 at either design, 1.10 needs $3.5\times10^7$, the error bars do not recover |
| D. Accept and state the bias | report one-qubit incoherent numbers with the simulated bias as a caveat, or as upper bounds | none | last resort, if A fails and B does not help |

## 7. The plan

**Step 0: your decision, now.** Does the device report need the one-qubit incoherent weights and infidelities to a stated accuracy, for example to compare with randomized benchmarking?
- **No:** run the device as planned. Step 1 is not needed, and steps 2–4 become optional checks of R6.
- **Yes (recommended,** because comparing with randomized benchmarking is a stated aim, report Section 11). Proposed target: *after correction, the remaining bias of a one-qubit gate's incoherent weight is below its statistical error.* That is about ±10 % of the weight at ×2 [Numerical: $4.6\times10^{-4}/4.8\times10^{-3}$].

**Steps on Baldur** (each needs all 8 cores, so one after the other; your go before each run):

| step | what | code | Baldur time | answers |
|---|---|---|---|---|
| 1 | design evaluations, wave 1: (3500, 40), (4600, 40) at ×1 and ×2 | done 2026-12-09 (script 47, notebook `design_wave1_4q.ipynb`) | about 36 min | **only a little**: $\bar u$ 1.54 → 1.90 → 2.06 at ×2; option B closed; section 9 and 7.15 |
| 2 | bootstrap check at ×2: 4 replicates from the d0 and d1 estimates | done 2026-12-08 (script 46, notebook `bootstrap_check_4q.ipynb`) | 2.7–3.0 h | **partial**: 63 % captured; section 8 and 7.14 |
| ■ | **checkpoint 1:** read 1 and 2 together | | | |
| 3 | ×1 rehearsal: ×1 truth with seed 42, 2 fits, its widths | to write: a `--truth-scale` option for script 35, a launcher step (about 1 h of work, smoke test on the laptop without a fit) | about 3.5 h (truth 20 min, then fits and widths in parallel) | how large is the bias at the device level? |
| 4 | bootstrap check at ×1: 4 replicates from the two ×1 fits | ready after step 3 (same mode) | about 3 h | does R6 still work where truth and estimate are on different sides of the measured range? |
| ■ | **checkpoint 2:** decide | | | |

Step 1 comes first. It is the only step whose answer can change how the device data are taken, and it is short.

**Decision at checkpoint 2:**

| outcome | decision |
|---|---|
| correction within target at ×2 and ×1 | **A**: keep (2300, 40), run the device; report the one-qubit incoherent numbers corrected, with the bootstrap bias and its uncertainty |
| within target at ×2, not at ×1 | R6 needs a better correction. Candidate [Inferred, not tested]: an iterated bootstrap, simulating again from the corrected estimate, to correct the bias of the bias estimate. If step 1 showed a large gain, also consider B |
| fails at ×2 already | the bootstrap does not see this bias. B if step 1 showed a large gain and a confirming rehearsal fit at the new design shows a smaller bias; else D |

**What does not change, whatever the outcome:** the per-element results and their δ, D3 (go to the device), the freeze in the fit, and reporting only the combined SPAM error.

**Does this block the device run?**
- Only through option B, which needs step 1 and possibly one confirming fit.
- Steps 2–4 concern the analysis. They could even run after the device data are taken, because the data do not depend on them.
- If you prefer to run the device soon: take step 1 now. If it shows no large gain, B is off the table, and the device can run while steps 2–4 proceed.

**Total machine time:** about 10 h on Baldur over 1–2 days, plus about 1 h of coding for step 3.

---

## 8. Status after step 2 (2026-12-08)

Step 2, the bootstrap check at ×2, has run. Step 1 has not. Full results: FOUR_QUBIT_DEVICE.md 7.14 and the notebook [`../bootstrap_check_4q.ipynb`](../bootstrap_check_4q.ipynb).

**What step 2 found.**
- **R6 as planned under-corrects.** The bootstrap captures 63 % of the one-qubit bias for both sources. The corrected one-qubit mean is 1.16 times the truth, against the target of $1.00\pm0.10$.
- **Why:** the bias shrinks as the source's incoherent weight grows (slope $s=-0.41\pm0.12$). The bootstrap starts from the inflated estimate, so it sees a smaller bias. It captures the share $1+s$.
- **Section 5, item 3 was wrong.** "A constant number of σ" holds when the shots change, not when the source changes.
- **A slope-aware correction, $\hat w-b^*/(1+s)$, brings the one-qubit mean to 0.97** for both sources.
  - It uses only what the device bootstrap provides: the slope comes from the spread of the eight gates.
  - It was found post hoc, so it is a candidate, not a validated remedy.
- **Single gates cannot meet the step-0 target**, a remaining bias below the statistical error, about ±10 % per gate.
  - Part of the bias is gate-specific (about 19 %), and the bootstrap does not reproduce it.
  - Even a perfect correction leaves about 16 % statistical error per gate on the device, because dividing by $1+s$ amplifies the noise.
  - The one-qubit mean can meet the target: −3 % after the slope-aware correction, statistical error about 6 %.

**Where this leaves the options (section 6).**
- **A (keep the design, correct the bias)** still holds for the one-qubit mean, with the slope-aware correction. Per gate, it becomes A with D: per-gate values come with a stated systematic uncertainty of about 25–30 %.
- **B (change the design)** is the only option that could improve the per-gate numbers. Step 1 tells whether it exists at all.

**Proposed next steps** (your decision; nothing started):
1. **Step 1, the design wave** (40 min, no fits), as before. If it shows a large gain in $\bar u$, B could bring the per-gate numbers within reach.
2. **Steps 3–4 (×1), with the slope-aware correction pre-registered.** At ×1 the correction must extrapolate further below the bootstrap points than here. This is the test it has not had. Code for step 3 still to write (about 1 h).
3. **Optional: a direct test of the line** (code to write, about 3 h on Baldur). Simulate replicates from the estimate with its one-qubit incoherent weight scaled down to the slope-corrected value, and check that their bias matches. On the device, the same construction would measure the slope from two operating points instead of from the gate-to-gate spread.
4. **Step-0 target, revised proposal:** the remaining bias of the **one-qubit mean** below its statistical error (about ±6 %). For single gates, a stated systematic uncertainty.

---

## 9. Status after step 1 (2026-12-09)

Step 1, the design evaluations with more circuits, has run. Full results: FOUR_QUBIT_DEVICE.md 7.15 and the notebook [`../design_wave1_4q.ipynb`](../design_wave1_4q.ipynb).

- **More circuits help, with diminishing returns.** At ×2 the mean one-qubit resolution goes from 1.54 to 1.90 and 2.06 at $N$ = 3500 and 4600. That is worth about twice the shots, and the gain is levelling off.
- **The predicted one-qubit ratio barely moves:** 1.44 → 1.36 → 1.33 at ×2, 1.65 → 1.51 → 1.46 at ×1. A 10 % residual would need about $10^7$ shots even at (4600, 40).
- **The costs grow:** 1.5–2× the fit time, $B = 50$ beyond 48 h, twice the device jobs, and up to half of the outcomes with an expected count below 5.
- **Option B is closed. Keep (2300, 40).** The device run is no longer blocked by the design question.

**What remains for the one-qubit incoherent numbers:**
- the slope-aware bootstrap correction for summed quantities, tested at ×1 (steps 3–4);
- a stated systematic uncertainty for single gates;
- a model parametrized by the error generators you need, the one lever not yet tried.

**Added 2026-12-09: a larger budget.** The budget of $10^6$ shots can be raised if that removes the bias. Three fits measure the bias at about $5\times10^6$ and $10^7$ shots, at (2300, 40) and (3500, 40) (FOUR_QUBIT_DEVICE.md 7.16; part 1 in 7.17 and section 10). By the rule, $10^7$ shots at (3500, 40) give 1.11 at ×2 and 1.16 at ×1. The question the fits answer is whether the bias stays at about $2\sigma$ there, or vanishes once the rates are resolved. (The premise that resolved rates are unbiased, as CZ–CZ seemed to show, did not hold: section 10.)

---

## 10. Status after the budget scan, part 1 (2026-12-09)

One of the three budget fits has run: (2300, 40) at 5 × 430 = 2150 shots per circuit, $4.9\times10^6$ in total. The two fits at about $10^7$ were killed by a reboot of Baldur and have to be relaunched (`stage3_rehearsal.sh budget10x`, about 7.5 h for both). Full results: FOUR_QUBIT_DEVICE.md 7.17 and the notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb).

- **The one-qubit ratio is as predicted: $1.222\pm0.015$** (rule 1.193, measured-scaling band 1.19–1.24).
- **In units of σ the bias does not shrink:** $2.32\pm0.16\,\sigma$ per gate at $\bar u = 3.5$, after 1.95 and 2.18 at the lower shot levels. It is gauge-invariant, and it is not the optimizer's stop.
- **CZ–CZ, resolved at $u\approx10$, is $3\sigma$ below its truth** in both fits with more shots. So "resolve the rates well enough" is no design criterion for honest error bars on incoherent rates at four qubits. This answers the question of section 3 negatively for any budget, not only for $10^6$.
- **Projection to $10^7$** [Inferred]: about 1.16 at (2300, 40) and 1.13 at (3500, 40). A 10 % residual needs about $1.6\times10^7$ shots at (3500, 40). The error bars would still be off by about 2σ.

**Where this leaves the options (section 6).**
- **C (more shots)** buys a smaller *relative* bias, about 13–16 % at $10^7$ instead of 42 % at $10^6$. It does not buy honest error bars. It is worth it only if a bias of that size, stated, is acceptable for the error-generator use.
- **A (correct the bias)** remains needed at any budget. The slope-aware correction (section 8) has to cover CZ–CZ's negative shift too, which section 8 did not examine.
- **A model parametrized by the error generators** stays the one lever not yet tried.

**Proposed next steps** (your decision; nothing started):
1. **Relaunch the two 10× fits** (`budget10x`), if the exact number at $10^7$ matters for the budget decision. Otherwise the 5× point is enough to say that shots alone do not fix the error bars.
2. **Bootstrap on CZ–CZ: checked, undecided.** The replicates of 7.14 show no CZ–CZ shift ($-0.03\pm0.45\,\sigma$). The sources' shift at $m = 430$ is itself only $-1.1\pm0.6\,\sigma$, so this does not show that the bootstrap misses it (7.17). A real test needs replicates at 4–5× the shots; not proposed.
3. **Steps 3–4 (×1)**, as before.

---

## 11. Status after the budget scan, part 2 (2026-12-10)

Both fits at about $10^7$ shots have run. Full results: FOUR_QUBIT_DEVICE.md 7.18 and the notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb).

- **$10^7$ shots give a one-qubit ratio of 1.16–1.17 at both designs.** (3500, 40) is no better than (2300, 40), although it resolves the rates better. Its pre-registered reading is "worse".
- **The bias is a function of the total shots alone:** ratio $-\,1\approx0.42\,(M/10^6)^{-0.40}$ across both designs. A 10 % residual needs about $3.5\times10^7$ shots.
- **CZ–CZ stays about 10 % low at every budget from $4\times10^6$ on;** the SPAM error is about 3 % low. Coverage of the other entries falls to 84 %. *(Corrected 2026-12-13, FOUR_QUBIT_DEVICE 7.26: an artifact of widths scaled as $1/\sqrt m$; with grid-calibrated widths it is 98 %.)*
- **Section 10's reading holds and gets stronger:** shots shrink the relative bias, slowly, and never give honest error bars on the incoherent rates.

**New open question, before any remedy:** do the fits reach the maximum of the likelihood?
- All the biases studied since 7.11 could be the optimizer's: sampled fits ending on a plateau that is not the maximum. $\Lambda/n_{\rm id}$ stays at 0.74–0.77 instead of about 1.
- They could equally be the estimator's.
- If they are the optimizer's, the remedy is the optimizer, not a correction or a budget. The bootstrap of section 8 would then be calibrating an optimizer artefact.

**Proposed next step** (your decision; nothing started): **a fit started from the truth on the same data,** d0 at $m = 430$ and at 10×, together on 4 cores of Baldur, about 4.5 h, plus about 30 min of code. It decides between the two explanations, and it should come before steps 3–4 (×1). If the explanation is the optimizer, steps 3–4 would measure the wrong thing.

**Added 2026-12-10:** the truth-start test is prepared (FOUR_QUBIT_DEVICE.md 7.19; launcher step `truthstart`, three fits, at most about 4.7 h on 6 cores of Baldur; analysis script 49 with a pre-registered reading). Run 2026-12-10: section 12.

**Pinned 2026-12-10, to decide after the truth-start results** (nothing prepared; the result is "estimator", so both are now open for decision, section 12):
- **Depth test.** Cold-start fits at (2300, 24) and (2300, 64) at $10^6$ shots, against the existing (2300, 40) fits at 1.42.
  - If only the total shots set the bias (7.18), all three give about 1.42.
  - Depth is the one design axis not yet tested for the bias. The longest sequences at L = 40 still keep about 73 % of their signal at ×2, and each gate appears only about 4.4 times in a length-40 sequence [Inferred].
  - Design evaluations exist for both depths (one-qubit mean resolution 1.18 and 1.84 at ×2). Setup: `--design 2300 24|64 --copy-truth-from`.
  - About 1.3 h and 3.5 h, up to 6.7 h at the cap.
- **Truth-scale test, ×4 and ×1** (step 3 code: a truth-scale option for script 35).
  - The predictions at (2300, 40), $10^6$ shots, are far apart [Inferred]: the bootstrap's weight slope (7.14) gives ratio about 1.0 at ×4 and 2.2 at ×1; the 7.11 rule gives 1.33 and 1.65.
  - So the pair tests directly the slope that the slope-aware correction relies on.
- Both are worth running only if the truth start reads "estimator". If it reads "optimizer", they would measure the optimizer.


---

## 12. Status after the truth-start test (2026-12-10)

The three truth-start fits have run. Full results: FOUR_QUBIT_DEVICE.md 7.20 and the notebook [`../budget_bias_4q.ipynb`](../budget_bias_4q.ipynb), part 3.

- **The pre-registered reading is "estimator" in all three pairs.** Started at the truth, on the same data, each fit walks away from the truth to the cold start's end point.
  - The deviance differences are 0, +14 and −111 units, against a threshold of ±348.
  - The one-qubit ratios agree to 0.016 (m 430) and 0.003 (m 4300).
  - CZ–CZ, the SPAM error, $\Lambda/n_{\rm id}$ and the per-gate pattern agree too.
- **So the bias numbers of sections 8–11 are statistics, not optimizer artefacts.** The bootstrap of section 8 calibrates the right thing. No optimizer remedy exists.
- **The one-qubit excess appears with the state and measurement held at the truth.** In the first outer iteration only the gates move, and that one block already takes 72–84 % of the final excess. The CZ–CZ deficit appears only once the state and POVM (positive operator-valued measure) move.

**The pinned tests are now worth deciding** (they were conditional on this reading). Nothing is prepared.

| test | what it decides | cost on Baldur | code |
|---|---|---|---|
| **depth**: (2300, 24) and (2300, 64) at $10^6$ shots | whether the one design axis not yet tested changes the bias; the only one of the two that can change how the device data are taken | about 1.3 h and 3.5 h (cap 6.7 h), 2 cores each | none: `--design 2300 24\|64 --copy-truth-from`, then fits as for (3500, 40) |
| **truth scale ×4 and ×1** at (2300, 40), $10^6$ shots | whether the bias falls with the truth's weight as the bootstrap slope says (ratio about 1.0 at ×4, 2.2 at ×1) or as the 7.11 rule says (1.33, 1.65): the assumption of the slope-aware correction, and the ×1 case of section 5 | about 2–2.5 h each (the cold starts at $m$ 430 took 2.1–2.3 h) [Inferred], 2 cores each, plus a new truth and its data | step 3: a truth-scale option for script 35, about 1 h with a smoke test [Inferred] |

- The two tests fit on Baldur's 8 cores at once (four fits on 2 cores each, about 24 GB) [Inferred].
- **My recommendation:** run both together.
  - The depth test is the only open item that can still change the device run.
  - The truth-scale test is the cheapest check of the correction the device analysis will rely on.
- A different estimator (for example a lower Kraus rank for the one-qubit gates) is the other branch that 7.20 opens. Not proposed before these two tests.

**Added after review (2026-12-10): is the T3 stopping rule loose enough to matter at four qubits?** Partly yes (7.20, items 1 and 3).
- It stops when an outer iteration gains less than $10^{-3}$ of the reducible cost. That cost grows with the number of free outcome frequencies (15 per circuit here), so at four qubits the rule stops below 22–27 deviance units per iteration.
- Under LAN the whole incoherent shift is worth only 14–28 deviance units. The rule, and the ΔD threshold of 7.19, therefore cannot resolve it by the deviance.
- In the Kraus block, 5 trust-region iterations with at most 10 conjugate-gradient steps each work on 18 432 real parameters. Truncated conjugate gradients resolve high-curvature directions first, and the poorly resolved incoherent directions have low curvature, so they would converge last [Inferred, not tested].
- **The evidence against an early stop causing the bias** [Inferred from the trajectories]:
  - the truth start begins with zero bias and builds it up while the deviance falls;
  - at the stop both starts still drift away from the truth (one-qubit up, CZ–CZ down).
- **Proposed check, for decision** (no automatic escalation; not the tight rule):
  - d0 at $m = 430$, cold start and truth start, with a stricter relative rule $10^{-4}$ (about 2.7 deviance units per iteration, 5× below the bias's LAN value) and a cap of 40, both trajectories stored;
  - about 3–5 h on 4 cores of Baldur, up to 8.5 h at the cap [Inferred, from the decrement factors 0.55–0.87];
  - code: one settings entry in `device_fit.OPTIMIZER_SETTINGS`, and the trajectory stored for any setting other than T3.
  - **Pre-registered reading:** both end points within ±0.03 of 1.41 → the stopping rule is not the cause; both fall below 1.30 → it is, and 7.11–7.20 must be revisited; anything else → mixed.
  - It can run alongside the depth test (4 + 4 cores).

**Prepared 2026-12-10 (your decision: both, depth first):** the depth test and the stopping-rule check, FOUR_QUBIT_DEVICE.md 7.21. Launcher steps `depth`, then `strict` (it can start beside `depth` on cores 4–7); analysis script 50. The stopping-rule reading was refined before the run: "not the stopping rule" if both strict end points are at 1.38 or above and within 0.03 of each other (an end point above 1.44 counts too, since the T3 drift points upward). Run 2026-12-10/11; results in section 13.

## 13. Status after the depth test and the stopping-rule check (2026-12-11)

Both ran. Full results: FOUR_QUBIT_DEVICE.md 7.22, figure `4q_depth_stopping.png` (script 50).

- **Depth: "deeper helps", by far more than predicted.** At $10^6$ shots and 2300 circuits the one-qubit ratio is 1.815, 1.42 and 1.241 at $L_{\max}$ = 24, 40 and 64 (one standard error 0.044, 0.033, 0.028).
  - The excess falls as $L_{\max}^{-1.27}$, against $M^{-0.40}$ in the total shots (section 11). So depth 64 at $10^6$ shots matches depth 40 at $4\times10^6$ (the existing fit there: 1.232).
  - Both pre-registered predictions fail: "total shots alone" by 8 and 5 standard errors, the 7.11 rule by 5.5 and 4.4.
  - All eight one-qubit gates move the same way.
  - CZ–CZ is not helped (1.15, 0.97/0.87, 0.86). The one-qubit coverage reaches only 57 % at depth 64, so a bias correction is still needed.
- **Stopping rule: not the cause.** A 10× stricter rule ends at 1.421 (cold) and 1.418 (truth start). It gains 42–45 deviance units and moves the T3 end points by +0.002 and +0.016. T3 stays the rule for the device fits and the bootstrap; every number of sections 8–12 stands.

**What is open now** (decision together; nothing prepared):

| option | what it decides | cost [Inferred where marked] | code |
|---|---|---|---|
| **A. A second dataset at (2300, 64)** (d1) | whether the depth-64 value holds on another dataset; a direct error estimate at depth 64 (the current one is scaled from depth 40, whose circuits differ) | 3.3 h, 2 cores, 8.7 GB | small: the launcher step `depth` fixes dataset 0; a dataset variable for it |
| **B. Fisher design evaluations at depth 96 and 128** (2300 circuits) | whether depth keeps paying beyond 64 before any fit there; the widths, rate resolution and conditioning, as in Stage 2 | 4 evaluations (×1, ×2 at each depth), about 1 h each [Inferred: 34–36 min and 7.1 GB at (3500, 40); the cost grows with depth, not measured above 64] | none: `stage2_design.sh round2` once per depth, `ROUND2_N=2300 ROUND2_L=96`, then 128 |
| **C. Reopen D2: (2300, 64) for the device** | half the one-qubit excess at the same shots and circuits | fit 3.3 h instead of 2.1–2.3 h; bootstrap $B = 50$ in about 43–56 h on 4 workers [Inferred]; longer circuits; leakage risk at depth not tested (tests A and B of 7.9 ran at depth 40) | design pin and run files only |
| **D. The truth-scale test ×4 / ×1** (still pinned from section 12) | the assumption of the slope-aware correction | about 2–2.5 h per fit at depth 40, 3.3 h at 64 [Inferred] | step 3 of section 12 |

- **My recommendation:** A and B together (A on 2 cores, B beside it), then decide C with the hardware side: circuit duration and leakage at depth 64 are device questions this simulation cannot answer. D should then run at the depth chosen for the device.
- A second fit at depth 24 is not needed: its difference from depth 40 is 8 standard errors, and it is not a candidate design.

**Decided 2026-12-12 and prepared: A and B, plus depth 64 at about $10^7$ shots** (FOUR_QUBIT_DEVICE.md 7.23).
- The user and their coauthor raised the device budget to slightly above $10^7$ shots.
- At the user's suggestion, a third fit at (2300, 64) with 10 times the shots per circuit (4300, $9.9\times10^6$), in addition to A.
  - More shots per circuit rather than more circuits: at depth 40 and $10^7$, 2300 and 3500 circuits gave the same ratios, and more circuits only narrowed the error bars and cost fit time.
  - Pre-registered: the product of the two laws gives 1.096. Depth 40 at the same shots gave 1.164.
- **The user's question, whether CZ–CZ gets worse with depth because it is the noisiest gate:**
  - In ratio, CZ–CZ stays about 10 % low from $10^6$ to $10^7$ shots. Relative to its shrinking error bar it gets worse, from −1 to −4/−5 σ, with coverage 6–8 % at $10^7$.
  - From depth 40 to 64 it changes by less than one standard error. With exact probabilities it is recovered, and its information still grows with depth up to 64.
  - Tested by the 10× fit at depth 64 (CZ–CZ against 0.904 at depth 40) and by B (does CZ–CZ's information peak at a smaller depth?).
  - A fit with SPAM held at the truth would test the competing explanation, a trade with SPAM: proposed, not prepared.
- Launch: `stage3_rehearsal.sh depth64` (cores 0–3) and `FIRST_CORE=4 MAX_CORES=4 stage2_design.sh deep` (cores 4–7). Analysis: script 51.

## 14. Status after depth and shots together (2026-12-13)

Results in FOUR_QUBIT_DEVICE.md 7.24; script 51; all readings were pre-registered in 7.23.
- **A: depth effect confirmed.** d1 at (2300, 64), $10^6$: 1.242, against 1.241 for d0 and 1.42 at depth 40.
- **Shots and depth combine:** (2300, 64) at $9.9\times10^6$ shots gives **1.101 ± 0.009** (product form 1.096; depth 40 at the same shots 1.164).
  - The one-qubit excess is 1.75 σ (depth 40: 2.40 σ); the coverage of the survival elements is 41 % (19 %).
  - The fit stopped at the cap with a slow upward drift of about +0.001 per iteration. Depth 40 at 10× drifts the same way.
- **CZ–CZ unchanged by depth:** 0.906 at depth 64 against 0.903 and 0.905 at depth 40, all at about $10^7$. Excess −4.7 σ, coverage 10 %.
- **B: no earlier CZ saturation.** $\bar u$ of both gate classes rises by the same fractions at every step and flattens at 96–128 (×2).
- So the hypothesis that CZ–CZ, the noisiest gate, suffers at depth is not supported. Its 10 % deficit is independent of depth and of shots from $4\times10^6$ up. With exact probabilities CZ–CZ is recovered, so the deficit comes from the estimator on noisy data; a trade with SPAM is untested.
- Post hoc: the per-gate one-qubit pattern repeats across depths at $10^7$ (correlation 0.92), so it belongs to the gates, not to the circuit set (corrects section 13 / 7.22).

**Open, to decide together:**
1. **The device design:** (2300, 64) at 4300 shots per circuit against (2300, 40).
   - Depth 64 gives 1.10 against 1.16 and 41 % against 19 % coverage.
   - It costs 6.9 h against 4.6 h per fit, so 90–120 h for a bootstrap of $B = 50$ on 4 workers [Inferred].
   - Leakage and circuit duration at depth 64 are unchecked.
2. **The SPAM-held fit of 7.23**, about 4.5 h on 2 cores, no new code. It is now the main open test of the CZ–CZ deficit: CZ–CZ near 1.0 means a trade with SPAM; near 0.90, the gate model.
3. **A fit at depth 96 at $10^7$.** The information flattens there, while the extrapolated bias would be about 1.06 [Inferred]. About 10–11 h at the cap and 12–13 GB [Inferred].
4. **A bias correction at the chosen operating point.** It is required for CZ–CZ in any case; the slope-aware correction of 7.14 was calibrated at (2300, 40) and $10^6$.

**Added 2026-12-13: the full Fisher analysis of the deeper designs, and what the fits deliver** (FOUR_QUBIT_DEVICE.md 7.25, 7.26; scripts 53 and 52).
- **Deeper designs (7.25):**
  - $\delta$ is not binding at any depth: the worst element is 4–7 times below $\delta$ at $10^7$.
  - Every Fisher quantity saturates at about 96–128 (×2): +10 % from 64 to 96, under 3 % from 96 to 128.
  - The survival entries' van Trees widths are set by the prior: at depth 64, their median is 1.24 against 4.97 from the data alone, in units of $10^{-3}$.
- **(2300, 64) at 4300 shots per circuit (7.26):**
  - All 587 520 PTM elements lie within $\delta$, the worst error being $3.1\times10^{-3}$.
  - 99.6 % of the elements, and the coherent part of the error generators, have honest error bars.
  - The decay is biased: the Pauli decay rates and infidelities are about 10 % high for the one-qubit gates (+1.2 σ per survival entry) and 9 % low for CZ–CZ (−2.6 σ).
  - The earlier 10× coverages used too-narrow widths and were too pessimistic (78 % rather than 41 % for the one-qubit survival entries).
- **Bias correction:** at $10^7$ the bias is one shift per gate class. Subtracting the true shifts restores 96 % and 94 % coverage. An estimator exists, and is untested here, only for the one-qubit shift (7.14). None exists for CZ–CZ's.

**Open, to decide together (replaces the list above):**
1. The device design: (2300, 64) at 4300 shots per circuit, or (2300, 40).
2. A bootstrap at that operating point, four replicates at about 7–9 h on 8 cores: can the data alone estimate the two shifts, CZ–CZ's in particular?
3. The SPAM-held fit, about 4.5 h: the mechanism of the CZ–CZ shift.
4. Exact van Trees widths at 4300 shots, about 1 h, with a small option in script 34.
5. A fit at depth 96 has low priority: the Fisher gains beyond 64 are small.

**Added 2026-12-15.**
- **A start from below the truth is not needed.** The perturbed-target start already has 0.4 times the truth's one-qubit incoherent weight, and 0.1 times CZ–CZ's. The fit overshoots in the first outer iteration (1.65 at depth 40, 2.06 at depth 64, at $10^7$) and comes down to the same end point as the truth start (7.20). CZ–CZ is approached from below by the cold start and from above by the truth start. Both directions end at the same biased maximum.
- **Item 2 is prepared** (FOUR_QUBIT_DEVICE.md 7.27): four replicates of the depth-64 fit at $10^7$ first, then the rest of the 20 for the experimental side. Pre-registered: one-qubit share about 0.6 (partial); CZ–CZ not seen.

**Added 2026-12-16: item 2, first four replicates** (FOUR_QUBIT_DEVICE.md 7.28).
- The bootstrap at depth 64 and $10^7$ captures 72 % of the one-qubit shift (87 % slope-aware) and, unexpectedly, 59 % of CZ–CZ's. After the class correction the decay totals are 1.03 (one-qubit mean; 1.01 slope-aware) and 0.96 (CZ–CZ), and one-qubit survival coverage is 94 %.
- The per-gate pattern (0.95–1.14 after correction) is systematic and not reproduced by the bootstrap (correlation −0.21).
- New: every element error carries a systematic part of about 0.4σ that repeats across independent datasets and starts. The bootstrap widths match the noise part only, so bootstrap error bars undercover (92 % on the non-survival entries). A per-element bias correction makes the errors larger. Error-bar options for the experimental side: 7.28.
- Updated 2026-12-17 (7.28): the fidelities inherit the decay bias (at most 0.1 percentage points in average gate fidelity, but 0.4–24 bootstrap SDs), and the one-qubit ranking is mostly bias. The class correction cannot fix single gates. The bootstrap RMSE about the estimate, which includes the bias, covers 8 of 9 gates (preliminary). The per-gate pattern correlates with the gates' occurrence counts in the seed-0 designs: design or gates is open. The three small Choi eigenvalues are nearly equal, so no single one near zero carries the bias. Next: reduce the bias (track B) and validate the RMSE recipe (track V), to decide.
