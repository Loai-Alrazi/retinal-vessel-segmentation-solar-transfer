# DR-001 — Capstone Project Selection

**Date:** 2026-11-27.

**Status:** DECIDED by the lead. GPU work waits for owner approval.

**How this record was written:**
- §1–§6 were written **before** the independent critic's output was read, so the critic could not anchor them.
- §7 records how each critic and fact-check finding was resolved.

**Evidence base:** `docs/CAPSTONE_DECISION_MEMO.md` and `reports/research/capstone_pilot/STAGE1_REPORT.md`.

**Labels:** V/M = verified or measured. E = estimate. H = hypothesis.

## 1. Decision

The capstone is **retinal vessel segmentation**, framed as a controlled study:

> **How much annotation does native-resolution retinal vessel segmentation need, and does pretraining on a different curvilinear domain (solar filaments) reduce it?**

**ARCADE is not pursued.** No further pilot is needed to make this selection.

## 2. Why: comparison on the decision criteria

| Criterion | Retina (HRF and others) | ARCADE |
|---|---|---|
| Feasibility with our stack | **M.** It runs end to end at native HRF resolution with unmodified `src/` code (model builder, sliding-window Hann predictor, losses). Test Dice is 0.793 after one training image and about 5 min of training. Peak memory is 4.5 GB, so it fits the 6 GB GPU. | **Not measured.** It needs a 25-class head, COCO polygon export and a scorer harness. |
| Reuse of trained checkpoints | **M.** The solar encoder is non-inferior on Dice (CI low −0.29 pp) and gives AP +1.07 pp in 5/5 replicates (exploratory). The full solar checkpoint, decoder included, gives nothing (SOLF). | **H.** Untested. A priori less plausible because of the label-scope conflict in the next row. |
| Label definition | **V.** Binary vessel masks with FOV masks; a generic curvilinear target. | **V.** Only named SYNTAX segments are labelled. Visible side branches, the catheter and sternal wires are unlabelled, which conflicts with any generic curvilinear prior. |
| Evaluation reliability | **V.** Standard pixel metrics, computed by our own audited code. | **V, from code.** The official scorer is order-dependent and zeroes every class of an image for one wrong class. Running it needs owner approval. |
| Remaining engineering | **E.** 3–5 days. Data, metrics and inference already exist in `pilot_hrf.py`. | **E.** 6–9 days. |
| Remaining training | **E.** About 2.3 GPU-h required, plus about 1.1 optional (§5). | **E.** Several GPU-h; not benchmarked. |
| Open-source baselines | **V.** LWNet (MIT) and FR-UNet (MIT) exist, so the benchmark is saturated and we cannot claim state of the art. | **V.** No public ARCADE-trained weights exist; one unlicensed 0★ repo. |
| Originality headroom | Medium. The transfer study's source domain is new (to be confirmed in §7). | Higher on the task. The scorer audit is new, but it is an evaluation contribution, not a model contribution. |

**Retina dominates** on:
- measured feasibility;
- cost;
- reuse;
- evaluation reliability.

ARCADE's one advantage is novelty headroom. It costs more engineering, an unverified transfer and an unreliable official metric.

## 3. Decision value of another pilot (Stage 2-LS)

| Question | Verdict | Why |
|---|---|---|
| Does it change the project selection? | **No, so it is not run as a pilot.** | A positive result strengthens the retina contribution. A negative result leaves retina preferred on the measured criteria in §2. Neither outcome makes ARCADE the better choice. |
| Does the deliverable need it? | **Yes.** | It is the first point on the label-efficiency curve that the chosen capstone needs anyway. It is therefore redesignated **C1**, the first capstone experiment (§5), and it still needs owner approval. |

Stage 2 at 12 images is treated the same way: it was no-go as a pilot, but it is needed as **C2**. The full-budget model and the right end of the curve come from it.

## 4. Original contribution (measurable)

**A pre-registered, controlled transfer study across label budgets.** For each budget, the same matched-decoder, paired-seed protocol compares an ImageNet encoder with a solar-filament encoder.

**Budgets:**
- a sub-image window;
- 1 image (Stage 1, done);
- 12 images.

**Reported for each:**
- test Dice, clDice and AP with CIs;
- recall stratified by vessel width;
- an external test on a second dataset, with no retraining.

**Novel element.** This was narrowed after the §7 fact-check. The novel element is the **solar-filament source domain** (a real, non-medical curvilinear domain), tested against ImageNet under a matched-decoder protocol. No prior work with this source was found (UNVERIFIED, since absence cannot be proven). The label-budget curve is context, not the claim: ESRVS, YoloCurvSeg and Lahiri 2018 already study label efficiency.

The pre-registered rule makes the study valid **whichever way it comes out**. The capstone's value does not depend on transfer helping.

## 5. Scope and expected training

The configuration is fixed as in Stage 1 unless stated. Every run saves its weights.

| ID | Experiment | Runs | GPU-h (E, from measured 6.4 / 11.7 min per run) | Status |
|---|---|---|---|---|
| C1 | IN vs SOL, 1/16-image labelled window, 5 replicates, training images drawn without replacement. Threshold grid 0.05–0.95 in steps of 0.025. Primary metric Dice, with the same rule as Stage 1. Pre-registered secondary: AP. Sensitivity: test Dice at each arm's oracle threshold. | 10 | ≈ 1.1 | Needs approval |
| C2 | IN vs SOL, 12 images, 3 replicates. Gives the final model and the end of the curve. | 6 | ≈ 1.2 | Needs approval |
| C3 | Optional quarter-image budget. Only if C1 and budget 1 disagree in direction. | 10 | ≈ 1.1 | Conditional |
| Z | Zero-shot: solar ensemble and Frangi on HRF. Inference only. | — | ≈ 0.25 | Optional |

**Deliverable system:**
- the best C2 model with flip4 TTA;
- an inference CLI that produces a vessel map, an overlay and metrics;
- a small demo;
- an external-dataset evaluation;
- a report.

## 6. Acceptance criteria

| ID | Criterion |
|---|---|
| AC1 | Every reported number can be regenerated from the JSON records (seeds, hashes, script sha). Checkpoint sha256 values are unchanged. |
| AC2 | The full-budget model on HRF 06–15 (native resolution, FOV mask) reaches **Dice ≥ 0.80 and full-pixel AUC ≥ 0.975**, i.e. within about 1 pp of LWNet's 0.8103 / 0.9825. We do not claim state of the art. |
| AC3 | Transfer is tested at at least 3 budgets with the pre-registered rule, and the verdict is stated even if it is null. |
| AC4 | An external test on a second dataset, with no retraining, is reported. |
| AC5 | One command runs inference on a fundus image on the 6 GB GPU. A demo shows the overlay. |
| AC6 | Limitations, data licences and all deviations from pre-registration are documented. |

## 7. Critic and fact-check resolution

**Critic: Codex CLI 0.166.0, read-only.** It received the evidence files but not this record. Output: `scratchpad/codex_critic_out.md`, a session file whose content is summarized here.

**Its independent recommendation was A (retina).** The reasons it gave:
- lowest execution risk;
- the only demonstrated reuse of the solar checkpoints;
- ARCADE's originality is conditional on unmeasured scorer impact.

This **concurs** with §1.

| # | Critic finding | Rating | Lead resolution | Impact |
|---|---|---|---|---|
| 1 | **C1 *could* change the choice.** A null would remove retina's strongest novelty claim, making ARCADE's scorer audit possibly preferable. | consequential | **Modify.** A null C1 weakens the *transfer* claim, but switching would cost +2–4 dev-days (E), an unmeasured pipeline and an unreliable official metric. Those are the criteria the owner prioritized, and they stay unchanged whatever C1 shows. Under a null, the contribution shifts to: the label-efficiency curve, plus a pre-registered negative transfer result, plus the ranking-versus-operating-point analysis. Whether that is "original enough" against ARCADE's novelty is a **value judgment for the owner**, flagged in the handoff. C1 still runs first because it is the cheapest, most informative step. | No change to the selection. Explicit fallback framing. |
| 2 | **Unstable operating point.** The threshold comes from 3 validation images on a coarse grid, with edge hits. | consequential | **Accept.** It adds variance to both arms without biasing either. For C1 and C2: a 0.05–0.95 grid with step 0.025. Report test Dice at each arm's oracle threshold as a *sensitivity analysis* (not the decision), plus AP. Saved weights allow re-thresholding. | Code-only change; no cost. |
| 3 | **Recipe-specific null.** One shared LR, normalization and schedule. | consequential | **Modify.** Claims are scoped to "under a shared recipe"; the Stage 1 wording is now fixed. No per-arm LR sweep: it would multiply cost and cannot change the selection. A shared recipe is the standard way to compare initializations. Recorded as a limitation. | Wording. |
| 4 | **Weak replication.** 4 distinct images; fold, seed and image confounded. | consequential | **Accept.** C1 already draws training images without replacement. The fold–seed–image bundle stays as one random replicate effect, with the arms paired within each replicate. The "powered" claim is scoped to the sampling recipe. | Wording. C1 design kept. |
| 5 | **AP is exploratory** (8 uncorrected contrasts, sign test p = 0.0625). | consequential | **Already stated.** Pre-register AP as the *primary secondary* metric for C1/C2, so it is no longer one of eight. | Pre-registration. |
| 6 | **AP subsample spatially correlated.** | minor | **Reject further action.** The CIs resample images, not pixels, so pixel correlation affects only per-image estimation noise. | Limitation only. |

**Fact-check: researcher subagent, primary sources.** Items are VERIFIED unless marked otherwise.

| Finding | Source | Lead resolution |
|---|---|---|
| **HRF, same test set (06–15).** LWNet Dice 0.8103 / AUC 0.9825. Genetic U-Net F1 0.8179. Laibacher U-Net F1 0.788. LWNet validates on 3 of 01–05, chosen by `int(0.8·15)`; we validate on all of 05. | Sci Rep 2022 (PMC9007957); arXiv 2010.15560; arXiv 1909.03856 | **AC2 set:** the full-budget model must reach Dice ≥ 0.80 and full-pixel AUC ≥ 0.975, within about 1 pp of LWNet. The 1-image IN baseline (0.793) is already 1.7 pp below LWNet. |
| **Label-efficient vessel segmentation already exists:** ESRVS (2026, one image), YoloCurvSeg (2023, one noisy skeleton), Lahiri 2018 (patches). | arXiv 2607.24453, 2212.05566, 1809.01348 | **The label-efficiency curve is not novel by itself.** It becomes the context of the study, not its claim (§4 revised below). |
| **Synthetic or fractal curvilinear pretraining already exists:** FreeCOS (ICCV 2023), YoloCurvSeg. **No solar or astronomical source was found** (UNVERIFIED, since absence cannot be proven). | arXiv 2307.07245, 2212.05566 | The novel element narrows to **a real, non-medical curvilinear domain (solar filaments) as the pretraining source, tested against ImageNet under a matched-decoder protocol**. FreeCOS and YoloCurvSeg are cited as related work. A synthetic-pretraining arm is *not* added (engineering cost; it does not affect the selection). |
| **FIVES:** 800 images at 2048², CC BY 4.0, a single 1.76 GB archive. | PMC9352679; figshare 19688169 | Over the 1 GB limit, so it needs owner approval for AC4. The fallbacks are CHASE_DB1 or the DRIVE training labels. |
| **ARCADE challenge:** the reported team scores are mean F1 0.44 (Medipixel) and 0.43 (YOLO-Angio, 3rd). No official ranking or summary paper was found (UNVERIFIED). | arXiv 2311.10306, 2310.15898 | This confirms ARCADE has a low ceiling and is hard to demonstrate. It **supports** §1. |

**Effect on the decision.** The selection is unchanged. The contribution claim is narrowed, which makes critic item 1 more pressing: if the solar transfer is null on both C1 and C2, the novel content reduces to a pre-registered negative result for a new source domain. That value judgment remains with the owner.

## 8. Amendment A1 — external review triage (2026-11-27, session 2)

**Status.** The owner approved DR-001, C1, C2 and the FIVES download. Five external review observations were triaged under workflow §4. The lead's own pre-run review added three items, marked L. §1–§7 above are unchanged; corrections to their wording are listed here.

| # | Observation | Evidence | Resolution | Impact |
|---|---|---|---|---|
| 1 | Separate training from validation annotation budgets | **M.** The validation labels (05 × 3) cover 20.7 Mpx of FOV: 3.0× Stage 1's training budget (6.9 Mpx) and about 40× C1's window (0.51 Mpx). They are used only for the threshold and the curves; there is no epoch selection. **M.** Across Stage 1's 15 runs, a fixed t = 0.5 costs 0.0–1.6 pp of validation Dice. | **Accept, modified.** Both arms get the same validation labels, so the paired contrast is unbiased. The primary therefore stays as pre-planned, for continuity with Stage 1. Every table reports both budgets. Two label-free readouts are pre-registered: AP (threshold-free) and Dice at a fixed t = 0.5. *Rejected:* a matched-size validation window as the primary. It would change the rule after Stage 1, add threshold noise, and leave the contrast's validity unchanged. | Reporting, plus one free secondary readout |
| 2 | HRF test exposure; keep FIVES independent | **V.** Stage 1's HRF test results informed two choices: AP as the secondary (picked from 8 test contrasts) and the window-budget design (H2). Fixed before any Stage 1 result: the Dice primary, the recipe (including C2's 1,600 updates) and the split. | **Accept.** The HRF test stays valid for the Dice primary. On HRF the AP hypothesis is labelled *test-informed*; its confirmatory test is on FIVES. The FIVES protocol is frozen in a spec before any FIVES prediction; FIVES is scored once and never used for a choice. Any recipe change made after C2 is judged on FIVES, and its HRF number is flagged post hoc. | Design: FIVES becomes the confirmatory set |
| 3 | Justify any non-inferiority claim | **V.** Stage 1's M2 ("non-inferior") had no pre-specified margin. | **Accept.** M2 is reworded as an estimate (see the amendment in `STAGE1_REPORT.md`). For C1 and C2, a margin δ = 1.0 pp Dice is pre-registered. It equals the minimum effect of interest and the AC2 tolerance. NI holds iff both two-sided 95% CI lower bounds are above −1.0 pp. | Wording; pre-registered rule |
| 4 | Oracle test thresholds strictly diagnostic | Already planned (§7 item 2). | **Accept, no change.** They are stored as `diagnostic_oracle`, kept out of every rule, AC and headline table. | None |
| 5 | No unsupported novelty or ARCADE-ceiling claims | **V.** §7 says "This confirms ARCADE has a low ceiling", based on two team-reported scores with no verified ranking. | **Accept.** Corrected wording: *the reported team scores (mean F1 0.43–0.44) are low; we make no claim about ARCADE's achievable ceiling.* The selection rests on the measured criteria in §2, not on this. Novelty is phrased only as "we found no prior work using solar filaments as a pretraining source", never "first". | Wording only |
| L1 | C2 has 3 replicates, so Stage 1's "≥ 4/5 positive" cannot be met | Code | The sign criterion becomes ≥ ⌈0.8 n⌉ (4/5; 3/3). | Pre-registered rule |
| L2 | "Best C2 model" must not be chosen on the test set | DR-001 §5 | The deliverable arm is chosen on validation Dice (`C1_C2_SPEC.md` §8). | Pre-registered rule |
| L3 | `script_sha` was read from disk at every run, so an edit during a batch breaks pairing | Code | It is computed once, at import. | Code |

**Effect on the decision.** None. The selection stands. The contribution claim is unchanged from §7. The C1/C2 pre-registration is `reports/research/capstone_pilot/C1_C2_SPEC.md`.

## 9. Amendment A2 — second external review triage (2026-11-27, session 3)

**Timing.** Written after C1 replicates 0–1 had finished, but before any C2 run, before `analyze` was run on C1/C2, and before any FIVES image, label or prediction was viewed. It changes no C1/C2 rule. The three observations were triaged under workflow §4; L4 is the lead's own item.

| # | Observation | Evidence | Resolution | Impact |
|---|---|---|---|---|
| 1 | Keep FIVES an independent external test set. Do not use its results for recipe changes or model selection unless a separate untouched set exists. | **V.** A1 item 2 says a post-C2 recipe change "is judged on FIVES", and `C1_C2_SPEC.md` §8 says "FIVES is its primary evaluation". Read literally, comparing such a model with the deliverable on FIVES and keeping the better one would turn FIVES into a selection set. That would bias AC4 and every external claim. | **Accept.** Binding from now on: **(a)** The AC4 model is fixed now as the C2 deliverable (`C1_C2_SPEC.md` §8); no later model replaces it. **(b)** FIVES test labels never inform a choice: arm, recipe, threshold, checkpoint, TTA, preprocessing, or the choice between the deliverable and any post-hoc model. **(c)** A post-hoc recipe change is selected and frozen on HRF validation alone. Its FIVES result is reported as a flagged post-hoc secondary, beside AC4 and never in its place. "Judged on FIVES" in A1 item 2 is to be read as "reported on FIVES". **(d)** A choice made after FIVES test predictions exist needs a new untouched test set, pre-registered separately and approved by the owner. Candidates: CHASE_DB1; DRIVE test via Grand Challenge only. The FIVES training labels stay unused: using them for selection would make the FIVES test in-domain-tuned rather than external. | Protocol wording; no cost |
| 2 | External confirmation of a solar transfer benefit needs a controlled IN-vs-SOL comparison, not only the final model. | **V.** This is already designed. `FIVES_SPEC.md` §1 row 2 scores the paired C1 and C2 runs of both arms (16 runs, no TTA) on the same subset S of 100 images. Each run uses its own HRF-validation threshold, with paired CIs and Holm. The deliverable is one arm, chosen on validation, and has no comparator. | **Accept; already implemented.** Reporting guard: AC4 numbers are never cited for or against transfer. Any external transfer statement cites only the paired contrasts in `FIVES_SPEC.md` §5. On FIVES only AP is confirmatory, so Dice transfer statements there are exploratory. b1 cannot be tested externally because its weights were not saved. | Reporting rule |
| 3 | Non-inferiority conclusions must come from the statistical procedure, not merely from the predefined margin. | **V.** The NI reading is implemented in `pilot_hrf.py:528-529`. It returns NON-INFERIOR iff min(crossed-bootstrap CI95 low, replicate-t CI95 low) > −1.0 pp, i.e. the confidence-interval form of a one-sided test at α = 0.025, applied to both intervals. The point estimate plays no part. It is evaluated only on the complete replicate set. With n = 3 (C2), t₀.₉₇₅,₂ = 4.30, so "not shown" is likely unless the replicate SD is small. Gaps: no wording rule for the null case, no multiplicity statement for NI, no NI rule on FIVES. | **Accept, modified.** No code change. Report rules: **(i)** "non-inferior" is written only when the rule returns NON-INFERIOR. Otherwise the report says "non-inferiority not shown", and never "equivalent", "comparable" or "no difference". NOT SUPPORTED is not evidence of no effect. **(ii)** No equivalence claim: that would need an upper margin (TOST), which was not pre-registered. **(iii)** NI is stated per budget. A joint statement "non-inferior at every tested budget" is an intersection–union test and needs no correction. No "non-inferior at some budget" statement is made. **(iv)** b1 gets no NI claim, because no margin was pre-registered for it (Stage 1 M2 amendment). **(v)** Beside the rule, the report shows the replicate-t one-sided NI p-value (H0: Δ ≤ −1 pp). It is the same test in p-value form; the rule remains the CI rule. **(vi)** On FIVES, any NI reading is exploratory unless it is pre-registered by a `FIVES_SPEC.md` amendment before any FIVES prediction. | Reporting rules |
| L4 | AC2 does not say how per-image results are aggregated | **V.** AC2 says "Dice ≥ 0.80 and full-pixel AUC ≥ 0.975" without saying whether metrics are averaged per image or pooled over pixels. LWNet's convention is UNVERIFIED: the primary sources could not be fetched this session (proxy block). | Fixed before the deliverable is scored. **Primary:** the mean over the 30 test images of per-image Dice and per-image full-FOV AUC, consistent with every run record. **Also reported:** pooled Dice and pooled full-FOV AUC. If the two disagree on pass/fail, AC2 is reported as AGGREGATION-DEPENDENT. The LWNet comparison is stated as approximate. | Pre-registered definition |

**Effect on the decision.** None. The study design and the C1/C2 rules are unchanged. Item 1 closes a selection loophole in the conditional post-AC2 path. Items 2 and 3 confirm existing procedures and add reporting rules.

## 10. Amendment A3 — FIVES confirmatory family (2026-11-28, before any FIVES test prediction)

Recorded in `FIVES_SPEC.md` §8. On FIVES, two confirmatory Dice tests are added: replication of the HRF w16 harm and of the b12 non-inferiority. One Holm family of four claims (2 AP + 2 Dice) replaces the two-member AP family.

**Results that motivated it** (`C1_C2_REPORT.md`):
- C1 (w16): HARMFUL, −6.22 pp;
- C2 (b12): NOT SUPPORTED / NON-INFERIOR, +0.02 pp;
- AC2: PASS. The deliverable is IN, by the validation tie rule.

**C3** (its trigger is met) is deferred as optional. It informs no AC or deliverable choice, and the C1/C2 critic concurred.
