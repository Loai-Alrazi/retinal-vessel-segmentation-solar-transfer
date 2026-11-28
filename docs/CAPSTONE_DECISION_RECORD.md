# DR-001 — Capstone Project Selection

**Date:** 2026-11-27.

**Status:** DECIDED by the lead. Binding scope and completion plan: §11 (A4).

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

**Critic: independent reviewer, read-only.** It received the evidence files but not this record. Output: a session file whose content is summarized here.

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

## 11. Amendment A4 — closure of open questions, repository architecture, completion plan (2026-11-28, session 4)

**Timing.** Written while the FIVES run was in progress; no FIVES test result had been viewed. §11.1–§11.6 were drafted before the critic's output was read; §11.7 records the resolution and the changes it caused. Owner instruction for this session: the lead decides scientific and engineering questions; the owner authorizes resources, destructive or remote actions and objective changes.

### 11.1 FIVES external evaluation — run unchanged (owner-approved 2026-11-28)
- **Necessity.** AC4 requires an external test. The paired IN/SOL runs on FIVES are the only confirmatory test of the AP hypothesis (test-informed on HRF) and the only external replication of the C1 harm and the C2 NI verdict (A3).
- **Scope: exactly as pre-registered.** *Rejected:* AC4 only (saves 1.1 GPU-h, drops the confirmatory family); CHASE_DB1 instead (discards the frozen, tested pipeline and the pre-registration; less power); dropping the native-resolution diagnostic (0.14 GPU-h; it measures the scale sensitivity that CLI users meet on non-HRF images).
- Solar sha256 before the run: `data/interim/capstone_pilot/solar_sha_before_fives.txt`.

### 11.2 C3 — CLOSED, not run
The trigger is met, but C3 informs no AC, deliverable or FIVES choice, and AC3 is already met. It would add one descriptive point between 0.5 and 6.9 Mpx. With no pre-registered budget × arm test, and update counts that differ across budgets, it cannot support a causal statement. No FIVES outcome raises its value: C3 is on HRF and cannot resolve an HRF/FIVES discordance. The final report states that the 0.5–6.9 Mpx transition is unresolved. Reopened only by an explicit owner scope expansion.

### 11.3 Sufficiency of the capstone (closes the value judgment left open in §7)
- **Model:** AC2 PASS (0.8149 / 0.9847). The AC5 CLI reproduces the scored deliverable exactly (HRF 06_h Dice 0.884916369; 10.2 s per image, peak 2.0 GB). No further training: no SOTA claim is made, the benchmark is saturated, and any later model is post hoc on HRF (A2).
- **Contribution:** a pre-registered, matched-decoder transfer study from a real non-medical curvilinear source, with a budget-dependent outcome (harm at 0.5 Mpx, NI at 83 Mpx) and a pre-registered external replication. §4 made it valid in either direction. **Judged sufficient.** A switch to ARCADE is rejected: there is no new evidence, and the measured criteria of §2 are unchanged.
- **Evaluation:** sufficient (pre-registration, paired CIs, Holm, external test, integrity checks).
- **Claims discipline:** the system is a research vessel-segmentation model, not a diagnostic device. No clinical claim is made.

### 11.4 Architecture — independent capstone repository, extracted with history
**Evidence (M).**
- The capstone imports 5 frozen `src/` modules (611 lines, owner-authored). No solar code imports capstone code.
- Run records bind code by `script_sha`/`eval_sha` = sha256 of the file bytes.
- Pre-registration timing is evidenced by commit dates and order.
- The owner's `.gitignore` and the `Projects_and_Homeworks/Retinal_Vessel_AI_Diagnostic_System/` folder show a separate project was intended.
- Of the post-audit commits, `dcb8028` is **mixed**: it also adds the solar post-competition research (`scripts/research/{b1,oof,data}`, `docs/B1_PROTOCOL.md`, `docs/RESEARCH_DIAGNOSIS_AND_PLAN.md`). The other 8 are capstone-only.
- The root commit `b15f274` hard-codes a Kaggle API token (`scripts/auto_evaluate_and_submit.py`).

| Option | Verdict | Reason |
|---|---|---|
| Monorepo as is | Rejected | The deliverable stays buried in a Kaggle solar repo (README, requirements, 38 GB of data, Kaggle scripts); contrary to owner intent |
| Feature branch in this repo (session-3 proposal) | Rejected | Same repo identity and README. The proposed reset of the solar branch to `6f50130` would also remove the solar research of `dcb8028` from it |
| Full-history copy plus a cleanup commit (critic) | Rejected | Copies the root-commit credential into a repo meant to be shared. Removing it rewrites every hash from the root, which forfeits that option's only advantage |
| New repo with fresh history | Rejected | Loses the commit-order evidence of pre-registration |
| Shared installable package | Rejected | Over-engineering for 611 frozen lines; changes import paths, so script bytes and `script_sha` |
| **History-preserving extraction**: `git filter-repo` on a clone, path allow-list, layout unchanged | **Chosen** | Own identity; commit dates and order kept; byte-exact scripts keep `script_sha` valid; every commit keeps its `src/` closure; the credential is excluded; the source repo is untouched and stays the hash-level anchor |

- **Location:** `Projects_and_Homeworks/Retinal_Vessel_AI_Diagnostic_System/` (the owner's existing files there are left untouched).
- **Allow-list (byte-exact, frozen, no refactoring):** the 5 `src/` modules; `scripts/research/capstone_pilot/`; `scripts/capstone/`; `tests/test_{eval_external,predict_vessels,model_and_loss,artifacts,fives_tables}.py`; `pytest.ini`; `reports/research/capstone_pilot/`; `docs/CAPSTONE_*`; `docs/RESEARCH_WORKFLOW.md`; `docs/handoffs/`; `docs/archive/PROJECT_HANDOFF_RETINAL_VESSEL_AI.md`. The rehearsal (2026-11-28) produced 64 files with identical blobs and 13 commits.
- **New in the capstone repo:** README, capstone-only `requirements.txt`, the project rules file, `.gitignore`, `PROVENANCE.md` (old→new commit map, source repo path, extraction commands), `ARTIFACTS.md` plus a hash-verification script, the final report and the demo.
- **Local assets (git-ignored), copied and sha-verified, never moved:**
  - `models/best_model_densenet_fold{0-4}.pth` (5 × 164 MB);
  - `data/external/{hrf,fives}`;
  - `data/interim/capstone_pilot` (16 run weight files, 881 MB).
- **Timing:** once, after the FIVES results and `FIVES_REPORT.md` are committed here.
- **Solar repo:** no branch reset; all history and the solar research are kept. An optional end-state commit, removing capstone-only paths from its HEAD with a pointer to the new repo, needs owner approval because it deletes tracked files.

**Migration acceptance tests (all required):**
1. Every allow-listed blob equals the source commit's.
2. A secret scan of the full new history finds no credential.
3. The test suite passes.
4. `c1c2_tables.py`, `fives_tables.py` and `fives-analyze` regenerate their committed outputs, and so does `analyze` with the full-audit assets present: `git status` stays clean afterwards. Line endings are normalized by git; Python on Windows writes CRLF. The capstone repo's `.gitattributes` sets `*.py -text`, so scripts check out byte-exact while outputs stay EOL-normalized.
5. Every `script_sha`/`eval_sha` in the records matches a committed version of its script in the new history.
6. The CLI on HRF 06_h reproduces Dice 0.884916369.
7. A clean clone, with assets placed per `ARTIFACTS.md`, passes hash verification and the tests, and runs the CLI.
8. Solar sha256 values are unchanged in both locations.

**Fallback:** if any test still fails after two fix cycles, keep the source repo as the deliverable, document the layout, and record the failure.

### 11.5 Completion plan (definition of done)

| ID | Item | Acceptance criterion |
|---|---|---|
| **M1** | FIVES: run → `fives-analyze` → `FIVES_REPORT.md` → 1 critic round → commit | `status: COMPLETE` (200 deliverable images, 100 paired images × 16 runs); the 4 confirmatory verdicts verbatim with Holm; AC4 overall and per category with CIs; no transfer claim from AC4 |
| **M2** | Repository extraction (§11.4) | All 8 migration tests pass |
| **M3** | AC5 demo | Demo images chosen by rule, not by eye: the deliverable's lower-median- and minimum-Dice test image on HRF (`12_g`, `09_dr`; from `deliverable_hrf.json`) and on FIVES (from `fives_tables.md`). They are run after `fives-run`, to avoid GPU contention. HRF 06_h, the best of 30, serves only as the AC5 equality check (done). Timing and peak memory are recorded |
| **M4** | `CAPSTONE_REPORT.md` → 1 critic round | AC1–AC6 table with evidence paths; figures: training-label curve (Dice and AP; descriptive, confounds stated), Δ by budget with CIs on HRF and FIVES, AC4 per category, demo overlays; licences; deviations from pre-registration; environment (package, CUDA, GPU) and measured inference resources |
| **M5** | README, `requirements.txt`, the project rules file, `PROVENANCE.md`, `ARTIFACTS.md` | From the README alone, a fresh reader can install, obtain the data and weights, verify their hashes, regenerate every table and run the CLI |
| **M6** | Closure | Final handoff. Owner requests, one consolidated list: publishing (push; a weights release, about 165 MB for the deliverable tier, about 1.5 GB for the full-audit tier), the optional solar end-state commit, deletion of duplicated data |

**WON'T (closed):**
- C3; Z (zero-shot); recipe or LR sweeps; any training for performance;
- further external datasets (DRIVE, CHASE_DB1); ARCADE;
- clinical biomarkers (no validation ground truth; tortuosity and AVR claims would be unverifiable);
- a Streamlit app: the validated CLI already satisfies AC5. Reconsidered only if the owner shows a course requirement for an interactive demo;
- SOTA or clinical claims.

**Remaining resources:**
- GPU: the approved FIVES run plus < 10 GPU-min (demo, verification). No training.
- Disk: about 3.5 GB of copies.

**Stopping conditions.**
- **DONE** when M1–M6 meet their criteria, each report has passed one critic round with no open consequential finding, and the final handoff is written.
- **After DONE,** work resumes only on a new, owner-approved scope with its own decision record.
- **Within the plan:** one critic round per artifact; a second only if a decision or a headline number changes. After two failed correction cycles, decide and record.

### 11.6 Governance
`RESEARCH_WORKFLOW.md` §9 and the project rules file make this plan the binding scope for later sessions.

### 11.7 Critic resolution (independent read-only review; it received the evidence and questions, not this amendment)
**Independent recommendations:**
- **Architecture:** an independent repo with the full history preserved, plus a cleanup commit.
- **C3:** do not run.
- **Sufficiency:** the scientific core is strong, the submission incomplete.
- **Streamlit, biomarkers, DRIVE:** out.

Brief and output: `data/interim/capstone_pilot/critic_a4_{brief,out}.md`.

| # | Finding | Rating | Resolution | Impact |
|---|---|---|---|---|
| 1 | `filter-repo` rewrites the commit hashes cited as provenance; prefer a full-history copy | consequential | **Reject, with new evidence.** The full history contains a Kaggle credential in the root commit. Removing it rewrites all hashes, so hash preservation is unattainable in a shareable repo either way. The concern is met by kept dates and order, a commit map in `PROVENANCE.md`, the unchanged source repo as anchor, and test 5 (recorded shas match committed scripts). | Method kept; tests 2 and 5 added |
| 2 | A clean clone cannot reproduce without an artifact manifest and a distribution route | consequential | **Accept, modified.** M5 adds `ARTIFACTS.md` and hash verification with two tiers: deliverable (3 weight files, about 165 MB) and full audit (13 further run weights plus 5 solar checkpoints, about 1.5 GB). Data are fetched from the official sources, not redistributed. Remote distribution needs owner approval (M6). | New M5 content; test 7 |
| 3 | Avoid "clinical diagnostic system" wording | consequential | **Accept.** §11.3 claims discipline; the README carries a disclaimer. Renaming the owner's folder is suggested to the owner, not done. | Wording |
| 4 | Do not present the 3 points as a causal curve | consequential | **Accept; already in force** (`C1_C2_REPORT.md` §5). Carried into M4. | None |
| 5 | Streamlit out unless the rubric requires it | — | **Accept.** It disagreed with the draft's optional S1; S1 moved to WON'T, since no AC needs it. | Scope reduced |
| 6 | Duplicated `src/` may diverge | minor | Accept: `PROVENANCE.md` pins the source commit; no cross-repo parity is maintained. | Limitation |
| 7 | State that the 0.5–6.9 Mpx transition is unresolved | minor | Accept (§11.2). | Wording |
| 8 | Record package, CUDA and GPU versions and inference resources | minor | Accept (M4). | Report content |

**No second round** (workflow §3.2): the resolution kept the draft's decisions or adopted the critic's own recommendations. No headline number changed, and no consequential finding is open.

### 11.8 Record audit while drafting the final report (2026-11-28, before any FIVES result was viewed)

The report-drafting subagent cross-checked the records. Its findings, and the lead's resolutions:

| # | Finding (V) | Resolution | Impact |
|---|---|---|---|
| 1 | §4 promised "recall stratified by vessel width". The binding C1/C2 spec never included it, and it was never computed. | **Recorded as a deviation; not computed.** It informs no AC, decision or confirmatory claim. Computing it now would be post-hoc analysis on an exposed test set (§11.5 WON'T). The w16 deficit is already characterized as a ranking deficit (AP, AUC, clDice, oracle threshold). | Deviation listed in the final report |
| 2 | No commit predates the Stage 1 (b1) results. They were committed with `dcb8028`. | Accept. The report presents b1 as a pilot whose rule has no commit-evidenced pre-registration. C1/C2 and FIVES do have one. | Wording |
| 3 | `c1c2_tables.md` prints an NI p-value for b1. | Accept. The report labels it "computed mechanically; no claim" (A2 iii–iv). The generator stays unchanged, so the output still regenerates exactly. | Wording |
| 4 | The demo image 06_h is the best of the 30 HRF test images (0.885 vs median 0.804). | Accept. M3 now chooses demo images by rule; 06_h is kept only as the AC5 equality check. | M3 changed |
| 5 | The ImageNet encoder weights are torchvision's `densenet121-a639ec97.pth`, not timm's. | Accept. The licence section uses this. | Wording |
| 6 | Counts: 16 run weights, not 18; `src/` closure 611 lines; 2 new tests missing from the allow-list; regenerated outputs differ only in line endings on Windows. | Corrected in §11.4–§11.5. | Factual corrections |

### 11.9 Post-FIVES decisions (2026-11-28, after `fives-analyze`)

**Evidence (M):** `FIVES_REPORT.md`.
- None of the four confirmatory claims holds (Holm p ≥ 0.29). The external test is inconclusive: between-replicate variance is an order of magnitude larger than on HRF.
- AC4: Dice 0.4023, AUC 0.8737.
- DIAGNOSTIC ONLY: without the FOV-diameter rescaling, Dice is 25.6 pp higher on 98/100 paired images. The overlays rule out a geometry defect.

| Question | Decision | Reason |
|---|---|---|
| Change the deliverable or the CLI default to native resolution? | **No** | §9 (b): FIVES labels never inform preprocessing. §9 (d): a choice made after FIVES predictions exist needs a new, separately pre-registered, untouched test set. HRF validation cannot discriminate, because HRF is at s = 1 by definition. Reported as a limitation; `--native` is documented with the diagnostic as context, not as a recommendation. |
| Add a new external set to settle the scale rule, or add replicates to sharpen the contrasts? | **No (WON'T stands)** | Neither changes any AC: AC4 is met. Clean licensed candidates are scarce (the CHASE_DB1 licence conflicts; DRIVE test is Grand Challenge only). It would reopen development after the plan's stopping point. Recorded as future work. |
| Does the capstone remain sufficient (§11.3)? | **Yes** | The pre-registered design is valid in either direction. Inconclusive external replication and a preprocessing-sensitivity finding are reportable results, and both are documented. |

The completion plan (§11.5) is unchanged.

### 11.10 Completion status (2026-11-28, end of session 4)

| ID | Status | Evidence |
|---|---|---|
| M1 | **DONE** | `FIVES_REPORT.md`; `fives_summary.json` COMPLETE; one critic round, resolved (`CAPSTONE_REPORT.md` §13) |
| M2 | **DONE** | This repository. All 8 migration tests pass: 285 blobs identical; secret scan clean; 19/19 tests in a fresh environment built from `requirements.txt`; regeneration identical except the documented line-ending form of one `eval_sha` stamp (`PROVENANCE.md`); 418/418 provenance; CLI reproduces 06_h; a clean clone with the deliverable tier passes; solar sha256 unchanged in both locations. The planned `ARTIFACTS.md` was not created, because the README's Data and Weights sections plus `scripts/capstone/artifacts.json` already serve as the manifest |
| M3 | **DONE** | Rule-chosen demo images (HRF `12_g`, `09_dr`; FIVES `115_G`, `136_G`), `figures/fig4_demo.png`, `demo/*.json` |
| M4 | **DONE** | `CAPSTONE_REPORT.md` FINAL. AC1 met, with the Stage 1 exception; AC2 PASS; AC3 met, qualified; AC4 met; AC5 met; AC6 met |
| M5 | **DONE** | `README.md`, `requirements.txt`, the project rules file, `PROVENANCE.md`, `.gitattributes` |
| M6 | **DONE** | Final handoff (`docs/handoffs/`) with the consolidated owner requests |

**The stopping conditions of §11.5 hold: the capstone is DONE.** Further work needs an owner-approved scope and a new decision record. The remaining items are owner decisions about publication (push, weights release, licence), not development.

**Owner security notice (not a capstone item).** The solar repo's root commit `b15f274` contains a Kaggle API token. The solar history must not be pushed as is, and the token should be revoked at Kaggle if it is not already.

## 12. Amendment A5 — post-completion judgment and release decisions (2026-11-28, session 5)

**Trigger.** The owner asked for an independent judgment on two questions:
- whether the capstone, already DONE under §11.5, is also strong enough as a final CV project;
- how to resolve the release decisions that §11.10 left open.

No run, record, report verdict or acceptance criterion changes.

**Critic.** One independent read-only critic round. It received the evidence and the questions, not this amendment. Brief and output: `data/interim/capstone_pilot/critic_a5_{brief,out}.md`. It concurred on every consequential point below; its one wording refinement (the runtime note says neither mode is validated) was adopted.

### 12.1 Sufficiency as a final CV project — finalize unchanged

**Evidence (M):** HRF Dice 0.815 vs FIVES 0.402; no external confirmatory claim established; native resolution +25.6 pp on 98/100 paired FIVES images.

**Judgment:** the capstone is finalized unchanged, as a research study. It is not a cross-camera product.

**Why the project stands:** its contribution is a pre-registered, matched-decoder transfer study with an external replication (§11.3). That contribution is valid in either direction. An inconclusive replication and a large preprocessing sensitivity are reported findings, not defects of the study.

**What the gap does show:** an engineering limitation of the deliverable's off-HRF default. It is disclosed in the README, in report §6.5 and §9, and now at run time (§12.2). It bars any claim of robust cross-camera use; none is made.

### 12.2 The native-resolution diagnostic — no pipeline change; runtime disclosure only

**What it establishes:** on one dataset at one scale ratio (s ≈ 1.62, upsampling), the FOV-diameter rule harms this model. The effect is large, nearly universal, and also appears in the threshold-free AUC.

**What it does not establish:** a correct general rule.
- Native resolution is untested at other ratios.
- The same FOV-diameter rule applied to a DRIVE-sized image (FOV ≈ 540 px) would upsample it about 6×, and native would leave its vessels about 6× thinner than in HRF. Both are far outside the evidence.
- HRF validation cannot discriminate between rules, because HRF sits at s = 1.

**Options considered:**

| Option | Verdict | Reason |
|---|---|---|
| Change the CLI default to native | **Rejected** | It would turn FIVES into a selection set (§9 (b), (d)), and it generalizes one ratio to all |
| Require an explicit scale mode | **Rejected here; future work** | It breaks AC5's single command and adds no validated guidance. Suitable for a product-oriented successor |
| New bounded study now | **Deferred** | No acceptance criterion needs it. The binding constraint is a licence-clean, untouched external set, which is scarce (§11.9). A positive result on one more set would still not give a general rule |
| Non-behavioural runtime note | **Adopted** | `predict_vessels.py` prints a stderr note when the default rescales an image by more than 5 %. Outputs, JSON and frozen scripts are unchanged; the test suite covers the note. AC5 was re-verified: HRF 06_h Dice 0.884916369 |
| Finalize with no change at all | Rejected | A user who skips the README would silently run a default with a known poor external result |

**Future-work protocol (recorded, not authorized):**
- **Rule selection:** choose the scale rule on development data. FIVES may serve as development data, labelled as exposed.
- **Pre-registration:** register the rule, the paired comparison (native vs FOV-diameter vs the new rule), the primary metric (Dice, with a sign count) and the stopping rule.
- **Test:** test once, with no retraining, on untouched, licence-checked sets covering both upsampling and downsampling regimes. Expected cost: about 10–20 GPU-min of inference; the data search dominates.
- **Stopping:** stop if no licence-clean set exists. Never report FIVES as independent for the revised rule.

### 12.3 Release decisions

| Item | Decision |
|---|---|
| **Positioning and name** | The public repository name is `retinal-vessel-segmentation-solar-transfer`. The README and report titles are already accurate. The local folder name ("…Diagnostic_System") is not published and is left as is: renaming it would only break the solar repository's pointers. `docs/archive/README.md` marks the archived pre-selection blueprint as rejected clinical scope |
| **Code licence** | MIT (`LICENSE`). It covers code and documentation only |
| **Deliverable weights** | CC BY-NC 4.0, as a research artifact. They carry HRF attribution and the torchvision ImageNet-initialization provenance; no commercial right is asserted. Distributed as a release asset of the published repository, together with the sha256 values from `artifacts.json` |
| **Audit tier** | Not distributed publicly. The SOL weights derive from checkpoints trained on MAGFiLO (CC BY-NC 4.0) under Kaggle competition terms, which have not been archived. Available on request for verification. Any later release would be CC BY-NC at most, never MIT |
| **Security** | Release gates passed (session 5): full-history secret scan clean; weights are sha256-verified before `torch.load(weights_only=True)`. Only the solar repository's root commit holds a credential: it must never be pushed unchanged, and the owner should revoke the token |
| **Provenance** | 418/418 hashes matched; 20/20 tests pass |
| **Cleanup** | None needed for release. Deleting the duplicated solar-repository data and `D:/ext_repos_tmp` is optional housekeeping that needs owner approval; it does not block release |

**Owner authorizations still required:**
1. Create the remote repository and push.
2. Publish the deliverable weights.
3. Optional deletions.

### 12.4 Weight redistribution — resolution (session 6; supersedes the weight and audit rows of §12.3)

**Trigger.** The owner observed that labelling the deliverable weights CC BY-NC 4.0 does not by itself establish a right to redistribute weights initialized from torchvision's ImageNet DenseNet121 checkpoint. **Accepted.**

**Sources.** The fetch layer refused every licence page this session, so the evidence comes from:
- web search reproducing the torchvision README and docs, and the ImageNet Terms of Access;
- torchvision 0.21.0's installed `LICENSE`;
- the HRF and MAGFiLO licences as verified in the selection research.

The Kaggle competition rules could not be retrieved.

**Evidence: four chains of rights, kept separate.**
1. **Code.** The repository code is owner-authored and MIT. No torchvision code is vendored; the key-remapping loader in `src/` is the author's own.
2. **Pretrained weights.** torchvision's BSD-3-Clause licence covers its code. For pretrained models it says they "may have their own licenses or terms and conditions derived from the dataset used for training. It is your responsibility to determine whether you have permission to use the models for your use case." No licence for `densenet121-a639ec97.pth` was found.
3. **Datasets.**
   - **ImageNet:** non-commercial research and educational use only; sharing only with associates who accept the terms. This is a contract with database recipients, and it says nothing about models.
   - **HRF:** CC BY 4.0, so attribution is required.
   - **MAGFiLO:** CC BY-NC 4.0, plus Kaggle competition rules that have not been verified.
   - **FIVES:** used for evaluation only; nothing was trained on it.
4. **Fine-tuned weights.** A licensor can license only rights it holds. Whether trained parameters derive legally from an initialization or from training data is unsettled, and uncertainty is not permission. Fine-tuning does not reliably erase that provenance. On-request delivery is still distribution.

**Provenance (M).** All 21 weight files trace back to the torchvision checkpoint:
- the 8 IN run weights (3 deliverable, 5 audit), directly through `pilot_hrf.py`;
- the 5 solar checkpoints, through source `b15f274:scripts/train_densenet.py`;
- the 8 SOL run weights, through the solar checkpoints.

**Critic.** One independent critic round, read-only (`data/interim/capstone_pilot/critic_a5b_{brief,out}.md`). It concurred on chains 1–4, on rejecting the "CC BY-NC" label, on on-request delivery counting as distribution, and on the audit-tier block. It recommended no distribution of any tier until there is written clearance or a counsel opinion. **Modified** for the deliverable tier only:
- Clearance is not practically obtainable. torchvision delegates the question to users, ImageNet issues no clearances for models, and counsel is out of proportion for a course capstone. "Pending clearance" would therefore mean never, even for examiners.
- The residual risk is a legal-liability choice that only the owner can accept. It is offered as an explicit, narrow authorization, not adopted by default.

**Policy.**

| Asset | Decision |
|---|---|
| Code, records, reports, hashes | Public under MIT once the push is authorized. Not affected by the weight question |
| Deliverable `IN_b12_r{0,1,2}` | **No public release.** Private sharing only with named academic evaluators, under written terms: non-commercial evaluation, no onward redistribution, the provenance notice (README Licences). Allowed only if the owner explicitly accepts the residual risk. **Lead recommendation: accept, for evaluators only.** The scope matches the most restrictive plausible upstream term, ImageNet's non-commercial research and education, and its sharing pattern (recipients bound to the terms). It serves the capstone's real need (examiners running the CLI) at minimal exposure |
| Audit `IN_w16_*` (5) | Not distributed. As a partial set they serve no verification purpose: `analyze` needs all 21 files, and every table regenerates from the records |
| Audit `SOL_*` (8) and solar checkpoints (5) | **Not distributed.** On top of the ImageNet question they carry CC BY-NC data and unverified Kaggle rules. Revisited only if the owner archives the exact competition rules and they permit sharing checkpoints |
| Public weight release (any tier) | Not recommended. Reconsidered only if torchvision publishes an explicit licence for these weights, or a counsel opinion supports a release |

**Wording.** "Licensed CC BY-NC 4.0" is withdrawn everywhere. The README and the report (§10) now state the four chains and the policy. No run, record, verdict or acceptance criterion changes.

### 12.5 Initialization evidence and the final weight policy (session 6, after the owner's clarification; supersedes §12.4's policy table)

**Trigger.** The owner stated that they trained the solar checkpoints themselves (Antigravity), deleted earlier models and copied none. They asked for the actual initialization to be established, separating historical code defaults from what produced the retained checkpoints. They also asked for explicit restrictions to be separated from unresolved uncertainty.

**Correction.** §12.4 based the solar lineage on the committed training script (source `b15f274`). That commit postdates training, so it shows a code default, not the run itself. The evidence below replaces it.

**Evidence (M).** Read-only. Script `scripts/capstone/init_forensics.py`, output `reports/release/init_forensics.json`. Solar sha256 values were identical before and after.

| Group | Runtime evidence | Encoder conv correlation with `a639ec97` (120 layers) | Status |
|---|---|---|---|
| Solar checkpoints (5) | Embedded config `"encoder_weights": "imagenet"`; the ImageNet cache file was created 2026-11-10, and the checkpoints were written 2026-11-22 | Median 0.81–0.83, minimum 0.71, conv0 0.983 | **Established** |
| IN runs (8) | `pilot_hrf.py` aborts unless the ImageNet weights load | 0.99–1.00 | **Established** |
| SOL runs (8) | The encoder is loaded strictly from the solar checkpoints | 0.79–0.82 | **Established**, through the solar checkpoints |

**Control:** a random timm initialization correlates with `a639ec97` at 0.001.

**What the evidence does not show.** No original training log survives. The evidence establishes the torchvision ImageNet parameter lineage, not how the file was acquired. Initialization from a mirror of the checkpoint, or from an earlier owner model that itself started from it, would leave the lineage unchanged.

The owner's account and this evidence agree: the owner trained the checkpoints, starting from ImageNet weights.

**Explicit restrictions vs uncertainty.**
- **No explicit prohibition on redistributing models was found for any group.**
- **Explicit conditions:**
  - HRF CC BY 4.0: attribution (IN and SOL);
  - MAGFiLO CC BY-NC 4.0: attribution and non-commercial use, at dataset level (solar and SOL).
- **Unresolved:**
  - torchvision grants no licence for its weights;
  - whether ImageNet's database terms reach trained weights;
  - whether trained weights are "adapted material" of their data;
  - the Kaggle competition rules (unverified). These are the only potential explicit restriction still unchecked.

**Critic.** One independent critic round (`data/interim/capstone_pilot/critic_a5c_{brief,out}.md`):
- **Lineage:** "established to a strong forensic, practical standard", with the narrower wording adopted above.
- **Restriction table:** concurred.
- **Deliverable:** recommended the public non-commercial release.
- **Solar/SOL:** it would share them privately before checking the Kaggle rules. **Rejected.** That would still be distribution, ahead of the one potential explicit restriction left unchecked, and evaluators do not need these files.

**Policy (final).**

| Asset | Decision |
|---|---|
| Code, records, hashes | Public under MIT on push |
| **Deliverable `IN_b12_r{0,1,2}`** | **Public release asset, for non-commercial research and educational use, under the weights notice (README Licences).** No explicit prohibition applies; the use scope honours the narrowest plausible upstream term; the release enables independent use of the CLI. The owner knowingly bears the residual uncertainty, and a removal contact is given. This replaces §12.4's evaluator-only rule, which treated unresolved uncertainty as if it were a restriction |
| IN w16 (5) | Not released. Same terms would apply, but they have no standalone use |
| SOL (8), solar checkpoints (5) | Not distributed until the owner archives the exact Kaggle competition rules. If the rules permit, release only for non-commercial use, with MAGFiLO attribution and the same notice |

No run, record, verdict or acceptance criterion changes.
