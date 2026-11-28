# Retinal vessel segmentation with solar-filament transfer: a pre-registered study

**Status:** FINAL, 2026-11-28 (session 4). The critic round is resolved (§13). FIVES details are in `FIVES_REPORT.md`. Commit hashes cited here refer to the source repository; `PROVENANCE.md` maps them.
**Labels:** **M** = measured, from the run records; **H** = hypothesis, not tested.
**Sources:** DR-001 (`docs/CAPSTONE_DECISION_RECORD.md`), `C1_C2_SPEC.md`, `STAGE1_REPORT.md`, `C1_C2_REPORT.md`, `c1c2_tables.md`, `FIVES_SPEC.md`, `deliverable_hrf.json`, `demo/06_h.json`; paths relative to `reports/research/capstone_pilot/` unless stated.

## Abstract

We asked whether a DenseNet121 encoder pretrained for solar H-α filament segmentation (SOL) can replace an ImageNet encoder (IN) for native-resolution retinal vessel segmentation, comparing the two at three training-label budgets on HRF under a matched-decoder, paired-replicate protocol with one shared training recipe. The protocol was pre-registered for the 1/16-window and 12-image budgets and for the external test; the 1-image budget was a pilot whose pre-registration has no commit evidence. On HRF (M), SOL was HARMFUL with a 1/16-image labelled window (Δ Dice −6.22 pp, 0/5 replicates positive), NOT SUPPORTED with one image (+0.17 pp, no non-inferiority margin pre-registered), and NOT SUPPORTED but NON-INFERIOR (δ = 1 pp) with 12 images (+0.02 pp). The deliverable, a 3-replicate IN ensemble with flip4 test-time augmentation chosen by a pre-registered validation rule, passed AC2 on HRF 06–15 with mean per-image Dice 0.8149 and full-FOV AUC 0.9847 (M). On the independent FIVES test set (M), none of the four pre-registered external claims was confirmed: AP w16 and AP b12 NOT CONFIRMED, Dice harm w16 NOT REPLICATED, Dice NI b12 NOT SHOWN, with all Holm-adjusted p ≥ 0.29. Between-replicate variance there was an order of magnitude larger than on HRF, so the external test is inconclusive. Without retraining, the deliverable reached Dice 0.402 [0.366, 0.440] and full-FOV AUC 0.874 [0.859, 0.887] on the 200 FIVES test images. A diagnostic analysis (§6.5) shows that this external result is strongly sensitive to the pre-registered scale normalization; by protocol it changes no choice. Under this shared recipe, no benefit from the solar-filament source was shown at any tested budget; it was harmful at the smallest budget on HRF, and that harm was not replicated externally. The system is a research segmentation model, not a diagnostic device.

## 1. Question

DR-001 §1: *"How much annotation does native-resolution retinal vessel segmentation need, and does pretraining on a different curvilinear domain (solar filaments) reduce it?"*

Operationally (`C1_C2_SPEC.md` §1): at each training-label budget, does SOL beat IN on HRF test Dice, with an identical random decoder and one recipe? The study also delivers a model (AC2) and an external test (AC4).

## 2. Contribution and its scope

- **Contribution.** A transfer study in which one matched-decoder, paired-seed protocol compares IN with SOL at each label budget (DR-001 §4). It was pre-registered for the 1/16-window and 12-image budgets and for the external replication on FIVES; the 1-image budget was an exploratory pilot whose pre-registration has no commit evidence (§5).
- **Novel element.** The source domain: a real, non-medical curvilinear domain (solar filaments). We found no prior work using solar filaments as a pretraining source (DR-001 §7 fact-check; absence cannot be proven).
- **Not claimed as novel.** Label-efficient vessel segmentation (ESRVS, YoloCurvSeg, Lahiri 2018) and synthetic or fractal curvilinear pretraining (FreeCOS, YoloCurvSeg) already exist; the training-label curve is context, not the claim.
- **Scope.** Claims hold under one shared recipe (one learning rate, normalisation and schedule) and one sampling recipe, in which solar fold, seeds and training image vary together as one replicate effect (DR-001 §7 items 3–4). No state-of-the-art claim; no clinical claim.

## 3. Data and splits

| Set | Use | Content |
|---|---|---|
| HRF pool | Training | 01–04 × {dr, g, h}: 12 images at native resolution (2336 × 3504), manual vessel and FOV masks |
| HRF validation | Threshold selection and training curves only | 05 × {dr, g, h}: 3 images, 20.7 Mpx of FOV labels (M) |
| HRF test | Scored once per run, after training | 06–15 × {dr, g, h}: 30 images |
| FIVES test | External test (AC4) and confirmatory contrasts | 200 images at 2048 × 2048, 50 per category (AMD, DR, glaucoma, normal); contrasts on a seeded subset S of 25 per category (100) |
| FIVES train | FOV-rule sanity check only, on images, never labels | 600 images |

HRF test labels were also used once for AC2; FIVES never informs a choice (DR-001 §9).

## 4. Methods

**Model.** A U-Net with a timm DenseNet121 encoder (`src/models/segmenter.py`), one input channel (green), one output channel.
- **IN:** the ImageNet DenseNet121 checkpoint from the local cache (`densenet121-a639ec97.pth`, sha256 `a639ec97…`), first convolution averaged to one channel.
- **SOL:** the encoder of `models/best_model_densenet_fold{r}.pth`, the owner's solar-filament checkpoints, read-only.
- **Matched decoder:** decoder and head are built from `torch.manual_seed(10000 + r)` in both arms of replicate r, so their initialisation hashes are identical within each pair (verified by `analyze`). The Stage 1 SOLF arm (full solar checkpoint) was dropped after Stage 1 (`STAGE1_REPORT.md` M4).

**Shared recipe** (`C1_C2_SPEC.md` §5): 512² crops, batch 8; BCE + soft Dice (1:1); AdamW, lr 3e-4, wd 1e-4; 5% linear warm-up, cosine decay to 1e-6; AMP; rot90, flip, contrast 0.9–1.1, brightness ±10; green-channel CLAHE, (x/255 − 0.5)/0.5. No epoch selection.

**Budgets and replicates.**

| Budget | Training labels (FOV) | Updates | Replicates | Draws |
|---|---|---|---|---|
| w16 (C1) | one 584 × 876 window, 0.48–0.51 Mpx (M) | 800 | 5 | one pool image per replicate, without replacement; seeded window position with FOV ≥ 0.90 |
| b1 (Stage 1) | one image, ≈ 6.9 Mpx | 800 | 5 | one image per replicate, drawn **with** replacement (4 distinct images) |
| b12 (C2) | 12 images, 82.97 Mpx (M) | 1600 | 3 | all pool images; replicates differ in seeds and solar fold |

Seeds: decoder 10000 + r; crop and augmentation plan 20000 + r; solar fold r. All 20.7 Mpx of validation labels are available at every budget.

**Threshold selection.** C1/C2: grid 0.05–0.95, step 0.025 (37 values); per run, the first argmax of mean validation Dice. Stage 1 used a coarser grid, 0.20–0.90 in steps of 0.05 (`pilot_hrf.py:40`). The deliverable's threshold was re-selected on validation 05 with the C1/C2 grid: 0.600 (validation Dice 0.8125, M).

**Inference.** Sliding window with Hann blending (`src/inference/predictor.py`) at native HRF resolution; no test-time augmentation for C1/C2 runs; flip4 for the deliverable.

**Metrics.** Inside the FOV: Dice at the validation-selected threshold (primary); AP and AUC on one fixed 400k-pixel FOV subsample, identical across runs (paired); clDice; Dice at a fixed t = 0.5 (label-free). AC2 uses full-FOV AUC over all FOV pixels. Dice at each run's oracle test threshold is stored as diagnostic only.

**Statistics and decision rules** (`C1_C2_SPEC.md` §6, A1, A2). Δ = SOL − IN in pp, paired by replicate and test image, with two 95% CIs: a crossed bootstrap over replicates × images (10,000 draws) and a replicate t-interval. Sign criterion: ≥ ⌈0.8 n⌉ positive replicates (4/5; 3/3).

| Role | Rule |
|---|---|
| Primary: test Dice | SUPPORTED iff Δ ≥ +1.0 pp, both CI lows > 0, and the sign criterion holds; HARMFUL iff both CI highs < 0; otherwise NOT SUPPORTED |
| NI reading (w16, b12 only) | NON-INFERIOR iff both CI lows > −1.0 pp; otherwise "non-inferiority not shown". No equivalence claim; NI stated per budget |
| Secondary: AP | CONSISTENT iff both CI lows > 0 and the sign criterion holds; test-informed on HRF, confirmatory only on FIVES |
| Multiplicity | "Solar helps at some budget" only if it survives Holm across {w16, b1, b12} (two-sided replicate-t p, α = 0.05) |

The deliverable-arm rule (`C1_C2_SPEC.md` §8) and the AC2 aggregation (A2 L4) were also fixed before C2 ran (§6.2).

**FIVES protocol** (`FIVES_SPEC.md`, frozen before any FIVES prediction).
1. FOV: largest 8-connected component of max(R, G, B) > 15, holes filled (checked on training images only: PASS).
2. Green channel rescaled by s = 3263 / D (D = FOV bounding-box width; 3263 px = median HRF pool FOV diameter; s ≈ 1.62, M), then CLAHE.
3. HRF pipeline; probability map resized back to 2048²; scored inside the FOV against labels binarised at > 127.
4. Thresholds only from HRF validation.
5. Confirmatory family (A3) on subset S: {AP w16, AP b12, Dice-harm w16, Dice-NI b12}; confirmed only if the rule holds and Holm-adjusted p ≤ 0.05.
6. AC4: the deliverable on all 200 images, with image-bootstrap CIs and no pass mark.

## 5. Pre-registration and governance

Commit times are git author times (+0300); run times come from the records and handoffs (converted from Z).

| Time (+0300) | Event | Commit |
|---|---|---|
| 11-27 18:21 | Stage 1 (b1) runs launched (15:21:22Z) | — |
| 11-27 21:35:57 | Stage 1 records, `STAGE1_REPORT.md`, DR-001 §1–§7, decision memo | `dcb8028` |
| 11-27 21:58:08 | `C1_C2_SPEC.md`, Amendment A1, Stage 1 M2 rewording, `pilot_hrf.py` (`script_sha` `778916060bc49ad8`) | `68e1e94` |
| 11-27 21:58:16 | C1/C2 batch started (18:58:16Z) | — |
| 11-27 21:59:58 | `FIVES_SPEC.md`, before the archive was extracted or viewed | `3e883db` |
| 11-27 22:24:16 | Amendment A2, after C1 replicates 0–1 finished, before any C2 run, before `analyze`, before any FIVES data was viewed | `2fe0e55` |
| 11-27 22:34 / 22:41 | `eval_external.py`; AC5 CLI | `dced148`, `f6d4869` |
| 11-28 00:38:38 | C1/C2 batch ended, `exit=0` (21:38:38Z) | — |
| 11-28 00:54:18 | C1/C2 results, deliverable (AC2), FIVES check and bench, Amendment A3 | `9ceaa79` |
| 11-28 01:59 | First FIVES per-image record written (file time of `fives/1_A.json`; the run log prints no start time). The run was owner-approved and the solar sha256 was recorded beforehand | — |
| 11-28 02:06:32 | DR-001 Amendment A4, during the FIVES run, before any FIVES result was viewed | `df0121b` |
| 11-28 | DR-001 §11.8 record audit (width-recall deviation, rule-based demo) | `1733ecc` |
| 11-28 | `fives-run` halted at `122_G` on the label-format guard (121/200); FIVES_SPEC A4 committed, then the run resumed write-once | `5af3efc` |

**What the timeline shows.**
- The C1/C2 rules and the deliverable-selection rule were committed 8 s before the batch started.
- The FIVES protocol was committed before any FIVES data was viewed. A3 was committed after the HRF results and before the first FIVES test prediction.
- **Stage 1's rule is not evidenced by git.** No commit predates the Stage 1 results; their pre-result status rests on `STAGE1_REPORT.md` and the decision memo.

**Governance.** `analyze` aborts on any pairing mismatch; deliverable and FIVES outputs are write-once; DR-001 (§7), the C1/C2 report (§11) and A4 (§11.7) each had one AI-assisted read-only critic round. Every run record carries the sha256 of its script's bytes: `check_provenance.py` matched 54/54 recorded hashes at commit `524a7f9` and 134/134 when this draft was written, with FIVES records still accumulating (M). Stage 1 records predate the `script_sha` field and carry only initialisation and plan hashes.

## 6. Results

### 6.1 HRF transfer (M)

Verbatim from `C1_C2_REPORT.md` §3:

| Budget | IN Dice | SOL Dice | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Reps > 0 | **Primary verdict** | **NI reading** | NI one-sided p (t)¹ |
|---|---|---|---|---|---|---|---|---|---|
| w16 (C1) | 0.7632 | 0.7010 | **−6.22** | [−9.21, −3.42] | [−10.72, −1.73] | 0/5 | **HARMFUL** | **NOT SHOWN** | 0.98 |
| b1 (Stage 1) | 0.7929 | 0.7945 | +0.17 | [−0.27, +0.53] | [−0.29, +0.62] | 3/5 | NOT SUPPORTED | not pre-registered (estimate only) | — |
| b12 (C2) | 0.8113 | 0.8115 | **+0.02** | [−0.16, +0.21] | [−0.19, +0.23] | 2/3 | **NOT SUPPORTED** | **NON-INFERIOR** | 0.0012 |

| Budget | Δ AP (pp) | CI95 crossed bootstrap | CI95 replicate t | Reps > 0 | **AP verdict** |
|---|---|---|---|---|---|
| w16 (C1) | −4.11 | [−6.51, −1.96] | [−7.60, −0.61] | 0/5 | **NOT CONSISTENT (test-informed on HRF; confirmatory only on FIVES)** |
| b12 (C2) | +0.24 | [+0.05, +0.47] | [−0.24, +0.73] | 3/3 | **NOT CONSISTENT (test-informed on HRF; confirmatory only on FIVES)** |

¹ DR-001 A2 item 3(v): the p-value form of the t-CI NI rule (H0: Δ ≤ −1 pp). The rule remains the CI rule. `c1c2_tables.md` also prints this p for b1 (0.00104). The generator computes it mechanically for every budget; for b1 it carries no claim, because no margin was pre-registered (A2 items 3(iii)–(iv)).

**Reading (M).**
- **w16:** HARMFUL; non-inferiority not shown (the interval excludes the margin entirely). The deficit persists at t = 0.5 (−5.80 pp) and at the diagnostic oracle threshold (−5.82 pp): not a threshold artefact.
- **b1:** NOT SUPPORTED; no NI claim (no margin pre-registered).
- **b12:** NOT SUPPORTED and NON-INFERIOR at δ = 1 pp, with n = 3: the bootstrap has 3 replicate clusters, and the tightly clustered per-replicate Δ (+0.04, +0.10, −0.07 pp) weakly estimate between-replicate variance.
- **Holm** across {w16, b1, b12}: adjusted p = 0.055, 0.73, 0.73. No "helps" or family-wise "changes Dice at some budget" statement survives; HARMFUL and NON-INFERIOR are per-budget verdicts.
- **Budget pattern** (harm at 0.5 Mpx, no benefit at 6.9 Mpx, NI at 83 Mpx) is descriptive: no budget × arm interaction was tested.

**Hypothesis (H, untested).** Features specialised for solar filaments transfer worse than ImageNet's when the decoder must be learned from about 0.5 Mpx of labels.

![Training-label curve](figures/fig1_training_label_curve.png)

**Figure 1. Training-label curve under this protocol (M; descriptive, not a causal dose–response).** Mean HRF test Dice (left, at each run's validation-selected threshold) and test AP (right) against training labels (FOV Mpx, log scale); faint points are replicates. Confounds along the x-axis: update counts differ (800 / 800 / 1600); thresholded Dice uses the same 20.7 Mpx of validation labels at every budget, so it is not a function of training labels alone (AP uses none); b1 (Stage 1) used a coarser threshold grid and training images drawn with replacement; replicate counts differ (5 / 5 / 3).

![Delta by budget](figures/fig2_delta_by_budget.png)

**Figure 2. SOL − IN by budget, pp (M), with crossed-bootstrap (thick) and replicate-t (thin) 95% CIs.** The dashed −1 pp NI margin applies to w16 and b12 only; b1 had none, and its intervals are estimates. HRF AP is test-informed (it was chosen from Stage 1's test set); b1 AP was exploratory. Budgets also differ in update counts. Each budget is its own test; no interaction was tested. Bottom row: FIVES (subset S, 100 images, no TTA), on y-scales different from HRF's. None of the four FIVES claims is confirmed (§6.3).

### 6.2 Deliverable and AC2 (M)

Arm selection (`C1_C2_SPEC.md` §8): the C2 arm with the higher mean final validation Dice, a difference below 0.1 pp being a tie that goes to IN. IN 0.8101 vs SOL 0.8103 is a tie, so **the deliverable is IN**: IN b12 r0–r2, flip4, threshold 0.600. AC2 primary aggregation is the mean of per-image values; if pooled disagreed, AC2 would read AGGREGATION-DEPENDENT. Scored once (`deliverable_hrf.json`, `eval_sha` `b917176997fc8dac`):

| Aggregation (A2 L4) | Dice | Full-FOV AUC | AC2 (Dice ≥ 0.80 and AUC ≥ 0.975) |
|---|---|---|---|
| **Primary:** mean of per-image values | **0.8149** | **0.9847** | **PASS** |
| Pooled over all FOV pixels | 0.8199 | 0.9847 | PASS |

- **AC2: PASS**; both aggregations agree.
- Secondary readouts (per-image means): AP 0.9058, clDice 0.8246.
- Cost: 552 s for 3 validation + 30 test images, peak 2.0 GB.
- Context, not a claim: LWNet reports 0.8103 / 0.9825 on the same 30 images, but its aggregation and resolution conventions are unverified, so the comparison is approximate. No state-of-the-art claim is made.

### 6.3 FIVES confirmatory family

Subset S (100 images), Δ = SOL − IN, each run at its own HRF-validation threshold, Holm across the four claims (`FIVES_SPEC.md` §8).

| Claim | Rule | Δ pp [CI boot; CI t], reps > 0 | Verdict | p raw → Holm | Confirmed family-wise |
|---|---|---|---|---|---|
| AP w16 | CONFIRMED iff Δ > 0, both CI lows > 0, ≥ 4/5 positive | −4.67 [−11.94, +1.84; −15.57, +6.24], 2/5 | **NOT CONFIRMED** | 0.30 → 0.60 | no |
| AP b12 | same, ≥ 3/3 positive | +8.12 [+4.61, +12.21; −1.84, +18.09], 3/3 | **NOT CONFIRMED** | 0.073 → 0.29 | no |
| Dice-harm w16 | HARM REPLICATED iff both CI highs < 0; two-sided p | −3.88 [−10.12, +2.47; −13.81, +6.05], 2/5 | **NOT REPLICATED** | 0.34 → 0.60 | no |
| Dice-NI b12 | NON-INFERIOR iff both CI lows > −1.0 pp; one-sided p, H0: Δ ≤ −1 pp | +6.62 [+0.19, +14.06; −11.43, +24.66], 2/3 | **NOT SHOWN** | 0.11 → 0.32 | no |

**Reading (M).** None of the four external claims is confirmed.
- **w16:** the HRF harm is not replicated. Its point estimate is negative, but both intervals include 0.
- **b12:** non-inferiority is not shown. The point estimates favour SOL (+6.62 pp Dice; +8.12 pp AP, with 3/3 replicates positive and the crossed-bootstrap interval above 0), but the replicate-t intervals (df = 2) are very wide. No external benefit is claimed.
- **Variance.** Per-replicate Δ Dice at b12 is −0.06 to +14.35 pp on FIVES, against −0.07 to +0.10 pp on HRF. The external test is therefore **inconclusive**: it neither replicates nor contradicts the HRF verdicts.
- **Regime.** These contrasts ran under the FOV-diameter rescaling that the diagnostic (§6.5) found degrading for the deliverable. Its effect on individual IN/SOL runs, or on their Δ, was not tested.
- **Exploratory, no decision:** Dice at t = 0.5 gives w16 −2.73 pp and b12 +7.33 pp, with wide intervals (`fives_tables.md`).

External transfer statements cite only this table.

### 6.4 AC4: external test of the deliverable

| Group | n | Dice | Full-FOV AUC | AP | clDice |
|---|---|---|---|---|---|
| **Overall** | 200 | **0.4023 [0.3655, 0.4395]** | **0.8737 [0.8593, 0.8874]** | 0.6548 [0.6179, 0.6906] | 0.4188 [0.3834, 0.4546] |
| AMD | 50 | 0.4963 [0.4191, 0.5691] | 0.9201 [0.9000, 0.9385] | 0.7736 [0.7144, 0.8251] | 0.5239 [0.4520, 0.5957] |
| Diabetic retinopathy | 50 | 0.2773 [0.2152, 0.3419] | 0.8507 [0.8267, 0.8736] | 0.5840 [0.5169, 0.6486] | 0.3052 [0.2420, 0.3710] |
| Glaucoma | 50 | 0.3044 [0.2305, 0.3802] | 0.8118 [0.7757, 0.8464] | 0.4967 [0.4096, 0.5838] | 0.3227 [0.2504, 0.3952] |
| Normal | 50 | 0.5314 [0.4746, 0.5846] | 0.9121 [0.8928, 0.9290] | 0.7646 [0.7193, 0.8028] | 0.5233 [0.4685, 0.5748] |

**AC4 is met:** the deliverable was tested once on all 200 images, with no retraining, at the pre-registered preprocessing and threshold. Performance falls sharply from HRF (Dice 0.8149, AUC 0.9847). Normal and AMD images score best; DR and glaucoma worst. At a fixed t = 0.5 the mean Dice is 0.4395 (exploratory), so the 0.600 threshold is not the main cause.

![AC4 by category](figures/fig3_ac4_by_category.png)

**Figure 3. AC4 (M): deliverable Dice and full-FOV AUC on the FIVES test set, overall and per category, with image-bootstrap 95% CIs.** There is no pass mark: the model was not trained on FIVES, and the FIVES annotation style differs from HRF's. **These numbers are not evidence for or against transfer**: the deliverable is one arm (IN) with no comparator (DR-001 §9 item 2).

### 6.5 Native-resolution diagnostic — DIAGNOSTIC ONLY

The deliverable on subset S **without** the FOV-diameter rescaling, i.e. at s = 1. It measures sensitivity to the scale rule, which CLI users meet on non-HRF images. It is never a headline number. Numbers come from `fives_tables.md` (seeded image bootstrap).

| On S (100 images), paired | Rescaled (protocol) | Native (diagnostic) | Native − rescaled | Images where native is better |
|---|---|---|---|---|
| Dice | 0.3970 | 0.6533 | +25.64 pp [+23.27, +28.04] | 98/100 |
| Full-FOV AUC | 0.8715 | 0.9523 | +8.09 pp [+7.10, +9.10] | 100/100 |
| AP | 0.6490 | 0.8351 | +18.61 pp [+16.15, +21.15] | 100/100 |

**What the diagnostic shows (M):**
- Matching the FOV diameter to HRF, which upsamples FIVES by about 1.62×, degraded the model on nearly every image. Even its threshold-free ranking got worse.
- The displayed overlays (Figure 4) show no misalignment, though they cannot exclude geometry errors dataset-wide. The visible failure is under-segmentation.
- **H:** vessel appearance does not scale with FOV diameter across these cameras.

**Consequences:**
- AC4 and the FIVES contrasts were measured in this degraded regime.
- By protocol (DR-001 §9 (b), (d)), **no choice changes**. The deliverable and the CLI's default preprocessing stay as pre-registered. Choosing between `--native` and the rescaling default would need a new, separately pre-registered, untouched test set, which is outside this capstone's scope (DR-001 §11.5).

## 7. Deliverable system

**CLI** (`scripts/capstone/predict_vessels.py`). It loads the three sha256-verified deliverable weights and writes a probability map, mask, overlay and JSON per image; with `--gt` it adds Dice, full-FOV AUC, AP and clDice, and colours TP/FP/FN. By default images are rescaled to the HRF FOV diameter (the FIVES rule); `--native` skips this.

```
python scripts/capstone/predict_vessels.py data/external/hrf/images/06_h.jpg --native \
  --gt data/external/hrf/manual/06_h.tif --fov data/external/hrf/fov/06_h_mask.tif \
  --out reports/research/capstone_pilot/demo
```

**Measured (M), HRF 06_h, RTX 4050 Laptop 6 GB:**
- 10.2 s per image (3-model ensemble, flip4), peak 2.0 GB of GPU memory.
- Dice 0.884916369, full-FOV AUC and clDice are identical to the scored deliverable record.
- AP differs in the fourth decimal (0.96132 vs 0.96140), because the CLI computes AP over all FOV pixels and the record over the 400k subsample.

![Demo](figures/fig4_demo.png)

**Figure 4. AC5 demo: CLI overlays on images chosen by rule** (DR-001 §11.5 M3: the deliverable's lower-median and minimum Dice).
- **Rows:**
  - HRF `12_g` (0.8038) and `09_dr` (0.7097), native resolution with the HRF FOV mask;
  - FIVES `115_G` (0.4393) and `136_G` (0.0002), with the default FOV-diameter rescaling.
- **Colours:** yellow = TP, red = FP, blue = FN.
- **Panels:** left, the whole image downscaled; right, a 500 × 500 native-resolution centre crop.
- **What it shows:** on FIVES the failure is under-segmentation with no misalignment. `136_G` is a very dark, low-contrast image whose label marks only a few major vessels.
- **06_h**, the best HRF test image (0.885), is used only as the exact-reproduction check above.

Measured on FIVES: 15.3 s per image (rescaled input), peak 2.0 GB. The CLI reproduced each record's Dice, clDice and full-FOV AUC exactly. AP differs slightly, because the CLI uses the full FOV and the records a 400k-pixel subsample.

**Environment that produced every result:**
- Python 3.11.17, torch 2.6.0+cu124, CUDA 12.4, timm 1.0.31;
- numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, scikit-image 0.26.0, opencv-python 5.0.0.93, pandas 3.0.6, matplotlib 3.11.2;
- GPU: NVIDIA RTX 4050 Laptop, 6 GB.

## 8. Acceptance criteria

| ID | Criterion (DR-001 §6) | Status | Evidence |
|---|---|---|---|
| AC1 | Every number regenerable from JSON records; checkpoint sha256 unchanged | **MET, with one exception** (M). HRF: integrity checks true, `summary.json` byte-exact, 16/16 weights re-hash. FIVES: 200/200 records; `fives-analyze` and `fives_tables.py` regenerate byte-identically, including the paired diagnostic. Solar sha256 unchanged before and after FIVES. Provenance 418/418. **Exception:** Stage 1 (b1) records carry no script hash; their code identity rests on commit `dcb8028`, which also holds the results | `capstone_summary.json`, `c1c2_tables.md`, `fives_tables.md`, `scripts/capstone/check_provenance.py`, `scripts/capstone/artifacts.json` |
| AC2 | Full-budget model on HRF 06–15: Dice ≥ 0.80 and full-pixel AUC ≥ 0.975 | **PASS** (0.8149 / 0.9847; pooled 0.8199 / 0.9847) | `deliverable_hrf.json` |
| AC3 | Transfer tested at ≥ 3 budgets with the pre-registered rule; verdict stated even if null | **MET, qualified**: w16 HARMFUL, b1 NOT SUPPORTED, b12 NOT SUPPORTED / NON-INFERIOR, all under the same rule. w16 and b12 have commit-evidenced pre-registration. b1 is a Stage 1 pilot: its rule predates its results according to `STAGE1_REPORT.md`, but no timestamped commit can verify that (§5) | `capstone_summary.json`, `summary.json`, `C1_C2_REPORT.md` §3 |
| AC4 | External test on a second dataset, no retraining | **MET** (reported once, no retraining, no pass mark): Dice 0.4023, AUC 0.8737 overall; the confirmatory family is inconclusive | `fives_summary.json`, `fives_tables.md`, `FIVES_REPORT.md` |
| AC5 | One command runs inference on a fundus image on the 6 GB GPU; demo overlay | **MET**: about 10 s per image on HRF and 15.3 s on FIVES, peak 2.0 GB; demo images chosen by rule; the CLI reproduces each record's Dice, clDice and full-FOV AUC exactly | `demo/*.json`, `figures/fig4_demo.png` |
| AC6 | Limitations, data licences and all deviations documented | **MET**: §9–§11, after one AI-assisted critic round with no open consequential finding (§13) | this file, `FIVES_REPORT.md` |

## 9. Limitations

**Carried from `C1_C2_REPORT.md` §10:**
- **Shared recipe.** One learning rate, normalisation and schedule for both arms; claims are scoped to it.
- **Thresholds.** They are selected on 3 validation images, so threshold noise remains. The w16 harm is robust to it.
- **Not bit-deterministic.** Runs are not bit-deterministic. C2 training time varied from 694 to 974 s under concurrent load.
- **C1 window draws.** 3 of 5 windows came from dr images. The fold–seed–image bundle is one replicate effect.
- **Validation labels.** The fixed 20.7 Mpx of validation labels dominate w16's total labels.
- **AP subsample.** The 400k-pixel subsample is spatially correlated; the CIs resample images.
- **HRF test exposure.** The HRF test set is exposed: the AP hypothesis is test-informed there. Stage 1 b1 weights were not saved, so b1 has no external test.
- **C2 has n = 3.** The replicate-t interval has df = 2 and the bootstrap has 3 clusters; a fourth replicate could widen the interval.
- **No interaction test.** The budget × arm interaction was not tested, and update counts differ between budgets.

**Added here:**
- **The 0.5–6.9 Mpx transition is unresolved:** C3 was closed (DR-001 §11.2).
- **Stage 1 differs:** coarser threshold grid, images drawn with replacement, pre-registration not commit-evidenced (§5).
- **FIVES annotation style** differs from HRF's; AC4 has no pass mark.
- **FIVES FOV check order:** the first 20 training images by index are all category A; a non-binding extra check covered D, G and N.
- **Scale rule (M, diagnostic).** Matching the FOV diameter (FIVES upsampled about 1.62×) degraded the model on FIVES: native resolution scored 25.6 pp higher Dice on 98/100 paired images. AC4 and the FIVES contrasts were measured in this degraded regime. The CLI keeps the rescaling default because FIVES may not select preprocessing; `--native` exists, and choosing between the two needs a new untouched test set.
- **External contrasts inconclusive.** Between-replicate variance on FIVES is an order of magnitude larger than on HRF. With 3–5 replicates, the external test has little power.
- **Sparse FIVES labels.** In some images only a little of the FOV is labelled as vessel: `122_G` has about 1% of its FOV labelled.
- **FIVES contrasts** use subset S (100 of 200). Dice-NI is confirmatory only for b12; any other FIVES NI reading is exploratory. One external dataset.
- **LWNet comparison approximate;** width-stratified recall not computed (§11).

**No clinical use.** This is a research vessel-segmentation model, not a diagnostic device. It has no clinical validation, and no clinical or biomarker claim is made.

## 10. Licences and data use

- **HRF:** CC BY 4.0 (Budai et al., 2013), obtained from the official FAU page. Not redistributed.
- **FIVES:** CC BY 4.0 (Jin et al., *Scientific Data*, 2022; figshare 19688169), archive md5 `789c80dd5376a82063e27fa49192bac9`. Not redistributed. Test labels are read only by `eval_external.py fives-run`; training labels are unused.
- **ImageNet DenseNet121 weights:** torchvision's release `densenet121-a639ec97.pth`, loaded into the timm encoder and used only to initialize the IN arm for training. torchvision's code is BSD-3-Clause. The weights derive from ImageNet, whose terms allow non-commercial research and educational use, which covers this capstone.
- **Solar checkpoints:** the owner's own models, used read-only. The SOL run weights derive from them; the deliverable (IN) weights do not. The solar-derived (audit-tier) weights are not distributed: the source data are CC BY-NC 4.0 under competition terms (DR-001 §12.3).
- **Code:** the 5 vendored `src/` modules are owner-authored; no AGPL-licensed or unlicensed code was copied; LWNet is cited, not used. Code licence: MIT. The deliverable weights are released for non-commercial research and educational use, under a provenance notice: they derive from the torchvision ImageNet initialization, which carries no explicit licence. The solar-derived weights are not distributed (DR-001 §12.5).

## 11. Deviations from pre-registration

| Change | Commit | Timing relative to results it could affect | Effect |
|---|---|---|---|
| Stage 1 M2 reworded: "non-inferior" → estimate | `68e1e94` | After Stage 1 results; before any C1/C2 run | Weakens a claim; no rule changed |
| A1: NI margin 1 pp; t = 0.5 readout; ⌈0.8 n⌉ sign rule; deliverable chosen on validation; AP confirmatory only on FIVES; oracle Dice diagnostic only | `68e1e94` | After Stage 1 results (which motivated AP and w16); 8 s before the C1/C2 batch | C1/C2 rules fixed before their data; HRF AP test-informed |
| A2: FIVES never selects; NI wording; AC2 aggregation | `2fe0e55` | After C1 r0–1 finished (not analysed); before any C2 run, `analyze`, AC2 scoring and FIVES data | No C1/C2 rule changed |
| A3: Dice-harm w16 and Dice-NI b12 confirmatory on FIVES; four-claim Holm family | `9ceaa79` | After HRF results (motivated by them); before any FIVES test prediction or label read | Larger Holm family |
| A4: C3 closed; FIVES unchanged; repository; completion plan | `df0121b` | During the FIVES run; no FIVES result viewed | No rule changed |
| C3 not run (trigger met); zero-shot Z not run | `df0121b` | After C1 | 0.5–6.9 Mpx transition unresolved |
| b1 has no external test (weights not saved) | `3e883db` | Before FIVES | DR-001 §4 not met for b1 |
| Recall stratified by vessel width (planned in DR-001 §4; absent from the binding C1/C2 spec) was never computed. The omission was recorded only afterwards. | `1733ecc` (DR-001 §11.8) | Found while drafting this report; not computed afterwards, because that would be post-hoc analysis on an exposed test set | A planned readout of DR-001 §4 is missing; no AC or verdict depends on it |
| FIVES label-format guard: lower bound 0.01 → 0.001 (FIVES_SPEC A4) | `5af3efc` | During `fives-run`, after it halted at `122_G` (121/200 done); after viewing one label-derived QC statistic (the guard message), before any prediction-based or performance result was viewed | Restores the protocol's all-200 image set; no scoring rule, model or threshold changed; two `eval_sha` versions in the FIVES records |
| Demo images chosen by rule (lower-median and minimum Dice), replacing the ad hoc 06_h | `1733ecc` (DR-001 §11.8) | After AC2 scoring showed 06_h is the best HRF test image | Figure 4 is representative; 06_h kept only as the exact-reproduction check |

## 12. How to reproduce

See the capstone repository's `README.md`: installation, data from official sources, weight hash verification, regeneration of every table and figure, the CLI, and the provenance check (`PROVENANCE.md`).

## 13. Critic round (workflow §3; AI-assisted, read-only)

The critic first wrote its own reading of the FIVES evidence. It matched every verdict, and it judged both the guard amendment and the decision not to change the CLI default correct. It then audited this report and `FIVES_REPORT.md` against the records. Every principal verdict, effect, CI, p-value and AC2/AC4 value matched.

| # | Finding | Rating | Resolution | Impact |
|---|---|---|---|---|
| 1 | Diagnostic number and causal phrase in the abstract (a headline) | consequential | Accept: the abstract keeps a non-numeric pointer to §6.5 | Wording |
| 2 | "Degraded every model": only the deliverable was tested natively | consequential | Accept: its effect on individual runs and on Δ is stated as untested | Wording |
| 3 | Three-budget pre-registration overstated (b1 has no commit evidence) | consequential | Modify: AC3 reported MET, qualified, with the criterion unchanged; the abstract scopes pre-registration to w16, b12 and FIVES | Status wording |
| 4 | Paired diagnostic CI and counts not machine-generated; Stage 1 has no script hash | consequential | Accept: the comparison was added to `fives_tables.py` (seeded) and its values cited; AC1 states the Stage 1 exception | Generator; status |
| 5 | "Exact reproduction" overstated: CLI AP uses the full FOV | minor | Accept | Wording |
| 6 | The overlays cannot "rule out" geometry errors dataset-wide | minor | Accept | Wording |
| 7 | The guard amendment followed one label-derived QC statistic | minor | Accept: precise timing wording | Wording |

No decision or headline number changed, so there is no second round (workflow §3.2).
