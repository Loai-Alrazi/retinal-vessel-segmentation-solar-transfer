# HRF Pilot — Stage 1 Report

**Question.** Does a solar-trained DenseNet121 encoder beat an ImageNet encoder for retinal vessel segmentation?

**Setting.** One HRF training image per replicate, native resolution.

**Date:** 2026-11-27. **Status:** Stage 1 is complete. No further training has been run.

**Sources:**
- `runs/*.json`: 15 per-run records.
- `summary.json`: the analysis whose decision rule was fixed before any result was seen.
- `stage1_diagnostics.json`: read-only re-derivation of the run setup, plus per-category, curve and compute tables.

**Scripts:**
- `scripts/research/capstone_pilot/pilot_hrf.py`, with subcommand `analyze`.
- `scripts/research/capstone_pilot/stage1_diagnostics.py`.

**Labels used below:** **M** = measured in this pilot. **H** = hypothesis, not tested.

## 1. Results (test set: HRF 06–15 × {dr, g, h}, 30 images, scored once)

**Training budget.** One image (6.9 Mpx of FOV labels).

**Recipe.**
- 800 updates, batch 8, 512² crops, BCE + Dice.
- AdamW at 3e-4 with cosine decay.
- Threshold chosen on the validation images 05 × 3.

**Mean over 5 replicates:**

| Arm | Encoder init | Decoder init | Dice | clDice | AP | AUC |
|---|---|---|---|---|---|---|
| IN | ImageNet | random (dec seed) | 0.7929 | 0.7972 | 0.8607 | 0.9591 |
| SOL | solar fold r | **same** random | 0.7945 | 0.7968 | 0.8714 | 0.9701 |
| SOLF | solar fold r | solar fold r | 0.7886 | 0.7875 | 0.8653 | 0.9766 |

### Paired contrasts against IN

Values are percentage points. Two 95% CIs are given:
- **Crossed:** bootstrap that resamples replicates × images.
- **Replicate t:** t-interval over the 5 replicate means.

| Contrast | Metric | Δ | CI95 crossed | CI95 replicate-t | Replicates > 0 | Verdict |
|---|---|---|---|---|---|---|
| **SOL − IN** | **Dice (primary)** | **+0.17** | [−0.27, +0.53] | [−0.29, +0.62] | 3/5 | **NOT SUPPORTED** (rule needs ≥ +1.0, both CIs > 0, ≥ 4/5) |
| SOL − IN | AP | +1.07 | [+0.51, +1.75] | [+0.16, +1.97] | 5/5 | consistent, exploratory |
| SOL − IN | AUC | +1.10 | [+0.33, +1.90] | [−0.11, +2.31] | 4/5 | exploratory |
| SOL − IN | clDice | −0.03 | [−0.57, +0.48] | [−0.77, +0.71] | 3/5 | no effect |
| **SOLF − IN** | **Dice** | **−0.43** | [−1.62, +0.50] | [−2.03, +1.17] | 1/5 | **NOT SUPPORTED** |
| SOLF − IN | AP | +0.45 | [−1.65, +2.06] | [−2.44, +3.35] | 4/5 | no reliable effect |
| SOLF − IN | AUC | +1.75 | [+1.04, +2.48] | [+0.65, +2.85] | 5/5 | exploratory |
| SOLF − IN | clDice | −0.97 | [−2.93, +0.41] | [−3.67, +1.73] | 2/5 | — |

The secondary metrics are not corrected for the 8 secondary contrasts. The SOL AP result does not survive a Bonferroni-adjusted replicate t-CI, and its two-sided sign test gives p = 0.0625.

### Per replicate (test Dice)

| Rep | Training image | IN | SOL | SOLF | Δ SOL | Δ SOLF | Thresholds (IN / SOL / SOLF) |
|---|---|---|---|---|---|---|---|
| 0 | 04_g | 0.7985 | 0.7955 | 0.7973 | −0.30 | −0.12 | 0.65 / 0.70 / 0.50 |
| 1 | 04_dr | 0.7978 | 0.8039 | 0.8060 | +0.61 | +0.82 | 0.25 / 0.45 / 0.25 |
| 2 | 04_g | 0.7997 | 0.8006 | 0.7992 | +0.09 | −0.05 | 0.65 / 0.65 / 0.50 |
| 3 | 01_dr | 0.7723 | 0.7767 | 0.7461 | +0.44 | −2.62 | **0.20** / 0.40 / **0.20** |
| 4 | 01_h | 0.7961 | 0.7959 | 0.7944 | −0.02 | −0.17 | 0.85 / 0.80 / 0.70 |

Bold thresholds sit at the lower edge of the search grid.

### Secondary diagnostics (M)

**Per category, Δ Dice in pp:**
- SOL − IN: dr −0.47, g +0.14, h +0.83.
- SOLF − IN: dr −1.38, g −0.37, h +0.46.

**Image-level agreement:**
- SOL improves AP on 132 of 150 image × replicate pairs, and Dice on 96 of 150.
- Per pair, ΔAP and ΔDice correlate at r = 0.71.

**Validation curves (best-threshold val Dice, mean of 5 replicates):**

| Arm | 200 | 400 | 600 | 800 updates |
|---|---|---|---|---|
| IN | 0.798 | 0.802 | 0.805 | 0.805 |
| SOL | 0.792 | 0.799 | 0.803 | 0.805 |
| SOLF | 0.792 | 0.799 | 0.800 | 0.801 |

Solar init does not converge faster. The arms meet by 800 updates.

**Spread across replicates (SD of Δ Dice):** SOL 0.37 pp; SOLF 1.29 pp.

### Compute (M)

| Item | Value |
|---|---|
| Total GPU time | 1.82 GPU-h, against an estimate of 1.7 |
| Training | 1.51 h |
| Evaluation | 0.31 h |
| Median run | 6.4 min |
| Peak memory | 4.54 GB |
| Non-finite logged losses | none |

Replicate 4 ran about 1.7× slower in all three arms, most likely because of external GPU load. This affects timing only.

## 2. Validity assessment

| Check | Result |
|---|---|
| Completion | 15/15 records, process exit 0, no non-finite losses, all 30 test images in every run |
| Code provenance | Launched 15:21:22Z. Later edits touched only `analyze`, two record-only hash fields and the CLI, so the training/evaluation code that ran is identical to the current file. This is why the records lack `plan_hash_full` and `script_sha`. |
| Initialization (recomputed from on-disk checkpoints and code) | Encoder and decoder hashes match in 15/15 runs. SOL and IN have the identical decoder in 5/5 replicates. The SOLF decoder differs, by design. SOL and SOLF share the fold-r encoder. The IN encoder is constant (ImageNet cache sha256 `a639ec97…`, matching its torchvision name). The 5 solar encoders and 5 decoders are all distinct. |
| Seeds and data | Crop-plan hash recomputed equals the recorded hash, and it is identical across arms in every replicate. The same training image is used across arms. Seeds: dec 10000+r, data 20000+r, subset 30000+r. |
| Split | Training pool 01–04, validation 05 (threshold and curves only), test 06–15 scored once. No epoch selection, and no tuning on the test set. |
| Evaluation | Same threshold grid and selection rule for every arm. AUC/AP use the identical 400k-pixel FOV subsample in every run (paired). |
| Preservation | The 5 solar checkpoints are unchanged (sha256 `6c1fe730…`, `a9e73f79…`, `2882b52b…`, `91ac4608…`, `c2b55344…`). No project file was modified. |

**Threats.** None of these bias SOL vs IN, but they limit what the pilot can show:
1. **No trained weights or probability maps were saved** (by design, records only). Re-thresholding, width-stratified analysis and cross-dataset tests are impossible without retraining.
2. **Threshold grid edge.** 0.20 was hit in 2 of 15 runs (IN r3, SOLF r3). Replicate 3 alone drives SOLF's deficit.
3. **Training images were sampled with replacement across replicates.** Replicates 0 and 2 both used 04_g, so only 4 distinct training images were seen. Variance across training images is undersampled.
4. **Weak validation curves.** Validation uses only 3 images, so the curves are coarse (SD ≈ 1 pp).
5. **Runs are not bit-deterministic.** cuDNN was set to deterministic, but AMP and the upsampling backward pass are still nondeterministic. This applies equally to both arms, and the replicate SD captures it.
6. **One shared learning rate.** A different learning rate could favour the solar encoder; this was not tested. Δ is not borderline (its CI excludes +1 pp), so the planned LR check was not triggered.
7. **The AMP first-step skip** triggers PyTorch's scheduler-order warning, a one-step learning-rate offset. It is negligible and the same in every arm.

## 3. Findings

### Measured (M)

**M1. No meaningful Dice gain from the solar encoder at a one-image budget, under the shared recipe.** Both arms used one learning rate, schedule and normalization. The CI upper bound of +0.53/+0.62 pp excludes the pre-registered +1 pp effect **for this sampling recipe**: 5 replicates over 4 distinct training images, with solar fold, seed and image varying together. Recipes tuned separately for each initialization were not tested. This scope was tightened after the DR-001 critic review.

**M2. Solar init shows no Dice loss larger than about 0.3 pp.** The 95% CI lower bounds are −0.27 pp (crossed) and −0.29 pp (replicate t).
*Amended 2026-11-27 (DR-001 A1 #3):* this sentence first read "non-inferior". No non-inferiority margin was pre-registered for Stage 1, so it is an estimate, not a formal NI test. C1 and C2 pre-register a margin of 1.0 pp.

**M3. The same SOL encoder ranks pixels better.**
- AP rises by +1.07 pp in 5/5 replicates and on 88% of image × replicate pairs.
- Both CIs exclude zero, but this is an exploratory secondary result.

**M4. Reusing the full solar checkpoint (SOLF) adds nothing on Dice.** It is less stable (SD 1.29 vs 0.37 pp) and lowers clDice by about 1 pp. Its AUC gain does not carry over to AP. Reusing the decoder is not useful as it stands.

**M5. No convergence-speed advantage.** IN leads at 200 updates.

**M6. The baseline is strong and cheap.**
- IN reaches 0.793 test Dice from one image in about 5 minutes of training.
- One HRF image is about 25 DRIVE images' worth of labelled pixels (6.9 Mpx of FOV versus 0.33 Mpx).
- So budget 1 is not a label-scarce regime.

### Hypotheses (H, untested)

**H1.** The AP-without-Dice pattern comes from better ranking of faint thin vessels at the high-recall end, which a single F1 operating point barely registers. Testing it needs saved probability maps and recall stratified by vessel width.

**H2.** If solar transfer helps at all, it does so when annotation is scarce (a sub-image labelled area). Kukačka 2021 found gains only at 1–2 DRIVE-sized training images. Stage 1 did not test this regime.

**H3.** At 12 images the Dice effect would be no larger than at 1 image, because pretraining gains usually shrink as target data grows.

## 4. Go / no-go

**Stage 2 as planned (12 images, IN vs SOL, 3 replicates, ≈1.2 GPU-h): NO-GO.**
- The pre-registered gate (a positive trend at budget 1 on the primary metric) is not met.
- Stage 1 already excludes +1 pp at the smallest budget.
- Twelve images add labels, which should shrink any initialization effect rather than reveal one (H3).
- The money would most likely buy confirmation of a null.

**Transfer is not rejected.** Stage 1 tested a regime that is label-rich in pixels (M6), and it found a consistent ranking signal (M3). One experiment can still change the decision.

**Recommended next experiment: Stage 2-LS ("label-scarce"). Conditional GO, pending approval. Not run.**

| Item | Spec |
|---|---|
| Arms | IN vs SOL only. SOLF is dropped (M4). |
| Labelled budget | One window covering 1/16 of an image (876 × 584 ≈ 0.51 Mpx, about 7% of Stage 1's labels), at a seeded random position with ≥ 90% FOV |
| Training images | Drawn **without replacement** across replicates (5 distinct images) |
| Fixed as in Stage 1 | 800 updates, learning rate, loss, seeds scheme, validation/test split, test scored once |
| Threshold grid | Widened to 0.05–0.95 |
| Saved outputs | Final weights (≈ 55 MB per run, git-ignored) for re-thresholding, testing H1 and cross-dataset checks without retraining |
| Decision rule | Same as Stage 1, fixed beforehand: Δ Dice ≥ +1 pp, both CIs > 0, ≥ 4/5 replicates. Secondary: AP, clDice, recall by vessel width. |
| Cost | 10 runs × ~6.5 min ≈ **1.1 GPU-h**, plus about 30 lines of code (window budget, sampling without replacement, weight saving) |
| Optional, no training | `pilot_hrf.py zeroshot`: the solar ensemble and Frangi run on HRF without fine-tuning, about 15 min. It is a mechanism check for M3. |

**Outcomes:**
- **SUPPORTED:** the capstone's original contribution becomes "solar-pretrained curvilinear encoder for label-efficient retinal vessel segmentation", shown as a label-efficiency curve (window → 1 image → full).
- **NOT SUPPORTED:** Dice transfer is closed as a negative result in both regimes, reported together with M3. The retina-vs-ARCADE choice then rests on effort and how well each can be demonstrated. Before applying the memo's "fail → ARCADE" branch, re-weigh it against M6: the retina pipeline already works end to end.
