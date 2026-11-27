# C1 / C2 — Pre-registration

**Written:** 2026-11-27, before any C1 or C2 run, and before the analysis code that encodes these rules was run on any C1/C2 record.

**Parent records:**
- `docs/CAPSTONE_DECISION_RECORD.md`: DR-001 §5, §7, and Amendment A1 (§8).
- `STAGE1_REPORT.md`.

**Code:** `scripts/research/capstone_pilot/pilot_hrf.py`. The `script_sha` of the committed version that runs C1 and C2 is in every run record.

## 1. Questions

- **C1.** When the labelled training area is a single 1/16-image window, does a solar-filament DenseNet121 encoder (SOL) beat an ImageNet encoder (IN) on HRF test Dice? Both use an identical random decoder and a shared recipe.
- **C2.** The same question at the full 12-image training pool. C2 also supplies the deliverable model and the right end of the label-efficiency curve.

## 2. Arms (paired within a replicate)

| Arm | Encoder | Decoder and head |
|---|---|---|
| IN | ImageNet DenseNet121 (local cache, sha256 `a639ec97…`) | random, `torch.manual_seed(10000 + r)` |
| SOL | encoder of `models/best_model_densenet_fold{r}.pth` | identical to IN in the same replicate |

SOLF is dropped (Stage 1 M4).

**Held equal within a replicate:**
- training image(s) and window;
- crop and augmentation plan;
- decoder initialization;
- recipe;
- validation and test images;
- threshold grid and selection rule.

## 3. Annotation budgets (training and validation reported separately)

| Budget | Tag | Training labels (FOV px) | Validation labels (threshold only) | Replicates | Updates |
|---|---|---|---|---|---|
| 1/16-image window | `w16` | ≈ 0.46–0.51 Mpx; exact value per run, `train_label_px` | 20.7 Mpx (05 × {dr, g, h}) | 5 (r = 0–4) | 800 |
| 1 image (Stage 1, done) | `b1` | ≈ 6.9 Mpx | 20.7 Mpx | 5 | 800 |
| 12 images | `b12` | ≈ 83 Mpx | 20.7 Mpx | 3 (r = 0–2) | 1600 |

The validation labels never select an epoch or a model. They choose the threshold and give the training curves.

The **label-free readouts** (AP and Dice at t = 0.5, §6) use **no** validation labels. They are the ones that fit the training-budget axis of the label-efficiency curve.

## 4. Data draws (fixed now, identical across arms)

**w16.** Replicate r uses one pool image:
- the image is `POOL[perm[r]]`, where `perm = np.random.default_rng([31000]).permutation(12)`, so images are drawn without replacement across replicates;
- the window is 584 × 876 (¼ of the height × ¼ of the width);
- its top-left corner is uniform over valid positions under `np.random.default_rng([30000 + r])`;
- positions are rejected until the window's FOV fraction is ≥ 0.90 (at most 10,000 draws, otherwise abort);
- CLAHE is computed on the full image (unlabelled pixels are free), then cropped.

**b12.** All 12 pool images (01–04 × {dr, g, h}). Replicates differ in seeds and solar fold only.

**Seeds, as in Stage 1:**
- decoder: 10000 + r;
- crop/augmentation plan: 20000 + r;
- solar source: fold r.

**Split, unchanged from Stage 1:**
- pool 01–04;
- validation 05 × 3;
- test 06–15 × 3 (30 images), scored once per run, after training.

## 5. Recipe (unchanged from Stage 1)

| Item | Setting |
|---|---|
| Crops | 512², batch 8 |
| Loss | BCE + soft Dice (1:1) |
| Optimizer | AdamW, lr 3e-4, wd 1e-4 |
| Schedule | 5% linear warm-up, cosine decay to 1e-6 |
| Precision | AMP |
| Augmentation | rot90, flip, contrast 0.9–1.1, brightness ±10 |
| Normalization | green-channel CLAHE, (x/255 − 0.5)/0.5 |
| Updates | 800 (w16); 1600 (b12) |
| Test-time augmentation | none for C1/C2 runs |

## 6. Metrics and decision rules

**Threshold.**
- Grid 0.05–0.95, step 0.025 (37 values).
- Chosen per run as the first argmax of mean validation Dice.

**Per run, the record stores:**
- per-image TP/FP/FN inside the FOV at every grid threshold, for validation and test;
- AUC and AP on the same 400k-pixel FOV subsample as Stage 1;
- clDice;
- the final weights and their sha256.

Let Δ = SOL − IN, in pp, paired by replicate and test image. Every rule below uses the same two 95% CIs as Stage 1:
- a crossed bootstrap over replicates × images, 10,000 draws;
- a replicate t-interval.

The sign criterion requires at least ⌈0.8 n⌉ positive replicates: 4/5 for C1, 3/3 for C2.

| Role | Metric | Rule |
|---|---|---|
| **Primary** | Test Dice at the validation-selected threshold | **SUPPORTED** iff Δ ≥ +1.0 pp, both CI lows > 0, and the sign criterion holds. **HARMFUL** iff both CI highs < 0. Otherwise **NOT SUPPORTED**. Evaluated only on the complete replicate set. |
| Primary, NI reading | Same | **NON-INFERIOR** (margin δ = 1.0 pp) iff both CI lows > −1.0 pp. δ equals the minimum effect of interest and the AC2 tolerance. With n = 3 (C2) the t-interval has df = 2, so "inconclusive" is a valid outcome. |
| Pre-registered secondary | AP | **CONSISTENT** iff both CI lows > 0 and the sign criterion holds. On HRF this hypothesis is *test-informed* (it came from Stage 1's test set), so it is confirmed only on FIVES (`FIVES_SPEC.md`). |
| Pre-registered sensitivity, label-free | Test Dice at a fixed t = 0.5 | Same CIs; reported beside the primary. No decision. |
| **Diagnostic only** | Test Dice at each run's oracle test threshold | Reported in a separate table labelled *diagnostic*. Never used in a rule, an AC or a headline number. |
| Exploratory | AUC, clDice, per-category Δ | Uncorrected; labelled exploratory. |

**Multiplicity.** Each budget's primary is a separate pre-registered test. A statement of the form "solar helps at some budget" is made only if it survives Holm correction across {w16, b1, b12}. The correction uses the two-sided one-sample t-test p-values of the per-replicate Δ, at α = 0.05.

## 7. Integrity checks (in `analyze`, before any contrast is computed)

Within each pair, these must be equal:
- configuration, seeds, training stems and window;
- `plan_hash_full` and `script_sha`;
- the decoder init hash;
- the validation and test stem lists.

The IN encoder hash must be constant. The SOL encoder hash must differ by fold.

After the runs:
- the sha256 of the 5 solar checkpoints must be unchanged;
- each saved weight file must re-hash to its recorded sha256;
- the Stage 1 `summary.json` must reproduce byte-exact.

## 8. Deliverable model (fixed before C2 runs)

**Arm selection.** The deliverable arm is the C2 arm with the higher mean final validation Dice (`val_dice_best` at update 1600). A difference below 0.1 pp counts as a tie, and a tie goes to IN.

**The deliverable:**
- the 3-replicate ensemble of the chosen arm;
- flip4 test-time augmentation;
- a threshold re-selected on validation 05 with the same grid.

**AC2** (Dice ≥ 0.80 and full-FOV AUC ≥ 0.975 on HRF 06–15) is assessed **once**, on this deliverable. Single-run C2 numbers without TTA are reported from the records.

If AC2 fails, the failure is reported. Any later recipe change is post hoc: its HRF test number is flagged, and FIVES is its primary evaluation.

## 9. Cost and order

| Step | Runs | Estimate |
|---|---|---|
| C1 | 10 | ≈ 6.5 min each, about 1.1 GPU-h |
| C2 | 6 | ≈ 11.7 min each, about 1.2 GPU-h |

Weights take about 55 MB per run, 16 runs in all, under `data/interim/capstone_pilot/weights/` (git-ignored).

The order is: C1, then C2, then `analyze`, then the deliverable evaluation, then FIVES (its own spec).

C3 (quarter-image budget) runs only if the direction of C1's Δ Dice differs from Stage 1's. It needs a fresh approval.

## 10. Deviations from DR-001 §5

These are all recorded in DR-001 Amendment A1:
- the NI margin;
- the label-free t = 0.5 readout;
- the ⌈0.8 n⌉ sign criterion;
- the rule for choosing the deliverable on validation data;
- AP is confirmatory only on FIVES.

The window FOV ≥ 0.90 requirement and the image permutation implement the Stage 2-LS spec in `STAGE1_REPORT.md` §4.

## 11. Amendment A2 (2026-11-27, before any C2 run and before `analyze`)

Recorded in DR-001 §9. It changes no rule in §6.
- **§8, AC2 aggregation.** AC2 is assessed on the mean over the 30 test images of per-image Dice and per-image full-FOV AUC. Pooled Dice and pooled full-FOV AUC are also reported. If the two aggregations disagree on pass/fail, AC2 is reported as AGGREGATION-DEPENDENT.
- **§8, post-hoc recipe change.** Such a change is selected and frozen on HRF validation alone. Its FIVES result is a flagged post-hoc secondary and never replaces the deliverable in AC4. "FIVES is its primary evaluation" means *reported on*, not *selected on*.
- **§6, NI reading.** "Non-inferior" is written only when the rule returns NON-INFERIOR; otherwise "non-inferiority not shown". There is no equivalence claim. NI is stated per budget, and there is no "at some budget" NI statement. The one-sided replicate-t NI p-value (H0: Δ ≤ −1 pp) is reported beside the rule; it does not replace it.
