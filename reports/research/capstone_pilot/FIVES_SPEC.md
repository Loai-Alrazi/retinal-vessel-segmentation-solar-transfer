# FIVES external evaluation — Pre-registration

**Written:** 2026-11-27. This is before the FIVES archive finished downloading, before any FIVES image or label was viewed, and before any FIVES prediction.

**Parent records:**
- DR-001 Amendment A1, item 2: FIVES is the independent, confirmatory set.
- `C1_C2_SPEC.md`.

**Dataset.** FIVES (Jin et al., Sci Data 2022), figshare 19688169, CC BY 4.0.
- One RAR file, md5 `789c80dd5376a82063e27fa49192bac9`.
- Expected layout, to be verified on extraction: `train/` and `test/`, each with `Original/` and `Ground truth/`; files `{n}_{A|D|G|N}.png` at 2048 × 2048. The test split holds 200 images, 50 per category (AMD, DR, glaucoma, normal).
- If the layout differs, only this paragraph is amended, before any prediction.

## 1. Roles

| Role | Models | Images |
|---|---|---|
| **AC4: external test of the deliverable** | The C2 deliverable: 3-replicate ensemble with flip4 TTA (`C1_C2_SPEC.md` §8) | All 200 test images |
| **Confirmatory AP test of SOL vs IN** (the hypothesis came from HRF's test set) | The C1 (w16) and C2 (b12) runs, no TTA | Subset S (§3) |
| Exploratory Dice contrast | Same runs | Subset S |

The Stage 1 (b1) weights were not saved, so b1 cannot be tested on FIVES.

## 2. No FIVES label influences any choice

**Thresholds:**
- each run's own threshold chosen on HRF validation (`threshold` in its record);
- the deliverable's threshold chosen on HRF validation.

Dice at a fixed t = 0.5 is also reported.

**The FIVES training split** is used only to sanity-check the FOV rule (§4), on images and never labels.

**Scoring.** FIVES test is scored once per model. Nothing in the protocol is changed after FIVES predictions exist.

## 3. Subset S for the transfer contrasts (cost control)

S has 25 images per category, 100 in total:
- take the test file names sorted by their integer index, separately within each category letter;
- choose 25 per category with `np.random.default_rng([40000, k]).choice(50, 25, replace=False)`, where k is the category's position in `"ADGN"`.

## 4. Preprocessing (identical for every model)

1. Read the RGB image and take the green channel.
2. **FOV mask:** the largest 8-connected component of `max(R, G, B) > 15`, with holes filled. Sanity check on the first 20 FIVES *training* images: the FOV fraction must lie in 0.5–0.95, and the bbox width/height ratio in 0.9–1.1. If the check fails, only the intensity cut-off is changed, using training images, before any test prediction.
3. **Scale to HRF.** Let D be the image's FOV bbox width and s = 3263 / D, where 3263 px is the median FOV diameter of the 12 HRF pool images (M). Resize the green channel by s (INTER_LINEAR), then apply CLAHE (clip 2.0, 8 × 8 tiles, as for HRF). This matches FOV diameter, which needs no assumption about camera field angle.
4. Predict with the HRF pipeline: sliding window with Hann blending.
5. Resize the probability map back to 2048 × 2048 (INTER_LINEAR).
6. Score at native resolution inside the FOV, against the ground truth binarized at > 127 on any channel.

## 5. Metrics and rules

**Per image:**
- AP and AUC on a 400k-pixel FOV subsample, seeded by `[50000, image index, category]` and identical across models (paired);
- Dice at the HRF-validation threshold;
- Dice at t = 0.5;
- clDice.

**Contrasts.** Δ = SOL − IN, paired by replicate and image. The CIs are as in `C1_C2_SPEC.md`: a crossed bootstrap over replicates × images, and a replicate t-interval.

| Item | Rule |
|---|---|
| **AP confirmatory**, separately for budget b ∈ {w16, b12} | **CONFIRMED** iff Δ > 0, both CI lows > 0, and ≥ ⌈0.8 n⌉ replicates positive. A claim that "solar improves ranking externally" needs Holm correction across {w16, b12} on the replicate-t p-values, at α = 0.05. |
| Dice Δ (HRF-validation threshold, and t = 0.5) | Exploratory: reported with CIs, no decision. |
| AC4 | Report the deliverable's Dice, AUC, AP and clDice, overall and per category, with image-bootstrap CIs. No pass mark: the deliverable was not trained on FIVES, and FIVES's annotation style differs from HRF's (a stated limitation). |
| Diagnostic only | The deliverable at native resolution, without rescaling, on S. It shows sensitivity to the scale rule and is never a headline number. |

## 6. Cost (estimate; benchmark before running)

Inference at the HRF scale is about 1.3× an HRF image.

| Item | Estimate |
|---|---|
| Contrasts: 16 runs × 100 images, no TTA | ≈ 1.1 GPU-h |
| Deliverable: 3 models × flip4 × 200 images | ≈ 1.0 GPU-h |
| Native-resolution diagnostic | ≈ 0.1 GPU-h |
| **Total** | **≈ 2.2 GPU-h**, above the 30 GPU-min limit, so it needs **owner approval**. A `bench` on 5 training images gives the measured figure for the request. |

## 7. Amendment A2 (2026-11-27, before any FIVES image, label or prediction was viewed)

Recorded in DR-001 §9.
- **The AC4 model is fixed:** the C2 deliverable. No FIVES result is used to choose between models, including any post-hoc model. A post-hoc model's FIVES numbers are a flagged secondary. A choice needed after FIVES predictions exist requires a new, separately pre-registered untouched test set. The FIVES training labels remain unused.
- **Transfer statements** cite only the paired contrasts in §5, never the AC4 deliverable. Dice contrasts stay exploratory.
- **NI on FIVES** is not pre-registered. Any NI reading is exploratory unless this spec is amended before the first FIVES prediction.
