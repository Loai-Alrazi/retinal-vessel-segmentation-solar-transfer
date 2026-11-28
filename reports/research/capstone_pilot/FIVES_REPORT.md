# FIVES external evaluation — Results

**Date:** 2026-11-28 (session 4).
**Pre-registration:**
- `FIVES_SPEC.md` §1–§8 (A2, A3), frozen before any FIVES prediction;
- §9 (A4), the label-guard amendment, made during the run.

**Numbers:**
- `eval_external.py fives-analyze` → `fives_summary.json` (`status: COMPLETE`);
- `fives_tables.py` → `fives_tables.md`, with the full tables;
- figures from `figures.py`.

**Labels:** M = measured; H = hypothesis, not tested. All Δ are SOL − IN in percentage points (pp).

## 1. Integrity (M)

| Check | Result |
|---|---|
| Coverage | 200/200 test images with a deliverable result; 100/100 subset-S images with all 16 single-run results and the native diagnostic |
| Run | Owner-approved. It stopped once, at `122_G` (121/200 done), on an implementation label guard; it resumed write-once after FIVES_SPEC A4 (`5af3efc`). Final `exit=0` |
| Assets | Solar checkpoint sha256 identical before the run, after the first segment and after the resume (`data/interim/capstone_pilot/solar_sha_*.txt`) |
| Provenance | `check_provenance.py` matches 418/418 recorded hashes. FIVES records 1–121 carry `eval_sha` `9560cde6…` (`9ceaa79`), records 122–200 carry `b7a7ef8f…` (`5af3efc`); `pilot_script_sha` is `778916060bc49ad8` throughout |
| Labels | Before the analysis, FIVES labels were read only inside `fives-run`. Afterwards, the CLI read the labels of the two rule-chosen demo images for their overlays (§6), when every result was already final |

## 2. Pre-registered confirmatory family

Rules, verbatim:
- **AP** (§5): "**CONFIRMED** iff Δ > 0, both CI lows > 0, and ≥ ⌈0.8 n⌉ replicates positive."
- **Dice harm** (§8): "HARM REPLICATED iff both CI highs < 0".
- **Dice NI** (§8): "NON-INFERIOR iff both CI lows > −1.0 pp".
- **Multiplicity** (§8): "A claim is confirmed externally only if its rule holds **and** its Holm-adjusted p ≤ 0.05 within this family."

Subset S (100 images). Each run uses its own HRF-validation threshold; there is no TTA. The verdict strings are verbatim from `fives_summary.json`.

| Claim | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Reps > 0 | **Verdict** | p raw | p Holm | Confirmed |
|---|---|---|---|---|---|---|---|---|
| AP w16 | −4.67 | [−11.94, +1.84] | [−15.57, +6.24] | 2/5 | **NOT CONFIRMED** | 0.30 | 0.60 | no |
| AP b12 | +8.12 | [+4.61, +12.21] | [−1.84, +18.09] | 3/3 | **NOT CONFIRMED** | 0.073 | 0.29 | no |
| Dice harm w16 | −3.88 | [−10.12, +2.47] | [−13.81, +6.05] | 2/5 | **NOT REPLICATED** | 0.34 (two-sided) | 0.60 | no |
| Dice NI b12 | +6.62 | [+0.19, +14.06] | [−11.43, +24.66] | 2/3 | **NOT SHOWN** | 0.11 (one-sided NI) | 0.32 | no |

**None of the four pre-registered external claims is confirmed.**

Per-replicate Δ (M; mean over S):

| Budget | Metric | Per-replicate Δ (pp) |
|---|---|---|
| w16 | Dice | −8.69, +2.02, +5.54, −14.32, −3.95 |
| w16 | AP | −4.59, +1.04, +5.39, −17.55, −7.62 |
| b12 | Dice | +5.56, −0.06, +14.35 |
| b12 | AP | +7.23, +4.63, +12.50 |

## 3. Reading (wording rules: DR-001 §9 item 3)

- **w16:** the HRF harm is **not replicated** on FIVES. The point estimate is negative (−3.88 pp Dice, −4.67 pp AP), but both intervals include 0 and 2/5 replicates are positive. This is not evidence that the harm is absent.
- **b12:** **non-inferiority not shown.** The replicate-t lower bound (−11.43 pp) is far below the −1 pp margin. The point estimates favour SOL (+6.62 pp Dice, +8.12 pp AP; AP positive in 3/3 replicates, crossed bootstrap entirely above 0), but the AP rule fails on the replicate-t interval (df = 2). After Holm (p = 0.29), no external benefit claim can be made. These b12 estimates are reported, not claimed.
- **Variance.** Between-replicate spread on FIVES is an order of magnitude larger than on HRF. At b12, per-replicate Δ Dice is +0.04, +0.10 and −0.07 pp on HRF, but −0.06 to +14.35 pp on FIVES. With n = 3 or 5 replicates, the external test therefore has little power.
- **Overall:** the external test is **inconclusive**. It neither replicates nor contradicts the HRF verdicts.
- **H (untested):** under the domain shift of §5, the runs' scores depend on how each run handles inputs outside its training distribution. That behaviour varies from run to run and swamps the arm effect.
- **Guard (A2 item 2):** transfer statements cite only this section, never §4.

## 4. AC4 — the deliverable on all 200 test images (M)

Deliverable: the IN b12 r0–r2 ensemble with flip4. Threshold 0.600, from HRF validation. FIVES preprocessing per §4 (FOV-diameter rescaling, s ≈ 1.62). Image-bootstrap 95% CIs.

| Group | Dice | Full-FOV AUC | AP | clDice |
|---|---|---|---|---|
| **Overall (200)** | **0.4023 [0.3655, 0.4395]** | **0.8737 [0.8593, 0.8874]** | 0.6548 [0.6179, 0.6906] | 0.4188 [0.3834, 0.4546] |
| AMD (50) | 0.4963 [0.4191, 0.5691] | 0.9201 [0.9000, 0.9385] | 0.7736 [0.7144, 0.8251] | 0.5239 [0.4520, 0.5957] |
| Diabetic retinopathy (50) | 0.2773 [0.2152, 0.3419] | 0.8507 [0.8267, 0.8736] | 0.5840 [0.5169, 0.6486] | 0.3052 [0.2420, 0.3710] |
| Glaucoma (50) | 0.3044 [0.2305, 0.3802] | 0.8118 [0.7757, 0.8464] | 0.4967 [0.4096, 0.5838] | 0.3227 [0.2504, 0.3952] |
| Normal (50) | 0.5314 [0.4746, 0.5846] | 0.9121 [0.8928, 0.9290] | 0.7646 [0.7193, 0.8028] | 0.5233 [0.4685, 0.5748] |

- **AC4 is met:** the external test was run once, with no retraining, and is reported. There is no pass mark (§5).
- **Generalization (M):** performance falls sharply from HRF (Dice 0.8149, AUC 0.9847). Normal and AMD images do best; DR and glaucoma do worst.
- **Exploratory:** at a fixed t = 0.5, the deliverable's mean Dice is 0.4395. A lower threshold helps only slightly, so the 0.600 threshold is not the main cause.
- **Not transfer evidence:** these numbers are one arm with no comparator (A2 item 2).

## 5. Native-resolution diagnostic — DIAGNOSTIC ONLY

This is the deliverable on S without the FOV-diameter rescaling (s = 1), with everything else unchanged. It is never a headline number, it informs no choice (DR-001 §9 b), and its intervals are not pre-registered.

| On S (100 images), paired | Rescaled (protocol) | Native (diagnostic) | Native − rescaled [image-bootstrap CI95] | Images where native is better |
|---|---|---|---|---|
| Dice | 0.3970 | 0.6533 | +25.64 pp [+23.27, +28.04] | 98/100 |
| Full-FOV AUC | 0.8715 | 0.9523 | +8.09 pp [+7.10, +9.10] | 100/100 |
| AP | 0.6490 | 0.8351 | +18.61 pp [+16.15, +21.15] | 100/100 |

Per category, native Dice ranges from 0.53 (glaucoma) to 0.79 (normal); see `fives_tables.md`.

**What it shows (M, diagnostic):** on this dataset, the pre-registered rule of matching FOV diameter to HRF (upsampling ≈ 1.62×) degraded the model on nearly every image. Even the threshold-free ranking got worse.

The displayed overlays (§6) show no misalignment, with TP on the vessels and no offset bands. They cannot exclude geometry errors dataset-wide. The failure is **under-segmentation**: vessels fall below threshold, with few false positives.

**H (untested):** FOV-diameter matching assumes vessel appearance scales with FOV size. The upsampled FIVES vessels are wider and blurrier than the HRF vessels the model learned. Differences in field angle, optics or compression would break that assumption.

**Consequences:**
1. AC4 measures the deliverable under the pre-registered preprocessing. It understates what the model achieves at native scale on FIVES.
2. The transfer contrasts of §2 used the same rescaling. Its effect on individual IN/SOL runs, or on their Δ, was not tested, which limits how far the contrasts can be interpreted externally.
3. **No choice changes.**
   - The deliverable, the AC4 number and the CLI's default preprocessing stay as pre-registered.
   - Choosing a different default on this evidence would turn FIVES into a selection set. DR-001 §9 (d) would then require a new, separately pre-registered, untouched test set, and DR-001 §11.5 places that out of scope.
   - The CLI's existing `--native` option is documented with this diagnostic as context, not as a validated recommendation.

## 6. Demo images by rule (DR-001 §11.5 M3; `figures/fig4_demo.png`)

The rule sorts images by (deliverable Dice, stem) and takes the lower median and the minimum:
- **FIVES:** `115_G` (0.4393) and `136_G` (0.0002).
- **HRF:** `12_g` (0.8038) and `09_dr` (0.7097).

**Reproduction.** The CLI reproduced each record's Dice, clDice and full-FOV AUC exactly. AP differs slightly, because the CLI uses the full FOV and the records a 400k-pixel subsample. On FIVES it took 15.3 s per image with a 2.0 GB peak on the 6 GB GPU; on HRF, 10.0 s.

**`136_G`** is a very dark, low-contrast image. The model predicts almost nothing on it, and its label marks only a few major vessels.

## 7. Deviations

- **Label-format guard bound** (FIVES_SPEC A4): changed during the run, after viewing one label-derived QC statistic (the guard message) and before any prediction-based or performance result was viewed. It restored the protocol's full image set, so two `eval_sha` versions appear in the records.
- **Demo-overlay label reads** happened after the analysis (§1).

No scoring rule, model, threshold, subset or image set was changed.

## 8. Limitations

- **Annotation style.** FIVES's style differs from HRF's. Some labels are sparse: `122_G` has 0.95–1.0% of its FOV labelled as vessel, and `136_G` is near-empty in prediction.
- **Scale rule.** It was degrading on this dataset (§5).
- **Contrast power.** The contrasts use subset S (100 of 200) with n = 3 (b12) or 5 (w16) replicates. Between-replicate variance is large.
- **One external dataset.**
- **b1 is untested** (its weights were not saved).
- **Generalization of the AC4 numbers.** They describe this model under this preprocessing, not retinal vessel segmentation in general.

## 9. Critic round

There was one AI-assisted read-only critic round, covering this report and `CAPSTONE_REPORT.md`; resolutions are in `CAPSTONE_REPORT.md` §13. Here they changed the diagnostic CIs to the generated values (§5), the overlay and reproduction wording (§5–§6), the guard-timing wording (§7), and the untested-effect wording for the contrasts (§5).
