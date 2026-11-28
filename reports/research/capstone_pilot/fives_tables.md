# FIVES capstone tables

## Counts

- Images with a deliverable result: 200 (expected 200)
- Subset images with all 16 single-run results: 100 (expected 100)

## Confirmatory family

All deltas and confidence intervals are percentage points (SOL − IN).

| Claim | Delta (pp) | CI95 crossed bootstrap (pp) | CI95 replicate t (pp) | Replicates > 0 | Decision | p raw | p Holm | Confirmed familywise |
|---|---|---|---|---|---|---|---|---|
| ap_w16 | -4.67 | [-11.94, +1.84] | [-15.57, +6.24] | 2/5 | NOT CONFIRMED | 0.3006 | 0.6013 | False |
| ap_b12 | +8.12 | [+4.61, +12.21] | [-1.84, +18.09] | 3/3 | NOT CONFIRMED | 0.07259 | 0.2904 | False |
| dice_w16 | -3.88 | [-10.12, +2.47] | [-13.81, +6.05] | 2/5 | NOT REPLICATED | 0.3389 | 0.6013 | False |
| dice_b12 | +6.62 | [+0.19, +14.06] | [-11.43, +24.66] | 2/3 | NOT SHOWN | 0.1055 | 0.3166 | False |

## Exploratory: fixed-threshold Dice

These dice_t05 contrasts are exploratory; deltas and intervals are percentage points.

| Budget | Delta (pp) | CI95 crossed bootstrap (pp) | CI95 replicate t (pp) | Label |
|---|---|---|---|---|
| w16 | -2.73 | [-10.23, +5.51] | [-15.32, +9.85] | exploratory |
| b12 | +7.33 | [+1.05, +14.69] | [-10.51, +25.16] | exploratory |

## Per-replicate deltas on the 16-run subset

| Budget | Replicate | Dice delta (pp) | AP delta (pp) | Images |
|---|---|---|---|---|
| w16 | r0 | -8.69 | -4.59 | 100 |
| w16 | r1 | +2.02 | +1.04 | 100 |
| w16 | r2 | +5.54 | +5.39 | 100 |
| w16 | r3 | -14.32 | -17.55 | 100 |
| w16 | r4 | -3.95 | -7.62 | 100 |
| b12 | r0 | +5.56 | +7.23 | 100 |
| b12 | r1 | -0.06 | +4.63 | 100 |
| b12 | r2 | +14.35 | +12.50 | 100 |

## AC4 deliverable

| Group | Dice | Full-FOV AUC | AP | clDice |
|---|---|---|---|---|
| Overall | 0.4023 [0.3655, 0.4395] | 0.8737 [0.8593, 0.8874] | 0.6548 [0.6179, 0.6906] | 0.4188 [0.3834, 0.4546] |
| AMD | 0.4963 [0.4191, 0.5691] | 0.9201 [0.9000, 0.9385] | 0.7736 [0.7144, 0.8251] | 0.5239 [0.4520, 0.5957] |
| Diabetic retinopathy | 0.2773 [0.2152, 0.3419] | 0.8507 [0.8267, 0.8736] | 0.5840 [0.5169, 0.6486] | 0.3052 [0.2420, 0.3710] |
| Glaucoma | 0.3044 [0.2305, 0.3802] | 0.8118 [0.7757, 0.8464] | 0.4967 [0.4096, 0.5838] | 0.3227 [0.2504, 0.3952] |
| Normal | 0.5314 [0.4746, 0.5846] | 0.9121 [0.8928, 0.9290] | 0.7646 [0.7193, 0.8028] | 0.5233 [0.4685, 0.5748] |

## Native-resolution diagnostic — DIAGNOSTIC ONLY

| Group | Dice | Full-FOV AUC | AP | clDice |
|---|---|---|---|---|
| Overall | 0.6533 [0.6033, 0.6998] | 0.9523 [0.9383, 0.9645] | 0.8351 [0.7901, 0.8740] | 0.6911 [0.6430, 0.7371] |
| AMD | 0.7499 [0.6768, 0.8133] | 0.9769 [0.9668, 0.9857] | 0.9231 [0.8864, 0.9509] | 0.7965 [0.7332, 0.8497] |
| Diabetic retinopathy | 0.5438 [0.4492, 0.6329] | 0.9446 [0.9240, 0.9618] | 0.7939 [0.7124, 0.8611] | 0.5959 [0.4972, 0.6869] |
| Glaucoma | 0.5301 [0.4068, 0.6493] | 0.9086 [0.8612, 0.9486] | 0.7009 [0.5690, 0.8186] | 0.5662 [0.4397, 0.6850] |
| Normal | 0.7895 [0.7619, 0.8155] | 0.9793 [0.9755, 0.9827] | 0.9226 [0.9098, 0.9342] | 0.8060 [0.7770, 0.8323] |

## Native vs rescaled, paired on subset S — DIAGNOSTIC ONLY

Images: 100. Image-bootstrap CI95 of the mean difference (10,000 draws, seed 70000).

| Metric | Rescaled (protocol) | Native (diagnostic) | Native − rescaled (pp) | CI95 (pp) | Native better |
|---|---|---|---|---|---|
| dice | 0.3970 | 0.6533 | +25.64 | [+23.27, +28.04] | 98/100 |
| auc_full | 0.8715 | 0.9523 | +8.09 | [+7.10, +9.10] | 100/100 |
| ap | 0.6490 | 0.8351 | +18.61 | [+16.15, +21.15] | 100/100 |

## Demo selection rule

Sort all images with a deliverable result by `(deliverable Dice, stem)` ascending.

- Minimum Dice (index 0): `136_G` — 0.0002
- Lower median (index (n−1)//2): `115_G` — 0.4393
