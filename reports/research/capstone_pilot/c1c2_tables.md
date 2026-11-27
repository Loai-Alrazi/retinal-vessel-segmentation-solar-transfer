## Budgets (training and validation labels, two axes)

| Budget | Training labels, FOV Mpx (per replicate) | Validation labels, Mpx (threshold only) | Updates | Replicates |
|---|---|---|---|---|
| w16 | 0.51, 0.51, 0.51, 0.48, 0.51 | 20.7 | 800 | 5 |
| b1 (Stage 1) | ≈ 6.9 | 20.7 | 800 | 5 |
| b12 | 82.97, 82.97, 82.97 | 20.7 | 1600 | 3 |

## Primary: test Dice at the validation-selected threshold (Δ = SOL − IN, pp)

| Budget | IN | SOL | Δ | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 | Pre-registered verdict | NI reading (δ = 1 pp) | NI one-sided p (t) | p two-sided (t) | p Holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b1 (Stage 1) | 0.7929 | 0.7945 | +0.17 | [-0.27, +0.53] | [-0.29, +0.62] | 3/5 | NOT SUPPORTED | not pre-registered (estimate only) | 0.00104 (descriptive) | 0.367 | 0.735 |
| w16 | 0.7632 | 0.7010 | -6.22 | [-9.21, -3.42] | [-10.72, -1.73] | 0/5 | HARMFUL | NOT SHOWN | 0.984 | 0.0184 | 0.0551 |
| b12 | 0.8113 | 0.8115 | +0.02 | [-0.16, +0.21] | [-0.19, +0.23] | 2/3 | NOT SUPPORTED | NON-INFERIOR | 0.00118 | 0.729 | 0.735 |

## Pre-registered secondary: AP (test-informed on HRF; confirmatory only on FIVES)

| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 | Verdict |
|---|---|---|---|---|---|---|---|
| b1 (Stage 1) | 0.8607 | 0.8714 | +1.07 | [+0.51, +1.75] | [+0.16, +1.97] | 5/5 | (Stage 1: exploratory) |
| w16 | 0.7623 | 0.7213 | -4.11 | [-6.51, -1.96] | [-7.60, -0.61] | 0/5 | NOT CONSISTENT (test-informed on HRF; confirmatory only on FIVES) |
| b12 | 0.8988 | 0.9012 | +0.24 | [+0.05, +0.47] | [-0.24, +0.73] | 3/3 | NOT CONSISTENT (test-informed on HRF; confirmatory only on FIVES) |

## Pre-registered sensitivity, label-free: test Dice at fixed t = 0.5 (no decision)

| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 |
|---|---|---|---|---|---|---|
| w16 | 0.7607 | 0.7027 | -5.80 | [-8.65, -3.30] | [-9.91, -1.68] | 0/5 |
| b12 | 0.8099 | 0.8074 | -0.25 | [-0.50, -0.00] | [-0.76, +0.27] | 0/3 |

## Exploratory (uncorrected): full AUC on the 400k subsample

| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 |
|---|---|---|---|---|---|---|
| b1 (Stage 1) | 0.9591 | 0.9701 | +1.10 | [+0.33, +1.90] | [-0.11, +2.31] | 4/5 |
| w16 | 0.9071 | 0.8842 | -2.30 | [-4.24, -0.44] | [-5.23, +0.64] | 1/5 |
| b12 | 0.9816 | 0.9835 | +0.19 | [+0.04, +0.41] | [-0.31, +0.69] | 3/3 |

## Exploratory (uncorrected): clDice

| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 |
|---|---|---|---|---|---|---|
| b1 (Stage 1) | 0.7972 | 0.7968 | -0.03 | [-0.57, +0.48] | [-0.77, +0.71] | 3/5 |
| w16 | 0.7415 | 0.6800 | -6.15 | [-9.79, -2.78] | [-11.64, -0.67] | 0/5 |
| b12 | 0.8256 | 0.8248 | -0.08 | [-0.40, +0.25] | [-0.60, +0.43] | 1/3 |

## DIAGNOSTIC ONLY: test Dice at each run's oracle test threshold (never in a rule, AC or headline)

| Budget | IN | SOL | Δ (pp) | CI95 crossed bootstrap | CI95 replicate t | Replicates > 0 |
|---|---|---|---|---|---|---|
| w16 | 0.7635 | 0.7053 | -5.82 | [-8.60, -3.33] | [-9.88, -1.76] | 0/5 |
| b12 | 0.8117 | 0.8124 | +0.07 | [-0.14, +0.26] | [-0.01, +0.15] | 3/3 |

## Per replicate

| Budget | r | Training image(s) / window | Δ Dice (pp) | Δ AP (pp) | Threshold IN | Threshold SOL | Oracle thr IN | Oracle thr SOL |
|---|---|---|---|---|---|---|---|---|
| w16 | 0 | 02_h [1558, 790, 584, 876] | -10.27 | -7.07 | 0.475 | 0.625 | 0.375 | 0.65 |
| w16 | 1 | 04_g [1377, 949, 584, 876] | -5.12 | -2.79 | 0.4 | 0.8 | 0.55 | 0.75 |
| w16 | 2 | 03_dr [1475, 939, 584, 876] | -4.03 | -1.27 | 0.75 | 0.75 | 0.75 | 0.625 |
| w16 | 3 | 04_dr [129, 2360, 584, 876] | -2.00 | -2.21 | 0.225 | 0.275 | 0.25 | 0.225 |
| w16 | 4 | 01_dr [295, 501, 584, 876] | -9.71 | -7.19 | 0.225 | 0.85 | 0.225 | 0.225 |
| b12 | 0 | 12 images | +0.04 | +0.47 | 0.575 | 0.65 | 0.625 | 0.7 |
| b12 | 1 | 12 images | +0.10 | +0.12 | 0.6 | 0.65 | 0.675 | 0.7 |
| b12 | 2 | 12 images | -0.07 | +0.14 | 0.575 | 0.625 | 0.625 | 0.725 |

## Compute (measured)

| Run | Train s | s/update | Eval s | Peak GB | Non-finite losses |
|---|---|---|---|---|---|
| IN_b12_r0 | 694.0 | 0.4338 | 83.8 | 4.54 | 0 |
| IN_b12_r1 | 942.7 | 0.5892 | 106.2 | 4.54 | 0 |
| IN_b12_r2 | 868.7 | 0.5429 | 105.1 | 4.54 | 0 |
| IN_w16_r0 | 326.8 | 0.4085 | 82.4 | 4.54 | 0 |
| IN_w16_r1 | 334.4 | 0.418 | 66.8 | 4.54 | 0 |
| IN_w16_r2 | 329.8 | 0.4123 | 65.8 | 4.54 | 0 |
| IN_w16_r3 | 327.3 | 0.4091 | 61.8 | 4.54 | 0 |
| IN_w16_r4 | 327.7 | 0.4096 | 64.5 | 4.54 | 0 |
| SOL_b12_r0 | 699.1 | 0.4369 | 89.6 | 4.54 | 0 |
| SOL_b12_r1 | 765.7 | 0.4786 | 77.3 | 4.54 | 0 |
| SOL_b12_r2 | 973.6 | 0.6085 | 106.6 | 4.54 | 0 |
| SOL_w16_r0 | 330.8 | 0.4135 | 80.5 | 4.54 | 0 |
| SOL_w16_r1 | 330.1 | 0.4126 | 67.5 | 4.54 | 0 |
| SOL_w16_r2 | 328.5 | 0.4106 | 65.4 | 4.54 | 0 |
| SOL_w16_r3 | 326.8 | 0.4085 | 63.5 | 4.54 | 0 |
| SOL_w16_r4 | 328.6 | 0.4108 | 82.4 | 4.54 | 0 |

## Integrity (from capstone_summary.json)

- `IN_encoder_hash_constant`: True
- `weights_sha256_match`: True (16 files)
- `solar_checkpoints_unchanged`: True
