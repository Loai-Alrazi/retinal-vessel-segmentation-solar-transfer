# Handoff — 2026-11-28 01:05 — C1/C2 analysed and reported, AC2 PASS, FIVES ready (awaiting approval)

**Why this handoff was written:** it is a safe checkpoint under the context rule in the project rules file, and the next step needs owner approval.

**Session:** 89241963-9c91-49da-a9c8-83fb46932561 (session 3). This document is self-contained.

## 1. Objective and current decisions

**Objective.** The CV capstone: retinal vessel segmentation (HRF) as a controlled transfer study. It compares a solar-filament DenseNet121 encoder (SOL) with an ImageNet encoder (IN) across annotation budgets, plus a deliverable model and an external test on FIVES.

**Binding records:**
- `docs/CAPSTONE_DECISION_RECORD.md`, DR-001:
  - §8 A1, the first external-review triage;
  - **§9 A2**, the second triage, this session: FIVES independence, controlled external contrast, NI procedure and wording, AC2 aggregation;
  - **§10 A3**, the FIVES confirmatory family.
- `reports/research/capstone_pilot/C1_C2_SPEC.md`, including §11 (A2).
- `reports/research/capstone_pilot/FIVES_SPEC.md`, including §7 (A2) and **§8 (A3)**.

**Results** (`reports/research/capstone_pilot/C1_C2_REPORT.md`, final after one AI-assisted critic round):

| Contrast | Δ Dice (SOL − IN) | CI95 crossed bootstrap | CI95 replicate t | Reps > 0 | Verdict |
|---|---|---|---|---|---|
| **C1 (w16, 0.5 Mpx)** | −6.22 pp | [−9.21, −3.42] | [−10.72, −1.73] | 0/5 | **HARMFUL**; NI NOT SHOWN; AP NOT CONSISTENT (−4.11 pp) |
| **C2 (b12, 83 Mpx)** | +0.02 pp | [−0.16, +0.21] | [−0.19, +0.23] | 2/3 | **NOT SUPPORTED**; **NON-INFERIOR** (δ = 1 pp; one-sided NI p = 0.0012); AP NOT CONSISTENT (+0.24 pp; t-low < 0) |
| b1 (Stage 1) | +0.17 pp | — | — | — | NOT SUPPORTED (estimate only) |

- **Holm** across {w16, b1, b12}: w16 adjusted p = 0.055. The HARMFUL verdict is a per-budget pre-registered verdict, not a family-wise discovery.
- **Deliverable** (§8 rule): the arm is IN. Mean final validation Dice is 0.8101 (IN) vs 0.8103 (SOL); the difference is below 0.1 pp, a tie, which goes to IN.
- **AC2: PASS**, from the IN b12 r0–2 ensemble with flip4 at threshold 0.600:

  | Aggregation | Dice | Full-FOV AUC |
  |---|---|---|
  | Primary (mean of per-image values) | 0.8149 | 0.9847 |
  | Pooled | 0.8199 | 0.9847 |

  The HRF test set has now been used for AC2. Any later model is post hoc on HRF.
- **C3** (quarter-image budget): its trigger is met (C1's direction differs from Stage 1's), but it is **deferred as optional**. It informs no AC or deliverable choice, and the critic concurred. It needs fresh approval (≈ 1.1 GPU-h).

## 2. Methodology

`docs/RESEARCH_WORKFLOW.md`. No deviations were agreed with the owner.

## 3. Completed work and verified evidence (this session)

**External-review triage (DR-001 §9, commit `2fe0e55`).** Written before C2 ran and before any FIVES data was viewed.
- **Obs. 1, keep FIVES independent:** accepted. The AC4 model is fixed. FIVES never selects. A post-hoc model is chosen on HRF validation only and gets a flagged FIVES secondary. A new untouched set is needed for any choice made after FIVES predictions exist.
- **Obs. 2, controlled external comparison:** already designed in FIVES_SPEC §1 (paired IN/SOL runs on subset S). Reporting guard added.
- **Obs. 3, NI by procedure:** verified in code at `pilot_hrf.py:528-529`, the CI form, equivalent to one-sided α = 0.025. Wording, multiplicity and p-value rules added.
- **L4, AC2 aggregation:** primary is the mean of per-image values; pooled is also reported. LWNet's convention remains UNVERIFIED (fetch blocked).

**Code:**
- **`scripts/research/capstone_pilot/eval_external.py`** (`dced148`, A3 additions in `9ceaa79`). Subcommands: `deliverable`, `fives-check`, `fives-bench`, `fives-run --owner-approved`, `fives-analyze`. Implemented by an AI coding assistant from the lead's spec and reviewed by the lead, with these lead fixes:
  - an alpha-safe label reader plus a format guard;
  - the deliverable reuses resident models;
  - the bench mirrors run residency and times metric cost.

  Tests: `tests/test_eval_external.py`, 9 tests.
- **`scripts/capstone/predict_vessels.py`** (AC5 CLI, `f6d4869`): image(s) → `_prob.png`, `_mask.png`, `_overlay.png` (TP/FP/FN colouring when GT is given) and a `.json` with metrics. It uses the deliverable JSON's sha-verified weights. Tests: `tests/test_predict_vessels.py`. **Not yet run on GPU/real data.**
- **`scripts/research/capstone_pilot/c1c2_tables.py`** → `c1c2_tables.md`: every report table, plus the one-sided NI p-value.
- **Full suite:** `.venv/Scripts/python.exe -m pytest tests -q` → 51 passed.

**Runs and outputs:**
- **C1/C2 batch** finished with `exit=0` at 2026-11-27 21:38:38Z: 16 records, one `script_sha` `778916060bc49ad8`.
- **`analyze`:** every integrity check true (16 weight files re-hash; solar checkpoints unchanged; IN encoder constant; SOL encoders distinct). Stage 1 `summary.json` is byte-exact.
- **Deliverable:** `deliverable_hrf.json` (write-once): 552 s, peak 2.0 GB. Solar checkpoint sha256 prefixes were identical before and after.

**FIVES:**
- **Download:** resumed once after curl stopped at 1.32 GB. md5 `789c80dd5376a82063e27fa49192bac9` OK.
- **Extraction:** after listing (no unsafe paths), extracted with 7-Zip to `data/external/fives/FIVES A Fundus Image Dataset for AI-based Vessel Segmentation/{train,test}/{Original,Ground truth}`. train 600 (150 per category), test 200 (50 per category). **No label file has been opened.**
- **`fives_check.json`: PASS** (D ≈ 2010 px, s ≈ 1.62).
- **`fives_bench.json`:** 2.35 GPU-h, plus about 1.8 CPU-h of scoring in the same loop, so about 4 h wall. Peak 2.7 GB.
- **A3** (FIVES_SPEC §8) pre-registers Dice harm (w16) and NI (b12) replication. One Holm family covers {AP w16, AP b12, Dice-harm w16, Dice-NI b12}. It is implemented in `fives-analyze` and unit-tested.

## 4. Git state

**Branch:** `audit/comprehensive-remediation`. **HEAD:** `9ceaa79`, plus this handoff's commit. Nothing was pushed.

**Commits this session:**

| Commit | Contents |
|---|---|
| `2fe0e55` | A2 |
| `dced148` | eval_external |
| `f6d4869` | CLI |
| `9ceaa79` | results, report, deliverable, FIVES check/bench, A3 |

**`git status --short`:** clean, apart from this handoff before its commit.

## 5. Assets

**Solar checkpoints:** unchanged.

| Fold | sha256 prefix |
|---|---|
| 0 | `6c1fe730…` |
| 1 | `a9e73f79…` |
| 2 | `2882b52b…` |
| 3 | `91ac4608…` |
| 4 | `c2b55344…` |

Verified by `analyze` and before/after the deliverable run.

**Data and records:**
- **C1/C2 weights:** `data/interim/capstone_pilot/weights/{IN,SOL}_{w16_r0-4,b12_r0-2}.pth` (sha256 in the run JSONs).
- **Records:** `reports/research/capstone_pilot/runs/`, 31 files.
- **Logs:** `data/interim/capstone_pilot/{c1c2,deliverable,fives_bench}.log`.
- **FIVES archive:** kept at `data/external/fives_download/FIVES.rar` (1.76 GB). Deleting it needs owner approval.
- **`pilot_hrf.py`:** its read-only flag (set during the batch) has been removed.

## 6. Active processes

None.

## 7. Open findings, risks and decisions (awaiting the owner)

1. **Approval: FIVES evaluation**
   - Cost: 2.35 GPU-h measured, about 4 h wall.
   - Command (background, resumable per image, write-once per image): `C:/Users/Loay_Alrazi/miniconda3/envs/ml-course/python.exe -u scripts/research/capstone_pilot/eval_external.py fives-run --owner-approved > data/interim/capstone_pilot/fives_run.log 2>&1`
   - Run it only after the owner says yes.
2. **Approval: branch reorganization** (lead recommends):
   - `git branch feature/retinal-vessel-capstone` (at the current HEAD);
   - `git branch -f audit/comprehensive-remediation 6f50130`, the last audit commit;
   - switch to the feature branch.

   The capstone depends on `src/inference/predictor.py` (audit commit `b7f91c3`), so it must stack on the audit commits. All commits stay reachable and nothing is pushed. Optional; the owner decides.
3. **Optional C3:** ≈ 1.1 GPU-h. Deferred; it needs approval.
4. **Owner value judgment** (DR-001 §7 item 1). Transfer gave no benefit at any budget: harm at 0.5 Mpx and NI at 83 Mpx. The contribution is:
   - a pre-registered, budget-dependent transfer result for a new source domain;
   - the protocol-specific training-label curve;
   - external confirmation or refutation on FIVES.
5. **Owner housekeeping:** delete `D:/ext_repos_tmp/{arcade, cldice, dvu}`. Optionally delete `FIVES.rar`.
6. **Limitations carried forward:** see `C1_C2_REPORT.md` §10. Also:
   - FIVES annotation style;
   - FIVES FOV check order (the first 20 by index are all category A; the extra check covers D, G and N);
   - LWNet comparison approximate.

## 8. Exact next step

1. **On FIVES approval:** run item 7.1 in the background (≈ 4 h). Arm a watcher on the log, using `Traceback|Error` as failure signals plus the process exiting. Expect 200 files in `reports/research/capstone_pilot/fives/`.
2. **Then analyse:** run `.venv/Scripts/python.exe scripts/research/capstone_pilot/eval_external.py fives-analyze` → `fives_summary.json`. It must say `status: COMPLETE`.
3. **Then write `FIVES_REPORT.md`:**
   - the 4 confirmatory verdicts verbatim, with Holm;
   - AC4 overall and per category (image-bootstrap CIs);
   - exploratory Dice and t = 0.5;
   - the native-resolution diagnostic labelled DIAGNOSTIC ONLY;
   - **no transfer claim from AC4 numbers** (A2 item 2).

   Then one AI-assisted critic round, then commit.
4. **AC5 demo:** run `predict_vessels.py` on, e.g., HRF `06_h` with `--gt`/`--fov` (outputs under `reports/research/capstone_pilot/demo/`), plus one FIVES test image *after* `fives-run`. Check the 6 GB GPU fit and the timing.
5. **Final capstone report** covering AC1–AC6, with figures:
   - the training-label curve with both readouts, Dice and AP;
   - Δ by budget;
   - demo overlays.

## 9. Resumption instructions

**Read, in this order:**
1. the project rules file;
2. this file;
3. DR-001 §8–§10;
4. `C1_C2_REPORT.md`;
5. `FIVES_SPEC.md`, including §7–§8.

**Do not redo:**
- anything committed above;
- the A2 triage;
- the C1/C2 critic round (final, no open consequential finding);
- `deliverable` (write-once; HRF test scored once);
- `fives-check` and `fives-bench`;
- the AI-assisted reviews of `eval_external.py` and `predict_vessels.py`.

**Never rerun a completed run.** Do not open any FIVES label outside `fives-run`.
