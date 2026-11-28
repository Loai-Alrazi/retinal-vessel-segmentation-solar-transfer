# Handoff — 2026-11-27 20:52 — Capstone decision made; C1 awaiting approval

**Why this handoff was written:** the 40% context rule in the project rules file.

**Session:** 99ef9c96-4890-44b2-b4bf-9a17833f92dd. This document is self-contained.

## 1. Objective and current decisions

**Objective.** Deliver a strong, original, reproducible Computer Vision capstone, with minimal extra training and development, that reuses the solar-filament segmentation project:
- DenseNet121-UNet `TimmUNet`, with 5 E01 fold checkpoints;
- inference code: sliding window, Hann blending, TTA;
- losses and metrics.

**Decision DR-001: `docs/CAPSTONE_DECISION_RECORD.md`.** The capstone is **retinal vessel segmentation**, framed as:
> How much annotation does native-resolution vessel segmentation need, and does solar-filament pretraining reduce it?

- ARCADE is not pursued.
- The independent critic **concurred**, reaching A on its own.

**Records it supersedes:**
- the conditional decision tree in `docs/CAPSTONE_DECISION_MEMO.md` §7;
- the "fail → ARCADE" branch.

## 2. Methodology

Permanent workflow:
- The project rules file: auto-loaded; holds the hard rules.
- `docs/RESEARCH_WORKFLOW.md`: roles, delegation, criticism, experiment governance, the anti-loop rule and the handoff template.

No deviations from it have been agreed with the owner.

## 3. Completed work and verified evidence

**Earlier research (do not redo):**
- `docs/CAPSTONE_PROJECT_SELECTION.md`, superseded.
- `docs/CAPSTONE_DECISION_MEMO.md`: ARCADE label scope, scorer defects (verified from code), Kukačka evidence, a same-method characterization of the datasets.

**HRF pilot Stage 1. Done; do not rerun.**
- Setup: 15 runs = IN / SOL / SOLF × 5 replicates, one training image, 1.82 GPU-h.
- Report: `reports/research/capstone_pilot/STAGE1_REPORT.md`.
- Raw records: `runs/*.json`, `summary.json`, `stage1_diagnostics.json`.

Results:
- **SOL − IN Dice:** +0.17 pp, CI [−0.27, +0.53]. Verdict NOT SUPPORTED. Non-inferior.
- **AP:** +1.07 pp in 5/5 replicates (exploratory).
- **SOLF:** worse and less stable.
- **IN baseline:** 0.793 test Dice from one image.

All integrity checks passed:
- the code that ran matches the current code;
- encoder and decoder hashes recomputed;
- crop plans identical across arms;
- checkpoints unchanged.

**Critic round for DR-001: complete.** The resolution table is in DR-001 §7. Changes it produced:
- Stage 1's M1 wording is now scoped to "shared recipe / this sampling recipe";
- C1 spec: threshold grid step 0.025; AP pre-registered as the secondary metric; oracle-threshold sensitivity analysis.

**Scripts:**
- `scripts/research/capstone_pilot/pilot_hrf.py`: subcommands `bench | run | zeroshot | analyze`.
- `scripts/research/capstone_pilot/stage1_diagnostics.py`: read-only.

## 4. Git state

- **Branch:** `audit/comprehensive-remediation`.
- **HEAD:** `6f50130`.
- **Nothing was committed or pushed this session.**

**Working tree:**
- `M reports/experiments/EXPERIMENT_LOG.md`: pre-existing, from before this research.
- Untracked: the project rules file, `docs/B1_PROTOCOL.md`, `docs/CAPSTONE_DECISION_MEMO.md`, `docs/CAPSTONE_DECISION_RECORD.md`, `docs/CAPSTONE_PROJECT_SELECTION.md`, `docs/RESEARCH_DIAGNOSIS_AND_PLAN.md`, `docs/RESEARCH_WORKFLOW.md`, `docs/handoffs/`, `reports/research/`, `scripts/research/`.

The owner should decide whether to commit them. Committing needs approval.

## 5. Assets

**Checkpoints.** sha256 prefixes, verified unchanged at 20:4x today:

| File | sha256 prefix |
|---|---|
| `models/best_model_densenet_fold0.pth` | `6c1fe730e84ec19c` |
| fold1 | `a9e73f79bdb9fc86` |
| fold2 | `2882b52b82e6cbc8` |
| fold3 | `91ac4608272d4c76` |
| fold4 | `c2b55344d612e108` |
| `../Retinal_Vessel_AI_Diagnostic_System/models/pretrained_filament_densenet.pth` | a copy of fold 2 (`2882b52b…`) |
| ImageNet cache `C:/Users/Loay_Alrazi/.cache/torch/hub/checkpoints/densenet121-a639ec97.pth` | `a639ec97…` |

**Datasets:**
- `data/external/hrf/{images,manual,fov}`: 45 images each, 180 MB, CC BY 4.0, git-ignored.
- Split (LWNet): training pool 01–04, validation 05, test 06–15 × {dr, g, h}.

**Stage 1 trained weights: none were saved, by design.** Every future run must save its weights.

## 6. Active processes

None. Stage 1 (task `blgreh7jx`) and the independent critic (`bv7b06m5d`) have finished.

The fact-check subagent was still running when this was written. Its result arrives only in session 99ef9c96. If that session ended first, see §7 item 3.

## 7. Open findings, risks and unresolved decisions

**Awaiting owner approval:**
1. **C1** (≈ 1.1 GPU-h).
2. **C2** (≈ 1.2 GPU-h).

**Owner value judgment.** If C1 and C2 are both null on Dice, the contribution becomes:
- a label-efficiency curve;
- a pre-registered negative transfer result;
- a ranking-versus-operating-point analysis.

The lead still prefers retina in that case, on cost and reliability. The owner may weigh ARCADE's novelty differently; see DR-001 §7, item 1.

**Fact-check: DONE**, recorded in DR-001 §7. Do not rerun it. It produced three changes:
- **AC2 set:** Dice ≥ 0.80 and AUC ≥ 0.975, from LWNet's HRF results of 0.8103 / 0.9825.
- **Novelty narrowed to the solar source domain.** Label-efficient segmentation (ESRVS, YoloCurvSeg) and synthetic curvilinear pretraining (FreeCOS) already exist.
- **FIVES:** 1.76 GB, CC BY 4.0, so downloading it needs approval.

**External dataset for AC4.** Not yet chosen: FIVES, CHASE_DB1, or the DRIVE training labels. A download over 1 GB needs approval.

**Housekeeping, owner action:**
- delete `D:/ext_repos_tmp/{arcade, cldice, dvu}`: temporary clones; my deletion was blocked;
- the ARCADE scorer demo is moot now that ARCADE is not pursued.

**Limitations to carry into the report:**
- shared-recipe scope;
- threshold noise;
- runs are not bit-deterministic;
- the AP pixel subsample.

## 8. Exact next step

**Implement the C1 code changes in `pilot_hrf.py`.** About 30–40 lines; no GPU.

1. Add a `--window 1/16` budget mode: one 876 × 584 labelled window per replicate, at a seeded position (seed 30000+r) with ≥ 90% FOV, cropped from that replicate's training image.
2. Draw training images **without replacement** across replicates, by a seeded permutation of the 12-image pool.
3. Use a threshold grid of 0.05–0.95 in steps of 0.025.
4. Save final weights to `data/interim/capstone_pilot/weights/{run}.pth`.
5. In `analyze`, add AP as the pre-registered secondary metric and the oracle-threshold test-Dice sensitivity analysis.
6. Leave Stage 1 records and their analysis untouched. The new runs use new names, for example `IN_w16_r{r}`.

**Then:**
- one independent read-only verification of the diff, as in workflow §2;
- `bench` for cost;
- **ask the owner for approval of C1 (≈ 1.1 GPU-h) and C2 (≈ 1.2 GPU-h)**;
- run C1, then `analyze`.

**Acceptance for this step:**
- the diff passes independent verification with no consequential issue still open;
- the Stage 1 analysis reproduces exactly (rerun `analyze`, then compare `summary.json`);
- the C1 pre-registration section is added to `STAGE1_REPORT.md` or to a new `C1_SPEC.md` **before** any run.

## 9. Resumption instructions

**Read, in this order:**
1. the project rules file;
2. this file;
3. `docs/CAPSTONE_DECISION_RECORD.md`;
4. `reports/research/capstone_pilot/STAGE1_REPORT.md`.

Read the memo only for ARCADE details.

**Do not redo:**
- the capstone search;
- the ARCADE scorer audit;
- the Kukačka review;
- Stage 1 runs or diagnostics;
- the critic round for DR-001.

**Start at §8.**
