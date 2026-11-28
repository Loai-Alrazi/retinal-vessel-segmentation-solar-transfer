# Handoff — 2026-11-28 05:00 — Capstone DONE; owner publication decisions pending

**Why written:** final closure (DR-001 §11.5 M6). Session 4. Self-contained. Commit hashes in this file refer to **this** repository unless marked "source"; `PROVENANCE.md` maps source hashes.

## 1. Objective and current decisions

**Objective:** the CV capstone, a pre-registered retinal vessel segmentation transfer study (solar-filament encoder vs ImageNet) with a deliverable model and an external test.

**Binding record:** `docs/CAPSTONE_DECISION_RECORD.md`.
- §11 (A4) holds the completion plan, the WON'T list and the stopping conditions.
- §11.9 records the post-FIVES decisions.
- §11.10 records the completion status. **All of M1–M6 are DONE, so the capstone is DONE.**

## 2. Methodology

`docs/RESEARCH_WORKFLOW.md`, including §9 (decision authority, completion discipline). No owner-agreed deviations.

## 3. Results (M)

**HRF verdicts:**

| Budget | Verdict |
|---|---|
| w16 (C1) | HARMFUL (−6.22 pp) |
| b1 (Stage 1 pilot) | NOT SUPPORTED |
| b12 (C2) | NOT SUPPORTED, NON-INFERIOR |

**AC2: PASS** (0.8149 / 0.9847).

**FIVES (`reports/research/capstone_pilot/FIVES_REPORT.md`):**
- **Confirmatory family:** AP w16 and AP b12 NOT CONFIRMED; Dice harm w16 NOT REPLICATED; Dice NI b12 NOT SHOWN. All Holm-adjusted p ≥ 0.29, so the external test is inconclusive.
- **AC4:** Dice 0.4023 [0.3655, 0.4395], AUC 0.8737.
- **DIAGNOSTIC ONLY:** native resolution scored +25.64 pp Dice over the pre-registered rescaling, on 98/100 paired images. No choice was changed (DR-001 §9).

**AC status (`CAPSTONE_REPORT.md` §8):**

| AC | Status |
|---|---|
| AC1 | MET, with one exception (Stage 1 has no script hash) |
| AC2 | PASS |
| AC3 | MET, qualified (b1's pre-registration is not commit-evidenced) |
| AC4 | MET |
| AC5 | MET |
| AC6 | MET |

## 4. Git state

**This repository** (`Projects_and_Homeworks/Retinal_Vessel_AI_Diagnostic_System`):
- branch `main`, local only, never pushed;
- 25 extracted commits plus the closure commits;
- `git status` is clean apart from the git-ignored `.venv/`, `data/` and `models/`;
- the owner's pre-existing `PROJECT_HANDOFF.md` is left untouched and excluded locally via `.git/info/exclude`.

**Source solar repository:**
- branch `audit/comprehensive-remediation`, HEAD `ee140ce`;
- its project rules file now points here;
- no branch was moved and nothing was deleted or pushed.

## 5. Assets

- **Copies in this repository:**
  - `models/best_model_densenet_fold{0-4}.pth`, solar checkpoints, read-only: `6c1fe730`, `a9e73f79`, `2882b52b`, `91ac4608`, `c2b55344`;
  - `data/interim/capstone_pilot/weights/` (16 run weights);
  - `data/external/{hrf,fives,fives_download}`.

  All 31 verify (`python scripts/capstone/artifacts.py verify --tier all`).
- **Originals:** unchanged in the solar repository.
- **Environments:**
  - `.venv` (CPU, built from `requirements.txt`) runs the tests;
  - the GPU env is `ml-course`.

## 6. Active processes

None.

## 7. Owner decisions (consolidated; nothing below is required for DONE)

| # | Decision | Lead recommendation |
|---|---|---|
| 1 | **Revoke the Kaggle token** hard-coded in the solar repository's root commit (source `b15f274`, `scripts/auto_evaluate_and_submit.py`). Never push that history as it is. | Do it now; independent of the capstone |
| 2 | **Push this repository** to a remote of your choice (for example a new private GitHub repo). | Yes: the history is credential-free (scanned) |
| 3 | **Weights release.** Deliverable tier: 3 files, ≈ 165 MB. Audit tier: ≈ 1.5 GB, including weights derived from your solar checkpoints. | Release the deliverable tier. Release the audit tier only if the solar competition's data terms allow derived weights |
| 4 | **Code licence** for this repository. | MIT or BSD-3; the vendored `src/` is your own code |
| 5 | **Rename the folder** `Retinal_Vessel_AI_Diagnostic_System`, since "Diagnostic" conflicts with the report's no-clinical-claims rule. | Optional; for example `Retinal_Vessel_Segmentation_Capstone` |
| 6 | **Optional solar-repository clean-up:** a commit that removes capstone-only paths from its HEAD (history keeps them), and deletion of duplicated data there (`data/external/{hrf,fives,fives_download}`, `data/interim/capstone_pilot`; ≈ 5 GB). | Optional; only after the push in item 2 |
| 7 | **Housekeeping:** `D:/ext_repos_tmp/{arcade,cldice,dvu}`, from session 2. | Delete |

## 8. Exact next step

None within scope. The capstone is DONE (DR-001 §11.10). On the owner's answers to §7, execute items 2–7 as instructed.

New scientific work needs a new owner-approved scope recorded as a DR-001 amendment. These candidates are recorded only as future work (DR-001 §11.9), and the WON'T list stands:
- a pre-registered test of native versus rescaled preprocessing on a new, untouched external set;
- more replicates for the FIVES contrasts;
- C3.

## 9. Resumption instructions

**Read:**
1. the project rules file;
2. this file;
3. DR-001 §11;
4. `CAPSTONE_REPORT.md`.

**Do not redo:**
- any run or report;
- the extraction or migration tests;
- any critic round.

Never rerun completed runs. Never use FIVES to select anything.
