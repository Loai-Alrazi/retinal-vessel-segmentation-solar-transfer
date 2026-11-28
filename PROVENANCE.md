# Provenance

This repository was extracted on 2026-11-28 from the owner's solar-filament project (local repository `Projects_and_Homeworks/Solar_Filament_Panoptic_Segmentation`, branch `audit/comprehensive-remediation`, HEAD `8a17781`). The decision is DR-001 §11.4 (`docs/CAPSTONE_DECISION_RECORD.md`).

## How it was extracted

`git filter-repo --paths-from-file` was run on a fresh `--no-local` clone, with a path allow-list (below). Every file is byte-identical to its source version: 285 blobs compared, all equal. Commit dates, authors, messages and order are preserved, so the order in which pre-registrations and results were committed remains visible here. Only the commit hashes changed; the map below links them to the source repository, which is kept unchanged as the hash-level anchor.

**Allow-list:**

- `src/models/segmenter.py`
- `src/models/losses.py`
- `src/inference/predictor.py`
- `src/data/preprocessor.py`
- `src/utils/sliding_window.py`
- `scripts/research/capstone_pilot/`
- `scripts/capstone/`
- `tests/test_eval_external.py`
- `tests/test_predict_vessels.py`
- `tests/test_model_and_loss.py`
- `tests/test_artifacts.py`
- `tests/test_fives_tables.py`
- `pytest.ini`
- `reports/research/capstone_pilot/`
- `docs/CAPSTONE_DECISION_RECORD.md`
- `docs/CAPSTONE_DECISION_MEMO.md`
- `docs/CAPSTONE_PROJECT_SELECTION.md`
- `docs/RESEARCH_WORKFLOW.md`
- `docs/handoffs/`
- `docs/archive/PROJECT_HANDOFF_RETINAL_VESSEL_AI.md`

## Commit map (source → this repository)

Hashes cited inside documents (for example `68e1e94` or `5af3efc`) refer to the **source** repository; use this table to translate them.

| Source | Here | Date | Subject |
|---|---|---|---|
| `049ba24` | `f640b1a` | 2026-11-23 | fix: close audit regressions in PQ and Stage-2 gating |
| `1733ecc` | `a2a4efe` | 2026-11-28 | docs: DR-001 §11.8 record audit — width-recall deviation, Stage 1 timing, rule-based demo, count corrections |
| `292e2c6` | `3d919eb` | 2026-11-28 | docs: CAPSTONE_REPORT draft (FIVES placeholders) — drafted by subagent, lead-reviewed |
| `2ac5783` | `10ea1a1` | 2026-11-28 | docs: interim handoff — durable location of new-repo drafts |
| `2fe0e55` | `135301a` | 2026-11-27 | research: DR-001 Amendment A2 — FIVES independence, controlled external contrast, NI procedure, AC2 aggregation |
| `34ae992` | `1726d9a` | 2026-11-28 | docs: interim handoff — FIVES resuming, A4 completion plan in force |
| `3e883db` | `acfe1dd` | 2026-11-27 | research: FIVES external-evaluation pre-registration |
| `524a7f9` | `18334cb` | 2026-11-28 | feat: provenance check — every recorded script/eval hash matches a committed script version |
| `53518fa` | `15ac117` | 2026-11-28 | docs: DR-001 §11.9 post-FIVES decisions — no preprocessing change, no new external set, plan unchanged |
| `5af3efc` | `c2b5cbc` | 2026-11-28 | research: FIVES_SPEC Amendment A4 — label-format guard lower bound 0.01 -> 0.001 |
| `5f2dedf` | `9feac16` | 2026-11-28 | feat: FIVES table generator and report figures (training-label curve, delta by budget, AC4 by category, demo) |
| `68e1e94` | `35845f2` | 2026-11-27 | research: C1/C2 pre-registration and pilot_hrf implementation |
| `6ac9329` | `05a11ca` | 2026-11-28 | docs: handoff — C1/C2 reported, AC2 PASS, FIVES ready for approval |
| `8a17781` | `04e6bbb` | 2026-11-28 | docs: resolve critic round on FIVES_REPORT and CAPSTONE_REPORT (M1, M4) |
| `9c299b6` | `90c8fac` | 2026-11-27 | docs: handoff — C1/C2 running, FIVES pre-registered |
| `9ceaa79` | `9fe2b60` | 2026-11-28 | research: C1/C2 results, AC2 deliverable, FIVES check/bench, FIVES Amendment A3 |
| `9d75a67` | `a235e66` | 2026-11-28 | feat: capstone artifact hash manifest (deliverable / audit / data tiers) and verifier |
| `b15f274` | `5e7f255` | 2026-11-23 | feat: SOTA Top-2 solution for Kaggle Solar Filament Panoptic Segmentation |
| `b58f800` | `4431f5e` | 2026-11-28 | research: FIVES results (200 records, COMPLETE), FIVES_REPORT, rule-based demo, final report candidate |
| `b7f91c3` | `d200f8d` | 2026-11-23 | feat: shared inference path, official PQ evaluator, proximity grouping and test-map cache |
| `dcb8028` | `57e091e` | 2026-11-27 | research: capstone selection (DR-001), HRF Stage 1 pilot records and workflow |
| `dced148` | `69c4379` | 2026-11-27 | research: eval_external — HRF deliverable (AC2) and FIVES evaluation per FIVES_SPEC |
| `df0121b` | `e793bc4` | 2026-11-28 | docs: DR-001 Amendment A4 — FIVES approved, C3 closed, capstone repo architecture, completion plan; workflow §9 decision authority |
| `e6afe8b` | `a5f1d93` | 2026-11-23 | fix: audit security, evaluation, and reproducibility |
| `f6d4869` | `63a3c23` | 2026-11-27 | feat: predict_vessels CLI for the capstone deliverable (AC5) |

## Code hashes in the run records

Each record stores sha256(file bytes)[:16] of the script that wrote it: `script_sha`, `pilot_script_sha` or `eval_sha`. `python scripts/capstone/check_provenance.py` matches every recorded hash to a committed version of its script; at extraction, 418 of 418 matched.

Some records were written while the script's working copy had CRLF line endings (Windows autocrlf), so the check accepts either line-ending form and reports which one matched. `.gitattributes` sets `*.py -text`, so a fresh clone checks scripts out byte-for-byte; for example, `pilot_hrf.py` hashes to the records' `778916060bc49ad8`.

The Stage 1 (b1) records predate the `script_sha` field. Their code identity rests on the commit that added them (source `dcb8028`).

## What was deliberately left out

- **The solar project's own code, data, submissions and research.** It stays in the source repository. Only the 5 `src/` modules the capstone imports were vendored, and they are frozen.
- **A file in the source repository's root commit that hard-codes a credential.** It is outside the allow-list. A secret scan of this repository's full history found no credential.

## Local assets

The git-ignored weights, solar checkpoints and dataset archives were copied, not moved, from the source repository. Their sha256 values are in `scripts/capstone/artifacts.json`; check them with `python scripts/capstone/artifacts.py verify --tier all`. The solar checkpoints `models/best_model_densenet_fold{0-4}.pth` are read-only inputs, with sha256 prefixes `6c1fe730`, `a9e73f79`, `2882b52b`, `91ac4608` and `c2b55344`.

## Regenerating outputs (migration check, 2026-11-28)

In this repository, the following were regenerated and compared with the committed versions:
- `c1c2_tables.py`, `fives_tables.py` and `pilot_hrf.py analyze`: no difference.
- `eval_external.py fives-analyze`: one difference, the `eval_sha` stamp in `fives_summary.json`.

That stamp records the hash of the script that ran the analysis. The committed summary was written from a working copy with CRLF line endings (`b7a7ef8fabd3d377`). A fresh checkout here has LF endings (`4b4b8018614bdde4`), which is the same committed script in its LF form. Every value in the file is identical. The committed version is kept.
