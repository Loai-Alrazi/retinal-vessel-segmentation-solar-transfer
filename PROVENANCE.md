# Provenance

This repository was extracted on 2026-11-28 from the owner's solar-filament project (local repository `Projects_and_Homeworks/Solar_Filament_Panoptic_Segmentation`, branch `audit/comprehensive-remediation`, HEAD `8a17781`). The decision is DR-001 §11.4 (`docs/CAPSTONE_DECISION_RECORD.md`).

## How it was extracted

`git filter-repo --paths-from-file` was run on a fresh `--no-local` clone, with a path allow-list (below). Every file is byte-identical to its source version: 285 blobs compared, all equal. At extraction, commit dates, authors, messages and order were preserved, so the order in which pre-registrations and results were committed remains visible here. Only the commit hashes changed; the map below links them to the source repository, which is kept unchanged as the hash-level anchor.

**Later rewrite.** The commit messages were rewritten on 2026-11-28, after publication: AI co-author trailers and AI product names were removed. Dates, authors, committers, order and every file's content stayed identical. See "History rewrite" at the end of this file. The commit IDs below are the post-rewrite IDs.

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
| `1733ecc` | `6d3949f` | 2026-11-28 | docs: DR-001 §11.8 record audit — width-recall deviation, Stage 1 timing, rule-based demo, count corrections |
| `292e2c6` | `8a1707e` | 2026-11-28 | docs: CAPSTONE_REPORT draft (FIVES placeholders) — drafted by subagent, lead-reviewed |
| `2ac5783` | `834233f` | 2026-11-28 | docs: interim handoff — durable location of new-repo drafts |
| `2fe0e55` | `7ac942b` | 2026-11-27 | research: DR-001 Amendment A2 — FIVES independence, controlled external contrast, NI procedure, AC2 aggregation |
| `34ae992` | `f36e1af` | 2026-11-28 | docs: interim handoff — FIVES resuming, A4 completion plan in force |
| `3e883db` | `64729c5` | 2026-11-27 | research: FIVES external-evaluation pre-registration |
| `524a7f9` | `af81eaf` | 2026-11-28 | feat: provenance check — every recorded script/eval hash matches a committed script version |
| `53518fa` | `f83d98a` | 2026-11-28 | docs: DR-001 §11.9 post-FIVES decisions — no preprocessing change, no new external set, plan unchanged |
| `5af3efc` | `3332263` | 2026-11-28 | research: FIVES_SPEC Amendment A4 — label-format guard lower bound 0.01 -> 0.001 |
| `5f2dedf` | `3608e68` | 2026-11-28 | feat: FIVES table generator and report figures (training-label curve, delta by budget, AC4 by category, demo) |
| `68e1e94` | `ea7e3ad` | 2026-11-27 | research: C1/C2 pre-registration and pilot_hrf implementation |
| `6ac9329` | `2f41c80` | 2026-11-28 | docs: handoff — C1/C2 reported, AC2 PASS, FIVES ready for approval |
| `8a17781` | `045b701` | 2026-11-28 | docs: resolve critic round on FIVES_REPORT and CAPSTONE_REPORT (M1, M4) |
| `9c299b6` | `8a531d8` | 2026-11-27 | docs: handoff — C1/C2 running, FIVES pre-registered |
| `9ceaa79` | `3b059cf` | 2026-11-28 | research: C1/C2 results, AC2 deliverable, FIVES check/bench, FIVES Amendment A3 |
| `9d75a67` | `45c52ca` | 2026-11-28 | feat: capstone artifact hash manifest (deliverable / audit / data tiers) and verifier |
| `b15f274` | `5e7f255` | 2026-11-23 | feat: SOTA Top-2 solution for Kaggle Solar Filament Panoptic Segmentation |
| `b58f800` | `1154e61` | 2026-11-28 | research: FIVES results (200 records, COMPLETE), FIVES_REPORT, rule-based demo, final report candidate |
| `b7f91c3` | `d200f8d` | 2026-11-23 | feat: shared inference path, official PQ evaluator, proximity grouping and test-map cache |
| `dcb8028` | `57e091e` | 2026-11-27 | research: capstone selection (DR-001), HRF Stage 1 pilot records and workflow |
| `dced148` | `4cc9b56` | 2026-11-27 | research: eval_external — HRF deliverable (AC2) and FIVES evaluation per FIVES_SPEC |
| `df0121b` | `97ef85a` | 2026-11-28 | docs: DR-001 Amendment A4 — FIVES approved, C3 closed, capstone repo architecture, completion plan; workflow §9 decision authority |
| `e6afe8b` | `a5f1d93` | 2026-11-23 | fix: audit security, evaluation, and reproducibility |
| `f6d4869` | `cdfa52e` | 2026-11-27 | feat: predict_vessels CLI for the capstone deliverable (AC5) |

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

## History rewrite (2026-11-28)

On 2026-11-28, after publication, every commit message in this repository was rewritten:
- **Removed:** AI co-author trailers and AI product names.
- **Added:** a neutral `Assisted-by: AI coding assistant` trailer on the affected commits, keeping the disclosure (see README "AI assistance").

Nothing else changed. Verified pairwise for all 35 commits:
- the trees (all file contents, including pre-registrations, run records and scripts) are identical;
- author and committer names, emails and timestamps are identical;
- the parent order is identical.

The "Here" column above uses the new IDs. Commit IDs of this repository cited in documents written before the rewrite (handoffs, DR-001 §11–§12) are pre-rewrite IDs; translate them with this table. Source-repository IDs are unaffected.

| Before | After | Date and subject |
|---|---|---|
| `01cf04f` | `f1e5945` | 2026-11-28 release: DR-001 §12.4 — weight redistribution resolved; no public weights, CC BY-NC label withdrawn |
| `04e6bbb` | `045b701` | 2026-11-28 docs: resolve critic round on FIVES_REPORT and CAPSTONE_REPORT (M1, M4) |
| `059c4d7` | `1468907` | 2026-11-28 chore: standalone capstone repository — README, project rules file, requirements, provenance, git attributes |
| `05a11ca` | `2f41c80` | 2026-11-28 docs: handoff — C1/C2 reported, AC2 PASS, FIVES ready for approval |
| `0c983dc` | `c84382a` | 2026-11-28 docs: neutral tool-agnostic wording for reviews and delegation; project rules file kept local |
| `10ea1a1` | `834233f` | 2026-11-28 docs: interim handoff — durable location of new-repo drafts |
| `135301a` | `7ac942b` | 2026-11-27 research: DR-001 Amendment A2 — FIVES independence, controlled external contrast, NI procedure, AC2 aggregation |
| `15ac117` | `f83d98a` | 2026-11-28 docs: DR-001 §11.9 post-FIVES decisions — no preprocessing change, no new external set, plan unchanged |
| `1726d9a` | `f36e1af` | 2026-11-28 docs: interim handoff — FIVES resuming, A4 completion plan in force |
| `18334cb` | `af81eaf` | 2026-11-28 feat: provenance check — every recorded script/eval hash matches a committed script version |
| `277f6bc` | `906cf2d` | 2026-11-28 release: DR-001 A5 — finalize unchanged, CLI rescaling note, MIT code / CC BY-NC deliverable weights, audit tier withheld |
| `35845f2` | `ea7e3ad` | 2026-11-27 research: C1/C2 pre-registration and pilot_hrf implementation |
| `3d919eb` | `8a1707e` | 2026-11-28 docs: CAPSTONE_REPORT draft (FIVES placeholders) — drafted by subagent, lead-reviewed |
| `4431f5e` | `1154e61` | 2026-11-28 research: FIVES results (200 records, COMPLETE), FIVES_REPORT, rule-based demo, final report candidate |
| `4923709` | `884913c` | 2026-11-28 docs: handoff — release-ready (DR-001 A5), owner publication approvals pending |
| `57e091e` | `57e091e` | 2026-11-27 research: capstone selection (DR-001), HRF Stage 1 pilot records and workflow |
| `5e7f255` | `5e7f255` | 2026-11-23 feat: SOTA Top-2 solution for Kaggle Solar Filament Panoptic Segmentation |
| `62805f3` | `2bba24b` | 2026-11-28 docs: handoff — published (public repo, release v1.0.0 deliverable weights), verified from public artifacts |
| `63a3c23` | `cdfa52e` | 2026-11-27 feat: predict_vessels CLI for the capstone deliverable (AC5) |
| `69c4379` | `4cc9b56` | 2026-11-27 research: eval_external — HRF deliverable (AC2) and FIVES evaluation per FIVES_SPEC |
| `7e179f7` | `0f2e99b` | 2026-11-28 docs: capstone DONE — DR-001 §11.10 completion status, report FINAL, closure handoff (M6) |
| `90c8fac` | `8a531d8` | 2026-11-27 docs: handoff — C1/C2 running, FIVES pre-registered |
| `93c39f6` | `be7559f` | 2026-11-28 docs: README — deliverable weights published as release v1.0.0 (non-commercial research use) |
| `9fe2b60` | `3b059cf` | 2026-11-28 research: C1/C2 results, AC2 deliverable, FIVES check/bench, FIVES Amendment A3 |
| `9feac16` | `3608e68` | 2026-11-28 feat: FIVES table generator and report figures (training-label curve, delta by budget, AC4 by category, demo) |
| `a235e66` | `45c52ca` | 2026-11-28 feat: capstone artifact hash manifest (deliverable / audit / data tiers) and verifier |
| `a2a4efe` | `6d3949f` | 2026-11-28 docs: DR-001 §11.8 record audit — width-recall deviation, Stage 1 timing, rule-based demo, count corrections |
| `a5f1d93` | `a5f1d93` | 2026-11-23 fix: audit security, evaluation, and reproducibility |
| `acfe1dd` | `64729c5` | 2026-11-27 research: FIVES external-evaluation pre-registration |
| `c2b5cbc` | `3332263` | 2026-11-28 research: FIVES_SPEC Amendment A4 — label-format guard lower bound 0.01 -> 0.001 |
| `d200f8d` | `d200f8d` | 2026-11-23 feat: shared inference path, official PQ evaluator, proximity grouping and test-map cache |
| `e793bc4` | `97ef85a` | 2026-11-28 docs: DR-001 Amendment A4 — FIVES approved, C3 closed, capstone repo architecture, completion plan; workflow §9 decision authority |
| `ef41fce` | `05b2fae` | 2026-11-28 release: DR-001 §12.5 — ImageNet initialization established by runtime evidence; deliverable weights public (non-commercial), solar-derived withheld |
| `f4f2fc0` | `ae9e11d` | 2026-11-28 docs: provenance note — regeneration identical except the EOL form of the fives_summary eval_sha stamp |
| `f640b1a` | `f640b1a` | 2026-11-23 fix: close audit regressions in PQ and Stage-2 gating |
