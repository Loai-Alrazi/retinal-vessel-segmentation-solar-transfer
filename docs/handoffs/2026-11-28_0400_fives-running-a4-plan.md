# Handoff — 2026-11-28 04:00 — FIVES run resuming; A4 completion plan in force (interim)

**Why written:** interim safety checkpoint while a long approved run is active. Session 4. Self-contained.

## 1. Objective and current decisions
The retinal vessel capstone. The binding scope is **DR-001 §11 (A4)**, which:
- approves FIVES and keeps it unchanged;
- closes C3;
- judges the capstone sufficient;
- moves the capstone to an independent repository, extracted with history;
- sets completion plan M1–M6, the WON'T list and the stopping conditions.

§11.8 records audit corrections. Workflow §9 (decision authority, completion discipline) and the project rules' step 5 pointer are new.

## 2. Methodology
`docs/RESEARCH_WORKFLOW.md`. No owner-agreed deviations.

## 3. Completed this session (commits on `audit/comprehensive-remediation`)

| Commit | What |
|---|---|
| `df0121b` | DR-001 A4, workflow §9, project-rules pointer; AC5 CLI verified (HRF 06_h Dice 0.884916369 = deliverable record; 10.2 s, 2.0 GB) |
| `9d75a67` | `scripts/capstone/artifacts.py` + `artifacts.json`: 31 artifacts, tiers deliverable/audit/data, all verify |
| `524a7f9` | `scripts/capstone/check_provenance.py` + test. Every recorded `script_sha`/`eval_sha` matches a committed script version in LF or CRLF form |
| `5f2dedf` | `fives_tables.py`, `figures.py` (AI-assisted, lead-reviewed), HRF figures fig1, fig2, fig4 |
| `1733ecc` | DR-001 §11.8: width-recall deviation, Stage 1 timing, rule-based demo, count fixes |
| `5af3efc` | **FIVES_SPEC A4**: label guard 0.01 → 0.001 (`fives-run` halted at `122_G`, 121/200 done; fraction in [0.0095, 0.0100)). Committed before any further prediction |
| `292e2c6` | `CAPSTONE_REPORT.md` draft with `<<FIVES…>>` placeholders, lead-reviewed |

**Tests:** 56 pass. **Critic (A4):** AI-assisted review; brief and output in `data/interim/capstone_pilot/critic_a4_{brief,out}.md`.

**Owner security notice:** the solar root commit `b15f274` hard-codes a Kaggle token. The capstone extraction excludes that file.

## 4. Git state
Branch `audit/comprehensive-remediation`, HEAD `292e2c6` plus this handoff. Untracked:
- `reports/research/capstone_pilot/fives/`: records in progress;
- `demo/*.png`: large CLI outputs, kept out of git.

Nothing pushed.

## 5. Assets
- Solar sha256 is unchanged before and after the first run segment: `data/interim/capstone_pilot/solar_sha_{before,after}_fives.txt`.
- New-repo drafts (the project rules file, `README.md`, `requirements.txt`, `.gitignore`, `.gitattributes`) and `extract_capstone.sh` are kept durably in `data/interim/capstone_pilot/newrepo_drafts/` (git-ignored).

## 6. Active process
`eval_external.py fives-run --owner-approved` (resumed). Log `data/interim/capstone_pilot/fives_run_resume.log`; the last line is `exit=<rc>`. It writes `reports/research/capstone_pilot/fives/<stem>.json`, 200 expected. It is write-once and resumable: if interrupted, rerun the same command (completed images are skipped). Expected finish ≈ 05:30 +0300.

## 7. Open items, awaiting the owner at M6
- Push, and a weights release.
- Repository licence.
- Terms for releasing solar-derived weights.
- An optional solar end-state commit.
- Deletion of duplicated data and of `FIVES.rar`.
- Revoking the Kaggle token.

## 8. Exact next steps (DR-001 §11.5)
1. **Analyse.** When the log shows `exit=0` and 200 records exist:
   - record solar sha256 after the run;
   - run `.venv/Scripts/python.exe scripts/research/capstone_pilot/eval_external.py fives-analyze`; it must report `status: COMPLETE`;
   - run `fives_tables.py`, then `figures.py`.
2. **M3 demo** (GPU idle): run the CLI on HRF `12_g` and `09_dr` with `--native --gt --fov`, and on the FIVES lower-median and minimum stems from `fives_tables.md` with default scaling. Then `figures.py --demo-stems 12_g 09_dr <F_med> <F_min>`.
3. **M1.** Write `FIVES_REPORT.md`: verdicts verbatim, Holm, AC4, exploratory results, the diagnostic, and the guard deviation. Run one AI-assisted critic round, then commit.
4. **M2.** Extract with `extract_capstone.sh` (`core.longpaths`) into `Projects_and_Homeworks/Retinal_Vessel_AI_Diagnostic_System/`. Copy and verify the assets, add the new-repo files and `PROVENANCE.md` (commit map), and run migration tests 1–8.
5. **M4/M5.** Fill the report placeholders, run one critic round, finalize the README.
6. **M6.** Write the closure handoff and the consolidated owner requests.

## 9. Do not redo
- the A4 decisions or its critic round;
- the manifest, provenance and generator work;
- the 06_h AC5 check;
- completed FIVES records (write-once).

Never open FIVES labels outside `fives-run`.
