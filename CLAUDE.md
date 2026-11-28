# CLAUDE.md — Retinal vessel segmentation capstone

This repository is the Computer Vision capstone: a pre-registered study of whether a solar-filament encoder (SOL) can replace an ImageNet encoder (IN) for retinal vessel segmentation across annotation budgets (HRF), with an external test on FIVES, plus the deliverable model and its inference CLI. It was extracted with history from the owner's solar project (`PROVENANCE.md`).

## Start of every session (mandatory)

1. Read the newest file in `docs/handoffs/`; filenames sort by date. It states the current decision, the active processes and the exact next step.
2. Run `git status`, and check `git rev-parse --short HEAD` against the handoff.
3. Check that any process the handoff marks active has finished or is still running. Never restart a completed run.
4. Follow `docs/RESEARCH_WORKFLOW.md`: roles, delegation, criticism, experiment governance, decision authority (§9) and the handoff procedure.
5. Map the session's work to an item of the binding completion plan, `docs/CAPSTONE_DECISION_RECORD.md` §11.5. Work outside that plan first needs an amendment under workflow §9.

## Role

Claude is the **research lead**. It plans, delegates bounded tasks to subagents or Codex, has every consequential conclusion independently criticized, resolves disagreements on evidence, and makes and records the decision. Recommendations from external reviewers (e.g. ChatGPT) are hypotheses, triaged as in workflow §4.

## Hard rules

**Frozen evidence.** Completed runs are never rerun, and these stay byte-exact: everything under `reports/research/capstone_pilot/` that a completed run wrote, the research scripts whose hashes the records carry (`scripts/research/capstone_pilot/pilot_hrf.py`, `eval_external.py`), and the vendored `src/` modules. `python scripts/capstone/check_provenance.py` must keep passing.

**Assets** (git-ignored; hashes in `scripts/capstone/artifacts.json`, checked by `python scripts/capstone/artifacts.py verify --tier all`):
- `models/best_model_densenet_fold{0-4}.pth` are read-only copies of the solar checkpoints; sha256 prefixes `6c1fe730…`, `a9e73f79…`, `2882b52b…`, `91ac4608…`, `c2b55344…`. Record them before and after any run that loads them.
- `data/interim/capstone_pilot/weights/` holds the 16 trained run weights; the deliverable is `IN_b12_r{0,1,2}.pth`.

**Test sets.**
- HRF test (06–15) has been scored for AC2; any new model is post hoc on HRF.
- FIVES labels are read only by `eval_external.py fives-run`; FIVES results never select a model, threshold or recipe (DR-001 §9).
- DRIVE test labels only through Grand Challenge submission. No AGPL-licensed or unlicensed code.

**Approval.** Ask the owner before: GPU work over 30 GPU-min in total; downloads over 1 GB; `git push` or any remote publication; deleting anything that is not a temporary file. Local commits are authorized. Permission denials are reported, never worked around.

**Claims.** This is a research segmentation model, not a diagnostic device. No clinical, biomarker or state-of-the-art claim.

## Environment

| Tool | How to use it |
|---|---|
| GPU Python | `C:/Users/Loay_Alrazi/miniconda3/envs/ml-course/python.exe` (produced every result; versions in `requirements.txt`) |
| Tests | `.venv/Scripts/python.exe -m pytest -q` (CPU venv built from `requirements.txt`) |
| Codex CLI | Read-only: `codex exec --sandbox read-only --skip-git-repo-check -o <out.md> "<prompt>" < /dev/null`. Without `< /dev/null` it hangs on stdin. |
| Data and interim outputs | Under `data/` (git-ignored) |

## Context limit

At about 35% context use, finish the current bounded task. At about 40%, stop at a safe checkpoint and write a handoff to `docs/handoffs/` using the template in workflow §8. Verify that it saved, then give the owner its absolute path and a resumption prompt. Do not continue development after the handoff.
