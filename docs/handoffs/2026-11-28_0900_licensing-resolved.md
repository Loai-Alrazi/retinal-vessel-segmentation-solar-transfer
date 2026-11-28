# Handoff — 2026-11-28 09:00 — Weight licensing resolved; owner authorizations pending

**Why written:** end of session 6. This handoff is self-contained and supersedes §5 and §6 of `2026-11-28_0700_release-ready.md`.

## 1. Decision
The capstone stays **DONE**. DR-001 **§12.4** resolves weight redistribution: no weight file is released publicly.

**Basis.** All 21 weight files descend from torchvision's ImageNet DenseNet121 checkpoint, for which no redistribution licence exists. torchvision's BSD-3-Clause covers code only and leaves weight permission to users. ImageNet's terms are non-commercial research and education.

**The withdrawn label.** "CC BY-NC 4.0" is withdrawn: a licensor cannot grant rights it does not hold.

**Policy by tier:**

| Asset | Policy |
|---|---|
| Code | MIT, public on push |
| Deliverable weights | Shared only privately with named academic evaluators under written non-commercial terms, if the owner accepts the residual risk |
| Audit tier | Not distributed |

**The audit block.** The SOL weights and solar checkpoints are additionally blocked by MAGFiLO's CC BY-NC licence and by Kaggle competition rules that have not been verified.

**Critic.** One AI-assisted critic round (`data/interim/capstone_pilot/critic_a5b_{brief,out}.md`). It concurred, except that it wanted no evaluator sharing without clearance; that point was modified, with the reasons recorded in §12.4.

## 2. Verification
- Tests: 20/20 pass.
- Provenance: 418/418 hashes matched.
- No run, record or verdict changed.
- Licence pages could not be fetched (domain policy); the sources are web search plus the local torchvision `LICENSE`.

## 3. Git state
`main`, local only, never pushed. HEAD is the §12.4 commit plus this handoff. The working tree is clean.

## 4. Active processes
None.

## 5. Owner authorizations (the complete list)

| # | Authorization | Lead recommendation |
|---|---|---|
| 1 | Revoke the Kaggle token in the solar root commit (source `b15f274`) | Do it now |
| 2 | Create the remote `retinal-vessel-segmentation-solar-transfer` and push `main` (code, records and hashes; no weights) | Yes |
| 3 | Accept the residual legal risk of sharing `IN_b12_r{0,1,2}.pth` privately with named academic evaluators, under written non-commercial, no-onward-redistribution terms | Yes, for evaluators only |
| 4 | Optional deletions: duplicated solar-repository data (≈ 5 GB) and `D:/ext_repos_tmp` | Optional; after item 2 |

**Not requested:**
- a public weight release;
- any distribution of the audit tier.

**Reopening the audit block** for the SOL and solar weights would first need the owner to archive the exact Kaggle rules, and those rules to permit sharing checkpoints.

## 6. Exact next step
1. On item 2: push, then verify that a fresh clone passes the tests and the provenance check.
2. On item 3: draft the evaluator terms from the README Licences notice.

Nothing else is in scope.
