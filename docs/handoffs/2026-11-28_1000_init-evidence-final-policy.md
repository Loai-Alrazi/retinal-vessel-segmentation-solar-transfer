# Handoff — 2026-11-28 10:00 — Initialization established; final weight policy; owner authorizations pending

**Why written:** end of session 6 (second part), after the owner's clarification. This handoff is self-contained and supersedes `2026-11-28_0900_licensing-resolved.md` §1 and §5.

## 1. Decision (DR-001 §12.5)

**Initialization established (M):**
- **Solar checkpoints:** ImageNet-initialized, by the owner's own training, from torchvision's `densenet121-a639ec97` lineage. Three lines of evidence:
  - the embedded config `"encoder_weights": "imagenet"`;
  - encoder conv correlation of median 0.81–0.83 across 120 layers, against 0.001 for a random initialization;
  - the cache file predates training by 12 days.
- **IN runs:** ImageNet-initialized, enforced by code.
- **SOL runs:** initialized from the solar checkpoints.

**Correction:** §12.4 had based the solar lineage only on a code default; the evidence above replaces it.

**Restrictions:**
- No explicit prohibition on redistributing models was found.
- Explicit conditions: HRF attribution; MAGFiLO CC BY-NC (solar side).
- Unresolved: torchvision gives no licence for its weights; the reach of ImageNet's terms to trained weights; the Kaggle rules (unverified).

**Policy:**

| Asset | Policy |
|---|---|
| Deliverable weights | **Public**, non-commercial research and education, under the README weights notice. Replaces §12.4's evaluator-only rule |
| IN w16 | Not released |
| SOL and solar weights | Withheld until the owner archives the Kaggle rules |

**Critic:** one independent critic round (`data/interim/capstone_pilot/critic_a5c_*`). It concurred, except for early private sharing of the solar and SOL weights, which was rejected.

## 2. Verification
- Tests: 20/20 pass.
- Provenance: 418/418 hashes matched.
- Solar sha256 values unchanged (`6c1fe730`, `a9e73f79`, `2882b52b`, `91ac4608`, `c2b55344`).
- No weight file was modified. No training was run.

## 3. Git state
`main`, local only, never pushed. HEAD is the §12.5 commit; the working tree is clean.

## 4. Active processes
None.

## 5. Owner authorizations

| # | Authorization | Lead recommendation |
|---|---|---|
| 1 | Revoke the Kaggle token in the solar root commit (source `b15f274`) | Do it now |
| 2 | Create the remote `retinal-vessel-segmentation-solar-transfer` and push `main` | Yes |
| 3 | Publish `IN_b12_r{0,1,2}.pth` (≈ 165 MB) as a release asset, for non-commercial research and education under the README notice, knowingly accepting the residual licensing uncertainty | Yes |
| 4 | Optional: archive the exact Kaggle competition rules (data-use clause) in the solar repository, to allow reassessing the solar and SOL weights | Only if you want those released |
| 5 | Optional deletions: duplicated solar-repository data (≈ 5 GB) and `D:/ext_repos_tmp` | Optional; after item 2 |

## 6. Exact next step
On items 2 and 3:
1. Push.
2. Create the release with the 3 files, the sha256 list and the weights notice.
3. Put the URL in the README, replacing "request the files from the author", and commit.
4. Verify a fresh clone plus a download with `artifacts.py verify --tier deliverable` and the tests.
