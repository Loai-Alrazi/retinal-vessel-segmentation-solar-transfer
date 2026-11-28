# Handoff — 2026-11-28 23:30 — Message-only history rewrite published

**Why written:** owner-requested removal of AI product names and AI co-author trailers. This handoff is self-contained.

## 1. What changed
- **Commit messages (35 commits):**
  - AI co-author trailers and product names were removed;
  - a neutral `Assisted-by: AI coding assistant` trailer was added where applicable;
  - trees, authors, committers and timestamps are identical, verified pairwise.
- **New commits:**
  - `a517b4c`: truthful AI-assistance disclosure (README section; AI reviews described as AI-assisted, never as human); the 1-image budget labelled an exploratory pilot (README, `CAPSTONE_REPORT.md` §2);
  - `f86142d`: the PROVENANCE commit map (before → after) and the updated "Here" column.
- **Refs:**
  - `main` `0c983dc` → `f86142d`;
  - `v1.0.0` `ef41fce` → `05b2fae`;
  - the release is still published, with the same 4 assets.

## 2. Verification (M)
- **Before push:** frozen paths are byte-identical to the published v1.0.0 tree; pre-registration first-add dates and blobs are identical; tests 20/20; provenance 418/418.
- **After push, from a fresh public clone:**
  - 0 mentions in messages and files;
  - release checksums OK (3/3), and artifact verification 3/3;
  - tests 20/20; provenance 418/418;
  - CLI on HRF 06_h: Dice 0.884916369.
- **Working repository:** synced; `artifacts.py verify --tier all` 31/31.

## 3. Backup and rollback (procedure corrected 2026-11-28, closure audit)
- **Backup:** `Projects_and_Homeworks/_repo_backups/retinal_pre_rewrite_20261128/`, containing:
  - `repo.git` (mirror);
  - `repo_all.bundle`;
  - `remote_refs_before.txt` and `commits_before.txt`.
- **Pre-rewrite targets:**
  - `main` = `0c983dc27fa042df7d0c784d29890d99565bc4a8`;
  - `v1.0.0` = `ef41fce23e63e587689ecc0cdf17f4c7137386d4`.
- **Effect of a rollback:** it discards every commit made after the rewrite, from `f86142d` up to the current `main`. A `v1.0.1` tag, if one exists, keeps pointing at the post-rewrite history. Remove it, or its release, separately if you want a full rollback.

**Remote rollback.** Run from the backup folder and stop at any failed check:

```
cd Projects_and_Homeworks/_repo_backups/retinal_pre_rewrite_20261128/repo.git
URL=https://github.com/Loai-Alrazi/retinal-vessel-segmentation-solar-transfer.git
OLD_MAIN=0c983dc27fa042df7d0c784d29890d99565bc4a8
OLD_TAG=ef41fce23e63e587689ecc0cdf17f4c7137386d4
git bundle verify ../repo_all.bundle                                  # 1. backup intact
git cat-file -e $OLD_MAIN^{commit} && git cat-file -e $OLD_TAG^{commit}  # 2. targets present
MAIN_NOW=$(git ls-remote $URL refs/heads/main | cut -f1)              # 3. read the live refs
TAG_NOW=$(git ls-remote $URL refs/tags/v1.0.0 | cut -f1)
echo "main=$MAIN_NOW v1.0.0=$TAG_NOW"                                 #    check: v1.0.0 must be 05b2faeb573043d110716ec4d4a5f2e529dfdd38;
                                                                      #    main must be the commit you expect (git log on a fresh fetch)
git push --force-with-lease=refs/heads/main:$MAIN_NOW          --force-with-lease=refs/tags/v1.0.0:$TAG_NOW          $URL $OLD_MAIN:refs/heads/main $OLD_TAG:refs/tags/v1.0.0      # 4. leases = the values just read
git ls-remote $URL refs/heads/main refs/tags/v1.0.0                   # 5. confirm
```

If anyone pushes between steps 3 and 4, the lease rejects the push. Re-read and re-check before retrying.

**Local rollback** (working repository; ignored `data/`, `models/` and `.venv` are untouched):

```
git status --porcelain            # must print nothing tracked
git fetch <backup>/repo_all.bundle main:refs/backup/main
git rev-parse refs/backup/main    # must equal OLD_MAIN
git reset --hard refs/backup/main
```

## 4. Remaining references and limits
- **Old commits:** the pre-rewrite commits can remain retrievable on GitHub by SHA until GitHub garbage-collects them, and in any earlier clone.
- **Source repository:** the source solar repository's history is unchanged and was never pushed.
- **Historical wording:** DR-001 line 8 keeps its original phrase "independent critic" (historical record). The README disclosure states that all critic rounds were AI.

## 5. Temporary folders (owner may delete)
`D:/rvrw`, `D:/rvpub`, `D:/rvc_verify_tmp`, `D:/rvrw_msg.py`, `D:/rvrw_verify.py`.

## 6. Active processes and next step
None. The capstone is DONE and published.

## 7. Closure audit (2026-11-28)

**AI product references, by location** (a case-insensitive search for the names of the AI products and vendors involved):

| Location | Status |
|---|---|
| Current tree (`main`) | **0**, after the closure-audit commit. The last one, an AI product name in the workflow §4 heading, became "external AI assistants consulted by the owner" |
| Commit messages (all refs) | **0** |
| Release snapshot `v1.0.0` (`05b2fae`, the tree of the original publication) | **Contains them:** the project rules file plus 61 lines in 16 documentation files. It is kept as the historical release; its weights are the distributed weights |
| Release snapshot `v1.0.1` (`2a4b68c`, documentation-only) | **3 lines, all in this audit table** (the quoted search pattern and two quoted names), corrected on `main` afterwards. The tag was not moved (no force-push) |
| Historical file contents (older commit trees) | **Contain them** in 34 of 38 commits. Kept by design: those trees are byte-identical to the original, and rewriting them would alter pre-registration-era records |

**AI-assistance disclosure.** Truthful disclosure is kept in the README's "AI assistance" section and in the `Assisted-by: AI coding assistant` commit trailers.

**Corrections in this audit:**
- PROVENANCE separates the original extraction (messages preserved) from the later message-only rewrite;
- the rollback procedure (§3) uses live remote refs with explicit checks.

**Scientific evidence unchanged.** Code, specifications, run records, tables, weights and the hash manifest are byte-identical to `v1.0.0`.
