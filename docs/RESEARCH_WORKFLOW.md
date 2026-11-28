# Research and Engineering Workflow

The project rules file links to this file, and it applies to every session.

**Labels used in all reports:**
- **V/M** — verified or measured.
- **E** — estimate.
- **H** — hypothesis, not tested.

## 1. Leadership

The main session is the **lead**. It owns:
- the plan;
- the decision record;
- the final call on every consequential question.

The lead does not hand off any of the following:
- the decision itself;
- evaluating a critic's findings;
- approval requests to the owner.

The lead challenges its own assumptions and any instructions given to it. If evidence contradicts an earlier plan or recommendation, the lead says so and changes course, including against its own earlier output.

## 2. Roles and delegation

| Role | Default executor | Use when | Output |
|---|---|---|---|
| Researcher | `general-purpose` subagent (web) | Narrow, decision-relevant facts from primary sources | ≤ 500 words; each item tagged VERIFIED or UNVERIFIED, with a URL |
| Implementer | Lead inline, or an AI coding assistant for well-specified code over about 50 lines | A spec exists and the acceptance tests are clear | A diff, which the lead reviews before keeping it |
| Critic | **An AI reviewer, read-only** (a different model family from the lead) gives independent criticism. | Before a consequential decision, or before results that would be expensive to redo | ≤ 500 words: its own recommendation, the flaws it found, each rated consequential or minor |
| Verifier | An AI reviewer (read-only), or a script | Checking code or a method against its spec, before GPU time is spent | Pass/fail per item, with `file:line` |

**Delegation rules:**
- Delegate only when it materially improves quality or saves the lead's context. A lookup of 2–3 tool calls is done inline.
- The brief names the goal, the files to read, what is already settled, and a word cap. Briefs live in the scratchpad.
- Run independent tasks in parallel, as background tasks.
- Never duplicate a task that is already delegated.
- Give critics the **evidence, not the lead's conclusion**, and ask for their own recommendation first. This avoids anchoring.

## 3. Criticism and resolution

1. **One critic round per decision or artifact.** For each finding the lead records:
   - accept, modify or reject;
   - a one-line justification;
   - the impact: does it change a decision, a number, or only a stated limitation?
2. **A second round** happens only if the lead's resolution changed a decision or a headline number. A disagreement alone does not trigger one.
3. **Minor findings** go to the limitations list. They do not reopen work.
4. **Stop criterion.** Work is final when no consequential finding is still open. Unresolvable disagreements are recorded with both positions and the lead's reasoned choice.

## 4. External recommendations (external AI assistants consulted by the owner, other reviewers)

They are hypotheses, triaged with the same accept/modify/reject table as in §3. Changes are implemented only if they materially improve:
- correctness;
- reliability;
- the final result.

They never trigger a restart of an audit or development cycle on their own.

## 5. Experiment governance

1. **Decision-value test before any experiment.** Name the decision it informs and show that a plausible outcome would change that decision or is required for the deliverable. If neither holds, do not run it.
2. **Pre-register before the first run**, in a spec file:
   - the question;
   - the arms and the factors held equal;
   - seeds and splits (train / validation / test; the test set is scored once);
   - the primary metric;
   - the decision rule, with thresholds and CIs;
   - the planned cost.
   Analysis code that encodes the rule is written and reviewed **before** results exist.
3. **Benchmark cost first** with a short `bench` run. Ask for owner approval above the limits in the project rules file.
4. **Each run writes a JSON record** containing:
   - the configuration and seeds;
   - init hashes for the encoder and decoder;
   - a data-plan hash and the script sha;
   - timings, peak memory, curves and per-image test metrics.
   It also **saves final weights** (git-ignored) so later analyses need no retraining.
5. **Integrity checks after the runs:**
   - recompute hashes from code and checkpoints;
   - confirm the pairing of matched arms;
   - confirm the checkpoint sha256 values are unchanged.
6. **The report separates M from H.** It states the pre-registered verdict verbatim. Secondary metrics are marked exploratory, with their multiplicity noted.
7. **Never rerun completed runs.** Analysis is re-derived from the records.

## 6. Preventing loops

- Each consequential issue is fixed once. Minor issues become limitations.
- Do not re-audit settled facts. Cite the earlier report: `docs/CAPSTONE_*`, `reports/research/*`.
- Do not repeat a broad search. Extend an existing search only with a narrow question.
- If a task has had two correction cycles without converging, stop, write down the disagreement, and decide.

## 7. Context management

- **Keep tool output small:** use `head`/`grep`, read only the needed parts of large files, and keep subagent reports capped.
- **Write progress to files continuously,** so that a cut-off loses nothing:
  - results in `reports/`;
  - decisions in `docs/`.
- **At about 35% context:** finish the current bounded task and start no new large task.
- **At about 40% context:** reach a safe checkpoint, write the handoff (§8), verify it, give the owner its absolute path and a resumption prompt, and stop.
- **Background processes** are never killed for a handoff. Record their IDs, commands and output paths.

## 8. Handoff template

Save as `docs/handoffs/YYYY-MM-DD_HHMM_<topic>.md`. Verify it by reading the file back, using `wc` and `head`. It must be self-contained, with these sections:

1. **Objective and current decisions**, with links to the decision records.
2. **Methodology:** a pointer to this file, plus any deviations agreed with the owner.
3. **Completed work and verified evidence:** each item with its file path and key numbers.
4. **Git state:** branch, HEAD, and `git status --short`, including untracked files that matter.
5. **Assets:** checkpoints with sha256 prefixes, datasets with paths, experiment records.
6. **Active processes:** ID, command, output path, expected completion, and how to check it.
7. **Open findings, risks and unresolved decisions,** including what awaits owner approval.
8. **The exact next step:** its dependencies, acceptance criteria and estimated cost.
9. **Resumption instructions:** what to read and what *not* to redo.

## 9. Decision authority and completion discipline

**Authority.** The lead decides every scientific and engineering question and records it in the decision record, giving evidence, alternatives, trade-offs, cost, risk and acceptance criteria in proportion to the decision's weight. The owner is asked only to authorize:
- resources above the limits in the project rules file;
- destructive, irreversible or remote actions;
- changes to the project's objectives.

Each request carries the lead's concluded recommendation, the evidence, the expected consequences and the exact authorization needed.

**Binding scope.** The active completion plan (capstone: DR-001 §11.5) lists every remaining item with its acceptance criterion, plus the closed WON'T list. Each task serves one plan item. New work enters the plan only through a decision-record amendment that cites new evidence and the work's expected contribution to the final objective.

**Settled ground.** Completed runs, scored test sets, acceptance criteria and recorded decisions stay fixed. A decision is reopened only on new evidence, recorded in an amendment. Acceptance criteria are defined before results and keep their wording afterwards.

**Done.** When the plan's stopping conditions hold, the lead writes the final handoff and stops development.
