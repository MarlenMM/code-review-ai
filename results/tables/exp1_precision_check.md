# Experiment 1 — AI-Detection Precision Spot-Check

*Validation of the `is_ai_authored` / `is_ai_reviewed` flags produced by
`src/mining/ai_detection.py` on the mined dataset of 1,494 PRs.*

## Method

Of 1,494 mined PRs, **1,180 carry at least one AI flag** (380 `is_ai_authored`,
1,064 `is_ai_reviewed`). Two reviews were run against this flagged
population:

1. **Random sample** — 40 PRs drawn from the flagged union with a fixed seed
   (`pandas.sample(n=40, random_state=42)`, reproducible; audit trail in
   `results/tables/exp1_precision_sample.csv`). Each flag the PR carries was
   assessed individually against the PR's author login/type, the recorded detection
   `method`/`confidence`/`evidence`, and — for a subset — the raw cached GitHub
   JSON, not just the derived table.
2. **Full census of the weakest tier** — all 19 PRs flagged via the
   lower-confidence secondary signal (`commit_agent_identity`, confidence 0.80)
   were inspected individually against their actual commit trails, since that
   tier is where a false positive is most likely to hide.

## Results

| Review | PRs | Flag assessments | False positives | Precision |
|---|---|---|---|---|
| Random sample (flagged union) | 40 | 49 (12 authored + 37 reviewed) | 0 | **100%** |
| Secondary-signal census | 19 | 19 authored | at least 2, 1 unclear | **84–89%** (16–17 of 19) |

**No false positives were found in the random sample.** With 0 errors in 40 random
draws, the *rule of three* gives a 95% upper bound on the false-positive rate of
≈ 3/40 = 7.5% — i.e. the estimated flag precision is **≥ ~92.5% at 95%
confidence**. The census is a targeted review of the weakest signal, so its
results are reported separately.

### Why the sampled precision is high: the main signals are structural

The flags reduce to three tiers. The first two use account types that GitHub
assigns, and the third infers assistance from commits:

- **Allowlisted author + `Bot` type (361 PRs, conf 0.95).** Every one of the 361
  has author `copilot-swe-agent`, typed `Bot` by GitHub's GraphQL API —
  unambiguously GitHub's Copilot coding agent. No plausible false positive.
- **Allowlisted reviewer + `Bot` type (1,064 PRs).** Every AI-reviewer flag is
  `copilot-pull-request-reviewer` (1,060) or that plus `coderabbitai` (4), both
  genuine AI review bots typed `Bot`. Spot-checks against raw JSON confirmed the
  reviewer is genuinely present, and — importantly — that co-present *non-AI*
  bots (`vs-code-engineering`, `dependabot`, `home-assistant`) were correctly
  **not** flagged. The allowlist's exclusion of ordinary automation is working.
- **Secondary commit-identity signal (19 PRs, conf 0.80).** All 19 are PRs
  opened by a human (or, in one case, a deleted account) whose commit trail
  contains commits authored by the Copilot coding agent — identified by the
  agent's no-reply commit email (`…+Copilot@users.noreply.github.com`) and/or
  the `copilot-swe-agent[bot]` commit-author name. In 16 of the 19, the agent
  commits belong to the PR's own work.

## Findings

**Agent commits inherited from the main branch.** A branch that carries a large
amount of merged upstream history also carries the agent commits in that history.
The commit-trail signal then flags the PR although the agent did not work on it.
The dataset stores at most 100 commits per PR, so the counts below cover the
recorded commits only.

| PR | Recorded commits by Copilot | Assessment |
|---|---|---|
| `microsoft/vscode#320230` | 9 of 100, among 19 commit authors | False positive |
| `dotnet/runtime#131199` | 6 of 100, all on unrelated topics | False positive |
| `dotnet/runtime#131198` | 6 of 100, at most one related | Unclear |

All three changed more than 600 files and closed without merging. They remain in
the flagged group so that the published counts and rates match the recorded
detector output. None was used to train, test or prompt a model.

**One labeling nuance.** The author field of `microsoft/vscode#320230` is `null`
(a deleted account), but the PR is sub-categorised as `human_opened_ai_assisted`.
The `kind` value is imprecise when the author field is absent.

**Human-opened, AI-assisted PRs.** The secondary signal is meant for PRs that a
human opens and the Copilot coding agent contributes to. The agent's share varies.
In `dotnet/aspnetcore#67082` it wrote 4 of 7 commits, and in
`dotnet/runtime#131011` it wrote all 4. The pipeline keeps this group separately
labelled. It accounts for **5.0% of AI-authored flags** (19/380).

## Limitations

- This check measures **precision (false positives), not recall.** It says
  nothing about AI-authored/reviewed PRs the allowlist *missed* (e.g. an agent
  not on the curated list, or IDE-level Copilot autocomplete committed under a
  human's own identity, which leaves no structural trace). Those are
  false-negatives by construction and are out of scope for a precision audit.
- Precision is high partly *because* the design is deliberately conservative:
  anything `Bot`-typed but off the allowlist is reported as `other_bot`, never
  guessed into an AI bucket. That trades recall for precision on purpose.

## Summary

> A precision check was performed on the AI-detection flags. It covered a
> reproducible random sample of 40 flagged PRs (seed 42) and a full census of the
> 19 PRs flagged by the weakest secondary signal, for 59 distinct PRs and 68
> individual flag assessments. **The random sample had no false positives
> (≥ ~92.5% precision at 95% confidence by the rule of three).** The census found
> at least 2 false positives and 1 unclear case among 19, all caused by agent
> commits inherited from the main branch. Account typing by GitHub and a curated
> allowlist make the primary signals precise. The commit-trail signal is weaker
> and carries a lower recorded confidence.
