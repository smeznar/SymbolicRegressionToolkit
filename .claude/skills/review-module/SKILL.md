---
name: review-module
description: Run the codebase quality review (docstrings, spec-first tests, mutation testing, bug fixes) on one SRToolkit module from the checklist in notes/quality_review.md. Use when the user runs /review-module <path or checklist item>, or asks to review/continue the quality review of a module.
---

# review-module: quality review of one module

Argument: a module path (`SRToolkit/utils/serialization.py`) or a checklist item number from
`notes/quality_review.md`. Without an argument, take the first item marked `[ ]` or `[~]` and confirm it
with the user.

## Before starting

1. Read `notes/quality_review.md`: the checklist (including the
   findings noted next to this module), the per-module steps, and the gate commands.
2. Read the "Writing docstrings" and "Writing tests" sections of `CONTRIBUTING.md`.
3. Check the dependency order: if an earlier checklist item that this module imports is still
   `[ ]` or `[~]`, say so, and let the user decide whether to continue.
4. Tell the user which module you are reviewing and which known findings apply to it.

Rules for the whole review:
- Explain changes and get the user's approval before editing; every decision about intended
  behaviour belongs to the user.
- Never commit.
- Run mutmut yourself, in the background, only with the safe command from the notes (5G scope,
  CPUQuota, per-process `ulimit -v`, `--max-children 2`); never let an agent run `mutmut run`. When
  judging this module's test file alone, temporarily point `pytest_add_cli_args_test_selection` at
  it (with `-m "not slow"`), and restore it to `["tests/"]` afterwards.
- One module per review. Some checklist items group several files; review those together.

## Launching the agents

- **One fresh agent per phase.** Don't continue an agent with SendMessage: its context would carry
  every earlier phase. Launch a new one with the module, the phase number and the handoff file.
- **Handoff file**: `notes/review/<dotted.module>.md` (e.g. `notes/review/SRToolkit.utils.types.md`;
  `notes/` is gitignored). At the start, create it with the module path and the known findings for
  this module from the checklist. Each agent appends its report there. After the user decides, append
  their decisions under that report (`## Decisions on <agent> Phase N`), word for word where they
  amend a list or the test map. A phase with nothing to decide gets `## Decisions: none`. Delete the
  file when the module is ticked.
- **Model**: launch every phase on the default model, except `spec-tester` Phase 6 (applying the
  approved audit list), which is mechanical: launch it with `model: "sonnet"`.

## Steps (run the agents in module scope, and stop after each phase)

1. **Docs audit**: launch `doc-reviewer` Phase 1 on the module. Relay its purpose lines, the trim
   summary (line counts before → after) and
   decisions to the user concisely, with your recommendation for each. Wait for their decisions.
2. **Docs rewrite**: launch `doc-reviewer` Phase 2. Check that the code is unchanged (only
   docstrings and comments may change), and that doctests and lint pass.
3. **Test plan**: launch `spec-tester` Phase 1. Relay the **test map** (reason | what it pins |
   test | expected value), the spec gaps and the doc-clarity items. Send spec gaps and wording fixes
   back to a new `doc-reviewer` Phase 2 launch (they are in the handoff file) before continuing.
4. **Black-box tests**: `spec-tester` Phase 2. Known bugs become strict xfails (one per bug). Relay
   any failure that isn't a known bug: it is a new bug, a spec bug or a test bug.
5. **Clear-box**: `spec-tester` Phase 3 (coverage, dead code, suspected bugs).
6. **Mutation**: run mutmut yourself first, then give the agent the results: `spec-tester` Phase 4. Relay the old-vs-new mutation scores and classified survivors.
7. **Prune and audit**: `spec-tester` Phase 5 (prune the new tests to the lean budget; keep, merge,
   rewrite or delete each old test). The user approves the lists.
8. **Apply**: `spec-tester` Phase 6 on Sonnet. Coverage and mutation score must not drop: afterwards,
   rerun mutmut yourself and compare with the Phase 4 score. Check its numbers yourself; if it stopped on something unclear, settle it with the user and relaunch.
9. **Fix the bugs** the xfails record (with the user's go-ahead). Remove each xfail marker as its
   bug is fixed, run the full suite, and rerun the capped mutmut on the module.

Verify each agent report yourself before relaying it: rerun the tests, check that the claimed
numbers hold, and spot-check derivations. If a report is long, summarise it, keeping every decision
the user has to make.

## Finish

1. Run the gates from the notes (ruff, which includes the docstring rules, the full suite with coverage,
   and `mkdocs build` if docstrings changed; it is strict via mkdocs.yml).
2. Draft `CHANGELOG.md` lines (unreleased section, existing style) for anything a user would notice,
   and show them for approval.
3. Update `notes/quality_review.md`: tick the module (`[x]`, also for a `[~]` re-review) with a one-line result (tests, bugs fixed, mutation
   score). Move findings that belong to other modules next to those modules' checklist items.
4. Update the test map `tests/maps/<dotted.module>.md` for the bug fixes (new tests, decisions about
   untested behaviour) and run `python scripts/test_view.py tests/maps/<dotted.module>.md`: it must
   report 0 problems. Check that every test has its one-line docstring (CONTRIBUTING.md, "Writing tests").
5. Report: what changed, the bugs fixed, behaviour changes, anything left open, and the path of the
   module's test map.
