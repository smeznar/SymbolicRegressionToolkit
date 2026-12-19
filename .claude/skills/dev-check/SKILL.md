---
name: dev-check
description: Run the spec-first development workflow on the current changes to SRToolkit (new code, bug fixes, changed behaviour). Use when the user runs /dev-check, or asks to check, test or document what they changed, before they commit.
---

# dev-check: spec-first workflow for the current changes

Apply the project's testing and documentation rules (`CONTRIBUTING.md`: "Writing docstrings" and
"Writing tests") to what changed, not to whole modules. The `doc-reviewer` and `spec-tester` agents
do the work, each run with **lists of names** per module (their scoped mode). For a feature this
is the `/review-module` workflow narrowed to the change.

Rules that always apply:

- Explain what you will do and get the user's approval before editing files; every decision about
  intended behaviour belongs to the user.
- Never commit; the user reviews and commits.
- **Scope is the change.** Agents work only on the target names (below), never on whole modules or
  files: docs, tests, coverage and mutation all stay on those names.
- Run mutmut yourself, in the background, only with the capped command from
  `notes/quality_review.md` (5G scope, CPUQuota, per-process `ulimit -v 2000000`,
  `--max-children 2`); never let an agent run `mutmut run`.
- Verify each agent report before relaying it: rerun the tests, check the claimed numbers, and
  spot-check derivations. Summarise long reports, keeping every decision the user has to make.

## Agents and the handoff file

- **One fresh agent per phase, or per phase range in the slim path** (never continue one with
  SendMessage), covering the target names of every module, so the fixed cost of a launch is paid
  once and the agent sees how the modules' specs fit together. Give it the phase number, the target
  names per module and the handoff file.
- **Handoff file**: `notes/review/dev-<branch>.md` (`notes/` is gitignored). Start it with the target
  names per module, their classification and, for a feature, the **design decisions** agreed with
  the user (defaults, names, what is out of scope), word for word: agents test the agreed design,
  not what the code happens to do. Each agent appends its report; after the user decides, append
  their decisions under it (`## Decisions on <agent> Phase N [<module>]`), word for word where they
  amend a list or the test map. Delete the file when the check is finished.
- **Large changes**: above about 15 target names or a handful of modules, split each phase into one
  agent per module, run in parallel, and bring all their decisions to the user in one round.
- **Model**: the default model, except `spec-tester` Phase 6 (applying the approved audit list),
  which is mechanical: `model: "sonnet"`.

## 1. Find what changed

1. Collect the changes: `git diff master...HEAD` plus uncommitted work (`git diff HEAD`, and
   `git status` for new files). If the user names a base or specific files, use those.
2. List the **changed public names** under `SRToolkit/`, grouped by module: functions, classes and
   methods whose signature, docstring or body changed, and new ones. A private helper counts
   through the public names that use it: list those, even if their own body did not change.
3. List their **direct callers** in `SRToolkit/` (one level up, by `grep`) whose *documented*
   behaviour the change alters, e.g. a method whose docstring must now mention the new option.
   Callers whose spec stays the same are left out, even if they reach the changed code.
4. The **target names** are 2 and 3. Propose a size for the check and say it in the list:
   - **Small**: a line or two in a module (e.g. one skipped key). One test written directly, no agents.
   - **Normal**: up to about 5 target names in one or two modules. The slim path.
   - **Large**: more than that, or the user asks for it. The full path.
5. Show the list. If nothing under `SRToolkit/` changed, say so and stop.

## 2. Classify the change

Propose a classification for each module's changes with a one-line reason, and let the user confirm
or correct it (AskUserQuestion):

- **Refactor**: no behaviour change intended.
- **Bug fix**: the code violated its spec, or behaved wrongly where the spec was silent.
- **Feature / behaviour change**: new public names, or intended changes to what existing ones do.

## 3. Run the matching steps

**Refactor**
1. Run the module's tests and then the full suite.
2. If any existing test had to change, say so explicitly: either the behaviour changed (so this is
   not a refactor; reclassify) or that test checked the implementation rather than behaviour (propose
   rewriting it).

**Bug fix**
1. A failing test comes first, with the reason **regression**. Run `spec-tester` on the affected
   names, giving it the bug description, and limit it to Phase 2 for that one bug. Confirm that the
   test fails on the unfixed code. If the fix is already in the working tree, check this with
   `git stash` (and `git stash pop` afterwards), or explain why it can't be checked.
2. Fix, or confirm the existing fix, then run the test and the module's tests.
3. If the docstring was silent about the case, run `doc-reviewer` on those names so the spec states
   the intended behaviour.

**Feature / behaviour change, normal size: slim path** (two stops: doc decisions, if any, and the test map)
1. **Docs**: `doc-reviewer` "Phases 1–2" in one launch. It stops after Phase 1 only if the audit
   has decisions for the user; relay them with your recommendation, then launch Phase 2. Check that
   the code is unchanged and that doctests and lint pass.
2. **Test plan**: `spec-tester` Phase 1. Show the test map, spec gaps and doc-clarity items, and
   wait for approval. Make the approved wording fixes yourself instead of a new `doc-reviewer` launch.
3. **Tests**: `spec-tester` "Phases 2–3" in one launch: black-box tests from the approved map, then
   coverage of the target names' lines. After the user decides on its spec gaps, write the few
   resulting tests yourself.
4. **Mutation (optional)**: only for logic-heavy target names (numeric code, parsing, branching
   rules) or when the user asks. Run once (see below), then `spec-tester` Phase 4. Otherwise skip
   it and say so in the report. No Phases 5–6: the test map is planned to the lean budget.
5. **Fix the bugs** the xfails record (with the user's go-ahead), remove the markers and run the
   full suite.

**Feature / behaviour change, large: full path** (stop after each step for the user's decisions)
1. **Docs audit**: `doc-reviewer` Phase 1 on the target names. Relay the purpose lines and the
   decisions, with your recommendation for each. For code not written yet, it checks that each
   docstring is complete enough to test from.
2. **Docs rewrite**: `doc-reviewer` Phase 2. Check that the code is unchanged (only docstrings and
   comments), and that doctests and lint pass.
3. **Test plan**: `spec-tester` Phase 1. Show the **test map** (reason | what it pins | test |
   expected value), the spec gaps and the doc-clarity items; this is the review step that matters
   most. Behaviour that crosses modules (e.g. a run method using a new builder) is tested in the
   calling module's test file. Send spec gaps and wording fixes to a new `doc-reviewer` Phase 2
   launch before continuing.
4. **Black-box tests**: `spec-tester` Phase 2. Before implementation they are expected to fail
   ("red"). Once it exists, a failure is a bug, a spec bug or a test bug: known bugs become strict
   xfails, one per bug.
5. **Clear-box**: `spec-tester` Phase 3, coverage of the target names' lines only.
6. **Mutation**: run mutmut yourself on the target names only (see below), then `spec-tester`
   Phase 4 with the results. Relay the score and the classified survivors.
7. **Prune and audit**: `spec-tester` Phase 5. It prunes the new tests to the lean budget and
   audits only the existing tests of the target names. The user approves the lists.
8. **Apply**: `spec-tester` Phase 6 on Sonnet. If it removed tests, rerun the same mutmut selection
   yourself: coverage and mutation score must not drop below step 6.
9. **Fix the bugs** the xfails record (with the user's go-ahead). Remove each marker as its bug is
   fixed, run the full suite, and rerun the mutation selection.

### Mutation on the target names only

- Point `pytest_add_cli_args_test_selection` in `pyproject.toml` at the test files of the target
  modules, with `-m "not slow"`; restore it to `["tests/"]` afterwards.
- Pass one glob per target name, all in one run: `"SRToolkit.<dotted.module>.x_<function>*"` for a
  function, `"SRToolkit.<dotted.module>.xǁ<Class>ǁ<method>*"` for a method (private module
  functions keep their underscore: `x__free_name*`). Use the capped command from
  `notes/quality_review.md`, with the globs in place of the module glob.
- The progress counter's denominator is the package total, not the selection. Count the target
  names' mutants (killed / survived) in `mutants/<path>.meta` (`exit_code_by_key`: 0 survived).
- The tests run twice in one process: a test that keeps state in parametrize arguments (e.g. a
  shared `ModelResult`) can fail there only; give it a copy.

## 4. Finish (all kinds of change)

1. Gates for each touched module:
   ```
   ruff check SRToolkit tests && ruff format --check SRToolkit tests
   ruff check <module>
   pytest -q -p no:cacheprovider
   mkdocs build                 # strict via mkdocs.yml; only if docstrings changed
   ```
   Report only the docstring findings for the target names.
2. For a feature: update `tests/maps/<dotted.module>.md` of each touched module with the new tests
   and decisions, and run `python scripts/test_view.py tests/maps/<dotted.module>.md` (0 problems).
   Check that every new test has its one-line docstring.
3. For a feature or behaviour change: search the guides, tutorials and examples (`docs/`,
   `examples/`, `README.md`) for usage the change makes outdated, and propose the edits. Prose
   belongs in module docstrings, not in the `.md` pages.
4. If a user would notice the change, draft a `CHANGELOG.md` line under the unreleased section,
   matching the existing style, and show it for approval.
5. If the change implements a `notes/TODO.md` item, remove it (overview line and details); add
   follow-ups found along the way as new items.
6. Suggest `/code-review` on the diff for a bug hunt the tests may not cover.

## 5. Report

Finish with a short summary: what changed, the tests added (count, and the test map paths), bugs
found and fixed, the mutation score on the target names, gate results, and anything left open
(spec gaps, surviving mutants, a CHANGELOG draft).
