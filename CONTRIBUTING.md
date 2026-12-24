# Contributing

Thank you for your interest in contributing to SymbolicRegressionToolkit!

## Setting up a development environment

1. Fork the repository on GitHub and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/SymbolicRegressionToolkit.git
   cd SymbolicRegressionToolkit
   ```

2. Install the package in editable mode with development dependencies:

   ```bash
   pip install -e ".[dev]"
   ```

   To also work on the ML-based approaches (EDHiE), install the optional dependencies too:

   ```bash
   pip install -e ".[dev,approaches]"
   ```

3. Install the pre-commit hooks:

   ```bash
   pre-commit install
   ```

## Making changes

Create a branch for your work:

```bash
git checkout -b my-feature
```

## Running tests

Run the full test suite including doctests:

```bash
pytest --doctest-modules --cov=SRToolkit --cov-report=term-missing SRToolkit/ tests/
```

Tests marked `benchmark` require the Feynman/Nguyen datasets to be downloaded locally and are skipped by default. To run them:

```bash
pytest -m benchmark
```

## Code style

This project uses [ruff](https://docs.astral.sh/ruff/) for linting and formatting (line length 120, Python 3.12 target). The pre-commit hooks run automatically on `git commit`, or you can run them manually:

```bash
ruff check .   # lint
ruff format .  # format
```

## Building the documentation

```bash
pip install -e ".[dev]"
mkdocs build
```

The built site is written to `site/`. To preview it locally with live reload:

```bash
mkdocs serve
```

Docstrings follow the [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings) and are rendered automatically by mkdocstrings. Cross-references use the `[Name][full.dotted.path]` syntax.

## Writing docstrings

Docstrings are written for **a user of the library**, including one who is trying it for the first time. They are also the specification tests are designed from, but only for what a user relies on: they describe what a function is *supposed* to do, not every case it handles. Aim for the precision of NumPy/SciPy and the consistency of scikit-learn, in the concise Google syntax.

**Reader test:** every sentence must answer a question someone calling the function would ask. Cut internals (what is shared or copied, how something is cached or set up, the order of checks), restatements of other docstrings, and cases a user only meets by misusing the function. Rare cases are pinned by tests (and, if needed, a code comment), not by the docstring.

**Where content belongs:**

| Content | Location |
|---|---|
| What a function/class does, its parameters, returns and errors | Function/class docstring |
| Concepts, background, how the pieces fit together | Module docstring |
| End-to-end walkthroughs | `examples/` |
| Edge cases, input validation details and exhaustive behaviour checks | `tests/` |

**Rules:**

1. **Summary**: one line, imperative mood ("Return…", "Fit…", "Compute…"), ending with a period. It says *what*, not *how*.
2. **Description** (optional): only what a caller needs: semantics, side effects (caching, mutation of state, files written), randomness and seeding, guarantees such as symmetry or determinism, notable cost. Do not narrate the implementation. If it grows past about 8 lines, the material is probably explanation and belongs in the module docstring.
3. **Args**: types live in the annotations, not the prose. Give the meaning, valid values or range, array **shape** (e.g. `(n_samples, n_features)`), and what `None` or the default means.
   Say when an argument is ignored only if a user could reasonably expect it to have an effect.
4. **Returns**: what is returned, its shape, and the **special values** (`inf`, `nan`, empty list) a user meets in normal use, with when they occur. A step-by-step account of how special values arise belongs in `Notes`, and only if it is short.
5. **Raises**: one entry per exception type a caller can observe, with the triggers a user is likely to hit; summarise the rest (e.g. "or an argument is out of range; the message names it") instead of listing every check. Never list exceptions that cannot occur.
6. **Examples**: 1–3 short doctests showing typical use. They are documentation, not a test suite: edge cases go in `tests/`.
7. **Notes / References** (optional): formulas, and papers for methods (e.g. BED, ProGED, EDHiE).
   Write maths in LaTeX as `$...$` (inline) or `$$...$$` (display); the docs render it with KaTeX.
   Keep it readable as plain text too, since `help()` shows the source. A docstring with a backslash
   (`\sum`) must be a raw string (`r"""`, ruff D301). A literal `$` in prose goes inside backticks.
8. **Section order**: summary, description, `Args`, `Returns` / `Yields`, `Raises`, `See Also`, `Examples`, `Notes`, `References`.
   `See Also` lists related public names a user looking at this one would want, as a bullet list with one entry per bullet: `- [Name][full.dotted.path]: what it is for.` (bullets also for a single entry; plain lines run together into one paragraph when rendered).
9. **Classes**: describe what the object represents. `__init__` arguments are documented in the class docstring (`merge_init_into_class` is enabled). Public attributes go in an `Attributes` section.
10. **Private helpers** (`_name`): a one-line summary is enough unless the helper implements a non-trivial algorithm.
11. **Length**: as a guide, about 15–25 lines before `Examples` for a function and about 30 for a class. Longer usually means explanation that belongs in the module docstring, or detail that belongs in the tests.

**Example:**

```python
def rmse(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the root-mean-square error of a model's predictions.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``sqrt(mean((predict(X) - y) ** 2))``. ``nan`` if any prediction is ``nan``.

    Examples:
        >>> rmse(lambda X: X[:, 0], np.array([[1.0], [2.0]]), np.array([1.0, 4.0]))
        1.4142135623730951
    """
```

**Checking docstrings**: `ruff check` enforces the docstring rules (the project config enables the `D` rules and the `DOC` rules for undocumented returns, yields and exceptions), and `mkdocs build` fails on any warning, such as a broken cross-reference:

```bash
ruff check SRToolkit/path/to/module.py
pytest --doctest-modules SRToolkit/path/to/module.py
mkdocs build
```

## Writing tests

Tests check what the code is **supposed** to do, not what it currently does. The docstring states the user-facing contract; for details it leaves out on purpose (rare cases, the exact input checks), the intended behaviour is decided by the maintainer and the test is its record.

- Design tests from the signature and docstring first, then use coverage to find untested branches. `python scripts/spec_view.py <module>` prints a module's spec without function bodies.
- Use the strongest oracle available: a hand-computed or analytic value, then a trusted reference implementation (SciPy, NumPy), then a property (Hypothesis), then a metamorphic relation. Snapshot ("same as last time") tests are a last resort.
- Every assertion must be able to fail for a plausible bug. `isinstance(result, float)` on its own is not a test.
- Never set an expected value by copying the code's current output. A failing test is a finding: decide whether the code, the docstring or the test is wrong. Record confirmed bugs as `@pytest.mark.xfail(strict=True, reason="BUG: ...")`.
- Test through the public API. Use `pytest.raises(SpecificError, match="...")`, seed all randomness, and mock only external boundaries (network, filesystem locations, time).
- Keep tests lean, because every test has to be worth reading. Every test has a stated reason:
  - **clause**: a behaviour the docstring states;
  - **boundary**: an edge of the valid inputs the docstring defines (n = 1, empty, smallest allowed value);
  - **implied**: a contract users rely on without it being written (inputs not mutated, determinism under a seed, no global side effects, invalid input raises a clear error), a mathematical consequence of the documented definition, or consistency between functions;
  - **detail**: a behaviour the docstring leaves out on purpose because users rarely meet it (e.g. how `nan` entries are handled), whose intended form the maintainer has confirmed. The test's docstring or comment states the decision;
  - **regression**: a specific bug that was fixed.

  Group tests by the function or class they test, and within each group order them by reason: clause first, then boundary and implied, then invalid inputs, then detail and regression. The start of each group then shows typical use, and the rare cases follow.

  Give each test a one-line docstring of at most about 70 characters stating the expected behaviour, ending with its reason: `"""A re-added var keeps its column. (regression)"""`. Give parametrized cases short descriptive `ids`.

- Each reviewed module has a **test map**, `tests/maps/<dotted.module>.md`: per public function, what its tests check, so a reader can see at a glance what is and isn't covered. Start it with `# <dotted.module>` and ``Tests: `tests/<path>/test_<module>.py` ``, then one `## Class.method` section per public function (several closely tied ones may share a heading, comma-separated). Inside a section, use these subsections in this order, leaving out empty ones:
  - **Behaviour**: what the docstring promises.
  - **Guarantees**: implied contracts (inputs not mutated, consistency between functions).
  - **Edge cases**: boundaries and rare cases.
  - **Raises**: one bullet per exception type, the type first.
  - **Regressions**: fixed bugs, saying what used to go wrong.
  - **Not tested, on purpose**: known behaviour without a dedicated test, with the reason in brackets: `(wording)`, `(decided: ...)`, or `(covered)` followed by the test that covers it.

  One behaviour per bullet, at most about 80 characters, ending with `→` and the tests that check it, without the `test_` prefix: ``→ `add_symbol_invalid_raises` ``, or one case: ``→ `add_symbol_invalid_raises[bad-type]` ``. `python scripts/test_view.py` checks every map (each test referenced, each reference real, each public function with a section) and writes copies to `notes/test_maps/` that add to each heading the dates its code and newest test last changed, with ⚠ when the code changed after its tests.

  A test without one of these reasons does not belong. Implied behaviour that a typical user should rely on explicitly belongs in the docstring; rare details stay in the tests. Use the strongest one or two oracles per behaviour, parametrized tables for edge cases and invalid inputs, and one `xfail` per distinct bug. Tests that kill no mutant the others miss, and are not the only test for their reason, should be merged or deleted.
- Coverage finds untested code; mutation testing shows whether tested code is actually checked. Always run mutmut on one module, with a worker cap, a memory limit for the whole run and one per process: each worker imports the full scientific stack, and a mutant of a stopping condition can grow without bound (a plain 8 GB cap still froze a laptop). With `ulimit -v`, such a mutant crashes alone and counts as killed:

  ```bash
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 -p CPUQuota=400% \
      bash -c 'ulimit -v 2000000; exec nice -n 10 mutmut run --max-children 2 "SRToolkit.utils.measures*"'
  ```

  Construct the object inside the test when its constructor logic is under test: mutmut imports the test module once, so objects built in a `parametrize` list exist before a mutant is switched on, and constructor mutants look like survivors.

## Adding an approach

The [Approaches page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/approaches/) (`docs/approaches.md`) lists every approach with its status.

**Where it goes.** The library contains:

- native approaches, from the method's authors or their research group;
- approaches endorsed by an author of the method;
- textbook methods: well-established ones with many independent implementations, such as genetic programming (Koza, 1992).

Everything else is shared as a [bundle](https://smeznar.github.io/SymbolicRegressionToolkit/latest/guides/sharing/) and listed on the same page with the same information. That includes verified implementations whose authors have not replied.

**What a pull request needs:**

1. An entry on the Approaches page in the form of the existing ones: the idea, the paper and original code, what is the same, the main differences, the implementation differences, and how to describe it in a paper. Take the differences from the original code, not only from the paper.
2. A citation on the Citations page.
3. A licence check: code copied or translated from the original must have a licence compatible with GPL-3.0, and its notice must be kept.
4. For the status *verified*: a script that compares the implementation with the original, and the stored results of the original.
5. For the library: tests (see [Writing tests](#writing-tests)) and docstrings. Heavy dependencies go into an optional extra.

**The method's authors.** Contact them before an approach is added to the library, unless it is a textbook method, and record the answer in the entry. They can correct the entry, or have the approach renamed or removed, at any time. An endorsement names the author and the SRToolkit version, and lapses when the search changes until the author confirms it again.

**Moving between the two.** An approach can move from a bundle to the library, or from the library to a bundle, over time. Its entry stays on the page.

## Submitting a pull request

1. Push your branch to your fork:

   ```bash
   git push origin my-feature
   ```

2. Open a pull request against the `master` branch of `smeznar/SymbolicRegressionToolkit`.
3. Describe what the PR does and, if it fixes a bug, link the relevant issue.
4. Make sure all CI checks pass before requesting a review.
