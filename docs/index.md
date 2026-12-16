---
title: Home
hide:
  - navigation
  - toc
---

<style>
  .md-content__button { display: none; }
  .hero { display: flex; gap: 2.5rem; align-items: center; margin: 1rem 0 2.5rem; flex-wrap: wrap; }
  .hero img { width: 200px; flex: none; }
  .hero-text { flex: 1 1 320px; }
  .hero-text h1 { margin: 0 0 .4em; font-weight: 700; color: var(--md-typeset-color); }
  .hero-text p { font-size: 1.05rem; margin: 0 0 1.2em; }
  .hero-text .md-button { margin: 0 .5em .5em 0; }
</style>

<div class="hero" markdown>

![SRToolkit logo](assets/imgs/logo-light.webp#only-light)
![SRToolkit logo](assets/imgs/logo-dark.webp#only-dark)

<div class="hero-text" markdown>

# Symbolic Regression Toolkit

Shared infrastructure for symbolic regression and equation discovery research:
benchmarks, evaluation, expression tools and reproducible experiments.

[Get started](guides/quickstart.md){ .md-button .md-button--primary }
[API reference](references/index.md){ .md-button }

```bash
pip install symbolic-regression-toolkit
```

</div>
</div>

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } **Quickstart**

    ---

    Install SRToolkit and run your first benchmark in a few minutes.

    [:octicons-arrow-right-24: Quickstart](guides/quickstart.md)

-   :material-school-outline:{ .lg .middle } **Tutorial**

    ---

    A whole study on one task: run, improve with background knowledge, compare, share.

    [:octicons-arrow-right-24: Tutorial](guides/tutorial.md)

-   :material-chart-box-outline:{ .lg .middle } **Benchmark approaches**

    ---

    Evaluate SR approaches on Nguyen, Feynman and SRSD-Feynman, with checkpoints and grids.

    [:octicons-arrow-right-24: Benchmarking](guides/benchmarking.md)

-   :material-database-plus-outline:{ .lg .middle } **Bring your own task**

    ---

    Make tasks from your data or a formula, with units, constraints and priors.

    [:octicons-arrow-right-24: Custom dataset](guides/custom-dataset.md)

-   :material-puzzle-outline:{ .lg .middle } **Bring your own approach**

    ---

    Wrap your SR method and compare it with the built-in approaches.

    [:octicons-arrow-right-24: Custom approach](guides/custom-approach.md)

-   :material-file-tree-outline:{ .lg .middle } **Grammars**

    ---

    Generate expressions from grammars, with constraints on their structure.

    [:octicons-arrow-right-24: Grammars](guides/grammars.md)

-   :material-function-variant:{ .lg .middle } **Work with expressions**

    ---

    Parse, compile, simplify and compare expressions, and fit their constants.

    [:octicons-arrow-right-24: Expressions](guides/expression-manipulation.md)

-   :material-share-variant-outline:{ .lg .middle } **Share your work**

    ---

    One archive with a task or a whole study, its data and your custom code.

    [:octicons-arrow-right-24: Sharing](guides/sharing.md)

</div>

<!-- The README's title, logo and badges are replaced by the hero; its body follows. -->
--8<-- "README.md:body"
