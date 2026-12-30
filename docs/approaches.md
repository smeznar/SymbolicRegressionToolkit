---
hide:
  - navigation
---

# Approaches

This page lists the approaches available for SRToolkit: those in the library and those shared as
[bundles](guides/sharing.md). For each it says who stands behind the implementation and how it
differs from the original.

SRToolkit scores all approaches in the same way and under the same budget, and it fits the constants
of their expressions unless an approach supplies its own. Results obtained here therefore describe a
method's *search*, not its original software, which may fit constants, stop or rank expressions
differently.

| Approach | Idea | Fidelity | Authors | Get it |
|---|---|---|---|---|
| [ProGED](#approach-proged) | Samples expressions from a probabilistic grammar | Native | Endorsed | In the library |
| [GeneticProgramming](#approach-gp) | Evolves a population of expression trees | Textbook | – | In the library |
| [EDHiE](#approach-edhie) | Genetic search in a learned latent space of expressions | Native | Maintained by an author | In the library, `approaches` extra |
| [DSR](#approach-dsr) | Trains a recurrent network to write better expressions | Adapted | – | [Bundle](https://github.com/smeznar/SymbolicRegressionToolkit/raw/master/bundles/dsr/dsr.srtk) |

## What the statuses mean { #approach-statuses }

**Fidelity** says how the implementation relates to the published method. The first that fits applies:

- **Native**: comes from the method's authors or their research group.
- **Textbook**: a well-established method with many independent implementations, such as
  genetic programming (Koza, 1992).
- **Adapted**: written by others, with deliberate changes to the search; the entry lists them.
- **Verified**: written by others and compared with the original implementation; the entry links the
  comparison.
- **Experimental**: written by others and not yet compared with the original.

**Authors** says whether the method's authors have agreed to this version:

- **Maintained by an author**: an author of the method maintains this version.
- **Endorsed**: an author agrees that this version represents the method. The entry names the author
  and the SRToolkit version.
- **Contacted**: the authors were asked and have not endorsed it.
- **–**: the authors have not been asked.

The library contains native and endorsed approaches and textbook methods. All others are bundles,
which says nothing about their quality. Approaches can move between the library and bundles over time.

## Library approaches

### ProGED { #approach-proged }

Draws random expressions from a probabilistic context-free grammar. The rule probabilities make some
expressions more likely than others, so the grammar is where knowledge about the problem enters the
search.

| | |
|---|---|
| Class | [ProGED][SRToolkit.approaches.ProGED.ProGED] |
| Paper | [Brence et al. (2021)][cite-proged] |
| Original code | [brencej/ProGED](https://github.com/brencej/ProGED) |
| Fidelity | Native: all three authors of the paper have contributed to SRToolkit |
| Authors | Endorsed by Jure Brence, first author of the paper (SRToolkit 2.1) |
| Comparison with the original | Not done yet |

**Same:** independent (Monte Carlo) sampling from a probabilistic grammar.

**Main differences:** two features of the original are left out.

- *Differential equations:* the original also discovers systems of ordinary differential equations,
  including systems in which some variables are not observed. This version finds algebraic equations
  only.
- *Probabilities of expressions:* the original reports how probable each expression is under the
  grammar, summed over the sampled derivations that lead to it. This version does not compute it.

One is added:

- *Constraints* of the task guide the sampling: a rule is chosen only among those that the required
  constraints allow, custom ones included. The samples then no longer follow the probabilities of the
  grammar exactly. `constrained_sampling=False` turns this off, as in the original.

??? note "Implementation differences"
    - Expressions are evaluated as they are sampled, until the budget ends. The original first
      samples a set of models, then fits them.
    - By default, expressions are fitted as sampled, and repeats are recognised by their tokens. The
      original first simplifies each expression with SymPy and joins its constants, merges those with
      the same result, and drops those without a variable.
    - The default grammar is the task's reference grammar or, without one, a grammar built from its
      symbol library. The original builds it from a template, by default `universal`.
    - Samples that still break the task's required constraints are skipped. By default, a task allows
      at most 8 constants. The original does not fit models with more than 5 by default.
    - Expressions with consistent units come from adding
      [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits] to the grammar. The
      original has a grammar template for them.

In a paper, write "ProGED as implemented in SRToolkit", with the version you used, and cite both the
paper above and [SRToolkit][cite-srtoolkit].

### GeneticProgramming { #approach-gp }

Evolves a population of expression trees. Expressions with a lower error are more likely to become
parents, and crossover and mutation of their subtrees make the next generation. Most steps can be
changed with an option, and a subclass can replace or add operations.

| | |
|---|---|
| Class | [GeneticProgramming][SRToolkit.approaches.GP.GeneticProgramming] |
| Book | [Koza (1992)][cite-gp] |
| Fidelity | Textbook |
| Authors | – |

**Same as in the book:** generations of 500 expressions, subtree crossover with probability 0.9 that
prefers operators and functions over leaves, and trees at most 17 levels high; a child over the limit
is replaced by its parent.

**Main differences**, each with the option that gives the book's version:

- *Constants* are fitted by SRToolkit. In the book they are random numbers that only crossover moves
  around: `constants="evolve"`.
- *The first population* is sampled from the task's grammar instead of built by ramped half-and-half:
  `init="half_and_half"`.
- *Parents* are chosen by tournaments of 7 instead of in proportion to their fitness:
  `selection="roulette"`.
- *Mutation* is the operation in 10% of the draws, in which the book copies a parent instead:
  `p_subtree_mutation=0`.
- *The best expression* always stays in the population: `elites=0`.

??? note "Implementation differences"
    - Functions are not protected: an expression that is undefined on the data, e.g. through a
      division by zero, is not scored and counts as the worst.
    - An expression that was evaluated before keeps its error and does not use up the budget.
    - Children that break the task's required constraints are skipped, by default those with more
      than 8 constants.
    - Half-and-half draws the depth and the kind of each tree at random. The book makes equally many
      of each.

In a paper, write "genetic programming as implemented in SRToolkit", with the version and the options
you used, and cite both the book above and [SRToolkit][cite-srtoolkit].

### EDHiE { #approach-edhie }

Trains a hierarchical variational autoencoder (HVAE) on expressions sampled from the task's grammar,
so that similar expressions lie close together in its latent space. A genetic algorithm then searches
that space and evaluates the expression each point decodes to.

| | |
|---|---|
| Class | [EDHiE][SRToolkit.approaches.EDHiE.EDHiE] |
| Paper | [Mežnar et al. (2023)][cite-edhie] |
| Original code | [smeznar/HVAE](https://github.com/smeznar/HVAE) |
| Fidelity | Native |
| Authors | Maintained by Sebastian Mežnar, first author of the paper |
| Comparison with the original | Not done yet |

**Same:** the HVAE network, its loss with a linearly rising KL weight, the genetic algorithm and
its initial population.

**Main differences:**

- *Crossover* draws a separate mixing weight for every latent dimension; the original draws one per
  pair of parents.
- *Mutation* keeps children closer to their parents: the parent's weight is drawn from 0.75 to 1, in the
  original from 0 to 1. On 4 Feynman datasets this found more equations within 20,000 evaluations (24%
  against 14% of the runs), but its lead at 50,000 was not clear (36% against 29%).
  `min_parent_weight=0` mutates as in the original.
- *Constraints* of the task guide the decoding: every position gets the most likely symbol that the
  required constraints allow, custom ones included.
  `constrained_decoding=False` turns this off, as in the original.
- *The KL weight* in training rises to 0.035, as in the original's training script. The original's
  `EDHiE` function raises it to 1, because it passes `verbose` in the place of `max_beta`.

*Optional:* `kl_capacity` trains the HVAE with a rising target for the KL term instead of a rising weight,
as in Šega (2026), listed under [publications using SRToolkit][cite-using-srtoolkit]. In the thesis this
controls how much the latent space keeps about each expression. On 8 Feynman datasets a capacity of 20
found fewer equations than the default loss (19% against 33% of the runs), so it is off by default.

??? note "Implementation differences"
    - Decoded expressions are limited to `max_expression_length` symbols, brackets not counted. The original limits only the
      height of the tree.
    - Training expressions and candidates that break the task's required constraints are skipped.
    - Most defaults follow the example scripts of the original, not its `EDHiE` function: training
      expressions of at most 30 symbols instead of 35 tokens, 20 epochs instead of 40, and a population of 40
      instead of 200. The HVAE trains on 40,000 expressions; the function uses 50,000 and the scripts 20,000.
      Trees can be 20 levels high instead of 10.
    - Left out: HVAR, the random search in the same latent space.

The original code has itself changed since the paper, as its README notes. In a paper, write "EDHiE as
implemented in SRToolkit", with the version you used, and cite both the paper above and
[SRToolkit][cite-srtoolkit].

## Bundles

A bundle is a single `.srtk` file with the approach's code, installed with
[install][SRToolkit.bundle.install]. Installed bundles run their author's code on your computer, so
install only those you trust.

### DSR { #approach-dsr }

Trains a recurrent network that writes expressions one symbol at a time, so that the best expressions
become more likely (deep symbolic regression). With the option `gp`, genetic programming continues from
each batch of the network for a few generations before the network is trained.

| | |
|---|---|
| Class | `DSR` in [`dsr.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/bundles/dsr/dsr.py) |
| Download | [`dsr.srtk`](https://github.com/smeznar/SymbolicRegressionToolkit/raw/master/bundles/dsr/dsr.srtk), needs PyTorch and SRToolkit 2.1 |
| Paper | [Petersen et al. (2021)][cite-dsr]; for `gp`, [Mundhenk et al. (2021)][cite-dsr] |
| Original code | [dso-org/deep-symbolic-optimization-pytorch](https://github.com/dso-org/deep-symbolic-optimization-pytorch), and the older [TensorFlow version](https://github.com/dso-org/deep-symbolic-optimization) |
| Fidelity | Adapted |
| Authors | – |
| Comparison with the original | Not done yet |

```python
from SRToolkit.bundle import install

install("dsr.srtk")  # the downloaded file; asks for confirmation
from srtk_bundles.dsr_0_1_0.dsr import DSR
```

**Same:** the network and its inputs (the parent and the left sibling of the next symbol), the
risk-seeking policy gradient with the entropy bonus, the priority queue
(`training="priority_queue"`, the default with `gp`), the reward `1 / (1 + NRMSE)`, and the preferences
for the length, for equal use of operators, functions and operands, and against redundant symbols.

**Main differences:**

- *Rules* come from the task, custom constraints included. The original has its own: expressions of 4 to
  64 symbols, at most 3 constants, no nested trigonometric functions. Without a limit from the task,
  this version allows 1 to 64 symbols and 8 constants.
- *Batches* are smaller, for smaller budgets: 100 expressions with a learning rate of 0.0025. The
  original uses 1,000 with 0.0005: `DSR(batch_size=1000, learning_rate=0.0005)`.
- *Genetic programming* (`gp`) is SRToolkit's [GeneticProgramming][SRToolkit.approaches.GP.GeneticProgramming],
  with one kind of mutation by default where the original mixes several. It follows the task's required
  constraints but not its advisory ones or the redundancy rules. It is off by default, but in our
  experiments with small budgets (10,000 to 20,000 evaluations), DSR performed much better with it.
- *Left out:* the polynomial token and the pretraining of the later uDSR (Landajuela et al., 2022),
  training by proximal policy optimisation, the language-model prior and the search for control policies.

??? note "Implementation differences"
    - Constants are fitted by SRToolkit. An expression that was evaluated before counts for the training
      again, with its earlier result, and uses up only a budget on `generated`.
    - A constraint that would leave no symbol gives way, advisory ones before required ones. The others
      still hold.
    - The weights of the network start at random, as in the original's PyTorch version; in its TensorFlow
      version they start at zero.

In a paper, write "DSR as implemented in SRToolkit", with the version and the options you used, and cite
both the paper above (with `gp`, both papers) and [SRToolkit][cite-srtoolkit].

## Add an approach

We would like to list many more approaches, and those written by their own authors most of all.

- **You are an author of a method:** implement it yourself, or tell us how you would like it
  represented. If your method is listed here, you can correct its entry, endorse it, or have it
  renamed or removed at any time.
- **You implemented someone else's method:** share it as a bundle and propose an entry for this page.

Start with [Custom Approaches](guides/custom-approach.md) for the code. The requirements are in
[CONTRIBUTING.md](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/CONTRIBUTING.md#adding-an-approach),
and [an issue](https://github.com/smeznar/SymbolicRegressionToolkit/issues) is the place to ask.
