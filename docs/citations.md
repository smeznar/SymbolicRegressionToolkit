---
hide:
  - navigation
---

# Citations

This page lists how to cite SRToolkit and the publications behind the benchmarks and approaches
included in the toolkit. Click any entry to expand it and copy the BibTeX.

## Citing SRToolkit { #cite-srtoolkit }

If you use SRToolkit in your research, please cite:

??? quote "Mežnar et al. (2026) — SRToolkit: Shared Infrastructure for Symbolic Regression Research"
    Mežnar, S., Todorovski, L. & Džeroski, S. (2026). *IEEE WCCI 2026 Workshop on Symbolic
    Regression (SymReg 2026)*, oral presentation.
    [:material-link-variant: https://openreview.net/forum?id=du21XftP2Q](https://openreview.net/forum?id=du21XftP2Q)

    ```bibtex
    @inproceedings{Meznar2026SRToolkit,
      title     = {{SRToolkit: Shared Infrastructure for Symbolic Regression Research}},
      author    = {Me{\v{z}}nar, Sebastian and Todorovski, Ljup{\v{c}}o
                   and D{\v{z}}eroski, Sa{\v{s}}o},
      booktitle = {IEEE WCCI 2026 Workshop on Symbolic Regression (SymReg 2026)},
      year      = {2026},
      url       = {https://openreview.net/forum?id=du21XftP2Q}
    }
    ```

To cite a specific version of the software, use:

??? quote "Mežnar (2026) — SRToolkit, version 1.6.0"
    Mežnar, S. (2026). *SRToolkit: Symbolic Regression / Equation Discovery Benchmark Toolkit*,
    version 1.6.0.
    [:material-link-variant: https://github.com/smeznar/SymbolicRegressionToolkit](https://github.com/smeznar/SymbolicRegressionToolkit)

    ```bibtex
    @software{Meznar2026SRToolkitSoftware,
      title   = {{SRToolkit: Symbolic Regression / Equation Discovery Benchmark Toolkit}},
      author  = {Me{\v{z}}nar, Sebastian},
      year    = {2026},
      version = {1.6.0},
      url     = {https://github.com/smeznar/SymbolicRegressionToolkit}
    }
    ```

## Publications using SRToolkit { #cite-using-srtoolkit }

??? quote "Drnovšek (2026) — Equation discovery with Monte Carlo tree search"
    Drnovšek, T. (2026). *Odkrivanje enačb z drevesnim preiskovanjem Monte Carlo*
    [Equation discovery with Monte Carlo tree search]. Master's thesis, University of Ljubljana,
    Faculty of Mathematics and Physics. In Slovenian. Implements the Grams approach (grammar-based
    Monte Carlo tree search) on SRToolkit.
    [:material-link-variant: http://hdl.handle.net/20.500.12556/RUL-187297](http://hdl.handle.net/20.500.12556/RUL-187297)

    ```bibtex
    @mastersthesis{Drnovsek2026MCTS,
      title  = {{Odkrivanje ena{\v{c}}b z drevesnim preiskovanjem Monte Carlo
                [Equation discovery with Monte Carlo tree search]}},
      author = {Drnov{\v{s}}ek, Tina},
      school = {University of Ljubljana, Faculty of Mathematics and Physics},
      year   = {2026},
      note   = {In Slovenian},
      url    = {http://hdl.handle.net/20.500.12556/RUL-187297}
    }
    ```

??? quote "Šega (2026) — Variational autoencoders and their applications"
    Šega, J. (2026). *Variacijski samokodirniki in njihova uporaba* [Variational autoencoders and
    their applications]. Bachelor's thesis, University of Ljubljana, Faculty of Mathematics and
    Physics. In Slovenian. Trains the HVAE of EDHiE with a target for the KL term on expressions
    generated with SRToolkit.
    [:material-link-variant: https://repozitorij.uni-lj.si/Dokument.php?id=247486&lang=slv](https://repozitorij.uni-lj.si/Dokument.php?id=247486&lang=slv)

    ```bibtex
    @thesis{Sega2026VAE,
      title  = {{Variacijski samokodirniki in njihova uporaba
                [Variational autoencoders and their applications]}},
      author = {{\v{S}}ega, Jakob},
      type   = {Bachelor's thesis},
      school = {University of Ljubljana, Faculty of Mathematics and Physics},
      year   = {2026},
      url    = {https://repozitorij.uni-lj.si/Dokument.php?id=247486&lang=slv}
    }
    ```

??? quote "Morales & Ekárt (2026) — Exhaustive Canonical Skeletons Generation: A Formal Dataset for Decomposable Symbolic Regression"
    Morales, G. & Ekárt, A. (2026). *IEEE Computational Intelligence Letters*, 1–6. Uses SRToolkit
    as the infrastructure for evaluating 13 SR methods on the ExCaUS-Bench benchmark.
    [:material-link-variant: https://doi.org/10.1109/LCI.2026.3753204](https://doi.org/10.1109/LCI.2026.3753204)

    ```bibtex
    @article{Morales2026Skeletons,
      title   = {{Exhaustive Canonical Skeletons Generation: A Formal Dataset for
                  Decomposable Symbolic Regression}},
      author  = {Morales, Giorgio and Ek{\'a}rt, Anik{\'o}},
      journal = {IEEE Computational Intelligence Letters},
      year    = {2026},
      pages   = {1--6},
      doi     = {10.1109/LCI.2026.3753204}
    }
    ```

## Benchmarks

### Feynman { #cite-feynman }

??? quote "Udrescu & Tegmark (2020) — AI Feynman: A physics-inspired method for symbolic regression"
    Udrescu, S.-M. & Tegmark, M. (2020). *Science Advances*, 6(16), eaay2631.
    [:material-link-variant: https://doi.org/10.1126/sciadv.aay2631](https://doi.org/10.1126/sciadv.aay2631)

    ```bibtex
    @article{Tegmark2020Feynman,
      title = {{AI Feynman: A physics-inspired method for symbolic regression}},
      author = {Udrescu, Silviu-Marian and Tegmark, Max},
      journal = {Science Advances},
      volume = {6},
      number = {16},
      pages = {eaay2631},
      year = {2020},
      publisher = {American Association for the Advancement of Science},
      doi = {10.1126/sciadv.aay2631}
    }
    ```

### SRSD Feynman { #cite-srsd-feynman }

??? quote "Matsubara et al. (2024) — Rethinking Symbolic Regression Datasets and Benchmarks for Scientific Discovery"
    Matsubara, Y., Chiba, N., Igarashi, R. & Ushiku, Y. (2024). *Journal of Data-centric Machine Learning Research*.
    [:material-link-variant: https://openreview.net/forum?id=qrUdrXsiXX](https://openreview.net/forum?id=qrUdrXsiXX)

    ```bibtex
    @article{matsubara2024rethinking,
      title={Rethinking Symbolic Regression Datasets and Benchmarks for Scientific Discovery},
      author={Matsubara, Yoshitomo and Chiba, Naoya and Igarashi, Ryo and Ushiku, Yoshitaka},
      journal={Journal of Data-centric Machine Learning Research},
      year={2024},
      url={https://openreview.net/forum?id=qrUdrXsiXX}
    }
    ```

### Nguyen { #cite-nguyen }

??? quote "Uy et al. (2011) — Semantically-based crossover in genetic programming"
    Uy, N. Q., Hoai, N. X., O'Neill, M., McKay, R. I. & Galván-López, E. (2011).
    *Genetic Programming and Evolvable Machines*, 12(2), 91–119.
    [:material-link-variant: https://doi.org/10.1007/s10710-010-9121-2](https://doi.org/10.1007/s10710-010-9121-2)

    ```bibtex
    @article{Uy2011,
      title = {Semantically-based crossover in genetic programming:
                 application to real-valued symbolic regression},
      author = {Uy, Nguyen Quang and Hoai, Nguyen Xuan and O'Neill, Michael
                 and McKay, R. I. and Galv{\'a}n-L{\'o}pez, Edgar},
      journal = {Genetic Programming and Evolvable Machines},
      volume = {12},
      number = {2},
      pages = {91--119},
      year = {2011},
      month = {Jun},
      doi = {10.1007/s10710-010-9121-2}
    }
    ```

## Approaches

### ProGED { #cite-proged }

??? quote "Brence et al. (2021) — Probabilistic grammars for equation discovery"
    Brence, J., Todorovski, L. & Džeroski, S. (2021). *Knowledge-Based Systems*, 224, 107077.
    [:material-link-variant: https://doi.org/10.1016/j.knosys.2021.107077](https://doi.org/10.1016/j.knosys.2021.107077)

    ```bibtex
    @article{Brence2021ProGED,
      title   = {Probabilistic grammars for equation discovery},
      author  = {Brence, Jure and Todorovski, Ljup{\v{c}}o and D{\v{z}}eroski, Sa{\v{s}}o},
      journal = {Knowledge-Based Systems},
      volume  = {224},
      pages   = {107077},
      year    = {2021},
      doi     = {10.1016/j.knosys.2021.107077}
    }
    ```

### Genetic programming { #cite-gp }

??? quote "Koza (1992) — Genetic Programming: On the Programming of Computers by Means of Natural Selection"
    Koza, J. R. (1992). MIT Press. ISBN 0-262-11170-5.

    ```bibtex
    @book{Koza1992GP,
      title     = {{Genetic Programming: On the Programming of Computers by Means of Natural Selection}},
      author    = {Koza, John R.},
      publisher = {MIT Press},
      address   = {Cambridge, MA},
      year      = {1992},
      isbn      = {0-262-11170-5}
    }
    ```

### EDHiE { #cite-edhie }

??? quote "Mežnar et al. (2023) — Efficient generator of mathematical expressions for symbolic regression"
    Mežnar, S., Džeroski, S. & Todorovski, L. (2023). *Machine Learning*.
    [:material-link-variant: https://doi.org/10.1007/s10994-023-06400-2](https://doi.org/10.1007/s10994-023-06400-2)

    ```bibtex
    @article{Mežnar2023HVAE,
      title   = {Efficient generator of mathematical expressions for symbolic regression},
      author  = {Me{\v{z}}nar, Sebastian and D{\v{z}}eroski, Sa{\v{s}}o
                 and Todorovski, Ljup{\v{c}}o},
      journal = {Machine Learning},
      year    = {2023},
      month   = {Sep},
      issn    = {1573-0565},
      doi     = {10.1007/s10994-023-06400-2}
    }
    ```

### DSR { #cite-dsr }

??? quote "Petersen et al. (2021) — Deep symbolic regression: Recovering mathematical expressions from data via risk-seeking policy gradients"
    Petersen, B. K., Landajuela, M., Mundhenk, T. N., Santiago, C. P., Kim, S. K. & Kim, J. T. (2021).
    *International Conference on Learning Representations*.
    [:material-link-variant: https://openreview.net/forum?id=m5Qsh0kBQG](https://openreview.net/forum?id=m5Qsh0kBQG)

    ```bibtex
    @inproceedings{Petersen2021DSR,
      title     = {Deep symbolic regression: Recovering mathematical expressions from
                   data via risk-seeking policy gradients},
      author    = {Petersen, Brenden K and Landajuela, Mikel and Mundhenk, T Nathan and
                   Santiago, Claudio P and Kim, Soo K and Kim, Joanne T},
      booktitle = {International Conference on Learning Representations},
      year      = {2021},
      url       = {https://openreview.net/forum?id=m5Qsh0kBQG}
    }
    ```

??? quote "Mundhenk et al. (2021) — Symbolic Regression via Neural-Guided Genetic Programming Population Seeding"
    Mundhenk, T. N., Landajuela, M., Glatt, R., Santiago, C. P., Faissol, D. M. & Petersen, B. K. (2021).
    *Advances in Neural Information Processing Systems*. Describes DSR's option `gp`.
    [:material-link-variant: https://proceedings.neurips.cc/paper/2021/hash/d073bb8d0c47f317dd39de9c9f004e9d-Abstract.html](https://proceedings.neurips.cc/paper/2021/hash/d073bb8d0c47f317dd39de9c9f004e9d-Abstract.html)

    ```bibtex
    @inproceedings{Mundhenk2021Seeding,
      title     = {Symbolic Regression via Neural-Guided Genetic Programming Population Seeding},
      author    = {Mundhenk, T. Nathan and Landajuela, Mikel and Glatt, Ruben and
                   Santiago, Claudio P. and Faissol, Daniel M. and Petersen, Brenden K.},
      booktitle = {Advances in Neural Information Processing Systems},
      year      = {2021},
      url       = {https://proceedings.neurips.cc/paper/2021/hash/d073bb8d0c47f317dd39de9c9f004e9d-Abstract.html}
    }
    ```
