# SRToolkit.__init__

Tests: `tests/test_package.py`

Covers the package `__init__` files: the root, utils, utils.grammar, dataset, evaluation,
approaches, experiments and bundle.

## SRToolkit (package root)

**Behaviour**
- `import *` binds exactly the 7 submodules of the docstring's list. → `star_import_binds_exactly_the_subpackages`

**Guarantees**
- `import *` loads no torch or pymoo. → `star_import_binds_exactly_the_subpackages`

**Not tested, on purpose**
- `import SRToolkit` loads no torch/pymoo. (covered) `test_EDHiE.py::test_edhie_is_imported_on_first_access`
- `import SRToolkit` enables bundle imports. (covered) `test_bundle.py::TestPackageSurface::test_import_srtoolkit_puts_store_on_sys_path`
- The version has one source, `__version__` (decided: pyproject reads it; no test).

## Subpackage exports (package)

**Guarantees**
- Every subpackage `__all__` has no duplicates and every name resolves. → `subpackage_all_is_unique_and_resolves`

**Edge cases**
- DerivationError, RunSummary, the ranking classes: the defining objects (decided). → `new_exports_are_the_defining_objects`
- evaluation omits EvalResult, ModelResult, ModelStore, build_ranking (decided). → `evaluation_does_not_export_module_path_names`

**Not tested, on purpose**
- The exact `bundle.__all__` set. (covered) `test_bundle.py::TestPackageSurface::test_public_api`

## Lazy import in approaches/__init__ (package)

**Not tested, on purpose**
- EDHiE is imported on first access. (covered) `test_EDHiE.py::test_edhie_is_imported_on_first_access`
- Without the extra EDHiE imports; instantiating raises. (covered) `test_EDHiE.py::test_edhie_without_dependency_raises_on_instantiation`
- Other missing attributes raise AttributeError. (covered) `test_EDHiE.py::test_unknown_attribute_raises`
- After the submodule import, the package attribute is the class. (covered) `test_EDHiE.py::test_package_attribute_stays_the_class_after_submodule_import`
- Package attributes can still be assigned. (covered) `test_EDHiE.py::test_package_attributes_can_still_be_assigned`
- `from SRToolkit.approaches import *` imports torch and pymoo (decided: accepted, EDHiE stays in `__all__`).
