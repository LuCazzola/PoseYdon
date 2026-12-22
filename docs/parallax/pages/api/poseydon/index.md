# `poseydon`

The API pages are the library's docstrings, rendered from `src/poseydon/`: one page per package,
each with its modules. They say what each piece promises in its own words; the
[User Guide](../../user-guide/index.md) says how the pieces fit and why. This page is the top-level
package, with the command line, the config schemas, `Rig` and `MotionPipeline`.

The public surface is what each package's `__all__` lists. Every package `__init__.py` declares one.
The rule is that a name is public when `scripts/`, `tools/`, `tests/` or these docs use it, and internal
otherwise. A package that defines nothing of its own, such as `poseydon.core`, lists its submodules.
Some packages do not list every submodule the tooling imports yet (`poseydon.build.sources` is one).
`test_every_package_declares_its_public_names` (`tests/test_rules.py`) fails on a package without
`__all__`, or with a listed name that does not import; it does not check that the tooling's names are listed.

::: poseydon

::: poseydon.api

::: poseydon.cli

::: poseydon.config

::: poseydon.pipeline

::: poseydon.rig
