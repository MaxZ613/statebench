"""statebench.core: contracts and the standalone grading runtime.

Everything under ``statebench.core`` ships into the grader container, so it must import only the standard library and
other ``statebench.core`` modules (see "Grader portability" in ``docs/architecture.md``). This package deliberately
imports nothing on load; import the submodules you need.
"""
