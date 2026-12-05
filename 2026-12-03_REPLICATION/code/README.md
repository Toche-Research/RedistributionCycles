<!-- Describes what belongs in this directory. -->

# code

The replication package: the code that produces every number, table and figure the paper quotes, and
the outputs it writes.

| | |
|---|---|
| the package directory | the model itself, imported by the scripts; writes nothing |
| `scripts/` | the producers, which can be run from any directory |
| `tests/` | checks against closed forms and limiting cases |
| `out/` | everything the scripts write; generated, and reproducible |
| `runs/` | the dynamic programming solver, the direct maximizations and their stored outputs |

Each script finds its paths from its own location. Nothing writes outside the repository.
The paper reads the files of `out/macros/`, `out/tables/` and `out/figures/`.
