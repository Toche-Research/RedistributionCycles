# Replication package

"Cyclical Redistributive Taxation and Labor Supply", by Patrick Toche.

The package holds the code that produces the numbers, tables and figures of the paper and of its working paper, the outputs of that code, and the working paper.

## Layout

| | |
|---|---|
| `code/rediscycles/` | the model, imported by the scripts; writes no file |
| `code/scripts/` | the scripts that produce the numbers, tables and figures; `code/scripts/README.md` lists each script, what it writes and how long it runs |
| `code/runs/` | the dynamic programming solver, the direct maximizations and their stored outputs, read by `code/scripts/make_macros.py`; see `code/runs/README.md` |
| `code/tests/` | checks against closed forms and limiting cases |
| `code/out/` | everything the scripts write: `macros/` (the numbers quoted in the text), `tables/`, `figures/`, `data/` |
| `code/requirements.txt` | the Python libraries |
| `working_paper/redistribution_cycles_wp.pdf` | the working paper, 71 pages |

No data are used.

## Requirements

Python 3 with numpy, scipy and matplotlib (`python3 -m pip install -r code/requirements.txt`). The figure scripts use the pgf backend of matplotlib and need a LaTeX installation; no other script needs LaTeX.

## How to run

Each script finds its paths from its own location. `code/scripts/README.md` gives the order and the running times; `code/runs/README.md` gives the two commands that regenerate `macros_runs.tex` and `macros_closed_loop.tex` from the stored outputs.

## What was rerun, and what was not

- After the last change to the code that affects a number:
  - `cycle_checks.py A` and `B` were rerun in full and reproduce the stored results (the stored files gained one field); `cycle_checks.py C` and `D` were run, and their outputs are the files shipped; `cycle_checks.py macros` reproduces `macros_checks.tex` byte for byte.
  - `make_macros.py` and `runs/closed_loop/make_macros.py` reproduce `macros_runs.tex` and `macros_closed_loop.tex` byte for byte from the stored outputs.
  - `runs/bias_labour/local.py`, `runs/bias_labour/bound.py` and `runs/ces_crra/crra_hopf.py` reproduce their stored outputs byte for byte.
  - The scripts of `code/scripts/` other than the three long direct runs (`kls_run_direct.py S1`, `Q`, `E1`, about 25 minutes each) were rerun and reproduce the macro files and tables byte for byte.
- `code/scripts/prop11_check.py` draws 2,000,000 random parameter values and finds no violation of Proposition 11, parts (iii) and (iv). It prints its result and writes no file; no number of the paper comes from it.
- Not rerun for this package: the three long direct runs above, and the long runs of `code/runs/` (the dynamic programming grids and the direct maximizations). Their stored outputs are in the package.
- Comments and docstrings were edited after these runs, together with the first line of `macros_closed_loop.tex` and `macros_kls.tex`, which names the script that wrote the file. No line of code that computes a number changed.

## Known limits

- `runs/optimality/candidates.py` and `rank_candidates.py` read a folder that is not in the package; they produce no number of the paper.
- At a capital share of 0.9 the direct method of `cycle_checks.py` finds no feasible plan from its two starting paths; the paper's economy with that capital share is computed by `kls_labour.py` and `kls_run_direct.py E1`.
