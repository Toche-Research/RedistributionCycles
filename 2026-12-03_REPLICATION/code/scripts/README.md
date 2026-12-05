<!-- Describes what belongs in this directory. -->

# code/scripts

The scripts that produce everything the paper quotes: the figures, the table bodies and the macro
files holding the computed numbers.

They are run from anywhere: each resolves its paths from `__file__` and puts the package directory
beside it on `sys.path` itself, so no `PYTHONPATH` needs setting. Each writes into `code/out/`; none writes outside the repository. The paper reads what they write.

The model itself lives in the package directory, not here: these scripts set parameters, call it,
and format the output.

## The example of Kemp, Long and Shimomura, and optimal orbits

| script | writes | what |
|---|---|---|
| `kls_common.py` | nothing | closed-form canonical system (fixed or elastic hours), orbits, first Lyapunov coefficient, the concavity test of H^0 in (k, a), paths on the invariant manifold of an orbit |
| `kls_direct.py` | nothing | the direct method (consumption path as unknowns, exact adjoint gradient) |
| `kls_orbits.py` | `out/data/kls_orbits.json`, `kls_orbit_S1.npz`, `kls_orbit_Q.npz` | their example: Jacobian, roots, crossing, Lyapunov signs; orbits in completions S1 and Q; the path they describe |
| `kls_labour.py` | `out/data/kls_labour.json`, `kls_labour.npz` | economy E1 (elastic hours, bias one): Hopf point, orbits, the candidate path from mu(0) = 0, concavity on a box; thresholds B and G |
| `kls_run_direct.py CASE` | `out/data/kls_direct_CASE.json` | optimal or dominated, CASE in S1, Q, E1 |
| `kls_e1_checks.py` | `out/data/kls_e1_checks.json` | economy E1: concavity of H^0 on the box widened by 2 per cent, the global bound from k0, the interval of the bias over which mu still vanishes on the orbit |
| `kls_floor.py CASE` | `out/data/kls_floor_CASE.json` | S1 and Q: the gain over the candidate with capitalists' consumption bounded below by 0.5 c* and 0.8 c* |
| `kls_figures.py` | `out/figures/fig_kls.pdf` | Figure fig:kls |
| `kls_macros.py` | `out/macros/macros_kls.tex` | every number of Sections 8.2 and 9 |

Order: kls_orbits.py, kls_labour.py, kls_run_direct.py S1 / Q / E1 (about 25 minutes each), kls_e1_checks.py (about 1 minute), kls_floor.py S1 / Q (about 2 minutes each), kls_figures.py, kls_macros.py.

## Checks on the plans computed by the direct method

| script | writes | what |
|---|---|---|
| `cycle_checks.py A` | `out/data/cycle_checks_A.json` | first-order conditions at the plans with spells, the loss from forbidding a second spell, the dates of the spells at three horizons (about 20 minutes) |
| `cycle_checks.py B` | `out/data/cycle_checks_B.json` | a search for spells with isoelastic and exponential utility over capital shares, biases and Frisch elasticities (about 20 minutes) |
| `cycle_checks.py C` | `out/data/cycle_checks_C.json` | isoelastic utility above a positive minimum level of consumption, capital shares below one half (about 15 minutes on two cores) |
| `cycle_checks.py D` | `out/data/cycle_checks_D.json` | the checks of part A in the two completions of the example of Kemp, Long and Shimomura (about 10 minutes on two cores) |
| `cycle_checks.py macros` | `out/macros/macros_checks.tex` | the numbers of the two paragraphs after the observation on cycles through zero consumption |
| `distance.py` | `out/tables/tbl_distance.tex` | the pass-through against the threshold of complete instability at capital shares 0.3, 0.36 and 0.4 (closed forms; under a second) |
| `prop11_check.py` | nothing (prints) | a numerical check of Proposition 11, parts (iii) and (iv), on 2,000,000 random draws: the capital share that complete instability requires with isoelastic capitalists, (12 + 2 sqrt 2)/17 (a few seconds; needs numpy only) |

## The runs behind `macros_runs.tex` and `macros_closed_loop.tex`

`make_macros.py` reads the stored outputs in `code/runs/` (see `code/runs/README.md`) and writes `code/out/macros/macros_runs.tex`. `code/runs/closed_loop/make_macros.py` writes `macros_closed_loop.tex`.
