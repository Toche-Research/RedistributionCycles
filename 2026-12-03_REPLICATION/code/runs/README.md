# code/runs

The solver and the runs behind `macros_runs.tex` and `macros_closed_loop.tex`.

| folder | content | read by |
|---|---|---|
| `optimality/` | the economy (`econ.py`) and the dynamic programming solver (`hjb2.py`) | the other folders |
| `corners/` | plans at the lower bound of capitalists' consumption (`point.py`, `hara.py`, `direct_gen.py`; `klsecon.py`, the example of Kemp, Long and Shimomura; `arrow.py`, the local test of Arrow's sufficient condition) | `code/scripts/make_macros.py` |
| `bias_labour/` | local thresholds, the bound, the bias at which the best plan computed starts to cycle | `code/scripts/make_macros.py` |
| `ces_crra/` | isoelastic capitalists with a technology of constant elasticity of substitution | `code/scripts/make_macros.py` |
| `closed_loop/` | the government that cannot commit; its own `make_macros.py` writes `macros_closed_loop.tex` | the article |

Each script finds the other folders from its own location, so the folders can be run from any directory.
Python with numpy and scipy is required.

Lists of runs and their logs. `corners/drive.py` runs the map in lists: `main`, `sets` and `eta` are built into the
script (logs `corners/out/main_121.log`, `sets_121.log`, `eta_121.log`); the other lists are files of JSON specs, one
per line:

| list | points | log |
|---|---|---|
| `corners/eps05_n121_eps0_n161.jsonl` | eps = 0.5, sigma = 0.25, 0.5, 0.75, every R of the map, grid n = 121; and eps = 0, sigma = 0.5, R = 1.2, 1.5, 1.9 on the grid n = 161 with c/c* up to 10 | `corners/out/eps05_n121_eps0_n161.log` |
| `corners/epspm1_n201.jsonl` | eps = -1, sigma = 0.25, 0.5, 0.75, R from 0.8 to 1.9, and six points with eps = 1, on the finer grid n = 201 | `corners/out/epspm1_n201.log` |
| `corners/omega4_n201.jsonl` | the two points of the omega = 4 set (eps = 0, sigma = 0.25, R = 0.9, eta = 0 and 0.5), grid n = 201 | `corners/out/omega4_n201.log` |

The direct method of `corners/direct_gen.py` was run from three kinds of start (`hjb`, the saved grid plan; `rest`;
`floor`); its logs are named after the starts used: `corners/out/direct_hjb_rest_floor.log` (four economies, all three
starts), `direct_rest_floor.log` (eight economies) and `direct_hjb_rest.log` (four economies). The queues of
`ces_crra/dqueue.py` are `ces_crra/out/dq_exp.txt`, `dq_iso.txt` and `dq_iso_sig15.txt` (isoelastic capitalists with
sigma = 1.5, s = 0.5, 1, 2, R = 0.8 and 1.2, and one exponential point), each with its `.log`.

To regenerate the macros from the stored outputs:

    python3 code/scripts/make_macros.py          # code/out/macros/macros_runs.tex
    python3 code/runs/closed_loop/make_macros.py # code/runs/closed_loop/macros_closed_loop.tex

Both commands reproduce the macro files of the package byte for byte, and `bias_labour/local.py`,
`bias_labour/bound.py` and `ces_crra/crra_hopf.py`, rerun, reproduce their stored outputs byte for byte. The long runs
(the dynamic programming grids and the direct maximizations, whose outputs are in each folder's `out/`) were not
rerun for this package; their stored outputs are the ones the macros are computed from.

Not runnable as they stand: `optimality/candidates.py` and `optimality/rank_candidates.py` read a folder
(`second_check_code`) that is not part of this package; they produce no number of the paper.
`closed_loop/out/check_ol_bvp_steady_0_0.9.json` is a copy of one output of an independent boundary-value check of
the policy without commitment (its code is not part of this package); `closed_loop/make_macros.py` reads it.
