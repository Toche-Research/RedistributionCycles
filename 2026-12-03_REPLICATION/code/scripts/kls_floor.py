"""Domination without spells of zero consumption.

The best plans found by kls_run_direct.py in completions S1 and Q hold capitalists' consumption at zero for part
of the horizon, which the assumption u'(0) = infinity of Kemp, Long and Shimomura excludes. Here the direct method
is rerun with capitalists' consumption bounded below by a share of c* (0.5 and 0.8), at both step sizes of
kls_run_direct.py, started from the candidate path raised to the floor; the gain over the candidate path (on the
same grid) is reported. A plan that respects the floor is a plan, so a positive gain shows that the candidate is
dominated by a plan with no spell of low consumption.

usage: kls_floor.py CASE (CASE in S1, Q). Writes code/out/data/kls_floor_<CASE>.json.
"""
import os, sys, json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import Econ
from kls_direct import Direct, discrete_value

OUT = os.path.join(HERE, '..', 'out', 'data')
case = sys.argv[1]
J = lambda f: json.load(open(os.path.join(OUT, f)))
Z = lambda f: np.load(os.path.join(OUT, f))
DELTA_Q = -25.0 + 1.875
FLOORS = (0.5, 0.8)


def periodic_c(X, T, x_start):
    n = X.shape[1]
    scale = (X.max(axis=1) - X.min(axis=1))[:, None]
    i0 = int(np.argmin(np.sum(((X - x_start[:, None]) / scale) ** 2, axis=0)))
    cs = np.roll(X[1], -i0)
    return lambda t: np.interp(np.mod(t, T), np.linspace(0, T, n, endpoint=False), cs, period=T)


if case == 'S1':                             # as in kls_run_direct.py
    o = J('kls_orbits.json')['orbits']['S1']; d = Z('kls_orbit_S1.npz')
    E = Econ(rho=1.0, R=o['R']); k0 = E.ks
    cand = periodic_c(d['X'], o['period'], d['x_kstar'])
elif case == 'Q':
    o = J('kls_orbits.json')['orbits']; d = Z('kls_orbit_Q.npz')
    E = Econ(rho=1.0, R=o['Q']['R'], delta=DELTA_Q); k0 = d['path_X'][0, 0]
    tp, cp = d['path_t'], d['path_X'][1]; T_or = o['Q']['period']
    orb = periodic_c(d['X'], T_or, d['path_X'][:, -1])
    cand = lambda t: np.where(t <= tp[-1], np.interp(t, tp, cp), orb(t - tp[-1]))
else:
    raise SystemExit(case)

T = 30.0 / E.rho
unc = J(f'kls_direct_{case}.json')['runs']
res = dict(case=case, floors=FLOORS, runs={})
for h in (T / 1000, T / 2000):
    Wc, _ = discrete_value(E, cand, k0, T, h)
    row = dict(W_candidate=Wc, gain_unconstrained=unc[f'{h:.6g}']['gain_ce_best_over_candidate'], floors={})
    for fl in FLOORS:
        t0 = time.time()
        D = Direct(E, k0, T, h); D.cmin = fl * E.cs
        c0 = np.maximum(cand(D.t), 1.01 * fl * E.cs); c0[-1] = E.cs
        s = D.solve(c0)
        row['floors'][str(fl)] = dict(W=s['W'], gain_ce=float(E.ce(s['W']) - E.ce(Wc)), k0_err=s['k0_err'],
                                      cmin=float(s['c'].min() / E.cs), seconds=time.time() - t0)
        print(case, f'{h:.6g}', fl, row['floors'][str(fl)], flush=True)
    res['runs'][f'{h:.6g}'] = row
json.dump(res, open(os.path.join(OUT, f'kls_floor_{case}.json'), 'w'), indent=1, default=float)
print('wrote', f'kls_floor_{case}.json')
