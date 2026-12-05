"""Optimal or dominated: each candidate path against the best plan found by the direct method.

Cases (usage: kls_run_direct.py CASE, CASE in S1, Q, E1):
  S1  the example of Kemp, Long and Shimomura completed with Cobb--Douglas technology, bias 1.88: the plan that
      follows the closed orbit from the point where k = k* (kls_orbits.py);
  Q   the completion on the side their Appendix states, bias 1.92: the path from k* on the stable manifold of the
      closed orbit, which passes into the orbit about a completely unstable stationary state (kls_orbits.py);
  E1  elastic hours, bias one: the candidate path from k0 with mu(0) = 0 that converges to the closed orbit
      (kls_labour.py).
For each case, the direct method (kls_direct.py) is run from four starting paths at two step sizes, h and h/2,
over a horizon with rho T = 30. The candidate's consumption path is evaluated on the same grids. Reported:
the discrete welfare of the candidate and of the best plan found at each step size, the gain of the best plan
over the candidate in per cent of consumption (both classes, permanently, at the stationary state), and the
change of each between the step sizes, which measures the discretization error.
Writes code/out/data/kls_direct_<CASE>.json.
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


def periodic_c(X, T, x_start):
    """c(t) along the closed orbit sampled densely in phase (X, 4 x n, from phase 0), started at x_start."""
    n = X.shape[1]
    scale = (X.max(axis=1) - X.min(axis=1))[:, None]
    i0 = int(np.argmin(np.sum(((X - x_start[:, None]) / scale) ** 2, axis=0)))
    cs = np.roll(X[1], -i0)
    return lambda t: np.interp(np.mod(t, T), np.linspace(0, T, n, endpoint=False), cs, period=T)


if case == 'S1':
    o = J('kls_orbits.json')['orbits']['S1']; d = Z('kls_orbit_S1.npz')
    E = Econ(rho=1.0, R=o['R']); k0 = E.ks
    cand = periodic_c(d['X'], o['period'], d['x_kstar'])
    W_cont = o['W_orbit_from_kstar']
elif case == 'Q':
    o = J('kls_orbits.json')['orbits']; d = Z('kls_orbit_Q.npz')
    E = Econ(rho=1.0, R=o['Q']['R'], delta=DELTA_Q); k0 = d['path_X'][0, 0]
    tp, cp = d['path_t'], d['path_X'][1]; T_or = o['Q']['period']
    orb = periodic_c(d['X'], T_or, d['path_X'][:, -1])
    cand = lambda t: np.where(t <= tp[-1], np.interp(t, tp, cp), orb(t - tp[-1]))
    W_cont = o['Q_path']['W']
elif case == 'E1':
    r = J('kls_labour.json'); d = Z('kls_labour.npz')
    P = dict(r['params']); P['eta'] = r['path']['eta']
    E = Econ(**P); k0 = d['path_X'][0, 0]
    tp, cp = d['path_t'], d['path_X'][1]
    T_or = float(d['period'])
    # after the stretch computed (six periods), the path is continued by the orbit; its welfare weight there
    # is below exp(-6 rho T_or)
    orb = periodic_c(d['orbit_X'], T_or, d['path_X'][:, -1])
    cand = lambda t: np.where(t <= tp[-1], np.interp(t, tp, cp), orb(t - tp[-1]))
    W_cont = r['path']['W']
else:
    raise SystemExit(case)

T = 30.0 / E.rho
H = [T / 1000, T / 2000]


def starts(D):
    t = D.t; cs = E.cs; rt = E.rho * t
    taper = np.clip((T - 0.2 * T - t) / (0.1 * T), 0, 1)
    tp_ = lambda c: c * taper + cs * (1 - taper)
    out = dict(candidate=tp_(cand(t)),
               constant=cs * np.ones_like(t) * (k0 / E.ks),
               crash=tp_(cs * (1 - 0.7 * np.exp(-(rt / 1.5) ** 2))),
               boom=tp_(cs * (1 + 0.15 * np.exp(-((rt - 1) / 0.7) ** 2) - 0.5 * np.exp(-((rt - 3) / 0.6) ** 2))))
    for v in out.values():
        v[-1] = cs
    return out


res = dict(case=case, k0_over_kstar=float(k0 / E.ks), T=T, rhoT=E.rho * T, W_candidate_continuous=W_cont,
           ce_candidate_continuous=E.ce(W_cont), runs={})
for h in H:
    D = Direct(E, k0, T, h)
    Wc, gc = discrete_value(E, cand, k0, T, h)
    row = dict(W_candidate=Wc, k0_err_candidate=gc, starts={})
    best = None
    for name, c0 in starts(D).items():
        t0 = time.time()
        try:
            s = D.solve(c0)
        except Exception as e:                     # a start that leaves the domain is reported, not hidden
            row['starts'][name] = dict(error=str(e)); continue
        cmin = float(s['c'].min() / E.cs)
        ok = bool(np.isfinite(s['W']))
        row['starts'][name] = dict(W=s['W'], k0_err=s['k0_err'], cmin=cmin, seconds=time.time() - t0,
                                   gain_ce=float(E.ce(s['W']) - E.ce(Wc)) if ok else None)
        print(case, h, name, row['starts'][name], flush=True)
        if np.isfinite(s['W']) and abs(s['k0_err']) < 1e-8 and (best is None or s['W'] > best[1]['W']):
            best = (name, s)
    row['best_start'] = best[0]; row['W_best'] = best[1]['W']
    row['gain_ce_best_over_candidate'] = float(E.ce(best[1]['W']) - E.ce(Wc))
    row['ce_best'] = float(E.ce(best[1]['W'])); row['ce_candidate'] = float(E.ce(Wc))
    row['best_c_min'] = float(best[1]['c'].min() / E.cs)
    row['best_low_c_share'] = float(np.mean(best[1]['c'][:-1] <= 1e-3 * E.cs))
    np.savez_compressed(os.path.join(OUT, f'kls_direct_{case}_{len(res["runs"])}.npz'), t=D.t, c=best[1]['c'],
                        k=best[1]['k'], c_cand=cand(D.t))
    res['runs'][f'{h:.6g}'] = row
# discretization error: change of each quantity between the two step sizes
r0, r1 = (res['runs'][f'{h:.6g}'] for h in H)
res['disc_change_candidate_ce'] = abs(r1['ce_candidate'] - r0['ce_candidate'])
res['disc_change_best_ce'] = abs(r1['ce_best'] - r0['ce_best'])
res['disc_change_gain'] = abs(r1['gain_ce_best_over_candidate'] - r0['gain_ce_best_over_candidate'])
res['candidate_continuous_vs_fine_ce'] = abs(res['ce_candidate_continuous'] - r1['ce_candidate'])
json.dump(res, open(os.path.join(OUT, f'kls_direct_{case}.json'), 'w'), indent=1, default=float)
print('done', case, {k: v for k, v in res.items() if k != 'runs'})
