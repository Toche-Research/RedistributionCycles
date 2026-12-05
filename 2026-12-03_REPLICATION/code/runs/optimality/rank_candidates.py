"""Candidate plans and their welfare (planner, workers, capitalists), from the canonical system. Writes out/candidates.json."""
import numpy as np, json, pickle, time, warnings
from econ import Econ, SETS
from candidates import *
warnings.filterwarnings('ignore')
SCC = 'second_check_code/'   # an independent implementation, not part of this package
res = []
def ce(E, W, WL, WK):
    out = {}
    for key, f in (('ce_planner', lambda: E.ce_planner(W)), ('ce_workers', lambda: E.ce_workers(WL)), ('ce_capitalists', lambda: E.ce_capitalists(WK))):
        try: out[key] = float(f())
        except Exception: out[key] = None
    return out
def add(set_, eta, k0, name, W, WL=None, WK=None, **kw):
    E = Econ(eta=eta, **SETS[set_])
    d = dict(set=set_, eta=eta, k0rel=k0, candidate=name, W=float(W), WL=None if WL is None else float(WL), WK=None if WK is None else float(WK), **kw)
    d.update(ce(E, W, WL if WL is not None else np.nan, WK if WK is not None else np.nan))
    res.append(d); print(json.dumps(d), flush=True)

# --- steady: the paper's plan (mu(0)=0, convergent) and zero tax for ever, from 0.9 k*
import sys, os
if len(sys.argv) > 1 and sys.argv[1] == 'reuse_steady':   # rows already computed by the first run (out/candidates_part1.log)
    for l in open('out/candidates_part1.log'):
        if l.startswith('{') and json.loads(l)['set'] == 'steady': res.append(json.loads(l))
for eta in (() if len(sys.argv) > 1 else (0.0, 0.5, 2.0)):
    E = Econ(eta=eta, **SETS['steady'])
    sols, ks = plan_mu0(E, 0.9, nphi=72)
    for p, s, z, r in sols:
        t, Z, taus = path_from_backward(E, r, s)
        sign = t[np.where(np.sign(taus[1:]) != np.sign(taus[:-1]))[0]]
        add('steady', eta, 0.9, 'convergent plan, mu(0)=0 (the paper)', z[4], z[5], z[6], c0=float(z[1]/E.cs), tau0=float(taus[0]),
            first_sign_change=float(sign[0]) if len(sign) else None, tau_min=float(taus.min()))
    lf = laissez_faire(E, 0.9)
    add('steady', eta, 0.9, 'zero tax for ever', lf['W'], lf['WL'], lf['WK'], c0=float(lf['c0']))

# --- docile and recalcitrant, from k*: rest, best convergent path (mu(0) free), orbits
for set_, etas in (('docile', (0.0, 0.1389085813577187, 0.25, 0.5)), ('recalcitrant', (0.0, 0.3464114464563821, 0.5478187991745344, 1.0, 2.0))):
    for eta in etas:
        E = Econ(eta=eta, **SETS[set_])
        L, K = E.rest()
        add(set_, eta, 1.0, 'rest at the stationary state (zero tax)', L+E.pi*K, L, K)
        J = np.zeros((4, 4))
        for j in range(4):
            dd = np.zeros(4); dd[j] = 1e-6*abs(E.xs[j]); J[:, j] = (E.G(E.xs+dd)-E.G(E.xs-dd))/(2*dd[j])
        w = np.linalg.eigvals(J)
        if (w.real < 0).sum() == 2:
            rows, _ = manifold_at_k0(E, 1.0, nphi=36, T=3000.0)
            i = int(np.argmax(rows[:, 4]))
            add(set_, eta, 1.0, 'best convergent path from k* (mu(0) not zero)', rows[i, 4], rows[i, 5], rows[i, 6], c0=float(rows[i, 2]),
                mu0_over_mustar=float(rows[i, 3]/E.mus), tau0=float(rows[i, 7]), backward_time=float(rows[i, 1]),
                W_range=[float(rows[:, 4].min()), float(rows[:, 4].max())])
        else:
            add(set_, eta, 1.0, 'convergent path: none (completely unstable)', np.nan)
orbs = [('docile', 'gamma1_eta0.0.pkl', 'orbit at fixed hours (peak 16.4 per cent)'), ('docile', 'orbit_exp_0.080.pkl', 'orbit, peak 8 per cent'),
        ('recalcitrant', 'orbit_sub_0.080.pkl', 'orbit, peak 8 per cent'), ('recalcitrant', 'orbit_sub_0.040.pkl', 'orbit, peak 4 per cent')]
for set_, f, label in orbs:
    x0, T, eta = load_orbit(f)
    E = Econ(eta=eta, **SETS[set_])
    d = orbit_values(E, x0, T, 1.0)
    best = max(d['rows'], key=lambda r: r['W'])
    add(set_, float(eta), 1.0, label+', followed from k* (best phase)', best['W'], best['WL'], best['WK'], c0=float(best['c']), tau0=float(best['tau0']),
        period=float(T), closure=float(d['closure']), W_other_phase=[float(r['W']) for r in d['rows'] if r is not best], W_over_all_phases=[float(d['Wmin']), float(d['Wmax'])])
json.dump(res, open('out/candidates.json', 'w'), indent=1)
print('done')
