"""One point of the map: HJB solve (runs/optimality/hjb2.py, unchanged), the optimal plan from k* (c(0) free),
simulated 800 years, and the classification of its long run (years 400 to 800). Each point is saved to
out/pts/<tag>.json as soon as it finishes (and reused if present).

  rest       : consumption stays above its floor + 0.05 c*, capital varies by less than 8 per cent
  cycle      : interior, capital varies by more than 8 per cent
  corner     : consumption within 0.01 c* of its floor at least 90 per cent of the time
               (floor = cbar if cbar > 0, else 0)
  cycle0     : consumption at its floor between 1 and 90 per cent of the time (a cycle through the floor)
  other      : none of these
  The flag 'unresolved' is set when the grid value from k* is below the value of resting at x* by more than
  0.1 per cent of consumption: rest is feasible, so the grid has not resolved the optimum there.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os, time, hashlib
import numpy as np
sys.path.insert(0, _RUNS + '/corners')
from hara import make, floor_c, condC, jac_roots, eps_of
from hjb2 import Solver
import klsecon

OUT = _RUNS + '/corners/out/pts'
RANGE_REST = 0.08


def build(spec):
    if 'kls' in spec:
        E = klsecon.make(spec['kls'], spec['R']); E.hara = False
    else:
        E = make(spec['eps'], spec['sig'], spec['R'], spec.get('eta', 0.0), spec.get('theta', 0.3), spec.get('omega', 1.0))
    kw = dict(cmode='hard')
    if E.kind == 'exp' and not getattr(E, 'hara', False):
        kw['Zr'] = (-2.0, 0.5)                                       # as in the companion check of the example of Kemp, Long and Shimomura
    elif getattr(E, 'hara', False):
        b = E.cbar/E.cs
        kw['coord'] = 'XY'; kw['Yr'] = (np.log(-b), np.log(2.5-b))
    else:
        kw['Yr'] = (np.log(spec.get('clo', 1e-3)), np.log(spec.get('ctop', 2.5)))   # c - cbar in [clo, ctop] c*
    return E, kw


def tag_of(spec):
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def classify(E, o, S):
    t = o['t']; late = t >= 400
    cgap = (o['c']-floor_c(E))/E.cs
    kk = o['k']/E.ks
    at = cgap < 0.01
    share_at = float(at[late].mean())
    krange = float(kk[late].max()/kk[late].min()-1)
    if share_at >= 0.9: cls = 'corner'
    elif share_at >= 0.01: cls = 'cycle0'
    elif cgap[late].min() > 0.05 and krange < RANGE_REST: cls = 'rest'
    elif cgap[late].min() > 0.05: cls = 'cycle'
    else: cls = 'other'
    starts = t[1:][at[1:] & ~at[:-1]]
    return dict(cls=cls, share_at_floor=share_at, krange=krange, k_late=[float(kk[late].min()), float(kk[late].max())],
                k_end=float(kk[-1]), cgap_late=[float(cgap[late].min()), float(cgap[late].max())],
                tau_late=[float(o['tau'][late].min()), float(o['tau'][late].max())],
                tau_end=float(np.mean(o['tau'][-40:])), floor_starts=[float(x) for x in starts[:6]],
                near_edge=float(np.mean((o['Z'] < S.Z[0]+2*S.hZ) | (o['Z'] > S.Z[-1]-2*S.hZ) | (o['Y'] > S.Y[-1]-2*S.hY))))


def run(spec, force=False, save_path=False):
    tag = tag_of(spec); fn = f'{OUT}/{tag}.json'
    if os.path.exists(fn) and not force and (not save_path or os.path.exists(f'{OUT}/{tag}_path.npz')):
        return json.load(open(fn))
    t0 = time.time()
    E, kw = build(spec)
    S = Solver(E, spec.get('scheme', 'fd'), spec['n'], spec['n'], verbose=False, **kw)
    S.solve_ms()
    Z0, Y0, W0 = S.best_c0(1.0)
    o = S.simulate(Z0, Y0, T=800.0, dt=0.25)
    L, K = E.rest(); Wrest = L+E.pi*K
    d = dict(spec=spec, tag=tag, W=float(W0), W_rest=float(Wrest), c0=float(E.c_of_Y(Y0)/E.cs), tau0=float(o['tau'][0]),
             iters=S.iters, final_dV=S.final_dV, eps=eps_of(E))
    try: d['ce_vs_rest'] = float((1+E.ce_planner(W0))/(1+E.ce_planner(Wrest))-1)
    except Exception: d['ce_vs_rest'] = None
    d.update(classify(E, o, S))
    d['unresolved'] = bool(d['ce_vs_rest'] is not None and d['ce_vs_rest'] < -1e-3)
    if 'kls' not in spec:
        lhs, rhs = condC(E); d['C_lhs'], d['C_rhs'] = float(lhs), float(rhs)
    r = jac_roots(E); d['n_stable_roots'] = int(np.sum(r.real < -1e-9)); d['roots'] = [[float(z.real), float(z.imag)] for z in r]
    try:
        from arrow import local
        d['arrow_max_eig'] = float(local(E)['eig_scaled'][-1])
    except Exception as e:
        d['arrow_max_eig'] = None; d['arrow_err'] = repr(e)
    d['seconds'] = time.time()-t0
    json.dump(d, open(fn, 'w'), indent=1)
    if save_path:
        np.savez_compressed(f'{OUT}/{tag}_path.npz', **{k: o[k] for k in ('t', 'k', 'c', 'tau', 'rb')}, ks=E.ks, cs=E.cs,
                            fl=floor_c(E))
    return d


def line(d):
    s = d['spec']
    head = (f"KLS {s['kls']} R={s['R']}" if 'kls' in s else
            f"eps={s['eps']} sig={s['sig']} R={s['R']} eta={s.get('eta', 0)} th={s.get('theta', .3)} om={s.get('omega', 1)}")
    ce = d['ce_vs_rest']
    return (f"{head} n={s['n']} {s.get('scheme', 'fd')}: {d['cls']:7s}{' UNRES' if d['unresolved'] else ''} floor {d['share_at_floor']:.2f}"
            f" k {np.round(d['k_late'], 3)} tau_end {d['tau_end']:.3f} CE {100*ce if ce is not None else float('nan'):.2f}%"
            f" C {d.get('C_lhs', 0):.3f}/{d.get('C_rhs', 0):.3f} arrow {d['arrow_max_eig']} stable {d['n_stable_roots']}"
            f" edge {d['near_edge']:.2f} {d['seconds']:.0f}s")


if __name__ == '__main__':
    spec = json.loads(sys.argv[1])
    print(line(run(spec, force=len(sys.argv) > 2, save_path=True)), flush=True)
