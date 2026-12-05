"""One economy of the global map: HJB solve with runs/optimality/hjb2.py (unchanged) on the CES economy, optimal plan
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
from k* with c(0) free, simulated 800 years, classified on years 400 to 800 (rule copied from corners/point.py):
  rest    : c above its floor + 0.05 c*, k varies by less than 8 per cent
  cycle   : interior, k varies by more than 8 per cent
  corner  : c within 0.01 c* of its floor (0) at least 90 per cent of the time
  cycle0  : c at its floor between 1 and 90 per cent of the time
  other   : none of these
Flags: unresolved if the grid value from k* is below rest by more than 0.1 per cent (rest is feasible); edge = share of
the plan within two cells of a grid edge in k or at the top in c.
Spec keys: kind ('iso' | 'exp'), s, sig, R, eta, theta, omega, n, and grid options ctop (top of c/c*), clo, klo, khi, box, coord ('ZY' for iso), Zr.
Saved to out/pts/<tag>.json and <tag>_path.npz.
"""
import sys, json, os, time, hashlib
import numpy as np
sys.path.insert(0, _RUNS + '/ces_crra')
sys.path.insert(0, _RUNS + '/optimality')
from cesecon import CES
from hjb2 import Solver


class BoxSolver(Solver):
    """hjb2.Solver with every edge a state constraint (option box=True in the spec): at the bottom of the c grid only
    controls with rb >= rho, at the top only rb <= rho (the Euler equation holds at the edges, unlike the reflecting
    edges of hjb2), both k edges absorbing. The problem solved is the original one restricted to the box, so contact
    with an edge is a binding restriction, reported, and not a relaxation."""
    def _build(s):
        Solver._build(s)
        s.ok[:, 0, :] &= (s.bYq >= -1e-15)[None, :]
        s.ok[:, -1, :] &= (s.bYq <= 1e-15)[None, :]

    def step(s, Z, Y, dt):
        E = s.E; rb = s.RB; beta = np.exp(-E.rho*dt)
        n = 4; h = dt/n; Zs = np.full(rb.shape, Z, float); dY = E.kappa*(rb-E.rho)*dt
        rbZ = rb if s.coord == 'XY' else E.rho
        def fZ(t, z):
            k, c = s.kc(z, Y+dY*t/dt); return rbZ-c/k
        with np.errstate(all='ignore'):
            for i in range(n):
                t = i*h
                a = fZ(t, Zs); b = fZ(t+h/2, Zs+h/2*a); c = fZ(t+h/2, Zs+h/2*b); d = fZ(t+h, Zs+h*c)
                Zs = Zs+h/6*(a+2*b+2*c+d)
        Ye = Y+dY
        k, c = s.kc(Z, Y)
        Vw = E.flow_workers(np.full(rb.shape, k), rb)[0]
        R = Vw+E.pi*E.u(c)
        ok = np.isfinite(R) & np.isfinite(Zs) & (Ye >= s.Y[0]-1e-12) & (Ye <= s.Y[-1]+1e-12)
        Ye = np.clip(Ye, s.Y[0], s.Y[-1]); Zs = np.clip(Zs, s.Z[0]-1, s.Z[-1]+1)
        Q = np.where(ok, (1-beta)/E.rho*R+beta*s.Vat(Zs, Ye), -np.inf)
        q = int(np.argmax(Q))
        return rb[q], Zs[q], Ye[q]

OUT = _RUNS + '/ces_crra/out/pts'
os.makedirs(OUT, exist_ok=True)


def build(spec):
    E = CES(spec['kind'], spec['s'], theta=spec.get('theta', 0.3), omega=spec.get('omega', 1.0), sig=spec['sig'],
            R=spec['R'], eta=spec.get('eta', 0.0))
    kw = dict(cmode='hard')
    if spec['kind'] == 'exp':
        kw['Zr'] = (-2.0, 0.5)                                   # as corners/point.py
        if 'ctop' in spec: kw['Yr'] = (0.0, spec['ctop'])
    else:
        kw['Yr'] = (np.log(spec.get('clo', 1e-3)), np.log(spec.get('ctop', 2.5)))
        if spec.get('coord') == 'ZY':      # Z = ln(u'(c)k/(u'(c*)k*)) = ln(k/k*) - sigma ln(c/c*): the control moves Y only
            kw['coord'] = 'ZY'; kw['Zr'] = tuple(spec.get('Zr', (-2.0, 1.0)))
        else:
            kw['Zr'] = (np.log(spec.get('klo', 0.05)), np.log(spec.get('khi', 4.0)))
    return E, kw


def tag_of(spec):
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def classify(E, o, S):
    t = o['t']; late = t >= 400
    cgap = o['c']/E.cs
    kk = o['k']/E.ks
    at = cgap < 0.01
    share_at = float(at[late].mean())
    krange = float(kk[late].max()/kk[late].min()-1)
    if share_at >= 0.9: cls = 'corner'
    elif share_at >= 0.01: cls = 'cycle0'
    elif cgap[late].min() > 0.05 and krange < 0.08: cls = 'rest'
    elif cgap[late].min() > 0.05: cls = 'cycle'
    else: cls = 'other'
    edge = (o['Z'] < S.Z[0]+2*S.hZ) | (o['Z'] > S.Z[-1]-2*S.hZ) | (o['Y'] > S.Y[-1]-2*S.hY)
    bottom = (o['Y'] < S.Y[0]+2*S.hY) if S.E.kind == 'iso' else np.zeros_like(edge)
    return dict(cls=cls, share_at_floor=share_at, krange=krange, k_late=[float(kk[late].min()), float(kk[late].max())],
                k_end=float(kk[-1]), c_late=[float(cgap[late].min()), float(cgap[late].max())],
                c_max=float(cgap.max()), k_max=float(kk.max()), k_min=float(kk.min()),
                tau_late=[float(o['tau'][late].min()), float(o['tau'][late].max())],
                tau_end=float(np.mean(o['tau'][-40:])), near_edge=float(np.mean(edge)),
                edge_early=float(np.mean(edge[t < 200])), at_c_bottom=float(np.mean(bottom)),
                at_c_top=float(np.mean(o['Y'] > S.Y[-1]-2*S.hY)))


def run(spec, force=False):
    tag = tag_of(spec); fn = f'{OUT}/{tag}.json'
    if os.path.exists(fn) and not force:
        return json.load(open(fn))
    t0 = time.time()
    E, kw = build(spec)
    if spec.get('box'):
        kw['zhi'] = 'absorb'
        S = BoxSolver(E, 'fd', spec['n'], spec['n'], verbose=False, **kw)
    else:
        S = Solver(E, 'fd', spec['n'], spec['n'], verbose=False, **kw)
    S.solve_ms()
    Z0, Y0, W0 = S.best_c0(1.0)
    o = S.simulate(Z0, Y0, T=800.0, dt=0.25)
    L, K = E.rest(); Wrest = L+E.pi*K
    d = dict(spec=spec, tag=tag, W=float(W0), W_sim=float(o['W']), W_rest=float(Wrest), c0=float(E.c_of_Y(Y0)/E.cs),
             tau0=float(o['tau'][0]), iters=S.iters, final_dV=S.final_dV)
    try: d['ce_vs_rest'] = float((1+E.ce_planner(W0))/(1+E.ce_planner(Wrest))-1)
    except Exception: d['ce_vs_rest'] = None
    d.update(classify(E, o, S))
    d['unresolved'] = bool(d['ce_vs_rest'] is not None and d['ce_vs_rest'] < -1e-3)
    d['seconds'] = time.time()-t0
    json.dump(d, open(fn, 'w'), indent=1)
    np.savez_compressed(f'{OUT}/{tag}_path.npz', t=o['t'], k=o['k']/E.ks, c=o['c']/E.cs, tau=o['tau'], l=o['l'], rb=o['rb'])
    return d


def line(d):
    s = d['spec']; ce = d['ce_vs_rest']
    return (f"{s['kind']} s={s['s']} sig={s['sig']} R={s['R']} eta={s.get('eta', 0)} th={s.get('theta', .3)} om={s.get('omega', 1)}"
            f" n={s['n']} ctop={s.get('ctop', '-')}: {d['cls']:7s}{' UNRES' if d['unresolved'] else ''} floor {d['share_at_floor']:.2f}"
            f" k {np.round(d['k_late'], 3)} cmax {d['c_max']:.2f} tau_end {d['tau_end']:.3f} CE {100*ce if ce is not None else float('nan'):.3f}%"
            f" edge {d['near_edge']:.2f} {d['seconds']:.0f}s")


if __name__ == '__main__':
    print(line(run(json.loads(sys.argv[1]), force=len(sys.argv) > 2)), flush=True)
