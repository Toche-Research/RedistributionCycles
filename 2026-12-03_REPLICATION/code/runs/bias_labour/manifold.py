"""Task C, mechanism: does a solution of the canonical system with mu(0) = 0 and k(0) = k* converge to x*?
Sweep the phase of the two-dimensional stable manifold of x* (optimality/candidates.backward, backward integration
for up to T years from x* + 1e-7 (cos phi e1 + sin phi e2)); on each ray record k/k* at the first date at which mu = 0.
A convergent path from k* exists where k/k* = 1 is crossed between adjacent phases with a continuous k(phi);
the crossing is refined by bisection in phi, and the value of the path (carried along the backward integration)
is reported. usage: manifold.py SIG ETA THETA R [nphi]  -> JSON line"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, _RUNS + '/optimality')
sys.path.insert(0, _RUNS + '/corners')
from hara import make
import candidates as C
sig, eta, th, R = map(float, sys.argv[1:5]); nphi = int(sys.argv[5]) if len(sys.argv) > 5 else 144
E = make(1, sig, R, eta, th); e = C.stable_basis(E)

def first(phi):
    r = C.backward(E, phi, 1e-7, 2500.0, e)
    mu = r.y[3]; idx = np.where(np.sign(mu[1:]) != np.sign(mu[:-1]))[0]
    if len(idx) == 0: return None
    i = idx[0]; s = brentq(lambda s: r.sol(s)[3], r.t[i], r.t[i+1], xtol=1e-12)
    return s, r.sol(s)

phis = np.linspace(0, 2*np.pi, nphi, endpoint=False)
ks = []
for p in phis:
    a = first(p); ks.append(np.nan if a is None else a[1][0]/E.ks)
ks = np.array(ks)
sols = []
for i in range(nphi):
    a, b = ks[i], ks[(i+1) % nphi]
    if np.isfinite(a) and np.isfinite(b) and (a-1)*(b-1) < 0:
        lo, hi = phis[i], phis[i]+2*np.pi/nphi
        fa = a-1
        ok = True
        for _ in range(50):
            m = 0.5*(lo+hi); r = first(m)
            if r is None: ok = False; break
            fm = r[1][0]/E.ks-1
            if fm*fa < 0: hi = m
            else: lo, fa = m, fm
        if ok:
            s, z = first(0.5*(lo+hi))
            if abs(z[0]/E.ks-1) < 1e-6:
                W = float(z[4]); Wr = E.rest()[0]+E.pi*E.rest()[1]
                sols.append(dict(phi=0.5*(lo+hi), back_time=float(s), c0=float(z[1]/E.cs), W=W,
                                 ce_vs_rest=float((1+E.ce_planner(W))/(1+E.ce_planner(Wr))-1)))
print(json.dumps(dict(sig=sig, eta=eta, theta=th, R=R, n_mu0_rays=int(np.isfinite(ks).sum()), nphi=nphi,
                      k_at_mu0=[None if not np.isfinite(x) else round(float(x), 4) for x in ks], sols=sols)), flush=True)
