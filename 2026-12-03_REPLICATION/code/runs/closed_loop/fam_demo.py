"""The family of smooth equilibria and the selection, "steady" set, eta = 0, R = 0.9 (out/fam_demo.json).
(a) projection with kss free on two domains and from two starts; (b) kss fixed at 0.87 k* on a narrow domain and on a
wide one: maximum residual at N = 6, 10, 14, 18."""
import json, numpy as np
from scipy.optimize import least_squares
from mpe_core import economy, local
from colloc import Colloc
E = economy('steady', 0.0)
out = {'free': [], 'fixed': []}
for (lo, hi), x0 in [((0.5, 1.3), 0.84), ((0.5, 1.3), 0.87), ((0.7, 1.1), 0.857), ((0.8, 0.9), 0.84)]:
    p = None; xs = x0
    for N in [6, 10, 14, 18]:
        S = Colloc(E, lo*E.ks, hi*E.ks, N=N)
        if p is None: p = S.guess(xs*E.ks)
        else:
            n0 = len(p)//2; q = np.zeros(2*N); q[:n0] = p[:n0]; q[N:N+n0] = p[n0:]; p = q
        def F(z):
            S.kss = z[-1]*E.ks; return S.F(z[:-1])
        r = least_squares(F, np.r_[p, xs], method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
        p, xs = r.x[:-1], r.x[-1]; S.kss = xs*E.ks
        kq = np.linspace(S.ka, S.kb, 2001)[1:-1]; r1, r2, _, _ = S.resid(p, kq)
    out['free'].append(dict(domain=[lo, hi], start=x0, kss=float(xs), maxres=float(max(abs(r1).max(), abs(r2).max())),
                            D1=float(local(E, xs*E.ks)['D1']/E.rho)))
    print(out['free'][-1], flush=True)
for lo, hi in [(0.85, 0.89), (0.5, 1.3)]:
    p = None; lad = []
    for N in [6, 10, 14, 18]:
        S = Colloc(E, lo*E.ks, hi*E.ks, N=N).solve(0.87*E.ks, p); p = S.p; lad.append(S.maxres)
    out['fixed'].append(dict(domain=[lo, hi], kss=0.87, maxres=lad, tau=float(local(E, 0.87*E.ks)['tau']),
                             D1=float(local(E, 0.87*E.ks)['D1']/E.rho)))
    print(out['fixed'][-1], flush=True)
json.dump(out, open('out/fam_demo.json', 'w'), indent=1)
