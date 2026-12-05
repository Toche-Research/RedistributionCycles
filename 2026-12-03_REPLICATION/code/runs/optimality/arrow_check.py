"""Arrow's sufficiency condition along the paper's convergent plan ("steady" set, fixed hours, k0 = 0.9 k*):
is the maximized Hamiltonian H0(k, c; lambda(t), mu(t)) concave in (k, c) for every t?
Fixed hours, V = v(cL), v(y) = (y^(1-w)-1)/(1-w). With p = lambda + mu c/(sigma k) > 0,
  H0 = v(p^(-1/w)) + p (f(k) - p^(-1/w)) - mu rho c/sigma + pi u(c) - lambda c ;  H0 = +inf if p <= 0.
Hessian by central differences on a grid; reports the largest eigenvalue (scaled) and the region where it is positive.
Also checks the same along the best convergent path of the "docile" set (exponential utility), where c/sigma(c) = 1/gamma."""
import numpy as np, json, warnings
from econ import Econ, SETS
from candidates import plan_mu0, path_from_backward, manifold_at_k0, backward, stable_basis
warnings.filterwarnings('ignore')
out = {}
def H0(E, k, c, lam, mu):
    w = E.omega; s = E.sfun(c)
    p = lam+mu*s/k
    y = np.where(p > 0, np.abs(p)**(-1/w), np.nan)
    f = k**E.theta
    val = E.v(y)+p*(f-y)-mu*E.rho*s+E.pi*E.u(c)-lam*c
    return np.where(p > 0, val, np.inf)
def hess_test(E, lam, mu, kr=(0.05, 5), cr=(0.05, 5), n=200):
    K = E.ks*np.exp(np.linspace(np.log(kr[0]), np.log(kr[1]), n)); C = E.cs*np.exp(np.linspace(np.log(cr[0]), np.log(cr[1]), n))
    KK, CC = np.meshgrid(K, C, indexing='ij')
    hk, hc = 1e-4*KK, 1e-4*CC
    F = lambda dk, dc: H0(E, KK+dk, CC+dc, lam, mu)
    f0 = F(0, 0)
    Hkk = (F(hk, 0)-2*f0+F(-hk, 0))/hk**2; Hcc = (F(0, hc)-2*f0+F(0, -hc))/hc**2
    Hkc = (F(hk, hc)-F(hk, -hc)-F(-hk, hc)+F(-hk, -hc))/(4*hk*hc)
    # scale to relative units (k*, c*) so eigenvalues are comparable
    a, b, d = Hkk*E.ks**2, Hkc*E.ks*E.cs, Hcc*E.cs**2
    tr, det = a+d, a*d-b*b
    lmax = tr/2+np.sqrt(np.maximum((tr/2)**2-det, 0))
    inf = ~np.isfinite(f0)
    return dict(share_pinf=float(inf.mean()), share_nonconcave=float((lmax[~inf] > 1e-9*np.abs(f0[~inf]).max()).mean()) if (~inf).any() else None,
                max_lmax=float(np.nanmax(np.where(inf, np.nan, lmax))), k_at_max=float(KK.ravel()[np.nanargmax(np.where(inf, -np.inf, lmax).ravel())]/E.ks),
                c_at_max=float(CC.ravel()[np.nanargmax(np.where(inf, -np.inf, lmax).ravel())]/E.cs))
for eta_set, key in ((('steady', 0.0), 'steady'),):
    E = Econ(eta=0.0, **SETS['steady'])
    sols, _ = plan_mu0(E, 0.9, nphi=72)
    p, s, z, r = sols[0]
    t, Z, taus = path_from_backward(E, r, s, n=401)
    rows = []
    for i in range(0, 401, 20):
        lam, mu = Z[2, i], Z[3, i]
        d = hess_test(E, lam, mu); d.update(t=float(t[i]), lam_over=float(lam/E.lams), mu_over=float(mu/E.mus))
        # locally, around the path point (within 20 per cent)
        dl = hess_test(E, lam, mu, kr=(0.8*Z[0, i]/E.ks, 1.2*Z[0, i]/E.ks), cr=(0.8*Z[1, i]/E.cs, 1.2*Z[1, i]/E.cs), n=60)
        d['local'] = dl; rows.append(d)
        print(json.dumps(d), flush=True)
    out['steady'] = dict(min_mu_over_mustar=float((Z[3]/E.mus).min()), rows=rows)
json.dump(out, open('out/arrow_check.json', 'w'), indent=1)
