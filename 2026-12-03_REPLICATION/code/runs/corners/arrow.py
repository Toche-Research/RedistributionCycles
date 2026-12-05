"""Arrow's sufficient condition for the paper's model (example (i), Cobb-Douglas, hours elastic or fixed).

Maximized Hamiltonian, current value, at costates (lam, mu) of (k, c):
  H0(k, c) = Psi(m, k) + pi u(c) - lam c - rho mu s(c),   m = lam + mu s(c)/k,  s(c) = c/sigma(c),
  Psi(m, k) = max_{cL, l} [ V(cL, l) + m (f(k, l) - cL) ]   (finite iff m > 0).
With V = v(cL) - chi l^(1+1/eta)/(1+1/eta): cL = m^(-1/omega); l^(1/eta+theta) = m (1-theta) k^theta / chi.

1. Local test at x*: Hessian of H0 at (k*, c*) with the stationary costates, every parameter set, a range of eta.
   Closed form at fixed hours:
     concave at x*  iff  (R-1)^2 (w*/(rho k*)) [ (1-eps)^2/(R sigma) + 1/thetatilde ] <= (1-sigma)^2 omega,
   thetatilde = -k f''/f' (= 1-theta for Cobb-Douglas), eps = c sigma'(c)/sigma(c), all at x*.
2. Global test in the 'steady' set: concavity of H0 on a box of states, for every costate pair on the paper's
   convergent path (mu(0) = 0) from 0.9 k*.
Run as a script (main), it writes out/arrow.json under the working directory; point.py and make_map.py
use only local(E).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'optimality'))  # runs/optimality, for econ.py
from econ import Econ, SETS

def Psi(E, m, k):
    th, om = E.theta, E.omega
    cL = m**(-1/om)
    vv = np.log(cL) if om == 1 else (cL**(1-om)-1)/(1-om)
    if E.eta == 0:
        l = 1.0; dis = 0.0
    else:
        l = (m*(1-th)*k**th/E.chi)**(1/(1/E.eta+th)); dis = E.chi*l**(1+1/E.eta)/(1+1/E.eta)
    return vv-dis+m*(k**th*l**(1-th)-cL)

def H0(E, k, c, lam, mu):
    m = lam+mu*E.sfun(c)/k
    return np.where(m > 0, Psi(E, np.maximum(m, 1e-300), k)+E.pi*E.u(c)-lam*c-E.rho*mu*E.sfun(c), np.inf)

def hess(E, k, c, lam, mu, hk, hc):
    F = lambda a, b: H0(E, a, b, lam, mu)
    f0 = F(k, c)
    Hkk = (F(k+hk, c)-2*f0+F(k-hk, c))/hk**2
    Hcc = (F(k, c+hc)-2*f0+F(k, c-hc))/hc**2
    Hkc = (F(k+hk, c+hc)-F(k+hk, c-hc)-F(k-hk, c+hc)+F(k-hk, c-hc))/(4*hk*hc)
    return Hkk, Hcc, Hkc

def local(E):
    Hkk, Hcc, Hkc = hess(E, E.ks, E.cs, E.lams, E.mus, 1e-4*E.ks, 1e-4*E.cs)
    # scale-free: eigenvalues of D H D with D = diag(k*, c*), divided by m* (units of the workers' marginal utility)
    M = np.array([[Hkk*E.ks**2, Hkc*E.ks*E.cs], [Hkc*E.ks*E.cs, Hcc*E.cs**2]])/(E.ms*E.cs)
    return dict(Hkk=float(Hkk), Hcc=float(Hcc), Hkc=float(Hkc), eig_scaled=sorted(np.linalg.eigvalsh(M).tolist()),
                concave=bool(np.all(np.linalg.eigvalsh(M) <= 1e-9)))

def closed_form(E):
    """Fixed hours only. Returns (LHS, RHS) of the closed-form condition."""
    R, sig, th, om = E.R, E.sig, E.theta, E.omega
    if E.kind == 'exp': eps = 1.0
    elif E.kind == 'iso': eps = 0.0
    else: eps = -E.cbar/(E.cs-E.cbar)
    wrel = (1-th)/th; tt = 1-th
    return (R-1)**2*wrel*((1-eps)**2/(R*sig)+1/tt), (1-sig)**2*om

def main():
  out = dict(local=[], kls=None, steady_global=[])
  etas = {'steady': [0.0, 0.25, 0.5, 1.0, 2.0], 'docile': [0.0, 0.1, 0.160355, 0.25, 0.5], 'recalcitrant': [0.0, 0.3, 0.627028, 1.0, 2.0]}
  for name, kw in SETS.items():
      for eta in etas[name]:
          E = Econ(eta=eta, **kw)
          d = local(E); d.update(set=name, eta=eta)
          if eta == 0: d['closed_form_LHS_RHS'] = closed_form(E)
          out['local'].append(d); print(json.dumps(d))
  # KLS's example in this parametrization: theta = 1/2, omega = 1/1.3125, sigma = 1/2, exponential, R = 1.9107, fixed hours
  E = Econ('exp', theta=0.5, rho=0.04, omega=1/1.3125, sig=0.5, R=1.9107)
  d = local(E); d['closed_form_LHS_RHS'] = closed_form(E); out['kls'] = d; print('KLS', json.dumps(d))

  # global test in the steady set, along the paper's convergent path from 0.9 k*
  from candidates import plan_mu0
  for eta in (0.0, 0.5, 2.0):
      E = Econ(eta=eta, **SETS['steady'])
      sols, _ = plan_mu0(E, 0.9, nphi=72)
      p, s, z, r = sols[0]
      ts = np.linspace(s, 0, 60)
      Z = r.sol(ts)                                    # states and costates along the path (backward time s -> 0)
      boxes = {}
      for label, (kl, kh, cl, ch) in {'k in [0.5,2]k*, c in [0.5,2]c*': (0.5, 2, 0.5, 2),
                                       'k in [0.25,4]k*, c in [0.2,3]c*': (0.25, 4, 0.2, 3),
                                       'k in [0.05,4]k*, c in [0.2,3]c* (HJB domain)': (0.05, 4, 0.2, 3)}.items():
          K, C = np.meshgrid(np.geomspace(kl, kh, 121)*E.ks, np.geomspace(cl, ch, 121)*E.cs, indexing='ij')
          worst = -np.inf; where = None; mmin = np.inf
          for i in range(Z.shape[1]):
              lam, mu = Z[2, i], Z[3, i]
              Hkk, Hcc, Hkc = hess(E, K, C, lam, mu, 1e-4*K, 1e-4*C)
              # largest eigenvalue of the scaled Hessian
              a, b, cc = Hkk*K**2, Hkc*K*C, Hcc*C**2
              top = 0.5*(a+cc)+np.sqrt(0.25*(a-cc)**2+b**2)
              top = top/(E.ms*E.cs)
              j = np.nanargmax(top)
              if top.flat[j] > worst: worst = float(top.flat[j]); where = (float(K.flat[j]/E.ks), float(C.flat[j]/E.cs), float(mu/E.mus))
              mmin = min(mmin, float(np.min(lam+mu*E.sfun(C)/K)/E.ms))
          boxes[label] = dict(max_scaled_eig=worst, at_k_c_muRel=where, min_m_over_mstar=mmin)
      d = dict(eta=eta, mu_range=[float(Z[3].min()/E.mus), float(Z[3].max()/E.mus)], lam_range=[float(Z[2].min()/E.lams), float(Z[2].max()/E.lams)], boxes=boxes)
      out['steady_global'].append(d); print('steady global', json.dumps(d))
  json.dump(out, open('out/arrow.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
