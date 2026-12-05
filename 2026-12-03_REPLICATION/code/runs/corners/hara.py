"""A family of capitalists' utilities that spans the paper's three sets.

HARA:  u'(c) = (c - cbar)^(-sig0),  cbar = b c*,  so at c*:
   sigma(c*) = sig0/(1-b) = sig,   eps = c sigma'(c)/sigma(c) = -b/(1-b),   b = -eps/(1-eps).
   eps < 0 : subsistence level cbar = b c* > 0 ("recalcitrant" is eps = -1, b = 1/2); u'(cbar) infinite.
   eps = 0 : isoelastic ("steady"); floor c -> 0 with u'(0) infinite.
   0 < eps < 1 : cbar < 0, u'(0) finite; the bound c >= 0 is imposed as in the 'hard' mode of the solver.
   eps = 1 : exponential ("docile", the instance KLS name), the limit b -> -infinity; econ.Econ('exp').
Workers: the paper's example (i) (Cobb-Douglas share theta, CRRA omega, Frisch elasticity eta), econ.Econ unchanged.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys
import numpy as np
sys.path.insert(0, _RUNS + '/optimality')
from econ import Econ, SETS


class HEcon(Econ):
    """0 < eps < 1: HARA with cbar < 0. kind is set to 'exp' after construction so that the HJB solver treats the
    bottom edge of the grid (c = 0) as the hard bound c >= 0. Every utility formula is overridden here."""
    def __init__(s, share, **kw):
        Econ.__init__(s, 'sub', share=share, **kw)
        s.kind = 'exp'; s.hara = True

    def u(s, c):
        x = c-s.cbar
        return np.log(x) if abs(s.sig0-1) < 1e-12 else (x**(1-s.sig0)-1)/(1-s.sig0)

    def up(s, c): return (c-s.cbar)**(-s.sig0)
    def sfun(s, c): return (c-s.cbar)/s.sig0
    def c_of_Y(s, Y): return s.cbar+s.cs*np.exp(Y)
    def Y_of_c(s, c): return np.log((c-s.cbar)/s.cs)

    def G(s, x):
        k, c, lam, mu = x
        m, cL, l, f, rb, f1 = s.aux(k, c, lam, mu)
        return np.array([rb*k-c, (rb-s.rho)*s.sfun(c), lam*(s.rho-rb)-m*(f1-rb),
                         s.rho*mu+lam-s.pi*s.up(c)-mu*(rb-s.rho)/s.sig0])

    def ce_planner(s, W):
        from scipy.optimize import brentq
        hrs = (s.chi/(1+1/s.eta) if s.eta > 0 else 0.0)
        f = lambda g: (s.v(s.cLs*(1+g))-hrs+s.pi*s.u(s.cs*(1+g)))/s.rho-W
        return brentq(f, -0.999999, 50.0, xtol=1e-14)


def make(eps, sig, R, eta=0.0, theta=0.3, omega=1.0):
    if eps == 1:
        E = Econ('exp', theta=theta, omega=omega, sig=sig, R=R, eta=eta); E.hara = False; return E
    b = -eps/(1-eps)
    if b >= 0:
        if abs(sig*(1-b)-1) < 1e-9: raise ValueError('sig0 = 1')
        E = Econ('sub', theta=theta, omega=omega, sig=sig, R=R, eta=eta, share=b); E.hara = False; return E
    return HEcon(b, theta=theta, omega=omega, sig=sig, R=R, eta=eta)


def floor_c(E):
    return max(E.cbar, 0.0)


def eps_of(E):
    if E.kind == 'exp' and not getattr(E, 'hara', False): return 1.0
    return -E.cbar/(E.cs-E.cbar)


def condC(E):
    """Inequality (C) of KLS_ORBITS (fixed hours, Cobb-Douglas): (LHS, RHS); concave at x* iff LHS <= RHS."""
    R, sig, th, om, eps = E.R, E.sig, E.theta, E.omega, eps_of(E)
    return (R-1)**2*((1-th)/th)*((1-eps)**2/(R*sig)+1/(1-th)), (1-sig)**2*om


def jac_roots(E):
    x = E.xs; J = np.zeros((4, 4))
    for j in range(4):
        d = np.zeros(4); d[j] = 1e-6*abs(x[j])
        J[:, j] = (-E.G(x+2*d)+8*E.G(x+d)-8*E.G(x-d)+E.G(x-2*d))/(12*d[j])
    return np.linalg.eigvals(J)/E.rho


if __name__ == '__main__':
    for name, kw in SETS.items():
        E0 = Econ(**kw); eps = {'exp': 1.0, 'iso': 0.0, 'sub': -1.0}[kw['kind']]
        E1 = make(eps, kw['sig'], kw['R'], omega=kw['omega'])
        print(name, 'pi', E0.pi, E1.pi, 'mu*', E0.mus, E1.mus, 'resid', np.abs(E1.G(E1.xs)/E1.xs).max(), 'C', condC(E1))
    E = make(0.5, 0.4, 1.5); c = E.cs; h = 1e-5*c
    sg = lambda x: -x*(E.up(x+h)-E.up(x-h))/(2*h)/E.up(x)
    print('eps 0.5 check: fd sigma', sg(c), 'fd eps', c*(sg(c+h)-sg(c-h))/(2*h)/sg(c), 'resid', np.abs(E.G(E.xs)/E.xs).max())
