"""Closed-loop (Markov-perfect, feedback-Stackelberg) equilibria of the paper's economy.

The government chooses the net return rb as a function of capital k only (Kemp, Long and Shimomura 1993, Section 4).
Capitalists are atomistic: their aggregate consumption is a function c(k) along which their Euler equation holds,
    c'(k) D(k) = (rb(k) - rho) c / sigma(c),     D(k) = rb(k) k - c(k)  (= kdot).
The government's HJB, rho V = max_rb { W(k, rb) + pi u(c(k)) + V'(k) (rb k - c(k)) }, gives
    FOC   m(k, rb) = lam(k) := V'(k)      (workers' marginal utility of consumption equals the value of capital)
    GEE   lam'(k) D(k) = lam (rho - f_1) + (lam - pi u'(c)) c'(k).
The unknowns are lam(k) and c(k); rb, hours, f_1 follow from (k, lam) in closed form (econ.Econ.aux with mu = 0).

The economy objects are those of runs/optimality/econ.py and runs/corners/hara.py, imported unchanged.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys
import numpy as np
sys.path.insert(0, _RUNS + '/optimality')
sys.path.insert(0, _RUNS + '/corners')
from econ import Econ, SETS          # noqa: E402
from hara import make, eps_of        # noqa: E402

FAMILY = {'steady': 0.0, 'docile': 1.0, 'recalcitrant': -1.0}


def economy(name, eta, R=None, theta=0.3):
    kw = SETS[name]
    return make(FAMILY[name], kw['sig'], kw['R'] if R is None else R, eta, theta, kw['omega'])


def upp(E, c, h=1e-6):
    return (E.up(c*(1+h))-E.up(c*(1-h)))/(2*h*c)


def sigma(E, c):
    return c/E.sfun(c)


def from_lam(E, k, lam):
    """(rb, f1, l, cL, f) at capital k when workers' marginal utility is lam (FOC m = lam)."""
    m, cL, l, f, rb, f1 = E.aux(k, k, lam, 0.0)
    return rb, f1, l, cL, f


def m_of(E, k, rb):
    l = E.hours(k, rb); f = k**E.theta*l**(1-E.theta); cL = f-rb*k
    return cL**(-E.omega), l, f, E.theta*f/k


def local(E, kss):
    """First-order Taylor data of a smooth Markov equilibrium with steady state kss (rb = rho there)."""
    rho = E.rho
    lam, l, f, f1 = m_of(E, kss, rho)
    c0 = rho*kss; up = E.up(c0); sg = sigma(E, c0)
    c1 = lam*(f1-rho)/(lam-E.pi*up)                       # GEE at kss
    r1 = c1*(c1-rho)/(kss*(c1-rho/sg))                    # capitalists' equation, first order (L'Hopital)
    D1 = rho-c1+kss*r1                                    # d kdot / dk at kss: the speed of convergence is -D1
    h = 1e-6*kss
    lam1 = (m_of(E, kss+h, rho+r1*h)[0]-m_of(E, kss-h, rho-r1*h)[0])/(2*h)
    return dict(kss=kss, lam=lam, c0=c0, c1=c1, r1=r1, D1=D1, lam1=lam1, tau=1-rho/f1, f1=f1, l=l,
                Rss=E.pi*up/lam, sig=sg, cL=f-rho*kss)


def kls_selection(E, lo=0.3, hi=3.0):
    """Steady state of the selection c'(kss) = c(kss)/kss = rho (KLS Appendix B, exact when sigma = 1)."""
    from scipy.optimize import brentq
    g = lambda x: local(E, x*E.ks)['c1']/E.rho-1
    xs = np.linspace(lo, hi, 400); gs = np.array([g(x) for x in xs])
    roots = [brentq(g, xs[i], xs[i+1]) for i in range(len(xs)-1)
             if np.isfinite(gs[i]) and np.isfinite(gs[i+1]) and gs[i]*gs[i+1] < 0 and abs(gs[i]-gs[i+1]) < 5]
    return roots
