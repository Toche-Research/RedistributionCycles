"""Specifications of the KLS example for the HJB solver (runs/optimality/hjb2.py), in the paper's units (rho = 0.04).
KLS's example is scale-free once rho, k*, c* are normalized; here k* = (0.5/rho)^2 (Cobb-Douglas share 1/2), and
every specification has f'(k*) = rho, -k* f''/f' = 1/2, -(rho k*) v''/v' = 1/1.3125, exponential capitalists with
sigma(c*) = 1/2 (eps = 1), fixed hours, bias R = alpha u'(c*)/v'(w*).

  S1: f = k^(1/2) (Cobb-Douglas, w* = rho k*), v CRRA with omega = 1/1.3125
  S2: f = A k^0.3 + B k (w* = (5/3) rho k*), v CRRA with omega = (5/3)/1.3125
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'optimality'))  # runs/optimality, for econ.py
from econ import Econ

KLS_W = 1/1.3125


class KEcon(Econ):
    def __init__(s, a=0.5, R=1.9107, rho=0.04):
        Econ.__init__(s, 'exp', theta=0.5, rho=rho, omega=KLS_W, sig=0.5, R=R, eta=0.0)
        k = s.ks
        s.a = a
        s.A = 0.5*rho*k**(1-a)/(a*(1-a)); s.B = rho-0.5*rho/(1-a)
        s.cLs = s.A*k**a+s.B*k-rho*k
        s.omega = KLS_W*s.cLs/(rho*k)
        s.ms = s.cLs**(-s.omega)
        ups = np.exp(-s.gam*s.cs)
        s.pi = R*s.ms/ups
        s.mus = s.sig*(s.pi*ups-s.ms)/(rho*(s.sig-1)); s.lams = s.ms-rho*s.mus/s.sig
        s.xs = np.array([s.ks, s.cs, s.lams, s.mus])

    def fk(s, k): return s.A*k**s.a+s.B*k
    def f1k(s, k): return s.A*s.a*k**(s.a-1)+s.B

    def flow_workers(s, k, rb):
        k, rb = np.broadcast_arrays(np.asarray(k, float), np.asarray(rb, float))
        f = s.fk(k); cL = f-rb*k
        return s.v(cL), cL, np.ones_like(k), s.f1k(k)

    def aux(s, k, c, lam, mu):
        m = lam+mu*s.sfun(c)/k
        cL = m**(-1/s.omega)
        f = s.fk(k)
        return m, cL, 1.0+0*k, f, (f-cL)/k, s.f1k(k)


def make(spec, R):
    if spec == 'S1': return KEcon(0.5, R)
    if spec == 'S2': return KEcon(0.3, R)
    raise ValueError(spec)


if __name__ == '__main__':
    for sp in ('S1', 'S2'):
        E = make(sp, 1.9107)
        J = np.zeros((4, 4))
        for j in range(4):
            d = np.zeros(4); d[j] = 1e-6*abs(E.xs[j]); J[:, j] = (E.G(E.xs+d)-E.G(E.xs-d))/(2*d[j])
        print(sp, 'resid', np.abs(E.G(E.xs)/E.xs).max(), 'omega', E.omega, 'w*/(rho k*)', E.cLs/(E.rho*E.ks),
              'roots/rho', np.round(np.sort_complex(np.linalg.eigvals(J))/E.rho, 5), 'mu*/(m* k*)', E.mus/(E.ms*E.ks))
