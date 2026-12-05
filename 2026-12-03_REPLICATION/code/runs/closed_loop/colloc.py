"""Method 2: Chebyshev collocation of the two equilibrium equations in k (continuous time, no time step):
    R1 = D c' - (rb - rho) c/sigma(c) = 0,     R2 = D lam' - lam (rho - f_1) - (lam - pi u'(c)) c' = 0,
with c(k)/c* = sum a_j T_j and ln(lam(k)/m*) = sum b_j T_j on [ka, kb], solved by least squares at M > N nodes.
The smooth Markov equilibria form a one-parameter family indexed by the steady state kss, so kss is imposed:
rb(kss) = rho and c(kss) = rho kss. Residuals are reported at 2001 points that are not collocation nodes, scaled by
rho c* (R1) and rho lam(k) (R2).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import least_squares
from mpe_core import from_lam, local


class Colloc:
    def __init__(s, E, ka, kb, N=12, M=None):
        s.E, s.ka, s.kb, s.N = E, ka, kb, N
        s.M = M or 2*N+4
        s.xc = np.cos(np.pi*(np.arange(s.M)+0.5)/s.M)[::-1]
        s.fl = max(E.cbar, 0.0)

    def tox(s, k): return 2*(k-s.ka)/(s.kb-s.ka)-1
    def tok(s, x): return s.ka+(s.kb-s.ka)*(x+1)/2

    def funcs(s, p, k):
        E, N = s.E, s.N
        a, b = p[:N], p[N:]
        x = s.tox(k); J = 2/(s.kb-s.ka)
        c = E.cs*C.chebval(x, a); cp = E.cs*C.chebval(x, C.chebder(a))*J
        L = C.chebval(x, b); lam = E.ms*np.exp(L); lp = lam*C.chebval(x, C.chebder(b))*J
        return c, cp, lam, lp

    def resid(s, p, k):
        E = s.E
        c, cp, lam, lp = s.funcs(p, k)
        rb, f1, l, cL, f = from_lam(E, k, lam)
        D = rb*k-c
        with np.errstate(all='ignore'):
            r1 = (D*cp-(rb-E.rho)*E.sfun(c))/(E.rho*E.cs)
            r2 = (D*lp-lam*(E.rho-f1)-(lam-E.pi*E.up(c))*cp)/(E.rho*lam)
        return r1, r2, D, rb

    def F(s, p):
        k = s.tok(s.xc)
        r1, r2, D, rb = s.resid(p, k)
        c, _, lam, _ = s.funcs(p, np.array([s.kss]))
        rbs = from_lam(s.E, np.array([s.kss]), lam)[0]
        out = np.r_[r1, r2, 100*(rbs-s.E.rho)/s.E.rho, 100*(c-s.E.rho*s.kss)/s.E.cs]
        return np.where(np.isfinite(out), out, 1e3)

    def guess(s, kss):
        E, N = s.E, s.N
        d = local(E, kss)
        x = s.xc; k = s.tok(x)
        c = (d['c0']+d['c1']*(k-kss))/E.cs
        L = np.log(d['lam']/E.ms)+d['lam1']/d['lam']*(k-kss)
        return np.r_[C.chebfit(x, c, N-1), C.chebfit(x, L, N-1)]

    def solve(s, kss, p0=None):
        s.kss = kss
        if p0 is None: p0 = s.guess(kss)
        elif len(p0) != 2*s.N:                       # re-use a lower-order solution
            n0 = len(p0)//2; q = np.zeros(2*s.N); q[:n0] = p0[:n0]; q[s.N:s.N+n0] = p0[n0:]; p0 = q
        r = least_squares(s.F, p0, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        s.p = r.x
        kk = np.linspace(s.ka, s.kb, 2001)[1:-1]
        r1, r2, D, rb = s.resid(s.p, kk)
        s.maxres = float(max(np.max(np.abs(r1)), np.max(np.abs(r2))))
        s.cmin = float(np.min(s.funcs(s.p, kk)[0])/s.E.cs)
        return s

    # continuous-time objects
    def c(s, k): return s.funcs(s.p, k)[0]
    def lam(s, k): return s.funcs(s.p, k)[2]
    def rb(s, k): return from_lam(s.E, k, s.lam(k))[0]
    def D(s, k): return s.rb(k)*k-s.c(k)
