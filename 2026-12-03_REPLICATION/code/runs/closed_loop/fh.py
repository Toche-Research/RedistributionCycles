"""Method 1: the stationary Markov equilibrium as the limit of finite-horizon equilibria (backward induction in
time steps of length dt, "value-function iteration over smooth policies"). V and c are Chebyshev series in k on
[ka, kb]. At each step and each node k, the government sets rb so that m(k, rb) = exp(-rho dt) V'(k'), taking
capitalists' current consumption as given (KLS, footnote 8), and capitalists' consumption solves their Euler
equation over the step, u'(c) = exp((rb - rho) dt) u'(c_next(k')), with k' = k + dt (rb k - c); c >= floor.
Terminal conditions: 'zero' (from T on, rb = rho for ever: c_T = rho k, V_T = (W(k, rho) + pi u(rho k))/rho) or
'tilt' (the same c_T, V_T plus a multiple of m* (k - k*)) or 'high' (c_T = 1.2 rho k).
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from mpe_core import from_lam, m_of


class FH:
    def __init__(s, E, ka, kb, N=60, dt=0.5):
        s.E, s.ka, s.kb, s.N, s.dt = E, ka, kb, N, dt
        s.x = np.cos(np.pi*(np.arange(N)+0.5)/N)[::-1]           # Chebyshev nodes
        s.k = s.ka+(s.kb-s.ka)*(s.x+1)/2
        s.fl = max(E.cbar, 0.0)+(1e-9*E.cs if E.cbar > 0 else 0.0)
        s.exp = (E.kind == 'exp')

    def tox(s, k): return 2*(k-s.ka)/(s.kb-s.ka)-1

    def fit(s, y): return C.chebfit(s.x, y, s.N-1)

    def ev(s, a, k, d=0):
        x = np.clip(s.tox(k), -1, 1)
        if d == 0:
            v = C.chebval(x, a)
            # linear extension beyond the edges
            dv = C.chebval(x, C.chebder(a))*2/(s.kb-s.ka)
            return v+dv*(k-(s.ka+(s.kb-s.ka)*(x+1)/2))
        return C.chebval(x, C.chebder(a))*2/(s.kb-s.ka)

    def uinv(s, p):
        E = s.E
        if s.exp: return np.maximum(-np.log(np.minimum(p, 1.0))/E.gam, 0.0)
        if getattr(E, 'hara', False) or E.kind == 'sub': return E.cbar+p**(-1/E.sig0)
        return p**(-1/E.sig)

    def W(s, k, rb):
        E = s.E
        lam, l, f, f1 = None, None, None, None
        return E.flow_workers(k, rb)[0]

    def flowW(s, k, lam):
        E = s.E
        rb, f1, l, cL, f = from_lam(E, k, lam)
        V = E.v(cL)-(E.chi*l**(1+1/E.eta)/(1+1/E.eta) if E.eta > 0 else 0.0)
        return rb, V

    def terminal(s, kind='zero', kappa=0.3):
        E = s.E; k = s.k
        VL = E.flow_workers(k, E.rho+0*k)[0]
        V = (VL+E.pi*E.u(E.rho*k))/E.rho
        c = E.rho*k
        if kind == 'tilt': V = V+kappa*E.ms*(k-E.ks)          # adds kappa m* to V'
        if kind == 'high': c = 1.2*E.rho*k
        return s.fit(V), s.fit(c)

    def step(s, aV, ac, sweeps=30):
        E, dt, k = s.E, s.dt, s.k
        beta = np.exp(-E.rho*dt)
        c = s.ev(ac, k); c = np.maximum(c, s.fl)
        rb = E.rho+0*k
        for _ in range(sweeps):
            kn = k+dt*(rb*k-c)
            lam = beta*s.ev(aV, kn, 1)
            rb_new, VL = s.flowW(k, lam)
            cn = np.maximum(s.ev(ac, kn), s.fl)
            c_new = s.uinv(np.exp((rb_new-E.rho)*dt)*E.up(cn))
            c_new = np.maximum(c_new, s.fl)
            err = max(np.max(np.abs(rb_new-rb)), np.max(np.abs(c_new-c))/E.cs)
            rb, c = rb_new, c_new
            if err < 1e-13: break
        kn = k+dt*(rb*k-c)
        V = dt*(VL+E.pi*E.u(c))+beta*s.ev(aV, kn)
        return s.fit(V), s.fit(c), rb, c

    def solve(s, term='zero', T=4000.0, tol=1e-10, verbose=False, record=None):
        aV, ac = s.terminal(term)
        n = int(round(T/s.dt)); hist = []
        for i in range(n):
            aV2, ac2, rb, c = s.step(aV, ac)
            dc = np.max(np.abs(C.chebval(s.x, ac2)-C.chebval(s.x, ac)))/s.E.cs/s.dt
            aV, ac = aV2, ac2
            if record and i % record == 0:
                hist.append((i*s.dt, s.kss(aV, ac), dc))
                if verbose: print(f'  t={i*s.dt:7.1f} kss/k*={hist[-1][1]/s.E.ks:.6f} dc/dt={dc:.2e}', flush=True)
            if dc < tol: break
        s.aV, s.ac, s.iters, s.last_dc = aV, ac, i+1, dc
        return aV, ac, hist

    # ------------- continuous-time objects from the stationary limit
    def lam(s, k): return s.ev(s.aV, k, 1)
    def c(s, k): return np.maximum(s.ev(s.ac, k), s.fl)

    def rb(s, k): return from_lam(s.E, k, s.lam(k))[0]
    def D(s, k): return s.rb(k)*k-s.c(k)

    def kss(s, aV=None, ac=None):
        if aV is not None: s.aV, s.ac = aV, ac
        kk = np.linspace(s.ka, s.kb, 2001)
        with np.errstate(all='ignore'): d = s.D(kk)
        good = np.isfinite(d[:-1]) & np.isfinite(d[1:])
        idx = np.where(good & (np.sign(d[:-1]) != np.sign(d[1:])))[0]
        if len(idx) == 0: return np.nan
        from scipy.optimize import brentq
        roots = [brentq(s.D, kk[i], kk[i+1]) for i in idx]
        # the attracting one: D decreasing through it
        att = [r for r in roots if (s.D(r+1e-4*r)-s.D(r-1e-4*r)) < 0]
        return att[0] if att else roots[0]
