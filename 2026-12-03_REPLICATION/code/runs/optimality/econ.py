"""The economy of the paper (example (i), Cobb-Douglas f = k^theta l^(1-theta),
V = (cL^(1-omega)-1)/(1-omega) - chi l^(1+1/eta)/(1+1/eta), chi so that l* = 1), three utilities of capitalists:
  'exp'  exponential, u = -exp(-gam c)/gam, sigma(c) = gam c        ("docile")
  'iso'  isoelastic, sigma constant                                ("steady")
  'sub'  subsistence, u = ((c-cbar)^(1-sig0)-1)/(1-sig0)           ("recalcitrant")
Parameters as in the paper's Section 6 and in an independent implementation (second_check_code/model.py, not part of this package), whose
stationary-state numbers this file reproduces (see check at the bottom).

Coordinates used by the HJB solver:  X = ln(k/k*),  Y = c/c* ('exp'), ln(c/c*) ('iso'), ln((c-cbar)/c*) ('sub').
In every case  dY/dt = kappa (rbar - rho)  with kappa constant, and  dX/dt = rbar - c/k.
"""
import numpy as np

SETS = {
    'steady':       dict(kind='iso', sig=0.25, omega=4.0, R=0.9),
    'docile':       dict(kind='exp', sig=0.5, omega=1.0, R=1.9107),
    'recalcitrant': dict(kind='sub', sig=0.75, omega=1.0, R=0.6, share=0.5),
}


class Econ:
    def __init__(s, kind='exp', theta=0.3, rho=0.04, omega=1.0, sig=0.5, R=1.9107, eta=0.0, share=0.5):
        s.kind, s.theta, s.rho, s.omega, s.sig, s.R, s.eta, s.share = kind, theta, rho, omega, sig, R, eta, share
        th = theta
        s.ks = (th/rho)**(1/(1-th)); s.cs = rho*s.ks
        s.cLs = (1-th)*s.ks**th; s.ms = s.cLs**(-omega)
        s.chi = (1-th)*s.ks**th*s.ms
        s.cbar = 0.0
        if kind == 'exp':
            s.gam = sig/s.cs; ups = np.exp(-s.gam*s.cs); s.kappa = 1/sig          # Y = c/c*, dY/dt = (rb-rho)/(gam c*)
        elif kind == 'iso':
            ups = s.cs**(-sig); s.kappa = 1/sig
        elif kind == 'sub':
            s.cbar = share*s.cs; s.sig0 = sig*(1-share); ups = (s.cs-s.cbar)**(-s.sig0); s.kappa = 1/s.sig0
        s.pi = R*s.ms/ups
        s.mus = sig*(s.pi*ups-s.ms)/(rho*(sig-1)); s.lams = s.ms-rho*s.mus/sig
        s.xs = np.array([s.ks, s.cs, s.lams, s.mus])

    # ---------------- capitalists
    def u(s, c):
        if s.kind == 'exp': return -np.exp(-s.gam*c)/s.gam
        if s.kind == 'iso': return (c**(1-s.sig)-1)/(1-s.sig)
        return ((c-s.cbar)**(1-s.sig0)-1)/(1-s.sig0)

    def up(s, c):
        if s.kind == 'exp': return np.exp(-s.gam*c)
        if s.kind == 'iso': return c**(-s.sig)
        return (c-s.cbar)**(-s.sig0)

    def sfun(s, c):  # c/sigma(c)
        if s.kind == 'exp': return 1/s.gam+0*c
        if s.kind == 'iso': return c/s.sig
        return (c-s.cbar)/s.sig0

    def c_of_Y(s, Y):
        if s.kind == 'exp': return s.cs*Y
        if s.kind == 'iso': return s.cs*np.exp(Y)
        return s.cbar+s.cs*np.exp(Y)

    def Y_of_c(s, c):
        if s.kind == 'exp': return c/s.cs
        if s.kind == 'iso': return np.log(c/s.cs)
        return np.log((c-s.cbar)/s.cs)

    # ---------------- workers
    def v(s, cL):
        with np.errstate(all='ignore'):
            out = np.log(cL) if s.omega == 1 else (cL**(1-s.omega)-1)/(1-s.omega)
        return np.where(cL > 0, out, -np.inf)

    def hours(s, k, rb):
        """Hours from chi l^(1/eta) = f_2 cL^(-omega), cL = k^th l^(1-th) - rb k (unique root, bisection in ln l)."""
        k, rb = np.broadcast_arrays(np.asarray(k, float), np.asarray(rb, float))
        if s.eta == 0: return np.ones_like(k)
        th, eta = s.theta, s.eta
        # lower bracket: cL -> 0+ (if rb>0), else very small hours
        with np.errstate(all='ignore'):
            ylo = np.where(rb > 0, np.log(np.maximum(rb*k, 1e-300)/k**th)/(1-th), -30.0)
        yhi = np.maximum(ylo, 0.0)+10.0
        def F(y):
            cL = k**th*np.exp((1-th)*y)-rb*k
            with np.errstate(all='ignore'):
                return np.log(s.chi)+(1/eta+th)*y-np.log(1-th)-th*np.log(k)+s.omega*np.log(np.maximum(cL, 1e-300))
        a, b = ylo+1e-14, yhi
        for _ in range(100):
            mid = 0.5*(a+b); fm = F(mid)
            a = np.where(fm < 0, mid, a); b = np.where(fm < 0, b, mid)
        return np.exp(0.5*(a+b))

    def flow_workers(s, k, rb):
        """Workers' utility V(cL,l) at hours l(k,rb); -inf where cL <= 0. Returns (V, cL, l, f1)."""
        l = s.hours(k, rb)
        f = k**s.theta*l**(1-s.theta)
        cL = f-rb*k
        V = s.v(cL)
        if s.eta > 0: V = V-s.chi*l**(1+1/s.eta)/(1+1/s.eta)
        return V, cL, l, s.theta*f/k

    def tax(s, k, rb):
        _, _, _, f1 = s.flow_workers(k, rb)
        return 1-rb/f1

    # ---------------- stationary values and consumption equivalents
    def rest(s):
        VL = s.v(s.cLs)-(s.chi/(1+1/s.eta) if s.eta > 0 else 0.0)
        return VL/s.rho, s.u(s.cs)/s.rho   # workers' and capitalists' utility of resting at x*

    def ce_workers(s, UL):
        """Permanent proportional change g in workers' consumption at x* (hours 1) giving utility UL."""
        UL0, _ = s.rest()
        if s.omega == 1: return np.exp(s.rho*(UL-UL0))-1
        # (cL(1+g))^(1-w)/(1-w) shift
        a = (s.cLs**(1-s.omega))/(1-s.omega)
        return ((s.rho*(UL-UL0))/a+1)**(1/(1-s.omega))-1

    def ce_capitalists(s, UK):
        from scipy.optimize import brentq
        f = lambda g: s.u(s.cs*(1+g))/s.rho-UK
        lo = (s.cbar/s.cs-1)+1e-12 if s.kind == 'sub' else (-0.999999 if s.kind == 'iso' else -20.0)
        try:
            return brentq(f, lo, 50.0, xtol=1e-14)
        except ValueError:
            return np.nan

    def ce_planner(s, W):
        """Uniform permanent proportional change g in both classes' consumption at x* giving planner value W."""
        from scipy.optimize import brentq
        UL0, _ = s.rest()
        hrs = (s.chi/(1+1/s.eta) if s.eta > 0 else 0.0)
        f = lambda g: (s.v(s.cLs*(1+g))-hrs+s.pi*s.u(s.cs*(1+g)))/s.rho-W
        lo = max(-0.999999, (s.cbar/s.cs-1)+1e-12)
        return brentq(f, lo, 50.0, xtol=1e-14)

    # ---------------- canonical system (5)-(9), for candidates
    def aux(s, k, c, lam, mu):
        th = s.theta
        m = lam+mu*s.sfun(c)/k
        cL = m**(-1/s.omega)
        l = ((1-th)*k**th*m/s.chi)**(s.eta/(1+th*s.eta)) if s.eta > 0 else 1.0+0*k
        f = k**th*l**(1-th)
        rb = (f-cL)/k
        return m, cL, l, f, rb, th*f/k

    def G(s, x):
        k, c, lam, mu = x
        m, cL, l, f, rb, f1 = s.aux(k, c, lam, mu)
        sp = 0.0 if s.kind == 'exp' else (1/s.sig if s.kind == 'iso' else 1/s.sig0)
        return np.array([rb*k-c, (rb-s.rho)*s.sfun(c), lam*(s.rho-rb)-m*(f1-rb),
                         s.rho*mu+lam-s.pi*s.up(c)-mu*(rb-s.rho)*sp])

    def flow(s, k, c, rb):
        """Planner's flow, workers' flow, capitalists' flow."""
        VL = s.flow_workers(k, rb)[0]; UK = s.u(c)
        return VL+s.pi*UK, VL, UK


if __name__ == '__main__':
    for name, kw in SETS.items():
        E = Econ(**kw)
        print(name, 'k*', E.ks, 'c*', E.cs, 'pi', E.pi, 'mu*', E.mus, 'mu*/(m*k*)', E.mus/(E.ms*E.ks),
              'resid', np.abs(E.G(E.xs)).max())
