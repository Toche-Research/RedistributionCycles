"""Method 3 (local, used to map the family): integrate the two equilibrium equations outward from a candidate
steady state kss, starting from its first-order Taylor data (mpe_core.local), as in the time-elimination method.
    c' = (rb - rho) c/(sigma D),   lam' = [lam (rho - f_1) + (lam - pi u'(c)) c'] / D.
Reports how far the solution extends on each side before it stops being an equilibrium (D changes sign away from
kss, c reaches its floor, or the integrator fails)."""
import numpy as np
from scipy.integrate import solve_ivp
from mpe_core import from_lam, local


def rhs(E, k, y):
    c, L = y; lam = np.exp(L)
    rb, f1, l, cL, f = from_lam(E, k, lam)
    D = rb*k-c
    cp = (rb-E.rho)*E.sfun(c)/D
    lp = (lam*(E.rho-f1)+(lam-E.pi*E.up(c))*cp)/D
    return np.array([cp, lp/lam])


def branch(E, kss, side, kend, delta=1e-4, rtol=1e-10, atol=1e-12):
    d = local(E, kss)
    k0 = kss*(1+side*delta)
    y0 = np.array([d['c0']+d['c1']*(k0-kss), np.log(d['lam'])+d['lam1']/d['lam']*(k0-kss)])
    stop_D = lambda k, y: (from_lam(E, k, np.exp(y[1]))[0]*k-y[0])*side*np.sign(d['D1'])+0.0  # D must keep sign -D1*side
    def ev_D(k, y):
        rb = from_lam(E, k, np.exp(y[1]))[0]; return (rb*k-y[0])
    ev_D.terminal = True
    def ev_c(k, y): return y[0]-max(E.cbar, 0.0)-1e-6*E.cs
    ev_c.terminal = True
    sol = solve_ivp(lambda k, y: rhs(E, k, y), (k0, kend), y0, method='DOP853', rtol=rtol, atol=atol,
                    events=[ev_D, ev_c], dense_output=True)
    return sol


def reach(E, kss, lo, hi, **kw):
    out = {}
    for side, kend in [(-1, lo), (1, hi)]:
        s = branch(E, kss, side, kend, **kw)
        out[side] = (s.t[-1], s.status, [len(e) for e in s.t_events])
    return out
