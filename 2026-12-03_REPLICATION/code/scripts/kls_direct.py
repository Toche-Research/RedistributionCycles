"""Direct method for the open-loop problem, for the economies of kls_common.

The unknowns are capitalists' consumption at the nodes t_i = i h, i = 0..N, with c_N = c* and the stationary
state after T = N h, which is a feasible continuation. Along a best response of capitalists,
    u'(c(t)) k(t) = I(t) = int_t^inf e^{-rho (s - t)} u'(c(s)) c(s) ds
(Lemma 5 of the paper and the transversality condition), so the path of c fixes the path of k, and the budget
fixes capitalists' net income T = rbar k = kdot + c. Workers choose hours given k and T (kls_common.hours_of_T).
The constraint k(0) = k0 is imposed by an augmented Lagrangian, c >= 0 (exponential utility) or c >= 1e-6 c*
(isoelastic) by bounds. I is integrated by the trapezoid rule and welfare by the midpoint rule, so the discrete
welfare differs from the welfare of a continuous plan by O(h^2); the scripts report every comparison at two
step sizes. The gradient is exact for the discrete problem (adjoint of the recursion); L-BFGS-B.

discrete_value(E, c, k0, h, T) evaluates the discrete welfare of a given consumption path (used to put the
candidate paths of kls_orbits.py and kls_labour.py on the same footing as the plans found by the method).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter


class Direct:
    def __init__(s, E, k0, T, h):
        s.E, s.k0, s.T, s.h = E, k0, T, h
        s.N = int(round(T / h)); s.t = np.arange(s.N + 1) * h
        s.beta = np.exp(-E.rho * h)
        s.w = h * np.exp(-E.rho * (s.t[:-1] + h / 2))
        s.tail = np.exp(-E.rho * s.T) * (E.V(E.cLs, 1.0) + E.pi * E.u(E.cs)) / E.rho
        s.sc = np.exp(E.rho * s.t[:-1] / 3)
        s.cmin = 0.0 if E.util == 'exp' else 1e-6 * E.cs
        s.Sc = E.ms * E.cs / E.rho                  # welfare unit for the optimizer

    # u'(c) c and the map from I to k ---------------------------------------------------------
    def q(s, c):
        E = s.E
        return E.up(c) * c

    def dq(s, c):
        E = s.E
        return np.exp(-E.gam * c) * (1 - E.gam * c) if E.util == 'exp' else (1 - E.sig) * c ** (-E.sig)

    def forward(s, c):
        E, N, h, beta = s.E, s.N, s.h, s.beta
        q = s.q(c)
        I = np.empty(N + 1); I[N] = q[N] / E.rho
        b = h / 2 * (q[:-1] + beta * q[1:])                 # I_i = beta I_{i+1} + b_i
        I[:N] = lfilter([1.0], [1.0, -beta], b[::-1], zi=[beta * I[N]])[0][::-1]
        k = I / E.up(c)
        km = 0.5 * (k[1:] + k[:-1]); kd = (k[1:] - k[:-1]) / h; cm = 0.5 * (c[1:] + c[:-1])
        Tm = kd + cm
        l = E.hours_of_T(km, Tm)
        cL = E.f(km, l) - Tm
        return q, I, k, km, kd, cm, Tm, l, cL

    def welfare(s, c):
        q, I, k, km, kd, cm, Tm, l, cL = s.forward(c)
        E = s.E
        if np.any(cL <= 0) or np.any(km <= 0):
            return -np.inf, k
        return float(np.sum(s.w * (E.V(cL, l) + E.pi * E.u(cm))) + s.tail), k

    def reverse(s, c, I, k, Gk, Gc):
        E, N, h, beta = s.E, s.N, s.h, s.beta
        Gk = Gk.copy(); Gc = Gc.copy()
        if E.util == 'exp':
            Gc += Gk * k * E.gam; GI = Gk * np.exp(E.gam * c)
        else:
            Gc += Gk * k * E.sig / c; GI = Gk * c ** E.sig
        Gq = np.zeros(N + 1)
        acc = lfilter([1.0], [1.0, -beta], GI[:N])          # accumulated adjoint of I_0..I_{N-1}
        Gq[:N] += acc * h / 2; Gq[1:] += acc * h * beta / 2
        GIN = GI[N] + beta * acc[-1]
        Gq[N] += GIN / E.rho
        Gc += Gq * s.dq(c)
        return Gc

    def unpack(s, z):
        c = np.empty(s.N + 1); c[:s.N] = s.E.cs * (1 + z * s.sc); c[s.N] = s.E.cs
        return c

    def pack(s, c):
        return (c[:s.N] / s.E.cs - 1) / s.sc

    def fg(s, z, lam, pen):
        E, N, h = s.E, s.N, s.h
        c = s.unpack(z)
        q, I, k, km, kd, cm, Tm, l, cL = s.forward(c)
        if np.any(k <= 0) or np.any(cL <= 0) or not np.all(np.isfinite(cL)):
            return 1e10, np.zeros_like(z)
        W = np.sum(s.w * (E.V(cL, l) + E.pi * E.u(cm))) + s.tail
        g = (k[0] - s.k0) / s.k0
        V1 = cL ** (-E.omega)
        a = s.w * V1
        f1 = E.f1(km, l)
        a = a / s.Sc
        Gk = np.zeros(N + 1); Gk[:N] += a * (f1 / 2 + 1 / h); Gk[1:] += a * (f1 / 2 - 1 / h)
        dcm = -a / 2 + s.w * E.pi * E.up(cm) / (2 * s.Sc)
        Gc = np.zeros(N + 1); Gc[:N] += dcm; Gc[1:] += dcm
        Gk[0] += -(lam + 2 * pen * g) / s.k0
        Gfull = s.reverse(c, I, k, Gk, Gc)
        return -(W / s.Sc - lam * g - pen * g * g), -(Gfull[:N] * E.cs * s.sc)

    def solve(s, c_init, outer=12, verbose=False):
        z = s.pack(c_init)
        bounds = [((s.cmin / s.E.cs - 1) / x, None) for x in s.sc]
        lam, pen = 0.0, 10.0
        for it in range(outer):
            res = minimize(s.fg, z, args=(lam, pen), jac=True, method='L-BFGS-B', bounds=bounds,
                           options=dict(maxiter=40000, maxfun=80000, ftol=1e-16, gtol=1e-12, maxcor=50))
            z = res.x; c = s.unpack(z); k = s.forward(c)[2]; g = (k[0] - s.k0) / s.k0
            lam += 2 * pen * g
            if verbose:
                print(f'   outer {it}: W/Sc {-res.fun:.12f} g {g:.1e} nit {res.nit}', flush=True)
            if abs(g) < 1e-10 and it >= 1:
                break
            pen *= 3
        c = s.unpack(z)
        W, k = s.welfare(c)
        return dict(W=W, c=c, k=k, k0_err=float((k[0] - s.k0) / s.k0))


def discrete_value(E, c_of_t, k0, T, h):
    """Discrete welfare of the consumption path c_of_t (a function of time, or values at the nodes) on the
    grid of step h and horizon T, continued at the stationary state, and the error of its k(0)."""
    D = Direct(E, k0, T, h)
    c = c_of_t(D.t) if callable(c_of_t) else np.asarray(c_of_t, float)
    c = c.copy(); c[-1] = E.cs
    W, k = D.welfare(c)
    return W, float((k[0] - k0) / k0)
