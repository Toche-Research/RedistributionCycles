"""Shared model code for the scripts kls_*.py: the open-loop problem of
Kemp, Long and Shimomura (1993) with fixed hours, and the same problem with the separable preferences of
example (i) and elastic hours. Everything is in closed form.

The canonical system is the paper's (2.4)--(2.8) in x = (k, c, lam, mu). The government's first-order
condition k(lam - m) + mu c/sigma(c) = 0 gives workers' marginal utility directly, m = lam + mu s(c)/k with
s(c) = c/sigma(c); workers' consumption is cL = m^(-1/omega); with separable preferences, workers' first-order
condition chi l^(1/eta) = m f_2(k, l) gives hours in closed form; and the net return is rbar = (f - cL)/k.

Technology: f(k, l) = k^theta l^(1-theta) + rho k* G(k/k* - 1), where the optional term G (fixed hours only)
changes the fourth derivative of f at k* and nothing below it:
    G'(u) = (delta/6) u^3 exp(-u^2/s^2),  G(0) = 0,
so that, in the units of Kemp, Long and Shimomura (rho = k* = 1, f measured in units of rho k*),
f''''(k*) = f''''_CD + delta. This is the completion of their example on the side of the bifurcation that
their Appendix A states.

Capitalists: 'exp' (u = -exp(-gamma c)/gamma, sigma = gamma c, eps = 1) or 'iso' (isoelastic, eps = 0).
Workers: V = (cL^(1-omega) - 1)/(1 - omega) - chi l^(1+1/eta)/(1+1/eta), chi such that l* = 1; eta = 0 fixes
hours at one. The bias R = pi u'(c*)/m* sets pi.

This module writes nothing.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares

KLS_OMEGA = 1 / 1.3125     # -w v''/v' at the stationary state of the example of Kemp, Long and Shimomura


class Econ:
    def __init__(s, theta=0.5, rho=0.04, omega=KLS_OMEGA, eta=0.0, util='exp', sig=0.5, R=1.9107,
                 delta=0.0, width=0.3):
        s.theta, s.rho, s.omega, s.eta, s.util, s.sig, s.R = theta, rho, omega, eta, util, sig, R
        s.delta, s.width = delta, width
        th = theta
        s.ks = (th / rho) ** (1 / (1 - th)); s.cs = rho * s.ks
        s.cLs = (1 - th) * s.ks ** th                      # workers' stationary consumption (l* = 1, tau* = 0)
        s.ms = s.cLs ** (-omega)
        s.chi = (1 - th) * s.ks ** th * s.ms               # chi l*^(1/eta) = f_2 m* at l* = 1
        if util == 'exp':
            s.gam = sig / s.cs
        s.pi = R * s.ms / s.up(s.cs)
        s.mus = sig * (s.pi * s.up(s.cs) - s.ms) / (rho * (sig - 1))
        s.lams = s.ms - rho * s.mus / sig
        s.xs = np.array([s.ks, s.cs, s.lams, s.mus])
        s.sc = np.array([s.ks, s.cs, s.ms, s.ms / rho])   # scales of the deviations (mu* can be zero)

    # capitalists ------------------------------------------------------------------------------
    def u(s, c):
        if s.util == 'exp':
            return -np.exp(-s.gam * c) / s.gam
        return (c ** (1 - s.sig) - 1) / (1 - s.sig)

    def up(s, c):
        return np.exp(-s.gam * c) if s.util == 'exp' else c ** (-s.sig)

    def sfun(s, c):            # c / sigma(c)
        return 1 / s.gam + 0 * c if s.util == 'exp' else c / s.sig

    def dsfun(s, c):           # s'(c) = (1 - eps)/sigma
        return 0 * c if s.util == 'exp' else 1 / s.sig + 0 * c

    def eps(s):
        return 1.0 if s.util == 'exp' else 0.0

    # technology -------------------------------------------------------------------------------
    def _G(s, z):
        d, w = s.delta, s.width
        return (d / 6) * (w ** 2 / 2) * (w ** 2 - (z ** 2 + w ** 2) * np.exp(-z ** 2 / w ** 2))

    def _G1(s, z):
        return (s.delta / 6) * z ** 3 * np.exp(-z ** 2 / s.width ** 2)

    def f(s, k, l=1.0):
        out = k ** s.theta * l ** (1 - s.theta)
        if s.delta:
            out = out + s.rho * s.ks * s._G(k / s.ks - 1)
        return out

    def f1(s, k, l=1.0):
        out = s.theta * k ** (s.theta - 1) * l ** (1 - s.theta)
        if s.delta:
            out = out + s.rho * s._G1(k / s.ks - 1)
        return out

    def f11(s, k, l=1.0):
        out = s.theta * (s.theta - 1) * k ** (s.theta - 2) * l ** (1 - s.theta)
        if s.delta:
            z = k / s.ks - 1; w = s.width
            out = out + s.rho * (s.delta / 6) * (3 * z ** 2 - 2 * z ** 4 / w ** 2) * np.exp(-z ** 2 / w ** 2) / s.ks
        return out

    def f12(s, k, l=1.0):
        return s.theta * (1 - s.theta) * k ** (s.theta - 1) * l ** (-s.theta)

    def f22(s, k, l=1.0):
        return -s.theta * (1 - s.theta) * k ** s.theta * l ** (-s.theta - 1)

    def f2(s, k, l=1.0):
        return (1 - s.theta) * k ** s.theta * l ** (-s.theta)

    # workers ----------------------------------------------------------------------------------
    def v(s, cL):
        return np.log(cL) if s.omega == 1 else (cL ** (1 - s.omega) - 1) / (1 - s.omega)

    def hours_of_m(s, k, m):
        """Hours given workers' marginal utility m (workers' first-order condition)."""
        if s.eta == 0:
            return 1.0 + 0 * k
        th = s.theta
        return (m * (1 - th) * k ** th / s.chi) ** (1 / (1 / s.eta + th))

    def V(s, cL, l):
        out = s.v(cL)
        if s.eta > 0:
            out = out - s.chi * l ** (1 + 1 / s.eta) / (1 + 1 / s.eta)
        return out

    def hours_of_T(s, k, T):
        """Hours chosen when capitalists' net income is T = rbar k (Newton on the first-order condition,
        vectorized; the objective V(f(k, l) - T, l) is strictly concave in l)."""
        if s.eta == 0:
            return np.ones_like(np.asarray(k, float))
        th, om, eta, chi = s.theta, s.omega, s.eta, s.chi
        k = np.asarray(k, float); T = np.asarray(T, float)
        y = np.zeros(np.broadcast(k, T).shape)            # y = ln l
        lo = np.where(T > 0, np.log(np.maximum(T, 1e-300) / k ** th) / (1 - th), -50.0) + 1e-12
        y = np.maximum(y, lo + 0.1)
        for _ in range(100):
            l = np.exp(y); fk = k ** th * l ** (1 - th); cL = fk - T
            # g(y) = ln chi + y/eta - ln f_2 - ln m,  m = cL^-omega  (increasing in y)
            g = np.log(chi) + y / eta - np.log(1 - th) - th * np.log(k) + th * y + om * np.log(cL)
            dg = 1 / eta + th + om * (1 - th) * fk / cL
            ynew = y - g / dg
            ynew = np.where(ynew <= lo, 0.5 * (y + lo), ynew)
            if np.max(np.abs(ynew - y)) < 1e-14:
                y = ynew; break
            y = ynew
        return np.exp(y)

    # canonical system -------------------------------------------------------------------------
    def aux(s, x):
        k, c, lam, mu = x
        m = lam + mu * s.sfun(c) / k
        cL = m ** (-1 / s.omega)
        l = s.hours_of_m(k, m)
        f = s.f(k, l)
        rb = (f - cL) / k
        return m, cL, l, f, rb, s.f1(k, l)

    def G(s, x):
        k, c, lam, mu = x
        m, cL, l, f, rb, f1 = s.aux(x)
        return np.array([rb * k - c,
                         (rb - s.rho) * s.sfun(c),
                         lam * (s.rho - rb) - m * (f1 - rb),
                         s.rho * mu + lam - s.pi * s.up(c) - mu * (rb - s.rho) * s.dsfun(c)])

    def flow(s, x):
        m, cL, l, f, rb, f1 = s.aux(x)
        return s.V(cL, l) + s.pi * s.u(x[1])

    def tau(s, x):
        m, cL, l, f, rb, f1 = s.aux(x)
        return 1 - rb / f1

    def rest_value(s):
        return (s.V(s.cLs, 1.0) + s.pi * s.u(s.cs)) / s.rho

    def ce(s, W):
        """Permanent proportional rise in both classes' consumption at the stationary state worth W - rest."""
        W0 = s.rest_value()
        g = lambda e: (s.V(s.cLs * (1 + e), 1.0) + s.pi * s.u(s.cs * (1 + e))) / s.rho - W - 0 * W0
        return brentq(g, -0.9, 3.0, xtol=1e-14)

    # the maximized Hamiltonian in the states (k, a), a = u'(c) k (Section 6.2 of the paper) ---------
    def costates_ka(s, x):
        """(L, kappa) from (k, c, lam, mu): L = lam + mu c/(sigma k), kappa = -mu c/(sigma u'(c) k)."""
        k, c, lam, mu = x
        sc_ = s.sfun(c)
        return lam + mu * sc_ / k, -mu * sc_ / (s.up(c) * k)

    def c_of_upsilon(s, ups):
        return -np.log(ups) / s.gam if s.util == 'exp' else ups ** (-1 / s.sig)

    def H0_concavity(s, k, a, L, kap):
        """The two conditions of the working paper's proof of Proposition 10 for H^0(.; L, kappa) to be concave at
        (k, a): Theta_2 <= 0 and k^2 |Psi_kk| |Theta_2| >= (c u'/sigma) Theta_1^2. Returns the largest eigenvalue
        of the Hessian of H^0 scaled by diag(k, a) and by 1/(L c*), negative where H^0 is strictly concave."""
        ups = a / k
        c = s.c_of_upsilon(ups)
        sig = s.gam * c if s.util == 'exp' else s.sig + 0 * c
        eps = s.eps()
        th1 = s.pi - L / ups - kap * (1 - sig)
        th2 = ((1 - eps) / sig) * th1 - L / ups + eps * kap
        Hp = -(c / sig) * th1                      # H'(upsilon)
        Hpp = (c / (sig * ups)) * th2              # H''(upsilon)
        # Psi_kk: workers' consumption from V1 = L, hours from chi l^(1/eta) = L f_2(k, l)
        if s.eta == 0:
            l = 1.0 + 0 * k; Pkk = L * s.f11(k)
        else:
            l = (L * (1 - s.theta) * k ** s.theta / s.chi) ** (1 / (1 / s.eta + s.theta))
            dl = L * s.f12(k, l) / ((s.chi / s.eta) * l ** (1 / s.eta - 1) - L * s.f22(k, l))
            Pkk = L * (s.f11(k, l) + s.f12(k, l) * dl)
        # Hessian in (k, a) via upsilon = a/k: H = Psi(k) + Hcal(a/k) + kappa rho a
        uk, ua = -ups / k, 1 / k
        ukk, uka = 2 * ups / k ** 2, -1 / k ** 2
        Hkk = Pkk + Hpp * uk ** 2 + Hp * ukk
        Hka = Hpp * uk * ua + Hp * uka
        Haa = Hpp * ua ** 2
        # scale: diag(k, a) H diag(k, a) / (L c*)
        hkk, hka, haa = Hkk * k * k, Hka * k * a, Haa * a * a
        tr, det = hkk + haa, hkk * haa - hka ** 2
        lmax = 0.5 * (tr + np.sqrt(np.maximum(tr ** 2 - 4 * det, 0)))
        return lmax / (L * s.cs)

    # scaled coordinates x = x* + sc (y - 1), time in units of 1/rho ----------------------------
    def to_x(s, Y):
        Y = np.asarray(Y, float)
        return s.xs.reshape((4,) + (1,) * (Y.ndim - 1)) + s.sc.reshape((4,) + (1,) * (Y.ndim - 1)) * (Y - 1)

    def to_y(s, X):
        X = np.asarray(X, float)
        return 1 + (X - s.xs.reshape((4,) + (1,) * (X.ndim - 1))) / s.sc.reshape((4,) + (1,) * (X.ndim - 1))

    def scaled(s):
        def F(y):
            y = np.asarray(y, float)
            shp = (4,) + (1,) * (y.ndim - 1)
            return s.G(s.to_x(y)) / (s.sc.reshape(shp) * s.rho)
        return F

    def jacobian(s, h=1e-6):
        F = s.scaled(); J = np.zeros((4, 4)); y0 = np.ones(4)
        for j in range(4):
            d = np.zeros(4); d[j] = h; J[:, j] = (F(y0 + d) - F(y0 - d)) / (2 * h)
        return J       # in units of rho, scaled coordinates

    def jacobian_levels(s, h=1e-7):
        J = np.zeros((4, 4))
        for j in range(4):
            d = np.zeros(4); d[j] = h * s.sc[j]; J[:, j] = (s.G(s.xs + d) - s.G(s.xs - d)) / (2 * d[j])
        return J


# -------------------------------------------------------------------------------------------------
# Hopf points and the first Lyapunov coefficient
# -------------------------------------------------------------------------------------------------
def critical_real_part(E):
    w = np.linalg.eigvals(E.jacobian())
    return np.sort(w.real)[0]


def l1(E, h=2e-3):
    """First Lyapunov coefficient (Kuznetsov 1998, eq. (5.62)) in scaled coordinates and time unit 1/rho;
    positive: orbits on the side where the critical pair is stable (saddle side); negative: orbits around a
    completely unstable stationary state. Multilinear forms by finite differences with polarization."""
    F = E.scaled(); A = E.jacobian(); y0 = np.ones(4)
    w, Vv = np.linalg.eig(A); i = np.argmin(np.abs(w.real)); om = abs(w[i].imag)
    if w[i].imag < 0:
        i = [j for j in range(4) if abs(w[j] - np.conj(w[i])) < 1e-9][0]
    q = Vv[:, i] / np.linalg.norm(Vv[:, i])
    wl, U = np.linalg.eig(A.T); j = np.argmin(np.abs(wl + 1j * om))
    p = U[:, j]; p = p / np.conj(np.vdot(p, q))
    d2 = lambda u: (F(y0 + h * u) - 2 * F(y0) + F(y0 - h * u)) / h ** 2
    d3 = lambda u: (F(y0 + 2 * h * u) - 2 * F(y0 + h * u) + 2 * F(y0 - h * u) - F(y0 - 2 * h * u)) / (2 * h ** 3)
    B = lambda u, v: 0.25 * (d2(u + v) - d2(u - v))

    def C(u, v, z):
        return sum(a * b * d3(u + a * v + b * z) for a in (1, -1) for b in (1, -1)) / 24.0

    def Bc(u, v):
        return (B(u.real, v.real) - B(u.imag, v.imag)) + 1j * (B(u.real, v.imag) + B(u.imag, v.real))

    def Cc(u, v, z):
        out = 0
        for pu, cu in ((u.real, 1), (u.imag, 1j)):
            for pv, cv in ((v.real, 1), (v.imag, 1j)):
                for pz, cz in ((z.real, 1), (z.imag, 1j)):
                    out = out + cu * cv * cz * C(pu, pv, pz)
        return out
    qb = np.conj(q)
    t1 = np.vdot(p, Cc(q, q, qb))
    t2 = -2 * np.vdot(p, Bc(q, np.linalg.solve(A, Bc(q, qb))))
    t3 = np.vdot(p, Bc(qb, np.linalg.solve(2j * om * np.eye(4) - A, Bc(q, q))))
    return float(np.real(t1 + t2 + t3) / (2 * om)), om, q


# -------------------------------------------------------------------------------------------------
# Periodic orbits: Fourier collocation in scaled coordinates
# -------------------------------------------------------------------------------------------------
def _dphi(Y):
    M = Y.shape[1]; kk = np.fft.fftfreq(M, 1.0 / M)
    return np.real(np.fft.ifft(1j * kk * np.fft.fft(Y, axis=1), axis=1))


def orbit_guess(E, amp, M):
    A = E.jacobian(); lam, V = np.linalg.eig(A)
    i = np.argmin(np.abs(lam.real)); v = V[:, i]; om = abs(lam[i].imag)
    if lam[i].imag < 0:
        v = np.conj(v)
    v = v / v[0]
    ph = np.linspace(0, 2 * np.pi, M, endpoint=False)
    return 1.0 + amp * np.real(np.outer(v, np.exp(1j * (ph - np.pi / 2)))), om


def orbit_solve(E, Y0, w0, M, amp=None):
    """Unknowns: Y (4 x M) and the angular frequency w (time unit 1/rho). Phase condition: k = k* at node 0.
    With amp given, the peak of k is pinned instead (k at node M/4 equals 1 + amp) and the parameter is left
    to the caller."""
    F = E.scaled()

    def res(z):
        Y = z[:-1].reshape(4, M); w = z[-1]
        FY = F(Y)
        return np.r_[(w * _dphi(Y) - FY).ravel(), Y[0, 0] - 1.0]
    sol = least_squares(res, np.r_[Y0.ravel(), w0], method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=4000)
    Y = sol.x[:-1].reshape(4, M); w = sol.x[-1]
    return Y, w, float(np.abs(sol.fun).max())


def orbit_branch(make, par, amps, M, Y0=None, w0=None):
    """Closed orbits along a branch: for each amplitude a of the first harmonic of k (in units of k*), solve for
    the orbit, its angular frequency and the parameter, with the phase fixed by a real first harmonic of k.
    make(par) returns an Econ. Returns a list of (amplitude, par, Y, w, residual)."""
    out = []
    if Y0 is None:
        Y0, w0 = orbit_guess(make(par), amps[0], M)
    for a in amps:
        def res(z):
            Y = z[:4 * M].reshape(4, M); w = z[4 * M]; p_ = z[4 * M + 1]
            E = make(p_)
            r = (w * _dphi(Y) - E.scaled()(Y)).ravel()
            h1 = np.fft.fft(Y[0])[1] * 2 / M
            return np.r_[r, np.imag(h1), np.abs(h1) - a * E.ks / E.sc[0]]
        sol = least_squares(res, np.r_[Y0.ravel(), w0, par], method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15,
                            max_nfev=4000)
        Y0, w0, par = sol.x[:4 * M].reshape(4, M), sol.x[4 * M], sol.x[4 * M + 1]
        out.append((a, par, Y0.copy(), w0, float(np.abs(sol.fun).max())))
    return out


def orbit_closure(E, Y, w):
    T = 2 * np.pi / w / E.rho; x0 = E.to_x(Y[:, 0])
    r = solve_ivp(lambda t, x: E.G(x), [0, T], x0, method='DOP853', rtol=1e-12, atol=1e-13 * E.sc)
    return float(np.abs((r.y[:, -1] - x0) / E.sc).max()), T


def jac_at(E, x):
    """Jacobian of the vector field at x by central differences, all columns in one vectorized call."""
    d = 1e-7 * E.sc
    X = np.concatenate([x[:, None] + np.diag(d), x[:, None] - np.diag(d)], axis=1)
    GX = E.G(X)
    return (GX[:, :4] - GX[:, 4:]) / (2 * d[None, :])


def monodromy(E, x0, T, rtol=1e-10):
    def rhs(t, z):
        return np.r_[E.G(z[:4]), (jac_at(E, z[:4]) @ z[4:].reshape(4, 4)).ravel()]
    r = solve_ivp(rhs, [0, T], np.r_[x0, np.eye(4).ravel()], method='DOP853', rtol=rtol,
                  atol=1e-12 * np.r_[E.sc, np.ones(16)])
    return r.y[4:, -1].reshape(4, 4)


def orbit_dense(E, x0, T, n=20001):
    t = np.linspace(0, T, n)
    r = solve_ivp(lambda tt, x: E.G(x), [0, T], x0, method='DOP853', rtol=1e-12, atol=1e-13 * E.sc,
                  t_eval=t, dense_output=True)
    return r


def value_periodic(E, x0, T):
    """Welfare of the plan that follows the closed orbit through x0 (period T) from time zero:
    int_0^T e^(-rho t) F dt / (1 - e^(-rho T)), with F integrated along with the state."""
    def rhs(t, z):
        return np.r_[E.G(z[:4]), np.exp(-E.rho * t) * E.flow(z[:4])]
    r = solve_ivp(rhs, [0, T], np.r_[x0, 0.0], method='DOP853', rtol=1e-12, atol=1e-13)
    return r.y[4, -1] / (1 - np.exp(-E.rho * T))


def H0_direct(E, k, a, L, kap):
    """H^0(k, a; L, kappa) evaluated directly (for checking H0_concavity by finite differences)."""
    ups = a / k; c = E.c_of_upsilon(ups)
    cL = L ** (-1 / E.omega)
    if E.eta == 0:
        l = 1.0
    else:
        l = (L * (1 - E.theta) * k ** E.theta / E.chi) ** (1 / (1 / E.eta + E.theta))
    Psi = E.V(cL, l) + L * (E.f(k, l) - cL)
    return Psi + E.pi * E.u(c) - L * c - kap * ups * c + kap * E.rho * a


def H0_check(E, k, a, L, kap, h=1e-4):
    """Largest scaled eigenvalue of the finite-difference Hessian of H0_direct (same scaling as H0_concavity)."""
    F = lambda dk, da: H0_direct(E, k * (1 + dk), a * (1 + da), L, kap)
    hkk = (F(h, 0) - 2 * F(0, 0) + F(-h, 0)) / h ** 2
    haa = (F(0, h) - 2 * F(0, 0) + F(0, -h)) / h ** 2
    hka = (F(h, h) - F(h, -h) - F(-h, h) + F(-h, -h)) / (4 * h * h)
    tr, det = hkk + haa, hkk * haa - hka ** 2
    return 0.5 * (tr + np.sqrt(max(tr ** 2 - 4 * det, 0))) / (L * E.cs)


def stable_manifold_path(E, x_or, vs, T, target, kind='mu', s=1e-4, max_chunks=4000, keep=6):
    """A path on the stable manifold of a closed orbit that converges to it from inside, computed backward in
    time: start at x_or + s v (v the stable Floquet vector, pointing toward the stationary state) and integrate
    backward period by period until the half range of k over a period falls to target (a fraction of k*). The
    start x0 of the path is then the first point of that period at which mu = 0 (kind 'mu') or k = k* with k
    rising (kind 'kstar'). Returns x0, the forward-time path from x0 over the last `keep` periods computed
    (t, X), the forward time tau0 from x0 to x_or + s v, and the number of periods from x0 to the orbit."""
    sgn = -np.sign(np.dot((x_or - E.xs) / E.sc, vs / E.sc))
    x = x_or + sgn * s * vs
    starts = [x.copy()]
    n = 0
    while True:
        r = solve_ivp(lambda t, z: E.G(z), [0, -T], x, method='DOP853', rtol=1e-11, atol=1e-13 * E.sc,
                      t_eval=np.linspace(0, -T, 101))
        n += 1
        x = r.y[:, -1]; starts.append(x.copy())
        amp = 0.5 * (r.y[0].max() - r.y[0].min()) / E.ks
        if amp <= target or n >= max_chunks:
            break
    # redo the last `keep` periods with dense output, backward from the state `keep` periods before the end
    m = min(keep, n)
    xb = starts[n - m]
    r = solve_ivp(lambda t, z: E.G(z), [0, -m * T], xb, method='DOP853', rtol=1e-12, atol=1e-14 * E.sc,
                  dense_output=True,
                  events=(lambda t, z: z[3]) if kind == 'mu' else (lambda t, z: z[0] - E.ks))
    # events in the deepest period (backward time between -m T and -(m-1) T)
    ev = [te for te in r.t_events[0] if te <= -(m - 1) * T]
    if kind == 'kstar':
        ev = [te for te in ev if E.G(r.sol(te))[0] > 0]
    te0 = max(ev)                            # the event of that period closest to the orbit
    t = np.linspace(0, -te0, max(6001, int(400 * np.ceil(-te0 / T)) + 1))
    X = np.array([r.sol(te0 + u) for u in t]).T
    tau0 = -te0 + (n - m) * T                # forward time from x0 to x_or + s v
    return dict(x0=r.sol(te0), t=t, X=X, tau0=tau0, periods=tau0 / T, chunks=n, amp_end=amp,
                x_end=r.sol(0.0))


def path_value(E, P, W_after):
    """Welfare of a path P (from stable_manifold_path) continued by a plan worth W_after at its last point."""
    t, X = P['t'], P['X']
    F = E.flow(X)
    from scipy.integrate import simpson
    return float(simpson(np.exp(-E.rho * t) * F, x=t) + np.exp(-E.rho * t[-1]) * W_after)


def cm_path(E, x_or, T, frac=0.5, keep=4, kind='mu'):
    """A path on the centre manifold inside a closed orbit around a completely unstable stationary state, for an
    orbit whose stable Floquet multiplier is close to one (where stable_manifold_path would need thousands of
    periods). Start at y = x* + frac (x_or - x*) and integrate backward `keep` periods: in reverse time the two
    strongly unstable directions contract (by the factor of the two small reverse-time multipliers per period), so
    the reverse trajectory lands on the two-dimensional invariant manifold that contains the orbit, and the forward
    path from its deepest point over the next keep - 1 periods lies on that manifold to rounding error. The start
    x0 is the first point of the deepest period at which mu = 0 (kind 'mu') or k = k* with k rising ('kstar').
    Returns x0 and the forward path (t, X) over keep - 1 periods."""
    y = E.xs + frac * (x_or - E.xs)
    r = solve_ivp(lambda t, z: E.G(z), [0, -keep * T], y, method='DOP853', rtol=1e-12, atol=1e-14 * E.sc,
                  dense_output=True,
                  events=(lambda t, z: z[3]) if kind == 'mu' else (lambda t, z: z[0] - E.ks))
    ev = [te for te in r.t_events[0] if te <= -(keep - 1) * T]
    if kind == 'kstar':
        ev = [te for te in ev if E.G(r.sol(te))[0] > 0]
    te0 = max(ev)
    span = (keep - 1) * T
    t = np.linspace(0, span, int(400 * (keep - 1)) + 1)
    X = np.array([r.sol(te0 + u) for u in t]).T
    return dict(x0=r.sol(te0), t=t, X=X, tau0=span, periods=keep - 1, chunks=keep, amp_end=frac,
                x_end=r.sol(te0 + span))
