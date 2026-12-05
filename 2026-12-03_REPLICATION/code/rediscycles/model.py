"""Redistributive capital taxation with endogenous labour supply: the model.

Two classes. Capitalists own the capital stock k, consume c and have utility u(c) with
elasticity of marginal utility sigma(c) = -c u''(c)/u'(c) (isoelastic: constant sigma; CARA:
sigma(c) = gamma c). Workers supply labour l, do not save, and consume their wage income plus
the proceeds of a flat tax tau on capital income: c_L = f(k, l) - rbar k, where
rbar = (1 - tau) f_1(k, l) is the net return. Production f(k, l) = k^theta l^(1-theta).

The government chooses the path of rbar to maximise int exp(-rho t)[V(c_L, l) + pi u(c)] dt
subject to the capitalists' Euler equation and budget (open-loop Stackelberg with commitment,
as in Kemp, Long and Shimomura 1993), taking the workers' labour-supply response l(k, rbar)
as given. The canonical system is four-dimensional in x = (k, c, lam, mu), where lam and mu
are the costates of k and c.

Everything is in closed form except the two scalar equations l(k, rbar) (workers' first-order
condition) and rbar(x) (government's first-order condition), solved by bracketing.

This module writes nothing. scripts/run_all.py uses the dimensionless closed forms of rediscycles.analysis
for the tables and Figures 1 to 4 and this module for the paths and orbits of Figures 5 to 7; the checks in
tests/ compare the two against each other and against finite differences of the canonical system.

Naming: f1, f2 are the first partials of production with respect to capital and labour and f11, f12,
f22 the second; V1, V2 are the partials of the workers' felicity with respect to consumption and labour
and V11, V12, V22 the second. up and upp are the first and second derivatives of the capitalists'
felicity. All of them take levels, not logs.
"""
import numpy as np
from scipy.optimize import brentq


# ----------------------------------------------------------------------------------------------
# Capitalists' utility
# ----------------------------------------------------------------------------------------------
class Isoelastic:
    """u(c) = (c^(1-sigma) - 1)/(1 - sigma); sigma(c) = sigma, eps = c sigma'/sigma = 0."""
    eps = 0.0

    def eps_at(self, c):
        return 0.0

    def __init__(self, sigma):
        self.sig = float(sigma)

    def up(self, c):
        return c ** (-self.sig)

    def upp(self, c):
        return -self.sig * c ** (-self.sig - 1.0)

    def sigma(self, c):
        return self.sig

    def dsigma(self, c):
        return 0.0


class CARA:
    """u(c) = -exp(-gamma c)/gamma; sigma(c) = gamma c, eps = 1. Used only to reproduce the
    Kemp--Long--Shimomura (1993) example."""
    eps = 1.0

    def __init__(self, gamma):
        self.gamma = float(gamma)

    def up(self, c):
        return np.exp(-self.gamma * c)

    def upp(self, c):
        return -self.gamma * np.exp(-self.gamma * c)

    def sigma(self, c):
        return self.gamma * c

    def dsigma(self, c):
        return self.gamma

    def eps_at(self, c):
        return 1.0


class Subsistence:
    """u(c) = ((c - cbar)^(1-s0) - 1)/(1 - s0) with cbar > 0: capitalists with a subsistence level
    of consumption.  sigma(c) = s0 c/(c - cbar) FALLS with consumption, so that

        eps(c) = c sigma'(c)/sigma(c) = -cbar/(c - cbar) < 0,

    which is the second case of the sign condition eps (pi u'(c*)/m* - 1) > 0: an elasticity of
    marginal utility that falls with consumption asks for a government biased TOWARDS WORKERS, the
    bias a redistributive government would be expected to have.  s0 is the isoelastic limit, since
    sigma(c) -> s0 as cbar -> 0.  Unlike Isoelastic and CARA, eps is not constant here, so eps_at
    must be evaluated at the stationary consumption; the nonlinear vector field in Economy.G uses
    sigma(c) and dsigma(c) directly and is unaffected."""

    def __init__(self, s0, cbar):
        self.s0, self.cbar = float(s0), float(cbar)
        if self.cbar <= 0:
            raise ValueError('cbar must be positive; use Isoelastic for cbar = 0')

    def _x(self, c):
        x = c - self.cbar
        if np.any(x <= 0):
            raise ValueError('consumption below subsistence')
        return x

    def up(self, c):
        return self._x(c) ** (-self.s0)

    def upp(self, c):
        return -self.s0 * self._x(c) ** (-self.s0 - 1.0)

    def sigma(self, c):
        return self.s0 * c / self._x(c)

    def dsigma(self, c):
        return -self.s0 * self.cbar / self._x(c) ** 2

    def eps_at(self, c):
        return -self.cbar / self._x(c)

    @property
    def eps(self):
        raise AttributeError('eps varies with consumption for Subsistence; call eps_at(c)')


# ----------------------------------------------------------------------------------------------
# Workers' preferences V(c_L, l)
# ----------------------------------------------------------------------------------------------
class Separable:
    """V = (c^(1-omega) - 1)/(1-omega) - chi l^(1+1/eta)/(1+1/eta): Frisch elasticity eta.
    chi is set so that l* = 1 at the stationary state (normalisation)."""
    name = 'separable'

    def __init__(self, omega, eta, chi=1.0):
        self.om, self.eta, self.chi = float(omega), float(eta), float(chi)

    def V(self, c, l):
        om = self.om
        uc = np.log(c) if om == 1.0 else (c ** (1 - om) - 1) / (1 - om)
        return uc - self.chi * l ** (1 + 1 / self.eta) / (1 + 1 / self.eta)

    def V1(self, c, l):
        return c ** (-self.om)

    def V2(self, c, l):
        return -self.chi * l ** (1 / self.eta)

    def V11(self, c, l):
        return -self.om * c ** (-self.om - 1)

    def V12(self, c, l):
        return 0.0

    def V22(self, c, l):
        return -self.chi / self.eta * l ** (1 / self.eta - 1)

    def lstar(self, theta, rho):
        return 1.0

    def normalise(self, w, cL, l):
        """Set chi so that the first-order condition w V1 = chi l^(1/eta) holds at (w, cL, l)."""
        self.chi = w * cL ** (-self.om) / l ** (1 / self.eta)


class CobbDouglasLeisure:
    """V = [c (1-l)^phi]^(1-omega)/(1-omega) (omega != 1), or ln c + phi ln(1-l) (omega = 1).
    Concave iff omega >= phi/(1+phi) (for omega < 1 the exponents must sum to at most one)."""
    name = 'cobb-douglas'

    def __init__(self, omega, phi):
        self.om, self.phi = float(omega), float(phi)
        assert self.om >= self.phi / (1 + self.phi) - 1e-12, 'V not concave'

    def V(self, c, l):
        om, phi = self.om, self.phi
        if om == 1.0:
            return np.log(c) + phi * np.log(1 - l)
        return (c * (1 - l) ** phi) ** (1 - om) / (1 - om)

    def V1(self, c, l):
        om, phi = self.om, self.phi
        return c ** (-om) * (1 - l) ** (phi * (1 - om))

    def V2(self, c, l):
        om, phi = self.om, self.phi
        return -phi * c ** (1 - om) * (1 - l) ** (phi * (1 - om) - 1)

    def V11(self, c, l):
        om, phi = self.om, self.phi
        return -om * c ** (-om - 1) * (1 - l) ** (phi * (1 - om))

    def V12(self, c, l):
        om, phi = self.om, self.phi
        return -phi * (1 - om) * c ** (-om) * (1 - l) ** (phi * (1 - om) - 1)

    def V22(self, c, l):
        om, phi = self.om, self.phi
        return phi * (phi * (1 - om) - 1) * c ** (1 - om) * (1 - l) ** (phi * (1 - om) - 2)

    def lstar(self, theta, rho):
        return 1.0 / (1.0 + self.phi)

    def normalise(self, w, cL, l):
        pass


# ----------------------------------------------------------------------------------------------
# Production
# ----------------------------------------------------------------------------------------------
class CobbDouglas:
    """f(k, l) = k^theta l^(1-theta), with constant returns, so that the factor shares are theta and
    1 - theta whatever the tax."""

    def __init__(self, theta):
        self.th = float(theta)

    def f(self, k, l):
        return k ** self.th * l ** (1 - self.th)

    def f1(self, k, l):
        return self.th * k ** (self.th - 1) * l ** (1 - self.th)

    def f2(self, k, l):
        return (1 - self.th) * k ** self.th * l ** (-self.th)

    def f11(self, k, l):
        return self.th * (self.th - 1) * k ** (self.th - 2) * l ** (1 - self.th)

    def f12(self, k, l):
        return self.th * (1 - self.th) * k ** (self.th - 1) * l ** (-self.th)

    def f22(self, k, l):
        return -self.th * (1 - self.th) * k ** self.th * l ** (-self.th - 1)


# ----------------------------------------------------------------------------------------------
# The economy
# ----------------------------------------------------------------------------------------------
class Economy:
    """Parameters: rho (discount rate), pi (welfare weight on capitalists), u (capitalists'
    utility), V (workers' preferences), F (production), exog (labour fixed at its stationary
    level, the Kemp--Long--Shimomura case)."""

    def __init__(self, rho, pi, u, V, F, exog=False):
        self.rho, self.pi, self.u, self.V, self.F, self.exog = float(rho), float(pi), u, V, F, exog
        self._ss = None

    # --- stationary state -------------------------------------------------------------------
    def steady_state(self):
        """The stationary state of the canonical system, in closed form. The optimal tax is zero there,
        so the gross and net returns both equal the discount rate and capital follows from f_1 = rho;
        the costates then follow from the two stationary Euler equations. The workers' preference
        parameter chi is renormalised here so that labour is at the level the class declares, which is
        what makes the stationary state independent of the Frisch elasticity and of the welfare weight.
        Cached, and invalidated by setting _ss to None after changing a parameter."""
        if self._ss is not None:
            return self._ss
        rho, F, V, u = self.rho, self.F, self.V, self.u
        th = F.th
        l = V.lstar(th, rho)
        k = l * (th / rho) ** (1.0 / (1.0 - th))            # f_1(k, l) = rho
        c = rho * k
        y = F.f(k, l)
        cL = y - rho * k                                    # = (1 - theta) y, tau* = 0
        w = F.f2(k, l)
        V.normalise(w, cL, l)
        m = V.V1(cL, l)
        sig = u.sigma(c)
        g = self.pi * u.up(c) - m                           # redistribution gap
        mu = sig * g / (rho * (sig - 1.0))
        lam = m - mu * rho / sig
        self.lfix = l
        self._ss = dict(k=k, c=c, l=l, cL=cL, w=w, y=y, m=m, lam=lam, mu=mu, sig=sig, g=g,
                        x=np.array([k, c, lam, mu]))
        return self._ss

    # --- workers' labour supply l(k, rbar) ---------------------------------------------------
    def psi(self, l, k, rbar):
        """Residual of the workers' first-order condition V_2 + f_2 V_1 = 0, at labour l, capital k and
        net return rbar. Decreasing in l, so it brackets a unique labour supply."""
        cL = self.F.f(k, l) - rbar * k
        return self.V.V2(cL, l) + self.F.f2(k, l) * self.V.V1(cL, l)

    def labour(self, k, rbar):
        """Labour supply l(k, rbar): the root of psi. The lower end of the bracket is the labour at
        which workers' consumption vanishes; the upper end is a labour large enough to make psi
        negative, or the full time endowment when leisure is valued. Raises ValueError when no feasible
        labour supply exists, which happens at wild iterates of the boundary-value solver and is caught
        by the callers. With exog set, labour is frozen at its stationary level instead."""
        self.steady_state()
        if self.exog:
            return self.lfix
        th = self.F.th
        lo = (max(rbar, 0.0) * k ** (1 - th)) ** (1.0 / (1.0 - th)) * (1 + 1e-9) + 1e-12   # c_L > 0
        if self.V.name == 'separable':
            hi = max(2.0, 2 * lo)
            while self.psi(hi, k, rbar) > 0:
                hi *= 2.0
        else:
            hi = 1.0 - 1e-12
        if lo >= hi or self.psi(lo, k, rbar) < 0:
            raise ValueError('no feasible labour supply')
        return brentq(self.psi, lo, hi, args=(k, rbar), xtol=1e-15, rtol=1e-15, maxiter=500)

    def m(self, k, rbar):
        """Workers' marginal utility of consumption, with their optimal labour supply."""
        l = self.labour(k, rbar)
        return self.V.V1(self.F.f(k, l) - rbar * k, l)

    # --- government's first-order condition: rbar(x) --------------------------------------------
    def phi(self, rbar, k, c, lam, mu):
        """Residual of the government's first-order condition H_rbar = 0 at the state and costates
        given. Decreasing in rbar, because the workers' marginal utility rises with it."""
        return k * (lam - self.m(k, rbar)) + mu * c / self.u.sigma(c)

    def rbar_max(self, k):
        """Largest net return compatible with positive workers' consumption (bisection)."""
        lo, hi = self.rho, 4.0 * self.rho
        while True:
            try:
                self.labour(k, hi)
                lo, hi = hi, 2 * hi
            except ValueError:
                break
            if hi > 1e6:
                return hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            try:
                self.labour(k, mid)
                lo = mid
            except ValueError:
                hi = mid
        return lo

    def rbar(self, x):
        """The net return that solves the government's first-order condition H_rbar = 0. Since
        m(k, rbar) is increasing in rbar, phi is decreasing in rbar and the root is unique. If no
        interior root exists (only at wild iterates of the boundary-value solver) the nearest
        feasible endpoint is returned."""
        k, c, lam, mu = x
        rho = self.rho
        lo = rho * 0.5
        for _ in range(200):
            if self.phi(lo, k, c, lam, mu) > 0:
                break
            lo *= 0.5
        else:
            return lo
        hi = 1.5 * rho
        rmax = None
        for _ in range(200):
            try:
                if self.phi(hi, k, c, lam, mu) < 0:
                    break
            except ValueError:
                rmax = self.rbar_max(k) * (1 - 1e-9)
                try:
                    if self.phi(rmax, k, c, lam, mu) < 0:
                        hi = rmax
                        break
                except ValueError:
                    pass
                return rmax
            hi = lo + 1.5 * (hi - lo)
        return brentq(self.phi, lo, hi, args=(k, c, lam, mu), xtol=1e-15, rtol=1e-15, maxiter=500)

    # --- canonical system ---------------------------------------------------------------------
    def G(self, x, rbar=None):
        """The right-hand side of the canonical system at x = (k, c, lam, mu): capital accumulation,
        the capitalists' Euler equation, and the two costate equations. The net return is taken from
        the government's first-order condition unless one is supplied. This is the function integrated
        and collocated in rediscycles.dynamics."""
        k, c, lam, mu = x
        rho, u, pi = self.rho, self.u, self.pi
        if rbar is None:
            rbar = self.rbar(x)
        l = self.labour(k, rbar)
        m = self.V.V1(self.F.f(k, l) - rbar * k, l)
        f1 = self.F.f1(k, l)
        s, ds = u.sigma(c), u.dsigma(c)
        kdot = rbar * k - c
        cdot = (rbar - rho) * c / s
        ldot = lam * (rho - rbar) - m * (f1 - rbar)
        mdot = rho * mu + lam - pi * u.up(c) - mu * (rbar - rho) / s + mu * c * (rbar - rho) * ds / s ** 2
        return np.array([kdot, cdot, ldot, mdot])

    def tau(self, x, rbar=None):
        """The capital income tax rate implied by the state x: one minus the ratio of the net to the
        gross return. This is the quantity plotted in Figures 5, 6 and 7."""
        k = x[0]
        if rbar is None:
            rbar = self.rbar(x)
        l = self.labour(k, rbar)
        return 1.0 - rbar / self.F.f1(k, l)

    def jacobian_numeric(self, x=None, h=1e-4):
        """Central differences with one Richardson extrapolation."""
        if x is None:
            x = self.steady_state()['x']
        x = np.asarray(x, float)
        n = len(x)
        J = np.zeros((n, n))
        for i in range(n):
            hi = h * max(1.0, abs(x[i]))
            for step, wgt in ((hi, -1.0 / 3.0), (hi / 2, 4.0 / 3.0)):
                e = np.zeros(n)
                e[i] = step
                J[:, i] += wgt * (self.G(x + e) - self.G(x - e)) / (2 * step)
        return J

    # --- closed-form stationary-state objects and Jacobian -----------------------------------------
    def statistics(self):
        """The stationary-state derivatives that enter the Jacobian."""
        ss = self.steady_state()
        k, l, cL, m, lam, mu, sig = ss['k'], ss['l'], ss['cL'], ss['m'], ss['lam'], ss['mu'], ss['sig']
        F, V = self.F, self.V
        f1, f2, f11, f12, f22 = F.f1(k, l), F.f2(k, l), F.f11(k, l), F.f12(k, l), F.f22(k, l)
        V1, V11, V12, V22 = V.V1(cL, l), V.V11(cL, l), V.V12(cL, l), V.V22(cL, l)
        Om = V12 + f2 * V11                                  # income effect on the labour condition
        psil = V22 + 2 * f2 * V12 + f2 ** 2 * V11 + f22 * V1  # second-order condition (< 0)
        if self.exog:
            lk, lr = 0.0, 0.0
        else:
            lk = -f12 * V1 / psil
            lr = k * Om / psil
        Delta = -k * V11 + Om * lr                           # dm/drbar > 0
        mk = Om * lk
        Fk = f11 + f12 * lk                                  # d f_1/dk along the labour response
        Fr = f12 * lr                                        # d f_1/drbar
        A = m - lam - m * Fr
        B = m - lam + k * mk
        eps = self.u.eps_at(ss['c'])          # constant for Isoelastic and CARA, not for Subsistence
        return dict(k=k, l=l, cL=cL, m=m, lam=lam, mu=mu, sig=sig, f1=f1, f2=f2, f11=f11, f12=f12,
                    f22=f22, V1=V1, V11=V11, V12=V12, V22=V22, Om=Om, psil=psil, lk=lk, lr=lr,
                    Delta=Delta, mk=mk, Fk=Fk, Fr=Fr, A=A, B=B, eps=eps,
                    rbar_grad=np.array([-B / (k * Delta), (1 - eps) * mu / (sig * k * Delta), 1 / Delta,
                                        self.rho / (sig * Delta)]),
                    elr=self.rho * lr / l, elk=k * lk / l)

    def jacobian(self):
        s = self.statistics()
        rho = self.rho
        k, m, mu, sig, Delta, Fk, A = s['k'], s['m'], s['mu'], s['sig'], s['Delta'], s['Fk'], s['A']
        e = 1.0 - s['eps']
        a = A / Delta
        b = mu / (sig * Delta)
        upp = self.u.upp(self.steady_state()['c'])
        J = np.array([
            [rho - a, -1 + e * b, k / Delta, rho * k / (sig * Delta)],
            [-rho * a / sig, rho * e * b / sig, rho * k / (sig * Delta), rho ** 2 * k / (sig ** 2 * Delta)],
            [-m * Fk - A ** 2 / (k * Delta), e * A * b / k, a, rho * a / sig],
            [e * A * b / k, -self.pi * upp - e ** 2 * mu * b / (sig * k), 1 - e * b, rho - rho * e * b / sig]])
        return J

    def dockner(self):
        """K = M2 - rho^2 and det J in closed form."""
        s = self.statistics()
        rho = self.rho
        k, m, sig, Delta, Fk, Fr, eps = s['k'], s['m'], s['sig'], s['Delta'], s['Fk'], s['Fr'], s['eps']
        ss = self.steady_state()
        ratio = self.pi * self.u.up(ss['c']) / m                 # pi u'(c*)/m*
        scale = m * k / Delta
        detJ = scale * Fk * rho ** 2 * (sig - 1) / sig ** 2
        bracket = Fk - (rho / (sig * k)) * (1 + (sig - 2) * Fr + eps * (ratio - 1) / (sig - 1))
        K = scale * bracket
        return dict(K=K, detJ=detJ, scale=scale, bracket=bracket, Fk=Fk, Fr=Fr, Delta=Delta, m=m, k=k,
                    ratio=ratio)


def principal_minors_sum(J):
    """Sum of the 2x2 principal minors."""
    n = J.shape[0]
    M2 = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            M2 += J[i, i] * J[j, j] - J[i, j] * J[j, i]
    return M2


def classify(K, detJ, rho):
    """Dockner and Feichtinger (1991), Lemma 2, in levels rather than in units of rho: returns the
    region as a phrase. Nothing calls it; region and cls_name in rediscycles.analysis and scripts/run_all.py do
    the same job in dimensionless form, and this is the readable statement of the same lemma."""
    h = detJ - (K / 2) ** 2 - rho ** 2 * K / 2
    if detJ < 0:
        return 'one-dimensional stable manifold'
    if K < 0 and detJ <= (K / 2) ** 2:
        return 'saddle, real roots'
    if detJ > (K / 2) ** 2 and h > 0:
        return 'saddle, complex roots'
    if detJ > (K / 2) ** 2 and abs(h) < 1e-12:
        return 'Hopf (two pure imaginary roots)'
    return 'completely unstable'


def roots_dockner(K, detJ, rho):
    """The four roots from K and det J (Dockner and Feichtinger 1991, Lemma 1)."""
    inner = np.sqrt(complex(K ** 2 - 4 * detJ))
    out = []
    for s1 in (+1, -1):
        for s2 in (+1, -1):
            out.append(rho / 2 + s1 * np.sqrt(complex((rho / 2) ** 2 - K / 2 + s2 * inner / 2)))
    return np.array(out)


def make_economy(rho=0.04, theta=0.3, sigma=0.5, pi=1.0, worker='separable', omega=1.0, eta=1.0, phi=2.0,
                 exog=False, cara_gamma=None, ratio=None, cara=False, subs_share=None):
    """If ratio is given, pi is set so that pi u'(c*)/m* = ratio. If cara is True, the capitalists
    have CARA utility with gamma set so that sigma(c*) = sigma. If subs_share is given, they have
    subsistence utility with cbar = subs_share c* and the isoelastic limit s0 set so that
    sigma(c*) = sigma; the stationary state does not depend on the capitalists' preferences, so c*
    is read off an isoelastic economy with the same workers and technology."""
    if worker == 'separable':
        V = Separable(omega, eta)
    else:
        V = CobbDouglasLeisure(omega, phi)
    F = CobbDouglas(theta)
    if cara_gamma is not None:
        u = CARA(cara_gamma)
    elif cara:
        tmp = Economy(rho, 1.0, Isoelastic(sigma), V, F, exog=exog)
        u = CARA(sigma / tmp.steady_state()['c'])
    elif subs_share is not None:
        tmp = Economy(rho, 1.0, Isoelastic(sigma), V, F, exog=exog)
        cs = tmp.steady_state()['c']
        u = Subsistence(sigma * (1.0 - subs_share), subs_share * cs)
    else:
        u = Isoelastic(sigma)
    econ = Economy(rho, pi, u, V, F, exog=exog)
    if ratio is not None:
        ss = econ.steady_state()
        econ.pi = ratio * ss['m'] / u.up(ss['c'])
        econ._ss = None
    return econ
