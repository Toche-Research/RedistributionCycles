"""Numbers for Proposition prop:floor (isoelastic capitalists need a capital share above one half) and for the
example next to it (capitalists with a subsistence level, capital share 0.3).

Computes:
  1. the critical bias pi u'(c*)/m* below which the stationary state is completely unstable, for capitalists
     with a subsistence level of one half of stationary consumption and sigma(c*) = 0.75, in the separable
     specification (example (i)) with theta = 0.3 and omega = 1, with fixed hours and with perfectly elastic
     hours (rediscycles.analysis.ratio_hopf, the closed form of Proposition prop:cross); and the ratio of the
     marginal values of the two classes, its reciprocal;
  2. a check of the closed forms of the proof of Proposition prop:floor(iii) for CES production against the
     stationary-state statistics of rediscycles.model (Economy.dockner), in random economies;
  3. a check of part (iii) on random economies with capital share at most one half, and of its sharpness on
     random economies with capital share just above one half.

Reads nothing. Writes code/out/macros/macros_floor.tex, which the paper inputs, and prints the checks.
"""
import os
import sys
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from rediscycles import analysis as A
from rediscycles import model as M

OUT = os.path.join(HERE, '..', 'out', 'macros', 'macros_floor.tex')
THETA, OMEGA, SIG, SHARE = 0.3, 1.0, 0.75, 0.5


def critical_ratio(eta):
    """pi u'(c*)/m* at the Hopf point: R_H = 1 + Z/eps, with Z = R_H(eps = 1) - 1 and eps = -b/(1-b)."""
    st = A.stats_exogenous(THETA, OMEGA) if eta == 0 else A.stats_separable(THETA, OMEGA, eta)
    eps = -SHARE / (1 - SHARE)
    return 1 + (A.ratio_hopf(st, SIG) - 1) / eps


# --- the closed forms of the proof of part (iii) ------------------------------------------------------------
def ces_kappa_delta(theta, s, omega, eta, sigma):
    """K/rho^2 and det J/rho^4 for isoelastic capitalists, CES production with elasticity of substitution s and
    capital share theta at the stationary state, and the separable specification of workers' preferences."""
    x, a, B = 1.0 / eta, theta / s, (1 - theta) / theta
    c = (2 - sigma) / sigma
    u, v = a / (x + a), (x + omega) / omega
    kappa = B * (c * u - B * u * v - (v / (x + a) + u / omega) / sigma)
    delta = B ** 2 * (c ** 2 - 1) * u * v / 4
    return kappa, delta


class CES:
    """f(k, l) = Y0 [theta (k/k*)^psi + (1 - theta) l^psi]^(1/psi), psi = (s - 1)/s, normalized so that at
    (k*, 1) the marginal product of capital is rho and the capital share is theta."""
    def __init__(self, theta, s, rho):
        self.th, self.s, self.psi = theta, s, (s - 1) / s
        self.ks = (theta / rho) ** (1 / (1 - theta))
        self.Y0 = self.ks ** theta

    def f(self, k, l):
        p = self.psi
        return self.Y0 * (self.th * (k / self.ks) ** p + (1 - self.th) * l ** p) ** (1 / p)

    def f1(self, k, l):
        p = self.psi
        return self.Y0 ** p * self.f(k, l) ** (1 - p) * self.th * (k / self.ks) ** (p - 1) / self.ks

    def f2(self, k, l):
        p = self.psi
        return self.Y0 ** p * self.f(k, l) ** (1 - p) * (1 - self.th) * l ** (p - 1)

    def f12(self, k, l):
        return self.f1(k, l) * self.f2(k, l) / (self.s * self.f(k, l))

    def f11(self, k, l):
        return -self.f12(k, l) * l / k

    def f22(self, k, l):
        return -self.f12(k, l) * k / l


class CESEconomy(M.Economy):
    """The paper's economy with CES production: the stationary state is at (k*, 1) by the normalization."""
    def steady_state(self):
        if self._ss is not None:
            return self._ss
        F, rho, l = self.F, self.rho, 1.0
        k = F.ks
        c, y = rho * k, F.f(k, l)
        cL, w = y - rho * k, F.f2(k, l)
        self.V.normalise(w, cL, l)
        m = self.V.V1(cL, l)
        sig = self.u.sigma(c)
        g = self.pi * self.u.up(c) - m
        mu = sig * g / (rho * (sig - 1))
        self.lfix = l
        self._ss = dict(k=k, c=c, l=l, cL=cL, w=w, y=y, m=m, lam=m - mu * rho / sig, mu=mu, sig=sig, g=g,
                        x=np.array([k, c, m - mu * rho / sig, mu]))
        return self._ss


def completely_unstable(kappa, delta):
    return (delta > 0) & (kappa > np.sqrt(1 + 4 * delta) - 1)


def main():
    rng = np.random.default_rng(20261126)
    r0, rinf = critical_ratio(0), critical_ratio(np.inf)

    # 2. closed forms against the model's stationary-state statistics
    worst = 0.0
    for _ in range(500):
        th, s = rng.uniform(0.1, 0.8), np.exp(rng.uniform(-2.5, 1.5))
        if abs(s - 1) < 1e-3:
            continue
        om, eta, sig = np.exp(rng.uniform(-1, 3)), np.exp(rng.uniform(-2, 4)), rng.uniform(0.05, 0.95)
        e = CESEconomy(0.04, np.exp(rng.uniform(-1, 1)), M.Isoelastic(sig), M.Separable(om, eta), CES(th, s, 0.04))
        D = e.dockner()
        kap, dl = ces_kappa_delta(th, s, om, eta, sig)
        worst = max(worst, abs(D['K'] / 0.04 ** 2 - kap) / (1 + abs(kap)), abs(D['detJ'] / 0.04 ** 4 - dl) / (1 + abs(dl)))

    # 3. part (iii) and its sharpness on random economies
    N = 2_000_000
    def draws(theta):
        s = np.exp(rng.uniform(-9, 2, N)); om = np.exp(rng.uniform(-4, 14, N))
        eta = np.exp(rng.uniform(-6, 16, N)); sig = rng.uniform(1e-4, 0.9999, N)
        return completely_unstable(*ces_kappa_delta(theta, s, om, eta, sig)).sum()
    n_half = sum(draws(th) for th in (0.3, 0.45, 0.5))
    n_above = draws(0.51)

    with open(OUT, 'w') as fh:
        fh.write('% generated by code/scripts/iso_floor.py; do not edit\n')
        fh.write('\\newcommand{\\floorSubsRexog}{%.3f}%% critical bias, fixed hours\n' % r0)
        fh.write('\\newcommand{\\floorSubsRinf}{%.3f}%% critical bias, perfectly elastic hours\n' % rinf)
        fh.write('\\newcommand{\\floorSubsWexog}{%.2f}%% workers valued this many times capitalists, fixed hours\n' % (1 / r0))
        fh.write('\\newcommand{\\floorSubsWinf}{%.2f}%% the same, perfectly elastic hours\n' % (1 / rinf))
    print(f'critical bias {r0:.4f} (fixed hours), {rinf:.4f} (perfectly elastic hours)')
    print(f'closed forms of part (iii) against the model: largest relative difference {worst:.1e}')
    print(f'part (iii): {3 * N} random economies with capital share 0.3, 0.45, 0.5: {n_half} completely unstable')
    print(f'sharpness: {N} random economies with capital share 0.51: {n_above} completely unstable')


if __name__ == '__main__':
    main()
