"""Dimensionless Dockner--Feichtinger quantities in closed form for the two examples.

With Cobb--Douglas production and the preferences of the two examples, kappa = K/rho^2 and
d = det J/rho^4 depend only on (theta, sigma, omega, eta) [example (i)] or (theta, sigma, omega, phi)
[example (ii)], on eps = c sigma'(c)/sigma(c) at the stationary state and, when eps > 0, on the ratio
pi u'(c*)/m*. The discount rate sets the time scale only and the welfare weight pi drops out when
eps = 0. These formulas are checked against rediscycles.model (finite differences) in tests/test_analysis.py.

They are what Tables 1 to 3 and Figures 1 to 4 are built from: scripts/run_all.py sweeps the
parameters through these functions rather than through the full model, which is far slower and gives the
same answers to nine digits.
"""
import numpy as np


def stats_separable(theta, omega, eta):
    """Example (i): V = u(c) - chi l^(1+1/eta)/(1+1/eta), l* = 1. Returns the dimensionless
    statistics: scale*rho/k (the common factor), k F_k/rho, F_r, and the labour elasticities."""
    th, om = theta, omega
    inv = 1.0 / eta
    S = inv + om + th
    pref = ((1 - th) / (th * om)) * S / (inv + th)    # (m k/Delta)(rho/k)/rho^2 = (c_L/(omega rho k)) S/(1/eta+theta)
    kFk = -(1 - th) * (inv + om) / S                  # k F_k / rho
    Fr = om * th / S
    elr = om * th / ((1 - th) * S)                    # rho l_r / l
    elk = th / S                                      # k l_k / l
    return dict(pref=pref, kFk=kFk, Fr=Fr, elr=elr, elk=elk, Delta_ratio=(inv + th) / S)


def stats_cd(theta, omega, phi):
    """Example (ii): V = [c (1-l)^phi]^(1-omega)/(1-omega), l* = 1/(1+phi)."""
    th, om = theta, omega
    Q = 1 + phi + th * phi
    pref = ((1 - th) / th) * Q / (om * Q - phi)
    Fr = th * phi / Q
    kFk = -(1 - th) * (1 + phi) / Q
    elr = Fr / (1 - th)
    elk = Fr
    return dict(pref=pref, kFk=kFk, Fr=Fr, elr=elr, elk=elk, Delta_ratio=1 - phi / (om * Q))


def stats_exogenous(theta, omega):
    """Labour fixed: F_r = 0, F_k = f_11, Delta = -k V_11 (example (i) with eta -> 0)."""
    th, om = theta, omega
    return dict(pref=(1 - th) / (th * om), kFk=-(1 - th), Fr=0.0, elr=0.0, elk=0.0, Delta_ratio=1.0)


def kappa_d(st, sigma, eps=0.0, ratio=1.0):
    """kappa = K/rho^2 and d = det J/rho^4 from the dimensionless statistics returned by one of the
    stats_ functions above. sigma is the capitalists' elasticity of marginal utility at the stationary
    state. eps = c sigma'(c)/sigma(c) there: zero for isoelastic capitalists, one for exponential ones,
    in which case the welfare weight enters through ratio = pi u'(c*)/m*."""
    s = sigma
    d = st['pref'] * (-st['kFk']) * (1 - s) / s ** 2
    bracket = st['kFk'] - (1 / s) * (1 + (s - 2) * st['Fr'] + eps * (ratio - 1) / (s - 1))
    kappa = st['pref'] * bracket
    return kappa, d


def kappa_hopf(d):
    """kappa_H = sqrt(1 + 4 d) - 1, the value of K/rho^2 on the Hopf curve at det J/rho^4 = d > 0.

    The Hopf condition h = 0 reads kappa^2 + 2 kappa - 4 d = 0 in these units, whose two roots are
    -1 +- sqrt(1 + 4 d); only the upper one carries kappa > 0 and is a bifurcation. With d > 0, which
    holds iff sigma(c*) < 1, the stationary state is completely unstable iff kappa > kappa_H and a
    saddle iff kappa < kappa_H (Proposition on the frontier in the paper, case (i), whose three cases
    use only that d > 0 and so hold for any eps)."""
    return np.sqrt(1 + 4 * d) - 1


def fr_hopf(st, sigma, eps=0.0, ratio=1.0):
    """The critical cross-elasticity F_r at which the economy crosses the Hopf frontier.

    kappa is affine and strictly increasing in F_r with slope pref (2 - sigma)/sigma, and d does not
    depend on F_r at all, so solving kappa = kappa_H(d) for F_r gives the frontier in that one
    statistic.  st supplies the OTHER statistics; st['Fr'] is ignored, since it is what is solved for.

        F_r^H = [1 - eps (R-1)/(1-sigma) + sigma |k F_k|/rho + sigma kappa_H/pref] / (2 - sigma).

    Requires sigma < 1 (so that d > 0) and sigma < 2 (so that the slope is positive). The economy is
    completely unstable iff F_r > F_r^H: the set of cross-elasticities that produce a cycle is an
    interval unbounded above, so the labour margin can move the economy toward the frontier and never
    away from it."""
    s = sigma
    d = st['pref'] * (-st['kFk']) * (1 - s) / s ** 2
    return (1 - eps * (ratio - 1) / (1 - s) - s * st['kFk'] + s * kappa_hopf(d) / st['pref']) / (2 - s)


def period_hopf(d):
    """The period of the oscillation at a Hopf point, in units of 1/rho.

    At a Hopf point the critical pair is +- i sqrt(K/2), so the period is 2 pi/sqrt(K/2); since
    kappa = K/rho^2 equals kappa_H(d) there, the period depends on the determinant alone and not on
    the preferences of capitalists or on the welfare weight, except through d."""
    return 2 * np.pi / np.sqrt(kappa_hopf(d) / 2)


def hopf_margin(kappa, d):
    """h = d - (kappa/2)^2 - kappa/2 in units of rho: h = 0 on the Hopf curve, h < 0 and
    d > (kappa/2)^2 in the completely unstable region."""
    return d - kappa ** 2 / 4 - kappa / 2


def region(kappa, d):
    """Which of Dockner and Feichtinger's (1991, Lemma 2) regions the stationary state falls in, from
    kappa and d alone. Returns their numbering as a short code: 'i' saddle with real roots, 'ii' saddle
    with complex roots, 'iv' completely unstable, 'v' one-dimensional stable manifold. Region 'iii' is
    the boundary case and is never returned, since it has measure zero. cls_name in
    scripts/run_all.py turns these codes into the words printed in Tables 1 and 3."""
    if d < 0:
        return 'v'                      # one-dimensional stable manifold
    if kappa < 0 and d <= kappa ** 2 / 4:
        return 'i'                      # saddle, real roots
    if d > kappa ** 2 / 4 and hopf_margin(kappa, d) > 0:
        return 'ii'                     # saddle, complex roots
    return 'iv'                         # completely unstable (two pure imaginary roots on the boundary)


def roots(kappa, d):
    """The four roots divided by rho."""
    inner = np.sqrt(complex(kappa ** 2 - 4 * d))
    out = []
    for s1 in (+1, -1):
        for s2 in (+1, -1):
            out.append(0.5 + s1 * np.sqrt(complex(0.25 - kappa / 2 + s2 * inner / 2)))
    return np.array(out)


def stable_pair(kappa, d):
    """The two roots with negative real part (divided by rho), or None."""
    r = roots(kappa, d)
    st = r[r.real < -1e-12]
    return st if len(st) == 2 else None


def complex_condition_exogenous(theta, sigma, omega):
    """Exogenous labour, isoelastic capitalists: roots complex iff 4 theta omega (1-sigma) > (1+sigma(1-theta))^2."""
    return 4 * theta * omega * (1 - sigma) - (1 + sigma * (1 - theta)) ** 2


def ratio_hopf(st, sigma):
    """The critical welfare ratio R_H = pi u'(c*)/m* for exponential capitalists (eps = 1) at the
    dimensionless statistics st and sigma = sigma(c*) < 1: the stationary state is completely
    unstable if and only if the ratio exceeds R_H, and the roots include a pure imaginary pair on
    R = R_H. Closed form (Proposition on the Hopf frontier in the paper): on the Hopf curve
    kappa_H = sqrt(1 + 4 d) - 1, and kappa is affine in the ratio, so R_H follows by inversion."""
    s = sigma
    d = st['pref'] * (-st['kFk']) * (1 - s) / s ** 2
    kappa_H = np.sqrt(1 + 4 * d) - 1
    return 1 + (1 - s) * (1 - (2 - s) * st['Fr'] - s * st['kFk'] + s * kappa_H / st['pref'])
