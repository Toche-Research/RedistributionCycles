"""The dimensionless closed forms of rc.analysis against the full model in rc.model.

A verification script. It produces no number, table or figure of the paper: it exists to show that the
closed forms the paper is built on agree with the model they are derived from, at parameter values drawn
at random from wide ranges, and that the stationary comparative statics quoted in the text are right.

    python3 tests/test_analysis.py

Each test draws its own parameters from a fixed seed, so the comparisons are reproducible. The
tolerances are tight where both sides are analytic and looser where eigenvalues of a non-normal matrix
are involved, as noted at each assertion.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from rediscycles.model import make_economy, Economy, CARA, Separable, CobbDouglas, principal_minors_sum
from rediscycles.analysis import (stats_separable, stats_cd, stats_exogenous, kappa_d, roots,
                                  complex_condition_exogenous, kappa_hopf, fr_hopf, period_hopf,
                                  hopf_margin, region, ratio_hopf)


def test_separable():
    """Example (i), separable preferences: kappa, d, the two factor-return responses, the two labour
    elasticities and the ratio defining Delta, each against the model; the four roots against the
    characteristic polynomial; the identity c_3 = rho K among the coefficients of that polynomial; the
    same checks with labour frozen; and the closed-form condition for complex roots in that case."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        rho, th, sig, om, eta = rng.uniform(0.01, 0.1), rng.uniform(0.1, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.3, 5), rng.uniform(0.1, 10)
        e = make_economy(rho, th, sig, rng.uniform(0.1, 5), 'separable', omega=om, eta=eta)
        d = e.dockner(); s = e.statistics()
        st = stats_separable(th, om, eta)
        kap, dd = kappa_d(st, sig)
        assert abs(kap - d['K'] / rho ** 2) < 1e-9 * max(1, abs(kap)), (kap, d['K'] / rho ** 2)
        assert abs(dd - d['detJ'] / rho ** 4) < 1e-9 * max(1, abs(dd))
        assert abs(st['Fr'] - s['Fr']) < 1e-12 and abs(st['kFk'] - s['k'] * s['Fk'] / rho) < 1e-12
        assert abs(st['elr'] - s['elr']) < 1e-12 and abs(st['elk'] - s['elk']) < 1e-12
        assert abs(st['Delta_ratio'] - s['Delta'] / (-s['k'] * s['V11'])) < 1e-12
        J = e.jacobian()
        ev = np.sort_complex(np.linalg.eigvals(J) / rho)
        # numpy's eigenvalues of this non-normal matrix are accurate to about 1e-4 only near
        # double roots; the characteristic polynomial is checked exactly instead
        if np.max(np.abs(J)) / rho < 1e3:    # otherwise numpy's eigenvalues are not reliable
            assert np.max(np.abs(ev - np.sort_complex(roots(kap, dd)))) < 1e-3 * max(1, np.max(np.abs(ev))), (ev, roots(kap, dd))
        M2 = principal_minors_sum(J)
        minors3 = [np.linalg.det(np.delete(np.delete(J, i, 0), i, 1)) for i in range(4)]
        M3 = sum(minors3)
        if np.max(np.abs(J)) < 1e9:         # beyond that the minors cancel catastrophically in floating point
            assert abs(M3 - rho * (M2 - rho ** 2)) < 1e-8 * max(1, sum(abs(x) for x in minors3))     # c_3 = rho K
        # exogenous
        e.exog = True; e._ss = None
        d0 = e.dockner()
        kap0, dd0 = kappa_d(stats_exogenous(th, om), sig)
        assert abs(kap0 - d0['K'] / rho ** 2) < 1e-9 * max(1, abs(kap0)) and abs(dd0 - d0['detJ'] / rho ** 4) < 1e-9 * max(1, abs(dd0))
        # complex-root condition with exogenous labour
        J0 = e.jacobian(); ev0 = np.linalg.eigvals(J0)
        is_complex = np.max(np.abs(ev0.imag)) > 1e-9 * rho
        assert is_complex == (complex_condition_exogenous(th, sig, om) > 0), (th, sig, om, ev0)


def test_cd():
    """Example (ii), Cobb--Douglas in consumption and leisure: the same comparisons, plus the claim
    that kappa is negative throughout this example when capitalists are isoelastic, so that the
    stationary state is always a saddle there."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        rho, th, sig, phi = rng.uniform(0.01, 0.1), rng.uniform(0.1, 0.95), rng.uniform(0.05, 0.95), rng.uniform(0.2, 5)
        om = rng.uniform(max(0.3, phi / (1 + phi)), 5)
        e = make_economy(rho, th, sig, rng.uniform(0.1, 5), 'cd', omega=om, phi=phi)
        d = e.dockner(); s = e.statistics()
        st = stats_cd(th, om, phi)
        kap, dd = kappa_d(st, sig)
        assert abs(kap - d['K'] / rho ** 2) < 1e-9 * max(1, abs(kap)), (kap, d['K'] / rho ** 2)
        assert abs(dd - d['detJ'] / rho ** 4) < 1e-9 * max(1, abs(dd))
        assert abs(st['Fr'] - s['Fr']) < 1e-12 and abs(st['kFk'] - s['k'] * s['Fk'] / rho) < 1e-12
        assert abs(st['Delta_ratio'] - s['Delta'] / (-s['k'] * s['V11'])) < 1e-12
        # K < 0 always in example (ii) with isoelastic capitalists
        assert kap < 0


def test_cara_ratio():
    """CARA capitalists: eps = 1 and the ratio pi u'/m enters."""
    rng = np.random.default_rng(5)
    for _ in range(10):
        rho, th, sig, om, eta, ratio = rng.uniform(0.01, 0.1), rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.9), rng.uniform(0.5, 3), rng.uniform(0.2, 5), rng.uniform(0.5, 3)
        tmp = make_economy(rho, th, 0.5, 1.0, 'separable', omega=om, eta=eta); ss = tmp.steady_state()
        u = CARA(sig / ss['c']); pi = ratio * ss['m'] / u.up(ss['c'])
        e = Economy(rho, pi, u, Separable(om, eta), CobbDouglas(th))
        d = e.dockner()
        kap, dd = kappa_d(stats_separable(th, om, eta), sig, eps=1.0, ratio=ratio)
        assert abs(kap - d['K'] / rho ** 2) < 1e-9 * max(1, abs(kap)) and abs(dd - d['detJ'] / rho ** 4) < 1e-9 * max(1, abs(dd))
        Jc = e.jacobian(); err = np.inf
        for h in (1e-5, 1e-6, 1e-7):
            try:
                err = min(err, np.max(np.abs(e.jacobian_numeric(h=h) - Jc)) / max(1, np.max(np.abs(Jc))))
            except ValueError:
                pass
        assert err < 1e-6, err



def test_fr_hopf():
    """The critical cross-elasticity: that h vanishes there with K > 0, that complete instability is
    exactly the half-line above it, that it agrees with the critical welfare ratio where both are
    defined, and that the period at a Hopf point is the closed form in the determinant alone."""
    rng = np.random.default_rng(11)
    tested = 0
    for _ in range(200):
        th, sig = rng.uniform(0.1, 0.95), rng.uniform(0.05, 0.95)
        om, eta = rng.uniform(0.3, 5), rng.uniform(0.1, 10)
        eps = rng.choice([0.0, 1.0, -0.5, 2.0])
        ratio = 1.0 if eps == 0.0 else rng.uniform(0.2, 3.0)
        st = stats_separable(th, om, eta)
        frH = fr_hopf(st, sig, eps=eps, ratio=ratio)
        s2 = dict(st); s2['Fr'] = frH
        kap, d = kappa_d(s2, sig, eps=eps, ratio=ratio)
        # on the frontier: h = 0 and K > 0
        assert abs(hopf_margin(kap, d)) < 1e-10 * max(1.0, abs(d)), (hopf_margin(kap, d), kap, d)
        assert kap > 0, kap
        assert abs(kap - kappa_hopf(d)) < 1e-12 * max(1.0, kap)
        # complete instability is the half-line F_r > F_r^H, and nothing below it
        for dlt, want in ((+1e-6, True), (-1e-6, False)):
            s3 = dict(st); s3['Fr'] = frH + dlt
            k3, d3 = kappa_d(s3, sig, eps=eps, ratio=ratio)
            assert (region(k3, d3) == 'iv') == want, (dlt, region(k3, d3), frH)
        # the period at the Hopf point, against the roots
        r = roots(kap, d)
        im = np.max(np.abs(r.imag))
        assert np.min(np.abs(r.real)) < 1e-9 * max(1.0, im)                 # a pure imaginary pair
        assert abs(period_hopf(d) - 2 * np.pi / im) < 1e-8 * period_hopf(d), (period_hopf(d), 2 * np.pi / im)
        tested += 1
    assert tested == 200
    # agreement with the critical welfare ratio of the exponential case: at R = R_H the economy sits
    # on the frontier, so the critical cross-elasticity must be the one the economy actually has
    rng = np.random.default_rng(12)
    for _ in range(50):
        th, sig = rng.uniform(0.1, 0.95), rng.uniform(0.05, 0.95)
        om, eta = rng.uniform(0.3, 5), rng.uniform(0.1, 10)
        st = stats_separable(th, om, eta)
        R = ratio_hopf(st, sig)
        assert abs(fr_hopf(st, sig, eps=1.0, ratio=R) - st['Fr']) < 1e-9 * max(1.0, st['Fr']), (R, th, om, eta, sig)


def test_fr_hopf_model():
    """A Hopf point located by the critical cross-elasticity, checked on the full model: at the
    Frisch elasticity whose F_r equals F_r^H, the Jacobian of the canonical system has a pair of
    pure imaginary eigenvalues. The welfare ratio is set to the critical one so that the economy
    sits exactly on the frontier at a Frisch elasticity chosen in advance."""
    from scipy.optimize import brentq
    rho = 0.04
    for th, sig, om, eta in [(0.3, 0.5, 2.0, 1.0), (0.4, 0.75, 1.0, 0.5), (0.55, 0.3, 3.0, 2.0)]:
        st = stats_separable(th, om, eta)
        R = ratio_hopf(st, sig)
        assert abs(fr_hopf(st, sig, eps=1.0, ratio=R) - st['Fr']) < 1e-10
        tmp = make_economy(rho, th, 0.5, 1.0, 'separable', omega=om, eta=eta); ss = tmp.steady_state()
        u = CARA(sig / ss['c']); pi = R * ss['m'] / u.up(ss['c'])
        e = Economy(rho, pi, u, Separable(om, eta), CobbDouglas(th))
        ev = np.linalg.eigvals(e.jacobian())
        k = np.argsort(np.abs(ev.real))
        assert abs(ev[k[0]].real) < 1e-7 * rho and abs(ev[k[1]].real) < 1e-7 * rho, ev
        assert np.max(np.abs(ev.imag)) > 1e-3 * rho, ev
        # the period from the determinant alone matches the imaginary part of that pair
        d = e.dockner()['detJ'] / rho ** 4
        assert abs(period_hopf(d) / rho - 2 * np.pi / abs(ev[k[0]].imag)) < 1e-5 * period_hopf(d) / rho


def steady_state_with_tax(econ, tau):
    """Stationary state of the economy under a permanent tax tau (not optimal): (1-tau) f_1 = rho
    and the workers' first-order condition. Returns (k, l, cL)."""
    from scipy.optimize import brentq
    rho, F, V = econ.rho, econ.F, econ.V
    th = F.th
    kappa = ((1 - tau) * th / rho) ** (1.0 / (1.0 - th))        # k/l

    def g(l):
        k = kappa * l
        cL = F.f(k, l) - (1 - tau) * F.f1(k, l) * k
        return V.V2(cL, l) + F.f2(k, l) * V.V1(cL, l)
    hi = 0.999999 if V.name == 'cobb-douglas' else 20.0
    l = brentq(g, 1e-6, hi, xtol=1e-14)
    k = kappa * l
    return k, l, F.f(k, l) - (1 - tau) * F.f1(k, l) * k


def test_steady_state_tax():
    """The stationary comparative statics quoted in the paper, against the model solved under a
    permanent tax. Example (ii): labour is l(tau) = (1-theta)/[(1-theta)(1+phi) + phi theta tau]
    exactly. Example (i): the elasticity of labour to the tax at a zero tax is
    -theta/((1-theta)(1/eta+omega)), and workers' consumption falls at first order only through
    labour."""
    for th, phi, om in [(0.3, 2.0, 1.0), (0.4, 1.0, 2.0), (0.6, 0.5, 0.6)]:
        e = make_economy(0.04, th, 0.5, 1.0, 'cd', omega=om, phi=phi)
        e.steady_state()
        for tau in [0.0, 0.1, 0.25, 0.5]:
            k, l, cL = steady_state_with_tax(e, tau)
            assert abs(l - (1 - th) / ((1 - th) * (1 + phi) + phi * th * tau)) < 1e-10, (l, tau)
    for th, om, eta in [(0.3, 1.0, 1.0), (0.4, 2.0, 0.5), (0.6, 3.0, 4.0)]:
        e = make_economy(0.04, th, 0.5, 1.0, 'separable', omega=om, eta=eta)
        e.steady_state()
        h = 1e-5
        kp, lp, cp = steady_state_with_tax(e, h); km, lm, cm = steady_state_with_tax(e, -h)
        dlnl = (np.log(lp) - np.log(lm)) / (2 * h)
        assert abs(dlnl + th / ((1 - th) * (1 / eta + om))) < 1e-6, (dlnl, -th / ((1 - th) * (1 / eta + om)))
        # d cL/d tau at tau = 0 equals f_2 dl/dtau (first-order loss of workers' consumption)
        k0, l0, c0 = steady_state_with_tax(e, 0.0)
        dc = (cp - cm) / (2 * h); dl = (lp - lm) / (2 * h)
        assert abs(dc - e.F.f2(k0, l0) * dl) < 1e-6 * max(1, abs(dc)), (dc, e.F.f2(k0, l0) * dl)


if __name__ == '__main__':
    test_separable(); test_cd(); test_cara_ratio(); test_fr_hopf(); test_fr_hopf_model(); test_steady_state_tax()
    print('analysis tests passed')
