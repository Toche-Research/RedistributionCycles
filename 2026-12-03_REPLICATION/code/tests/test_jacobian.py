"""The closed-form Jacobian, K and det J against finite differences of the canonical system.

A verification script. It produces no number, table or figure of the paper.

    python3 tests/test_jacobian.py

The Jacobian of the canonical system is differentiated by hand in rc.model, which is the step most
likely to hide an algebraic slip. The check here is numerical rather than symbolic: the same derivatives
are taken by Richardson-extrapolated central differences at fifty parameter draws from wide ranges, and
the structural identities a discounted Hamiltonian system must satisfy are asserted besides. The last
test reproduces the worked example of Kemp, Long and Shimomura (1993), whose roots are known.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from rediscycles.model import (make_economy, principal_minors_sum, roots_dockner, Economy, CARA,
                               CobbDouglas, Separable, Subsistence)


def check(econ, label, tol=2e-6):
    """Everything asserted of one economy: that the stationary state is stationary and its tax zero;
    that the closed-form Jacobian matches central differences; that A equals B there, as the algebra
    claims; that K and det J match the principal minors and the determinant of that Jacobian; that the
    trace is twice the discount rate and the six symmetries of a discounted Hamiltonian system hold;
    and that the roots from K and det J are the eigenvalues. Returns the relative Jacobian error."""
    ss = econ.steady_state()
    x = ss['x']
    G0 = econ.G(x)
    assert np.max(np.abs(G0)) < 1e-9, (label, 'not a stationary point', G0)
    assert abs(econ.rbar(x) - econ.rho) < 1e-10
    Jc = econ.jacobian()
    err, Jn = np.inf, None
    for h in (1e-4, 1e-5, 1e-6, 1e-7):
        try:
            Jh = econ.jacobian_numeric(h=h)
        except ValueError:
            continue
        eh = np.max(np.abs(Jh - Jc)) / max(1.0, np.max(np.abs(Jc)))
        if eh < err:
            err, Jn = eh, Jh
    s = econ.statistics()
    assert abs(s['A'] - s['B']) < 1e-9 * max(1, abs(s['A'])), (label, 'A != B', s['A'], s['B'])
    assert err < tol, (label, 'Jacobian mismatch', err, Jn, Jc)
    d = econ.dockner()
    K_num = principal_minors_sum(Jc) - econ.rho ** 2
    det_num = np.linalg.det(Jc)
    assert abs(K_num - d['K']) < 1e-9 * max(1, abs(K_num)), (label, 'K', K_num, d['K'])
    assert abs(det_num - d['detJ']) < 1e-9 * max(1, abs(det_num)), (label, 'det', det_num, d['detJ'])
    assert abs(np.trace(Jc) - 2 * econ.rho) < 1e-10
    # the third identity of Proposition 1, which carries the root formula: the sum of the
    # principal minors of order three is rho K
    minors3 = sum(np.linalg.det(np.delete(np.delete(Jc, i, 0), i, 1)) for i in range(4))
    sc3 = sum(abs(np.linalg.det(np.delete(np.delete(Jc, i, 0), i, 1))) for i in range(4))
    assert abs(minors3 - econ.rho * d['K']) < 1e-8 * max(1.0, sc3), (label, 'c_3 != rho K')
    # Dockner structure
    assert abs(Jc[2, 2] - (econ.rho - Jc[0, 0])) < 1e-12 and abs(Jc[3, 3] - (econ.rho - Jc[1, 1])) < 1e-12
    assert abs(Jc[0, 3] - Jc[1, 2]) < 1e-12 and abs(Jc[2, 3] + Jc[1, 0]) < 1e-12
    assert abs(Jc[3, 0] - Jc[2, 1]) < 1e-12 and abs(Jc[3, 2] + Jc[0, 1]) < 1e-12
    # roots
    ev = np.sort_complex(np.linalg.eigvals(Jc))
    rd = np.sort_complex(roots_dockner(d['K'], d['detJ'], econ.rho))
    assert np.max(np.abs(ev - rd)) < 1e-7 * max(1, np.max(np.abs(ev))), (label, ev, rd)
    return err


def test_subsistence_draws():
    """Capitalists with a subsistence level of consumption, for whom the elasticity of marginal
    utility falls with consumption and eps = -cbar/(c - cbar) is negative and NOT constant. The
    closed-form Jacobian uses eps at the stationary state while the vector field uses sigma(c) and
    sigma'(c) at every point, so a mismatch between the two would show here and nowhere else. Every
    assertion of check() is made, including that the Dockner structure and the two invariants
    survive a non-constant elasticity."""
    rng = np.random.default_rng(21)
    worst = 0.0
    for _ in range(25):
        rho = rng.uniform(0.02, 0.08)
        th, om, eta = rng.uniform(0.2, 0.6), rng.uniform(0.5, 4.0), rng.uniform(0.1, 5.0)
        sig = rng.uniform(0.2, 0.9)                  # sigma(c*), which is what the bound binds on
        share = rng.uniform(0.05, 0.6)               # cbar/c*
        ratio = rng.uniform(0.2, 1.2)
        e = make_economy(rho, th, sig, 1.0, 'separable', omega=om, eta=eta, subs_share=share,
                         ratio=ratio)
        ss = e.steady_state()
        assert abs(e.u.sigma(ss['c']) - sig) < 1e-9, (e.u.sigma(ss['c']), sig)
        assert abs(e.u.eps_at(ss['c']) + share / (1 - share)) < 1e-9
        assert e.u.eps_at(ss['c']) < 0
        worst = max(worst, check(e, f'subsistence th={th:.2f} share={share:.2f}'))
    print('max relative Jacobian error, subsistence draws:', worst)


def test_random_draws():
    """Forty draws, alternating between the two examples, each checked with endogenous and then with
    frozen labour. Capitalists' elasticity of marginal utility is drawn on both sides of one, since the
    determinant changes sign there."""
    rng = np.random.default_rng(20261020)
    worst = 0.0
    for i in range(40):
        rho = rng.uniform(0.02, 0.08)
        theta = rng.uniform(0.2, 0.6)
        sigma = rng.choice([rng.uniform(0.2, 0.95), rng.uniform(1.1, 3.0)])
        pi = rng.uniform(0.2, 3.0)
        if i % 2 == 0:
            econ = make_economy(rho, theta, sigma, pi, 'separable', omega=rng.uniform(0.5, 3), eta=rng.uniform(0.2, 5))
        else:
            phi = rng.uniform(0.5, 3)
            omega = rng.uniform(max(0.5, phi / (1 + phi)), 3)
            econ = make_economy(rho, theta, sigma, pi, 'cd', omega=omega, phi=phi)
        worst = max(worst, check(econ, f'draw {i}'))
        econ.exog = True
        econ._ss = None
        worst = max(worst, check(econ, f'draw {i} exog'))
    print('max relative Jacobian error over draws:', worst)


def test_cara_draws():
    """Ten draws with exponential capitalists, for which eps = 1 and the welfare weight enters the
    invariants. This is the case the paper's instability results rest on."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for i in range(10):
        econ = make_economy(rng.uniform(0.02, 0.08), rng.uniform(0.2, 0.6), 0.5, rng.uniform(0.2, 3.0), 'separable',
                            omega=rng.uniform(0.5, 3), eta=rng.uniform(0.2, 5), cara_gamma=rng.uniform(0.1, 2))
        worst = max(worst, check(econ, f'cara {i}'))
    print('max relative Jacobian error, CARA draws:', worst)


def test_kls_example():
    """Kemp, Long and Shimomura (1993, Appendix A): rho = 1, k* = c* = 1, alpha = 1, beta = 0.5,
    f'' = -0.5, v' = 1, v'' = -1/1.3125, u' = 1.9107, u'' = -0.9553: roots 0 +- 0.866i, 1 +- 0.866i.
    Checked with the closed forms for K and det J from a synthetic economy (the production and
    utility functions are not Cobb--Douglas/isoelastic there, so only the formulas are used)."""
    from rediscycles.model import roots_dockner
    rho, k, m, v2, f2, sig, up = 1.0, 1.0, 1.0, -1 / 1.3125, -0.5, 0.5, 1.9107
    Delta = -k * v2
    scale = m * k / Delta
    detJ = scale * f2 * rho ** 2 * (sig - 1) / sig ** 2
    ratio = up / m
    K = scale * (f2 - (rho / (sig * k)) * (1 + 0 + 1.0 * (ratio - 1) / (sig - 1)))
    assert abs(detJ - 1.3125) < 1e-9, detJ
    assert abs(K - 1.5) < 1e-3, K
    r = roots_dockner(K, detJ, rho)
    print('KLS roots:', np.round(r, 4))
    assert np.min(np.abs(r.real)) < 2e-4 and abs(np.max(r.real) - 1) < 2e-4
    assert np.allclose(np.abs(r.imag), 0.5 * np.sqrt(3), atol=2e-3)


if __name__ == '__main__':
    test_random_draws()
    test_cara_draws()
    test_subsistence_draws()
    test_kls_example()
    print('all tests passed')
