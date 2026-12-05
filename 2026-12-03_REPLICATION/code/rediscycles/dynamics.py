"""Optimal paths: linearised saddle path, nonlinear boundary-value solution, periodic orbits.

Initial conditions: k(0) = k_0 is given; c(0) is free, so the costate of c satisfies mu(0) = 0;
lam(0) is free. A convergent path exists for generic k_0 iff the stable manifold is two-dimensional.

Figure 6 of the paper is drawn from nonlinear_path and path_details; Figures 7 and 8 and the Hopf points
quoted in Table 3 come from periodic_orbit_branch and hopf_in_parameter. periodic_orbit is the plain version of
periodic_orbit_branch, with the period as the only unknown; it feeds no figure and is kept as the simpler
statement of the same problem.
"""
import numpy as np
from scipy.linalg import eig
from scipy.integrate import solve_bvp, solve_ivp


def eigen(J):
    """Eigenvalues and right eigenvectors, stable ones first."""
    vals, vecs = eig(J)
    order = np.argsort(vals.real)
    return vals[order], vecs[:, order]


def linear_path(econ, k0, t):
    """Linearised saddle path from k(0) = k0 with mu(0) = 0. Returns x(t) (len(t) x 4)."""
    ss = econ.steady_state()
    xs = ss['x']
    J = econ.jacobian()
    vals, vecs = eigen(J)
    assert vals[1].real < 0 < vals[2].real, ('not a saddle', vals)
    V = vecs[:, :2]                                        # stable eigenvectors
    M = np.array([[V[0, 0], V[0, 1]], [V[3, 0], V[3, 1]]])
    rhs = np.array([k0 - xs[0], 0.0 - xs[3]])
    alpha = np.linalg.solve(M, rhs)
    t = np.asarray(t, float)
    dev = np.real((V * alpha) @ np.exp(np.outer(vals[:2], t)))   # 4 x len(t)
    return xs + dev.T


def path_details(econ, X):
    """Tax rate, labour, workers' consumption and net return along a path X (n x 4)."""
    out = dict(tau=[], l=[], cL=[], rbar=[])
    for x in X:
        rb = econ.rbar(x)
        l = econ.labour(x[0], rb)
        out['rbar'].append(rb)
        out['l'].append(l)
        out['cL'].append(econ.F.f(x[0], l) - rb * x[0])
        out['tau'].append(1.0 - rb / econ.F.f1(x[0], l))
    return {k: np.array(v) for k, v in out.items()}


def nonlinear_path(econ, k0, T, n=400, tol=1e-8, max_nodes=20000):
    """Saddle path of the nonlinear canonical system by collocation (solve_bvp): k(0) = k0,
    mu(0) = 0, and at T the deviation from the stationary state has no component along the
    unstable directions (left eigenvectors)."""
    ss = econ.steady_state()
    xs = ss['x']
    J = econ.jacobian()
    vals, vecs = eigen(J)
    W = np.linalg.inv(vecs)                               # rows: left eigenvectors
    Wu = W[2:, :]                                         # unstable ones
    if abs(vals[2].imag) > 1e-12:
        Wu = np.vstack([Wu[0].real, Wu[0].imag])
    else:
        Wu = Wu.real
    scale = np.abs(xs) + 1e-12

    def fun(t, y):
        return np.column_stack([econ.G(y[:, j]) for j in range(y.shape[1])]).reshape(4, -1) if y.ndim == 2 else econ.G(y)

    def bc(ya, yb):
        return np.array([(ya[0] - k0) / scale[0], ya[3] / scale[3] if scale[3] > 1 else ya[3],
                         *(Wu @ ((yb - xs) / scale))])

    t = np.linspace(0, T, n)
    Y0 = linear_path(econ, k0, t).T
    sol = solve_bvp(fun, bc, t, Y0, tol=tol, max_nodes=max_nodes, verbose=0)
    return sol


def periodic_orbit(econ, amplitude, direction=None, period_guess=None, n=200, tol=1e-8, max_nodes=50000):
    """A periodic orbit of the canonical system near a Hopf bifurcation. Unknowns: the orbit y(s),
    s in [0, 1], and the period T; conditions: y(0) = y(1) and the phase condition kdot(0) = 0.
    The initial guess is the linear oscillation with the given amplitude in k along the critical
    eigenvector."""
    ss = econ.steady_state()
    xs = ss['x']
    J = econ.jacobian()
    vals, vecs = eig(J)
    # critical pair: smallest |real part| among complex roots
    cand = [i for i in range(4) if abs(vals[i].imag) > 1e-10]
    i0 = min(cand, key=lambda i: abs(vals[i].real))
    v = vecs[:, i0]
    v = v / v[0]                                           # k-component real and equal to 1
    w = abs(vals[i0].imag)
    T0 = period_guess or 2 * np.pi / w
    scale = np.abs(xs) + 1e-12

    def fun(s, y, p):
        T = p[0]
        return T * np.column_stack([econ.G(y[:, j]) for j in range(y.shape[1])]).reshape(4, -1)

    def bc(ya, yb, p):
        return np.array([*((ya - yb) / scale), econ.G(ya)[0] / scale[0]])

    s = np.linspace(0, 1, n)
    Y0 = xs[:, None] + amplitude * np.real(v[:, None] * np.exp(2j * np.pi * s[None, :]))
    sol = solve_bvp(fun, bc, s, Y0, p=[T0], tol=tol, max_nodes=max_nodes, verbose=0)
    return sol


def hopf_in_parameter(build, lo, hi, tol=1e-10):
    """Bisection on a scalar parameter for the Hopf point: build(p) returns (kappa, d); the
    margin h = d - kappa^2/4 - kappa/2 changes sign at the Hopf curve."""
    from .analysis import hopf_margin

    def f(p):
        kappa, d = build(p)
        h = hopf_margin(kappa, d)
        return h if kappa > 0 else abs(h) + 1.0      # negative iff completely unstable
    a, b = lo, hi
    fa, fb = f(a), f(b)
    assert fa * fb < 0, (fa, fb)
    while b - a > tol:
        m = 0.5 * (a + b)
        fm = f(m)
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


def periodic_orbit_branch(econ, amplitude, param='pi', n=160, tol=1e-7, max_nodes=50000, guess=None):
    """A periodic orbit of prescribed amplitude in k near the Hopf bifurcation, with the period T
    and one model parameter (the welfare weight pi, or the Frisch elasticity eta) as unknowns.
    Conditions: y(0) = y(1) (periodicity), k(0) = k* + amplitude, kdot(0) = 0 (phase). The
    stationary state does not depend on pi or eta (chi is renormalised), so the comparison with
    the linear oscillation is exact. Returns the solve_bvp result; sol.p = [T, parameter]."""
    ss = econ.steady_state()
    xs = ss['x']
    w0, cL0, l0 = ss['w'], ss['cL'], ss['l']

    def set_param(p):
        if param == 'pi':
            econ.pi = p
        elif param == 'eta':
            econ.V.eta = p
            econ.V.normalise(w0, cL0, l0)
        else:
            raise ValueError(param)

    p0 = econ.pi if param == 'pi' else econ.V.eta
    J = econ.jacobian()
    vals, vecs = eig(J)
    cand = [i for i in range(4) if abs(vals[i].imag) > 1e-10]
    i0 = min(cand, key=lambda i: abs(vals[i].real))
    v = vecs[:, i0] / vecs[0, i0]
    T0 = 2 * np.pi / abs(vals[i0].imag)
    scale = np.abs(xs) + 1e-3 * np.max(np.abs(xs))

    def fun(s, y, p):
        set_param(p[1])
        return p[0] * np.column_stack([econ.G(y[:, j]) for j in range(y.shape[1])]).reshape(4, -1)

    def bc(ya, yb, p):
        set_param(p[1])
        return np.array([*((ya - yb) / scale), (ya[0] - xs[0] - amplitude) / scale[0], econ.G(ya)[0] / scale[0]])

    s = np.linspace(0, 1, n)
    if guess is None:
        Y0 = xs[:, None] + amplitude * np.real(v[:, None] * np.exp(2j * np.pi * s[None, :]))
        P0 = [T0, p0]
    else:
        Y0, P0 = guess
    sol = solve_bvp(fun, bc, s, Y0, p=P0, tol=tol, max_nodes=max_nodes, verbose=0)
    set_param(p0)
    econ._ss = None
    return sol
