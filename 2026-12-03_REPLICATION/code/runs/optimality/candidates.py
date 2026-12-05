"""Welfare of the candidate plans, by integration of the paper's canonical system (6)-(9) (econ.Econ.G).

  stable_manifold_sweep : backward integration of the two-dimensional stable manifold of x*, carrying the
                          values-to-go (planner, workers, capitalists). Gives
                          (a) the paper's plan in the "steady" set: the point with mu = 0 and k = k0;
                          (b) in every set, the best convergent path from k = k0 with mu(0) free, a feasible plan
                              that violates mu(0) = 0 (the plan the government would announce if it could choose c(0)).
  orbit_values          : a periodic orbit followed from the phase at which k = k0 (a feasible plan from k0 with
                          c(0) on the orbit).
  laissez_faire         : zero tax for ever (capitalists' saddle path at rb = f_1).
All values are current-value at date 0, in the units of the objective (6).
"""
import numpy as np, pickle
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from econ import Econ

SCC = 'second_check_code/'   # an independent implementation, not part of this package


def flows(E, x):
    k, c, lam, mu = x
    m, cL, l, f, rb, f1 = E.aux(k, c, lam, mu)
    VL = E.v(cL)-(E.chi*l**(1+1/E.eta)/(1+1/E.eta) if E.eta > 0 else 0.0)
    UK = E.u(c)
    return VL+E.pi*UK, VL, UK, 1-rb/f1, l


def stable_basis(E):
    J = np.zeros((4, 4)); x = E.xs
    for j in range(4):
        d = np.zeros(4); d[j] = 1e-6*abs(x[j])
        J[:, j] = (-E.G(x+2*d)+8*E.G(x+d)-8*E.G(x-d)+E.G(x-2*d))/(12*d[j])
    w, V = np.linalg.eig(J)
    st = np.where(w.real < 0)[0]
    if np.iscomplex(w[st[0]]):
        v = V[:, st[0]]; e1, e2 = v.real, v.imag
    else:
        e1, e2 = V[:, st[0]].real, V[:, st[1]].real
    n = lambda e: e/np.linalg.norm(e/E.xs)
    return n(e1), n(e2), w


def backward(E, phi, eps=1e-7, T=4000.0, e=None):
    e1, e2, w = stable_basis(E) if e is None else e
    x0 = E.xs+eps*(np.cos(phi)*e1+np.sin(phi)*e2)
    P0, L0, K0, _, _ = flows(E, E.xs)
    lam, mu = E.lams, E.mus
    dk, dc = x0[0]-E.ks, x0[1]-E.cs
    W0 = P0/E.rho+lam*dk+mu*dc                     # gradient of the value at x* = costates
    WL0, WK0 = L0/E.rho, K0/E.rho                  # O(eps) error, eps tiny
    def rhs(s, z):
        x = z[:4]; P, L, K, _, _ = flows(E, x)
        return np.r_[-E.G(x), -(E.rho*z[4]-P), -(E.rho*z[5]-L), -(E.rho*z[6]-K)]
    def out(s, z):
        k, c, lam, mu = z[:4]; m = lam+mu*E.sfun(c)/k
        return min(m, k, (c-E.cbar) if E.kind != 'exp' else c+10*E.cs, 6*E.ks-k)
    out.terminal = True
    r = solve_ivp(rhs, [0, T], np.r_[x0, W0, WL0, WK0], method='DOP853', rtol=1e-10, atol=1e-12, events=[out],
                  dense_output=True, max_step=2.0)
    return r


def manifold_at_k0(E, k0rel, nphi=180, T=4000.0, eps=1e-7):
    """Sweep phases; at every crossing of k = k0 record (phase, backward time, c, mu, W, WL, WK, tau)."""
    e = stable_basis(E); k0 = k0rel*E.ks; rows = []
    for phi in np.linspace(0, 2*np.pi, nphi, endpoint=False):
        r = backward(E, phi, eps, T, e)
        k = r.y[0]
        idx = np.where(np.sign(k[1:]-k0) != np.sign(k[:-1]-k0))[0]
        for i in idx:
            s = brentq(lambda s: r.sol(s)[0]-k0, r.t[i], r.t[i+1], xtol=1e-12)
            z = r.sol(s); P, L, K, tau, l = flows(E, z[:4])
            rows.append((phi, s, z[1]/E.cs, z[3], z[4], z[5], z[6], tau, z[2]))
    return np.array(rows), e


def plan_mu0(E, k0rel, nphi=360, T=4000.0, eps=1e-7):
    """The paper's plan: on the stable manifold, mu = 0 and k = k0 (first mu = 0 crossing on each backward ray)."""
    e = stable_basis(E); k0 = k0rel*E.ks
    def first_mu0(phi):
        r = backward(E, phi, eps, T, e)
        mu = r.y[3]; idx = np.where(np.sign(mu[1:]) != np.sign(mu[:-1]))[0]
        if len(idx) == 0: return None
        i = idx[0]
        s = brentq(lambda s: r.sol(s)[3], r.t[i], r.t[i+1], xtol=1e-12)
        return s, r.sol(s), r
    phis = np.linspace(0, 2*np.pi, nphi, endpoint=False)
    ks = []
    for p in phis:
        a = first_mu0(p); ks.append(np.nan if a is None else a[1][0]/E.ks)
    ks = np.array(ks)
    sols = []
    for i in range(nphi):
        a, b = ks[i], ks[(i+1) % nphi]
        if np.isfinite(a) and np.isfinite(b) and (a-k0rel)*(b-k0rel) < 0 and abs(a-b) < 0.2:
            p = brentq(lambda p: first_mu0(p)[1][0]/E.ks-k0rel, phis[i], phis[i]+2*np.pi/nphi, xtol=1e-13)
            s, z, r = first_mu0(p)
            sols.append((p, s, z, r))
    return sols, ks


def path_from_backward(E, r, s0, n=2001):
    """Forward path from the point at backward time s0 to x*: reverse of the backward ray."""
    ss = np.linspace(s0, 0, n); t = s0-ss
    z = r.sol(ss); taus = [flows(E, z[:4, i])[3] for i in range(n)]
    return t, z, np.array(taus)


def orbit_values(E, x0, T, k0rel, n=8000):
    """Integrate one period from x0, then the value from every phase; report the phases at which k = k0."""
    def rhs(t, x): return E.G(x)
    r = solve_ivp(rhs, [0, T], x0, method='DOP853', rtol=1e-12, atol=1e-13*np.abs(E.xs), dense_output=True)
    closure = np.abs((r.y[:, -1]-x0)/E.xs).max()
    t = np.linspace(0, T, n, endpoint=False); dt = T/n
    X = r.sol(t)
    F = np.array([flows(E, X[:, i]) for i in range(n)])   # P, L, K, tau, l
    disc = np.exp(-E.rho*t)*dt
    def val(series):
        # V(phi_i) = sum_j disc_j series_{i+j} / (1-exp(-rho T)), circular correlation by FFT
        return np.real(np.fft.ifft(np.conj(np.fft.fft(disc))*np.fft.fft(series)))/(1-np.exp(-E.rho*T))
    VP, VL, VK = val(F[:, 0]), val(F[:, 1]), val(F[:, 2])
    k = X[0]/E.ks
    idx = np.where(np.sign(k-k0rel) != np.sign(np.roll(k, -1)-k0rel))[0]
    rows = []
    for i in idx:
        a = (k0rel-k[i])/(k[(i+1) % n]-k[i])
        g = lambda A: A[i]+a*(A[(i+1) % n]-A[i])
        rows.append(dict(phase=t[i]/T, c=g(X[1])/E.cs, W=g(VP), WL=g(VL), WK=g(VK), tau0=g(F[:, 3]), kdot_sign=np.sign(k[(i+1) % n]-k[i])))
    return dict(closure=closure, rows=rows, Wmax=VP.max(), Wmin=VP.min(), taumin=F[:, 3].min(), taumax=F[:, 3].max(),
                kmin=k.min(), kmax=k.max(), cmin=(X[1]/E.cs).min(), cmax=(X[1]/E.cs).max())


def load_orbit(name):
    if name.endswith('gamma1_eta0.0.pkl'):
        d = pickle.load(open(SCC+'gamma1_eta0.0.pkl', 'rb'))
        return d['y'][:, 0], d['T'], d['eta']
    s, y, p, a = pickle.load(open(SCC+name, 'rb'))
    return y[:, 0], p[0], p[1]


def laissez_faire(E, k0rel, T=3000.0):
    """Zero tax for ever: rb = f_1(k, l), hours from the worker's condition at tau = 0. Shooting on c(0)."""
    k0 = k0rel*E.ks
    def rb_of(k):
        lo, hi = 0.0, 1.0
        # rb = f1(k, l(k, rb)) fixed point by iteration (contraction for the pass-through below one)
        rb = E.theta*k**(E.theta-1)
        for _ in range(200):
            l = E.hours(np.array(k), np.array(rb)); rbn = E.theta*k**(E.theta-1)*l**(1-E.theta)
            if abs(rbn-rb) < 1e-15: break
            rb = float(rbn)
        return float(rb)
    def rhs(t, z):
        k, c = z[0], z[1]; rb = rb_of(k)
        VL = E.flow_workers(np.array(k), np.array(rb))[0]
        P = float(VL)+E.pi*E.u(c)
        return [rb*k-c, (rb-E.rho)*E.sfun(c), E.rho*z[2]-P, E.rho*z[3]-float(VL), E.rho*z[4]-E.u(c)]   # forward time
    if abs(k0rel-1) < 1e-12:
        L, K = E.rest(); return dict(W=L+E.pi*K, WL=L, WK=K, c0=1.0)
    # backward from x* along the stable eigenvector of the 2-d laissez-faire system, value carried backward
    def g2(z): return np.array(rhs(0, np.r_[z, 0, 0, 0])[:2])
    J = np.zeros((2, 2)); z0 = np.array([E.ks, E.cs])
    for j in range(2):
        d = np.zeros(2); d[j] = 1e-6*z0[j]; J[:, j] = (g2(z0+d)-g2(z0-d))/(2*d[j])
    w, V = np.linalg.eig(J); v = V[:, np.argmin(w.real)].real
    v = v*np.sign(v[0])*(-1 if k0rel < 1 else 1)
    eps = 1e-7
    P0 = E.rest()[0]+E.pi*E.rest()[1]
    def back(t, z): return -np.array(rhs(t, z))
    zb = np.r_[z0+eps*E.ks*v/abs(v[0]), P0, E.rest()[0], E.rest()[1]]
    ev = lambda t, z: z[0]-k0; ev.terminal = True
    r = solve_ivp(back, [0, T], zb, method='DOP853', rtol=1e-11, atol=1e-13, events=[ev])
    z = r.y_events[0][0]
    return dict(W=z[2], WL=z[3], WK=z[4], c0=z[1]/E.cs, time=r.t_events[0][0])
