"""The example of Kemp, Long and Shimomura (1993, Appendix A, pp. 426--427), simulated.
Units of their example: rho = 1, time in units of 1/rho; periods are also reported in years
at rho = 0.04.

Their data, (A.6): alpha = 1, beta(c*) = 0.5, f''(k*) = -0.5, v' = 1, v'' = -1/1.3125 (printed without the
minus sign), u'(c*) = 1.9107, u''(c*) = -0.9553, eps(c*) = 1, rho = 1, k* = c* = 1. They give nothing above
second derivatives, so a global specification must be chosen. Two completions, each matching every value of
(A.6) (with k* rescaled; the Jacobian in units of rho is unchanged):
  S1  f = k^(1/2) (Cobb--Douglas, capital share one half), CRRA workers with -w v''/v' = 1/1.3125, exponential
      capitalists with sigma(c*) = 1/2;
  Q   S1 with f''''(k*) lowered from -1.875 to -25 by a term that leaves f, f', f'', f''' at k* unchanged
      (kls_common, delta = -23.125); this is a completion on the side of the bifurcation their Appendix states.

Part 1 (local): their Jacobian, its roots at (A.6), det J and delta, the crossing in their parameter
psi = f''(k*) and in the bias, the first Lyapunov coefficient in S1 and Q, the concavity test (T) and the second
derivative of the maximized Hamiltonian in k at the stationary state.
Part 2 (global): a closed orbit in S1 (bias 1.88, saddle side) and in Q (bias 1.92, completely unstable side);
in Q, a path on the stable manifold of the orbit, which "passes into a closed orbit" about "a completely unstable
steady state" (pp. 416, 427): the path they describe. Values of these paths from k*.
Writes code/out/data/kls_orbits.json and kls_orbits.npz.
"""
import os, sys, json, warnings
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import (Econ, critical_real_part, l1, orbit_guess, orbit_solve, orbit_branch, jac_at,
                        value_periodic, KLS_OMEGA, stable_manifold_path, path_value)

OUT = os.path.join(HERE, '..', 'out', 'data')
DELTA_Q = -25.0 + 1.875
res = {}

# ---------------------------------------------------------------------------------------------------------
# Part 1. Their Jacobian from the data (A.6), in closed form (the paper's (4.2) with fixed hours, eps = 1)
# ---------------------------------------------------------------------------------------------------------
def kls_J(psi, up=1.9107, upp=-0.9553, alpha=1.0, beta=0.5, vp=1.0, vpp=-1 / 1.3125, rho=1.0, k=1.0):
    eps = 1.0; c = rho * k
    m, Delta, Fk = vp, -k * vpp, psi
    mu = beta * (alpha * up - m) / (rho * (beta - 1)); lam = m - rho * mu / beta
    A = m - lam                                   # F_r = 0
    a, b, e = A / Delta, mu / (beta * Delta), 1 - eps
    s = beta
    return np.array([
        [rho - a, -1 + e * b, k / Delta, rho * k / (s * Delta)],
        [-rho * a / s, rho * e * b / s, rho * k / (s * Delta), rho ** 2 * k / (s ** 2 * Delta)],
        [-m * Fk - A ** 2 / (k * Delta), e * A * b / k, a, rho * a / s],
        [e * A * b / k, -alpha * upp - e ** 2 * mu * b / (s * k), 1 - e * b, rho - rho * e * b / s]]), mu, lam


J, mu_s, lam_s = kls_J(-0.5)
ev = np.linalg.eigvals(J)
M2 = sum(J[i, i] * J[j, j] - J[i, j] * J[j, i] for i in range(4) for j in range(i + 1, 4))
res['local'] = dict(roots=sorted([[z.real, z.imag] for z in ev]), detJ=float(np.linalg.det(J)), delta=M2 - 1.0,
                    mu_star=mu_s, lam_star=lam_s, trace=float(np.trace(J)))
# the same roots from the nonlinear completion S1 (numerical Jacobian, units of rho)
S1 = Econ(rho=1.0, R=1.9107)
res['local']['roots_S1'] = sorted([[z.real, z.imag] for z in np.linalg.eigvals(S1.jacobian())])
# crossing in psi = f''(k*): psi_bar and the sign of the real part on each side
crit = lambda psi: np.sort(np.linalg.eigvals(kls_J(psi)[0]).real)[0]
psibar = brentq(crit, -0.6, -0.4, xtol=1e-13)
res['local']['psi_bar'] = psibar
res['local']['re_left'] = float(crit(psibar - 0.01)); res['local']['re_right'] = float(crit(psibar + 0.01))
res['local']['re_left_all'] = np.sort(np.linalg.eigvals(kls_J(psibar - 0.01)[0]).real).tolist()
res['local']['re_right_all'] = np.sort(np.linalg.eigvals(kls_J(psibar + 0.01)[0]).real).tolist()
res['local']['dre_dpsi'] = float((crit(psibar + 1e-5) - crit(psibar - 1e-5)) / 2e-5)
# Hopf point in the bias (alpha u'/v'), the bifurcation parameter of the paper
RH = brentq(lambda R: critical_real_part(Econ(rho=1.0, R=R)), 1.85, 1.95, xtol=1e-13)
res['local']['R_H'] = RH
res['local']['dre_dR'] = float((critical_real_part(Econ(rho=1.0, R=RH + 1e-5))
                                - critical_real_part(Econ(rho=1.0, R=RH - 1e-5))) / 2e-5)
res['local']['period_H_years'] = float(2 * np.pi / abs(np.linalg.eigvals(Econ(rho=1.0, R=RH).jacobian()).imag).min()
                                       / 0.04)
# first Lyapunov coefficient (sign: + orbits on the saddle side, - on the completely unstable side)
res['local']['l1_S1'] = l1(Econ(rho=1.0, R=RH))[0]
RHq = brentq(lambda R: critical_real_part(Econ(rho=1.0, R=R, delta=DELTA_Q)), 1.85, 1.95, xtol=1e-13)
res['local']['R_H_Q'] = RHq
res['local']['l1_Q'] = l1(Econ(rho=1.0, R=RHq, delta=DELTA_Q))[0]
# concavity: test (T) eps (R - 1) <= 1 - sigma, and H^0 in (k, a) and in (k, c) at the stationary state
res['local']['testT'] = [1.0 * (1.9107 - 1), 1 - 0.5]
L, kap = S1.costates_ka(S1.xs)
res['local']['H0_ka_max_eig'] = float(S1.H0_concavity(S1.ks, S1.up(S1.cs) * S1.ks, L, kap))
s_ = mu_s * 1.0 / 0.5
res['local']['H0_kk_kc'] = 1.0 * (-0.5) + s_ ** 2 / (1.0 * (1 / 1.3125))   # v' f'' + s^2/(k^4 |v''|)
# B and G of Proposition 11 at fixed hours (G = (R_H - 1)/(1 - sigma) at eps = 1)
res['local']['B_fixed'] = 1 + 0.5 * 0.5            # 1 + sigma k|f''|/rho
res['local']['G_fixed'] = (RH - 1) / (1 - 0.5)
print('local', res['local'], flush=True)

# ---------------------------------------------------------------------------------------------------------
# Part 2. Orbits and paths
# ---------------------------------------------------------------------------------------------------------
Mn = 128


def orbit_info(E, Y, w):
    T = 2 * np.pi / w / E.rho; X = E.to_x(Y)
    seg = []
    for j in range(0, Mn, 8):
        r_ = solve_ivp(lambda t, x: E.G(x), [0, T / Mn], X[:, j], method='DOP853', rtol=1e-12, atol=1e-14 * E.sc)
        seg.append(np.abs((r_.y[:, -1] - X[:, (j + 1) % Mn]) / E.sc).max())

    def rhs(t, z):
        return np.r_[E.G(z[:4]), (jac_at(E, z[:4]) @ z[4:].reshape(4, 4)).ravel()]
    rb = solve_ivp(rhs, [0, -T], np.r_[X[:, 0], np.eye(4).ravel()], method='DOP853', rtol=1e-11,
                   atol=1e-13 * np.r_[E.sc, np.ones(16)])
    evb, vecb = np.linalg.eig(rb.y[4:, -1].reshape(4, 4))
    o = np.argsort(-np.abs(evb))
    return T, X, float(max(seg)), evb[o], vecb[:, o]


def dense(Y, n=20000):
    Yh = np.fft.fft(Y, axis=1); M = Y.shape[1]; kk = np.fft.fftfreq(M, 1.0 / M)
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return ph, np.real(np.exp(1j * np.outer(ph, kk)) @ Yh.T / M).T


def start_at_kstar(E, Y):
    """Phase on the orbit where k = k* with k rising, and the state there."""
    ph, Yd = dense(Y); Xd = E.to_x(Yd)
    i = [j for j in range(len(ph) - 1) if Xd[0, j] < E.ks <= Xd[0, j + 1]][0]
    return Xd[:, i], Xd


orb = {}
for name, R, delta, side_amp in (('S1', 1.88, 0.0, 0.05), ('Q', 1.92, DELTA_Q, 0.05)):
    E = Econ(rho=1.0, R=R, delta=delta)
    # continue along the branch from the Hopf point, the amplitude of k as the parameter and the bias as an
    # unknown, until the bias passes R; then solve at R
    RH_ = RH if name == 'S1' else RHq
    mk = lambda Rv, d_=delta: Econ(rho=1.0, R=Rv, delta=d_)
    Yg = wg = None; par = RH_; amp = 0.005; prev = None
    while True:
        a_, par, Yg, wg, rr = orbit_branch(mk, par, [amp], Mn, Yg, wg)[-1]
        if (par - R) * (RH_ - R) <= 0:
            break
        prev = (amp, par, Yg, wg)
        amp *= 1.2
    # bisection on the amplitude between prev (bias on the Hopf side of R) and amp (bias past R)
    lo, hi = prev[0], amp; Yl, wl, pl = prev[2], prev[3], prev[1]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        a_, pm, Ym, wm, rr = orbit_branch(mk, pl, [mid], Mn, Yl, wl)[-1]
        if (pm - R) * (RH_ - R) > 0:
            lo, Yl, wl, pl = mid, Ym, wm, pm
        else:
            hi = mid
        if abs(pm - R) < 1e-11:
            break
    Yg, wg = Ym, wm
    E = mk(pm)
    assert abs(pm - R) < 1e-8, (pm, R)
    T, X, clo, evb, vecb = orbit_info(E, Yg, wg)
    x_k, Xd = start_at_kstar(E, Yg)
    W_orb = value_periodic(E, x_k, T)
    o = dict(R=R, period=T, period_years=T / 0.04, closure=clo, colloc=rr,
             back_multipliers=np.abs(evb).tolist(),
             k_range=[float(Xd[0].min() / E.ks), float(Xd[0].max() / E.ks)],
             mu_over_mustar=[float((Xd[3] / E.mus).min()), float((Xd[3] / E.mus).max())],
             tau_range=[float(E.tau(Xd).min()), float(E.tau(Xd).max())],
             W_orbit_from_kstar=float(W_orb), W_rest=float(E.rest_value()),
             ce_orbit=float(E.ce(W_orb)), mu0_orbit_from_kstar=float(x_k[3] / E.mus),
             stationary_roots=sorted([[z.real, z.imag] for z in np.linalg.eigvals(E.jacobian())]))
    orb[name] = o
    print(name, o, flush=True)
    if name == 'S1':
        np.savez_compressed(os.path.join(OUT, 'kls_orbit_S1.npz'), X=Xd, xs=E.xs, ks=E.ks, cs=E.cs,
                            tau=E.tau(Xd), x_kstar=x_k)
    if name == 'Q':
        # the stable Floquet direction (eigenvalue 1/m of the reverse-time monodromy, the largest)
        vs = np.real(vecb[:, 0]); vs = vs / np.linalg.norm(vs / E.sc)
        half = 0.5 * (o['k_range'][1] - o['k_range'][0])
        PTH = stable_manifold_path(E, X[:, 0], vs, T, 0.5 * half, kind='kstar', s=1e-3, keep=10 ** 6)
        Xp, tt, x0 = PTH['X'], PTH['t'], PTH['x0']
        Wpath = path_value(E, PTH, value_periodic(E, X[:, 0], T))
        # the same path valued with a quadrature on half as many points, as a check
        PTH2 = dict(PTH); PTH2['t'] = tt[::2]; PTH2['X'] = Xp[:, ::2]
        orb['Q_path'] = dict(k0=float(x0[0] / E.ks), c0=float(x0[1] / E.cs), mu0_over_mustar=float(x0[3] / E.mus),
                             mu_over_mustar=[float((Xp[3] / E.mus).min()), float((Xp[3] / E.mus).max())],
                             years_to_orbit=float(PTH['tau0'] / 0.04), periods_to_orbit=float(PTH['periods']),
                             amp_start=float(PTH['amp_end']), W=float(Wpath), ce=float(E.ce(Wpath)),
                             W_quad_check=float(abs(path_value(E, PTH2, value_periodic(E, X[:, 0], T)) - Wpath)),
                             W_rest=float(E.rest_value()), stable_multiplier=float(1 / abs(evb[0])),
                             tau_range=[float(E.tau(Xp).min()), float(E.tau(Xp).max())],
                             k_range=[float(Xp[0].min() / E.ks), float(Xp[0].max() / E.ks)])
        print('Q path', orb['Q_path'], flush=True)
        np.savez_compressed(os.path.join(OUT, 'kls_orbit_Q.npz'), X=Xd, xs=E.xs, ks=E.ks, cs=E.cs, tau=E.tau(Xd),
                            path_t=tt, path_X=Xp, path_tau=E.tau(Xp), x_kstar=x_k)
res['orbits'] = orb
json.dump(res, open(os.path.join(OUT, 'kls_orbits.json'), 'w'), indent=1, default=float)
print('wrote kls_orbits.json')
