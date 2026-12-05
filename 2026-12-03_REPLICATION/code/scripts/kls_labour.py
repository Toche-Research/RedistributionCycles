"""An optimal closed orbit with elastic hours.

Economy E1: example (i) of the paper (Cobb--Douglas, separable workers with curvature omega and Frisch elasticity
eta), isoelastic capitalists, a government that values the marginal consumption of the two classes equally
(R = pi u'(c*)/m* = 1, so mu* = 0). The time unit is 1/rho; rho is set to theta so that k* = 1, which changes
nothing but the units (the model in units of k*, rho k* and 1/rho does not contain rho); periods are reported
in years at rho = 0.04.

Steps:
  1. the Hopf point eta_H in the Frisch elasticity, the crossing speed, the first Lyapunov coefficient and the
     critical eigenvector;
  2. closed orbits at several eta > eta_H (Fourier collocation), their closure segment by segment, the stable
     Floquet multiplier (from the monodromy in reverse time), the points where mu = 0;
  3. a candidate path: k(0) = k0, mu(0) = 0, on the stable manifold of the orbit, obtained by integrating backward
     from the orbit along its stable Floquet direction; its welfare;
  4. the concavity of H^0 in (k, a) on a box S that contains the orbit and the path, at every costate pair along
     them (Proposition 10 of the paper);
  5. the thresholds B and G of Proposition 11 against eta, for the figure, at the paper's "compliant" parameters
     and at the parameters of E1.
Writes code/out/data/kls_labour.json and code/out/data/kls_labour.npz.
"""
import os, sys, json, time, warnings
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import (Econ, critical_real_part, l1, orbit_guess, orbit_solve, orbit_branch, jac_at,
                        value_periodic, H0_check, stable_manifold_path, path_value, cm_path)

OUT = os.path.join(HERE, '..', 'out', 'data')
P = dict(theta=0.9, omega=20.0, util='iso', sig=0.3, R=1.0, rho=0.9)
YRS = lambda T, E: T * E.rho / 0.04          # a duration in model time, in years at rho = 0.04
M = 128
res = dict(params=P)

# 1. Hopf point ------------------------------------------------------------------------------------------
f = lambda eta: critical_real_part(Econ(eta=eta, **P))
etaH = brentq(f, 2.0, 6.0, xtol=1e-13)
EH = Econ(eta=etaH, **P)
d = 1e-4
speed = (f(etaH * (1 + d)) - f(etaH * (1 - d))) / (2 * d)       # d Re xi / d ln eta, units of rho
L1, omH, q = l1(EH)
# the (k, mu) components of the critical eigenvector are linearly independent (the centre manifold is a graph
# over (k, mu)), and the mu component is not zero
qk, qm = q[0], q[3]
detkm = float(np.real(qk) * np.imag(qm) - np.imag(qk) * np.real(qm))
res['hopf'] = dict(etaH=etaH, speed_dlneta=speed, l1=L1, freq=omH, period_years=2 * np.pi / omH / 0.04,
                   q_abs=np.abs(q).tolist(), det_k_mu=detkm / (abs(qk) * abs(qm)))
st = EH.jacobian(); res['hopf']['roots'] = [[z.real, z.imag] for z in np.linalg.eigvals(st)]
print('Hopf', res['hopf'], flush=True)

# 2. closed orbits ------------------------------------------------------------------------------------------
def orbit(E, Yg, wg):
    Y, w, r = orbit_solve(E, Yg, wg, M)
    T = 2 * np.pi / w / E.rho
    X = E.to_x(Y)
    # closure segment by segment: integrate from each node to the next
    seg = []
    for j in range(0, M, 8):
        r_ = solve_ivp(lambda t, x: E.G(x), [0, T / M], X[:, j], method='DOP853', rtol=1e-12,
                       atol=1e-14 * E.sc)
        seg.append(np.abs((r_.y[:, -1] - X[:, (j + 1) % M]) / E.sc).max())
    # monodromy in reverse time: eigenvalues 1, 1/m (m the stable multiplier) and two small ones
    def rhs(t, z):
        return np.r_[E.G(z[:4]), (jac_at(E, z[:4]) @ z[4:].reshape(4, 4)).ravel()]
    rb = solve_ivp(rhs, [0, -T], np.r_[X[:, 0], np.eye(4).ravel()], method='DOP853', rtol=1e-9,
                   atol=np.r_[1e-12 * E.sc, 1e-9 * np.ones(16)])
    Mb = rb.y[4:, -1].reshape(4, 4)
    ev, evec = np.linalg.eig(Mb)
    o = np.argsort(-np.abs(ev))
    return dict(Y=Y, w=w, T=T, X=X, colloc=r, closure=float(max(seg)), back_mult=ev[o], back_vec=evec[:, o])


def mu_zero_points(E, ob):
    """Points of the orbit where mu = 0, from the Fourier interpolant (dense phase grid)."""
    Y = ob['Y']; n = 20000
    Yh = np.fft.fft(Y, axis=1)
    Mfull = Y.shape[1]
    kk = np.fft.fftfreq(Mfull, 1.0 / Mfull)
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Yd = np.real(np.exp(1j * np.outer(ph, kk)) @ Yh.T / Mfull).T     # 4 x n
    Xd = E.to_x(Yd)
    s = np.sign(Xd[3]); idx = np.where(s[:-1] * s[1:] < 0)[0]
    return [dict(phase=float(ph[i]), k=float(Xd[0, i] / E.ks), c=float(Xd[1, i] / E.cs)) for i in idx], Xd


orbits = {}
mk = lambda eta: Econ(eta=eta, **P)
Yg = wg = None; par = etaH
for amp in (0.005, 0.01, 0.02, 0.03, 0.04):
    t0 = time.time()
    a_, par, Yg, wg, rr = orbit_branch(mk, par, [amp], M, Yg, wg)[-1]
    E = mk(par)
    ob = orbit(E, Yg, wg)
    zs, Xd = mu_zero_points(E, ob)
    kmin, kmax = Xd[0].min(), Xd[0].max()
    a_orb = E.up(Xd[1]) * Xd[0]
    KK, AA = np.meshgrid(np.linspace(kmin, kmax, 41), np.linspace(a_orb.min(), a_orb.max(), 41))
    worst = max(np.nanmax(E.H0_concavity(KK, AA, *E.costates_ka(Xd[:, j]))) for j in range(0, Xd.shape[1], 50))
    W = value_periodic(E, ob['X'][:, 0], ob['T'])
    orbits[amp] = dict(eta=E.eta, eta_over_etaH=E.eta / etaH, period_years=YRS(ob['T'], E),
                       closure=ob['closure'], colloc=rr,
                       k_range=[float(kmin / E.ks), float(kmax / E.ks)],
                       c_range=[float(Xd[1].min() / E.cs), float(Xd[1].max() / E.cs)],
                       mu_range=[float(Xd[3].min() / E.sc[3]), float(Xd[3].max() / E.sc[3])],
                       tau_range=[float(E.tau(Xd).min()), float(E.tau(Xd).max())],
                       hours_range=[float(E.aux(Xd)[2].min()), float(E.aux(Xd)[2].max())],
                       stable_multiplier=float(1 / abs(ob['back_mult'][0])),
                       back_mult=np.abs(ob['back_mult']).tolist(), mu_zero=zs,
                       H0_box_max_eig=float(worst), W=float(W), seconds=time.time() - t0)
    print(amp, {k: v for k, v in orbits[amp].items() if k != 'mu_zero'}, flush=True)
    orbits[amp]['_ob'] = ob
res['orbits'] = {str(k): {kk: vv for kk, vv in v.items() if kk != '_ob'} for k, v in orbits.items()}
json.dump(res, open(os.path.join(OUT, 'kls_labour_partial.json'), 'w'), indent=1, default=float)

# 3. the candidate path on the stable manifold of one orbit -----------------------------------------------------
# the largest orbit on which H^0 is concave on its box
ok = [a for a in orbits if orbits[a]['H0_box_max_eig'] < 0]
AMP = max(ok) if ok else min(orbits)
res['chosen_amp'] = AMP
E = Econ(eta=orbits[AMP]['eta'], **P); ob = orbits[AMP]['_ob']
vs = np.real(ob['back_vec'][:, 0]); vs = vs / np.linalg.norm(vs / E.sc)
x_or = ob['X'][:, 0]
half = 0.5 * (orbits[AMP]['k_range'][1] - orbits[AMP]['k_range'][0])
t0 = time.time()
PTH = cm_path(E, x_or, ob['T'], frac=0.5, keep=4, kind='mu')
x0 = PTH['x0']; tt2, Xp2 = PTH['t'], PTH['X']
Wpath = path_value(E, PTH, value_periodic(E, x_or, ob['T']))
print('path computed', time.time() - t0, 'periods', PTH['periods'], flush=True)
# concavity on the box of the path and the orbit, at every costate pair along both
Xall = np.concatenate([Xp2, mu_zero_points(E, ob)[1]], axis=1)
a_all = E.up(Xall[1]) * Xall[0]
KK, AA = np.meshgrid(np.linspace(Xall[0].min(), Xall[0].max(), 41), np.linspace(a_all.min(), a_all.max(), 41))
worst = max(np.nanmax(E.H0_concavity(KK, AA, *E.costates_ka(Xall[:, j]))) for j in range(0, Xall.shape[1], 40))
# spot check of the closed-form Hessian against finite differences of H^0 at points of the box
spot = []
for j in (0, Xall.shape[1] // 3, 2 * Xall.shape[1] // 3):
    Lc, kc = E.costates_ka(Xall[:, j])
    spot.append([float(E.H0_concavity(KK[5, 7], AA[5, 7], Lc, kc)), float(H0_check(E, KK[5, 7], AA[5, 7], Lc, kc))])
tau_p = E.tau(Xp2); hrs = E.aux(Xp2)[2]
first = tt2 <= ob['T']
res['path'] = dict(eta=E.eta, k0=float(x0[0] / E.ks), c0=float(x0[1] / E.cs), mu0=float(x0[3] / E.sc[3]),
                   periods_computed=float(PTH['periods']), years_computed=YRS(PTH['tau0'], E),
                   start_fraction=float(PTH['amp_end']), W=float(Wpath),
                   weight_after_computed=float(np.exp(-E.rho * PTH['tau0'])),
                   tau_range_first_period=[float(tau_p[first].min()), float(tau_p[first].max())],
                   hours_range_first_period=[float(hrs[first].min()), float(hrs[first].max())],
                   k_range_first_period=[float(Xp2[0, first].min() / E.ks), float(Xp2[0, first].max() / E.ks)],
                   H0_box_max_eig=float(worst), H0_spot_check=spot,
                   box_k=[float(Xall[0].min() / E.ks), float(Xall[0].max() / E.ks)],
                   box_c=[float(Xall[1].min() / E.cs), float(Xall[1].max() / E.cs)])
# the plan that follows the orbit from a point where mu = 0
zA = orbits[AMP]['mu_zero'][0]
Yh = np.fft.fft(ob['Y'], axis=1); kk = np.fft.fftfreq(M, 1.0 / M)
xA = E.to_x(np.real(np.exp(1j * zA['phase'] * kk) @ Yh.T / M))
res['path']['orbit_mu_zero_start'] = dict(k0=float(xA[0] / E.ks), mu0=float(xA[3] / E.sc[3]),
                                          W=float(value_periodic(E, xA, ob['T'])))
res['units'] = dict(time='1/rho', ms=E.ms, cs=E.cs, ks=E.ks, Sc=E.ms * E.cs / E.rho)
print('path', res['path'], flush=True)

# 4. thresholds of Proposition 11 against eta ---------------------------------------------------------------
def BG(theta, sig, omega, eta):
    """B and G of Proposition 11 (example (i)); G from the ratio at the Hopf point at eps = 1."""
    x = 1 / eta + omega
    B = (x * (1 + sig * (1 - theta)) + theta * (1 - (2 - sig) * omega)) / (x + theta)
    S = 1 / eta + omega + theta
    Pp = (1 - theta) / (theta * omega * (1 / eta + theta))
    D = Pp * (1 - theta) * x * (1 - sig) / sig ** 2
    G = B + sig * (np.sqrt(1 + 4 * D) - 1) / (Pp * S)      # sigma/Gamma (sqrt(1+4D)-1), Gamma = P S
    return B, G


def BG_check(theta, sig, omega, eta):
    """G from the Jacobian of the nonlinear system (compliant capitalists): R_H - 1 = (1 - sigma) G."""
    g = lambda R: critical_real_part(Econ(theta=theta, omega=omega, eta=eta, util='exp', sig=sig, R=R,
                                          rho=theta))
    RH = brentq(g, 0.2, 6.0, xtol=1e-12)
    return (RH - 1) / (1 - sig)


etas = np.geomspace(0.01, 100, 81)
curves = {}
for name, (th, sg, om) in dict(compliant=(0.3, 0.5, 1.0), E1=(0.9, 0.3, 20.0)).items():
    B, G = np.array([BG(th, sg, om, e) for e in etas]).T
    curves[name] = dict(theta=th, sig=sg, omega=om, eta=etas.tolist(), B=B.tolist(), G=G.tolist(),
                        G_check=[[e, float(BG(th, sg, om, e)[1]), BG_check(th, sg, om, e)] for e in (0.25, 1.0, 4.0)])
    # Frisch elasticity at which G = 1 (test (T) holds at the Hopf point beyond it) and G = 0 (Hopf at R = 1)
    for lev in (1.0, 0.0):
        gfun = lambda e: BG(th, sg, om, e)[1] - lev
        if gfun(etas[0]) > 0 > gfun(etas[-1]):
            curves[name][f'eta_G{int(lev)}'] = brentq(gfun, etas[0], etas[-1], xtol=1e-12)
        else:
            curves[name][f'eta_G{int(lev)}'] = None
    curves[name]['G_inf'] = float(BG(th, sg, om, 1e9)[1]); curves[name]['G_0'] = float(BG(th, sg, om, 1e-6)[1])
    curves[name]['B_inf'] = float(BG(th, sg, om, 1e9)[0])
    print(name, {k: v for k, v in curves[name].items() if k not in ('eta', 'B', 'G')}, flush=True)
res['curves'] = curves

# smallest capital share at which G(infinity) < 1 at the compliant sigma and omega (closed form by bisection)
gi = lambda th: BG(th, 0.5, 1.0, 1e9)[1] - 1.0
res['theta_G1_compliant'] = brentq(gi, 0.05, 0.95, xtol=1e-12) if gi(0.05) * gi(0.95) < 0 else None
print('theta at which G(inf) = 1, compliant sigma and omega:', res['theta_G1_compliant'])

json.dump(res, open(os.path.join(OUT, 'kls_labour.json'), 'w'), indent=1, default=float)
np.savez_compressed(os.path.join(OUT, 'kls_labour.npz'), path_t=tt2, path_X=Xp2, orbit_X=mu_zero_points(E, ob)[1],
                    orbit_start=x_or, period=ob['T'], xA=xA,
                    xs=E.xs, sc=E.sc, ks=E.ks, cs=E.cs, rho=E.rho, path_tau=tau_p, path_hours=hrs,
                    orbit_tau=E.tau(mu_zero_points(E, ob)[1]))
print('wrote kls_labour.json, kls_labour.npz')
