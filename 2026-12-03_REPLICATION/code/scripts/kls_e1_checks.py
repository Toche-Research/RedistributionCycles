"""Economy E1: three checks. Reads code/out/data/kls_labour.json, kls_labour.npz and kls_direct_E1.json (run kls_labour.py
and kls_run_direct.py E1 first). Writes code/out/data/kls_e1_checks.json.

  1. Concavity of H^0 on an enlarged box. The smallest rectangle in (k, a), a = u'(c) k, that contains
     the orbit and the candidate path has the extreme points of the orbit on its boundary, while Propositions
     prop:suff and prop:optorbit(ii) need them in the interior. Each side of the rectangle is moved outward by a
     share of the rectangle's width in that coordinate (0, 2 and 5 per cent), and the largest scaled eigenvalue
     of the Hessian of H^0 is computed on a 41 x 41 grid at every 40th costate pair along orbit and path, and on
     a 121 x 121 grid at every 10th pair.
  2. A global bound. The bound (eq:bound) of Proposition prop:bias, proved from k0 = k*, holds from
     any k0 with m* k0 in place of m* k* (the integration by parts is the only step that uses k0): every plan
     from k0 has J <= V_rest + m*(k0 - k*) + g/rho - int e^{-rho t} D(c) dt, and g = 0 at a bias of one. The gap
     between this bound and the candidate's exact welfare, in per cent of consumption (the unit of
     kls_run_direct.py), bounds by how much any plan from k0 can improve on the candidate.
  3. Bias close to one. With isoelastic capitalists (eps = 0), the bias does not enter the
     condition for complete instability (Proposition prop:biasloc(i)), so the Hopf point in eta is the same at
     every bias; this is checked. At the eta of the orbit of Observation obs:optorbit, the closed orbit is
     continued in the bias R, and the range of R around one is found over which mu still changes sign on the
     orbit and H^0 is concave on the enlarged box of the orbit at its costates. The first-order estimate
     |R - 1| < min(-mu_min, mu_max) (1 - sigma)/sigma (mu in units of m*/rho, from mu* = -sigma (R - 1) m* /
     (rho (1 - sigma))) is reported beside it.
"""
import os, sys, json, time, warnings
import numpy as np
from scipy.optimize import brentq
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import Econ, orbit_solve, critical_real_part

OUT = os.path.join(HERE, '..', 'out', 'data')
r = json.load(open(os.path.join(OUT, 'kls_labour.json')))
d = np.load(os.path.join(OUT, 'kls_labour.npz'))
dE = json.load(open(os.path.join(OUT, 'kls_direct_E1.json')))
P = dict(r['params']); P['eta'] = r['path']['eta']
E = Econ(**P)
res = dict(params=P)
M = 128


def box_check(E, X, frac, n, every):
    """Largest scaled eigenvalue of the Hessian of H^0 on the rectangle of the (k, a) of X, each side moved out
    by frac of the width, on an n x n grid, at every `every`-th costate pair of X."""
    a = E.up(X[1]) * X[0]
    k0, k1, a0, a1 = X[0].min(), X[0].max(), a.min(), a.max()
    dk, da = frac * (k1 - k0), frac * (a1 - a0)
    KK, AA = np.meshgrid(np.linspace(k0 - dk, k1 + dk, n), np.linspace(a0 - da, a1 + da, n))
    worst = max(np.nanmax(E.H0_concavity(KK, AA, *E.costates_ka(X[:, j]))) for j in range(0, X.shape[1], every))
    return float(worst), [float((k0 - dk) / E.ks), float((k1 + dk) / E.ks)], \
        [float((a0 - da) / (E.up(E.cs) * E.ks)), float((a1 + da) / (E.up(E.cs) * E.ks))]


# 1. enlarged box --------------------------------------------------------------------------------------------
Xall = np.concatenate([d['path_X'], d['orbit_X']], axis=1)
res['box'] = {}
for frac in (0.0, 0.02, 0.05):
    w41, kb, ab = box_check(E, Xall, frac, 41, 40)
    w121, _, _ = box_check(E, Xall, frac, 121, 10)
    res['box'][str(frac)] = dict(max_eig_41=w41, max_eig_121=w121, max_eig=max(w41, w121), k_box=kb, a_box=ab)
    print('box', frac, res['box'][str(frac)], flush=True)
res['box_frac'] = 0.02

# 2. global bound from k0 --------------------------------------------------------------------------------------
k0 = d['path_X'][0, 0]
W_bound = E.rest_value() + E.ms * (k0 - E.ks)
W_cand = r['path']['W']
runs = sorted(dE['runs'].items(), key=lambda z: -float(z[0]))
res['global'] = dict(k0=float(k0 / E.ks), ce_bound=E.ce(W_bound), ce_candidate=E.ce(W_cand),
                     gap_ce=E.ce(W_bound) - E.ce(W_cand),
                     # the best plans found by the direct method satisfy the bound
                     ce_best=[rr['ce_best'] for _, rr in runs],
                     best_below_bound=bool(all(rr['ce_best'] <= E.ce(W_bound) for _, rr in runs)),
                     # E1 comparison against the candidate's exact value: best plan found minus
                     # candidate, at the two step sizes, and the error of the discretized candidate in k(0)
                     best_minus_exact=[rr['ce_best'] - dE['ce_candidate_continuous'] for _, rr in runs],
                     k0_err_candidate=[rr['k0_err_candidate'] for _, rr in runs])
g = res['global']
g['best_minus_exact_ratio'] = g['best_minus_exact'][0] / g['best_minus_exact'][1]
print('global', g, flush=True)

# 3. bias close to one ------------------------------------------------------------------------------------------
etaH = r['hopf']['etaH']
res['bias'] = dict(hopf_real_part_at_etaH={str(R): float(critical_real_part(Econ(**{**P, 'eta': etaH, 'R': R})))
                                            for R in (0.95, 1.0, 1.05)})
mu_lo, mu_hi = r['orbits'][str(r['chosen_amp'])]['mu_range']
res['bias']['first_order'] = float(min(-mu_lo, mu_hi) * (1 - P['sig']) / P['sig'])

# orbit at R = 1 on 128 nodes, started at the point where k crosses k* upward
Xd = d['orbit_X']; n = Xd.shape[1]
i0 = int(np.where((Xd[0, :-1] < E.ks) & (Xd[0, 1:] >= E.ks))[0][0])
Xr = np.roll(Xd, -i0, axis=1)
ph = np.linspace(0, 1, n, endpoint=False); phM = np.linspace(0, 1, M, endpoint=False)
Y0 = E.to_y(np.array([np.interp(phM, ph, Xr[i], period=1) for i in range(4)]))
w0 = 2 * np.pi / (float(d['period']) * E.rho)


def orbit_at(R, Yg, wg):
    Er = Econ(**{**P, 'R': R})
    Y, w, err = orbit_solve(Er, Er.to_y(E.to_x(Yg)) if Yg is not None else None, wg, M)
    # dense interpolation of the orbit
    Yh = np.fft.fft(Y, axis=1); kk = np.fft.fftfreq(M, 1.0 / M)
    phd = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    Xo = Er.to_x(np.real(np.exp(1j * np.outer(phd, kk)) @ Yh.T / M).T)
    mu = Xo[3] / Er.sc[3]
    h0, _, _ = box_check(Er, Xo, res['box_frac'], 41, 20)
    amp = float((Xo[0].max() - Xo[0].min()) / (2 * Er.ks))
    return dict(R=R, mu_min=float(mu.min()), mu_max=float(mu.max()), mustar=float(Er.mus / Er.sc[3]),
                H0_max_eig=h0, k_amp=amp, colloc=err, period_years=2 * np.pi / w / Er.rho * Er.rho / 0.04), \
        E.to_y(Er.to_x(Y)), w


t0 = time.time()
o1, Y1, w1 = orbit_at(1.0, Y0, w0)
print('R = 1', o1, time.time() - t0, flush=True)
assert abs(o1['mu_min'] - mu_lo) < 1e-4 and abs(o1['mu_max'] - mu_hi) < 1e-4, (o1, mu_lo, mu_hi)
res['bias']['orbits'] = [o1]
cache = {1.0: (Y1, w1)}


def margin(R):
    """Positive while mu changes sign on the orbit at bias R: min(-mu_min, mu_max)."""
    near = min(cache, key=lambda x: abs(x - R))
    o, Y, w = orbit_at(R, *cache[near])
    cache[R] = (Y, w); res['bias']['orbits'].append(o)
    print('R', R, o, flush=True)
    return min(-o['mu_min'], o['mu_max'])


for sgn in (1, -1):
    Rs = [1 + sgn * s for s in (0.01, 0.02, 0.03, 0.04, 0.05)]
    prev = 1.0
    for R in Rs:
        if margin(R) < 0:
            Rc = brentq(margin, min(prev, R), max(prev, R), xtol=1e-5)
            res['bias']['R_hi' if sgn > 0 else 'R_lo'] = Rc
            break
        prev = R
res['bias']['orbits'].sort(key=lambda o: o['R'])
inside = [o for o in res['bias']['orbits'] if o['mu_min'] < 0 < o['mu_max']]
res['bias']['H0_max_eig_where_mu_vanishes'] = max(o['H0_max_eig'] for o in inside)
res['bias']['half_width'] = min(res['bias']['R_hi'] - 1, 1 - res['bias']['R_lo'])
print('bias', {k: v for k, v in res['bias'].items() if k != 'orbits'}, flush=True)

json.dump(res, open(os.path.join(OUT, 'kls_e1_checks.json'), 'w'), indent=1, default=float)
print('wrote kls_e1_checks.json')
