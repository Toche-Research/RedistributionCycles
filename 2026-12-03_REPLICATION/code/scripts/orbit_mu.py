"""Costate of capitalists' consumption along the periodic orbits of the paper.

Recomputes, with the paper's own code (code/rediscycles, imported unchanged; nothing is written there),
the two branches of periodic orbits of Section 5 of the paper: the "compliant" branch (exponential
capitalists, Figure 6) and the "resistant" branch (subsistence level, Figure 8), exactly as
code/scripts/run_all.py computes them, and records on every orbit the range of mu/mu*, where mu is the
costate of capitalists' consumption. The proposition on the non-optimality of orbits needs
mu to stay away from zero on an orbit. Output: out/orbit_mu.json (in this folder).
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))  # code/, for the rediscycles package
from rediscycles.model import make_economy
from rediscycles.analysis import stats_separable, stats_exogenous, kappa_d
from rediscycles.dynamics import hopf_in_parameter, periodic_orbit_branch

RHO = 0.04
KLS = dict(theta=0.3, sigma=0.5, omega=1.0, ratio=1.9107)   # as in run_all.py
SUB_SIGMA, SUB_CYCLE = 0.75, dict(share=0.5, ratio=0.6)       # as in run_all.py


def branch(e, ss, etaH, amps):
    out, guess = [], None
    for a in amps:
        sol = periodic_orbit_branch(e, a * ss['k'], param='eta', n=160, tol=1e-7, guess=guess)
        assert sol.status == 0, (a, sol.message)
        Y = sol.sol(np.linspace(0, 1, 401))
        r = Y[3] / ss['x'][3]
        lam = Y[2] / ss['x'][2]
        out.append(dict(amp=a, T=float(sol.p[0]), eta=float(sol.p[1]), mu_min=float(r.min()), mu_max=float(r.max()),
                        lam_min=float(lam.min()), lam_max=float(lam.max())))
        guess = (sol.sol(np.linspace(0, 1, 160)), list(sol.p))
        e.V.eta = etaH; e.V.normalise(ss['w'], ss['cL'], ss['l'])
    return out


def compliant():
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    kd = lambda eta: kappa_d(stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, eta), sig, eps=1.0, ratio=ratio)
    etaH = hopf_in_parameter(kd, 0.02, 1.0)
    e = make_economy(RHO, th, sig, 1.0, 'separable', omega=om, eta=etaH, ratio=ratio, cara=True)
    ss = e.steady_state()
    return dict(etaH=etaH, mu_star=float(ss['x'][3]), orbits=branch(e, ss, etaH, [0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.10, 0.11, 0.12]))


def resistant():
    th, om, sg = KLS['theta'], KLS['omega'], SUB_SIGMA
    share, ratio = SUB_CYCLE['share'], SUB_CYCLE['ratio']
    eps = -share / (1.0 - share)
    etaH = hopf_in_parameter(lambda e: kappa_d(stats_separable(th, om, e), sg, eps=eps, ratio=ratio), 0.01, 500.0)
    e = make_economy(RHO, th, sg, 1.0, 'separable', omega=om, eta=etaH, subs_share=share, ratio=ratio)
    ss = e.steady_state()
    return dict(etaH=etaH, mu_star=float(ss['x'][3]), orbits=branch(e, ss, etaH, [0.01, 0.02, 0.04, 0.06, 0.08]))


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, '..', 'out', 'data'), exist_ok=True)
    res = dict(compliant=compliant(), resistant=resistant())
    json.dump(res, open(os.path.join(HERE, '..', 'out', 'data', 'orbit_mu.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
