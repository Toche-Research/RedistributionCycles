"""Macros for the paper: every number in the text on the
example of Kemp, Long and Shimomura and on optimal orbits with elastic hours.
Reads code/out/data/kls_orbits.json, kls_labour.json, kls_direct_S1.json, kls_direct_Q.json, kls_direct_E1.json,
kls_e1_checks.json and kls_floor_S1.json, kls_floor_Q.json;
computes the fourth derivatives of technology at k* in the units of Kemp, Long and Shimomura from kls_common.
Writes code/out/macros/macros_kls.tex, which the paper inputs.
Run after kls_orbits.py, kls_labour.py, kls_run_direct.py S1, Q and E1, kls_e1_checks.py and kls_floor.py S1, Q.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import Econ

D = os.path.join(HERE, '..', 'out', 'data')
OUT = os.path.join(HERE, '..', 'out', 'macros', 'macros_kls.tex')
J = lambda f: json.load(open(os.path.join(D, f)))
o, r = J('kls_orbits.json'), J('kls_labour.json')
dS, dQ, dE = J('kls_direct_S1.json'), J('kls_direct_Q.json'), J('kls_direct_E1.json')
M = {}


def mac(name, val, src):
    assert name.isalpha() and name not in M, name
    M[name] = (val, src)


f = lambda x, n: f'{x:.{n}f}'
pc = lambda x, n=1: f'{100 * x:.{n}f}'
L = o['local']
# Part 1: their example, local
mac('klsDetJ', f(L['detJ'], 4), 'kls_orbits.json local.detJ')
mac('klsDelta', f(L['delta'], 2), 'kls_orbits.json local.delta (K = c2 - rho^2 in units of rho)')
mac('klsRootIm', f(abs(L['roots'][0][1]), 3), 'kls_orbits.json local.roots')
mac('klsPsiBarComp', f(L['psi_bar'], 4), 'kls_orbits.json local.psi_bar')
mac('klsDreDpsi', f(L['dre_dpsi'], 2), 'kls_orbits.json local.dre_dpsi')
mac('klsRH', f(L['R_H'], 6), 'kls_orbits.json local.R_H')
mac('klsTestLhs', f(L['testT'][0], 4), 'kls_orbits.json local.testT')
mac('klsTestRhs', f(L['testT'][1], 1), 'kls_orbits.json local.testT')


def f4(delta):
    """f''''(k*) in the units of Kemp, Long and Shimomura: phi''''(1) with f(k) = rho k* phi(k/k*)."""
    E = Econ(rho=1.0, R=1.9107, delta=delta); ks = E.ks; h = 1e-3 * ks; g = E.f1
    return (g(ks + 2 * h) - 2 * g(ks + h) + 2 * g(ks - h) - g(ks - 2 * h)) / (2 * h ** 3) * ks ** 3 / E.rho


mac('klsCDfour', f(f4(0.0), 3), 'finite differences of kls_common.Econ.f1, completion S1')
mac('klsQfour', f(f4(-25.0 + 1.875), 1), 'finite differences of kls_common.Econ.f1, completion Q')
# Part 2: orbits and paths
S1, Q, QP = o['orbits']['S1'], o['orbits']['Q'], o['orbits']['Q_path']
mac('klsSOneR', f(S1['R'], 2), 'kls_orbits.json orbits.S1.R')
mac('klsSOnePeriod', f(S1['period_years'], 0), 'kls_orbits.json orbits.S1.period_years')
mac('klsSOneKlo', f(S1['k_range'][0], 2), 'kls_orbits.json orbits.S1.k_range')
mac('klsSOneKhi', f(S1['k_range'][1], 2), 'kls_orbits.json orbits.S1.k_range')
mac('klsSOneSub', pc(-S1['tau_range'][0]), 'kls_orbits.json orbits.S1.tau_range')
mac('klsSOneTax', pc(S1['tau_range'][1]), 'kls_orbits.json orbits.S1.tau_range')
mac('klsSOneMuLo', f(S1['mu_over_mustar'][0], 2), 'kls_orbits.json orbits.S1.mu_over_mustar')
mac('klsSOneMuHi', f(S1['mu_over_mustar'][1], 2), 'kls_orbits.json orbits.S1.mu_over_mustar')
mac('klsQR', f(Q['R'], 2), 'kls_orbits.json orbits.Q.R')
mac('klsQPeriod', f(Q['period_years'], 0), 'kls_orbits.json orbits.Q.period_years')
mac('klsQMult', f(QP['stable_multiplier'], 2), 'kls_orbits.json orbits.Q_path.stable_multiplier')
lo = min(QP['mu_over_mustar'][0], Q['mu_over_mustar'][0]); hi = max(QP['mu_over_mustar'][1], Q['mu_over_mustar'][1])
mac('klsQMuLo', f(lo, 2), 'kls_orbits.json orbits.Q and Q_path, mu_over_mustar (both)')
mac('klsQMuHi', f(hi, 2), 'kls_orbits.json orbits.Q and Q_path, mu_over_mustar (both)')


def fine(d):
    return d['runs'][sorted(d['runs'], key=float)[0]]          # the smaller step


mac('klsSOneGain', pc(fine(dS)['gain_ce_best_over_candidate'], 2), 'kls_direct_S1.json, smaller step')
mac('klsQGain', pc(fine(dQ)['gain_ce_best_over_candidate'], 2), 'kls_direct_Q.json, smaller step')
mac('klsGainDisc', pc(max(dS['disc_change_gain'], dQ['disc_change_gain']), 3), 'kls_direct_S1/Q.json disc_change_gain')
# Part 3: economy E1
P, H, A = r['params'], r['hopf'], r['orbits'][str(r['chosen_amp'])]
pth = r['path']
mac('eoTheta', f(P['theta'], 1), 'kls_labour.py parameters')
mac('eoSigma', f(P['sig'], 1), 'kls_labour.py parameters')
mac('eoOmega', f(P['omega'], 0), 'kls_labour.py parameters')
mac('eoEtaH', f(H['etaH'], 3), 'kls_labour.json hopf.etaH')
mac('eoSpeed', f(H['speed_dlneta'], 4), 'kls_labour.json hopf.speed_dlneta')
mac('eoLone', f(H['l1'], 3), 'kls_labour.json hopf.l1')
mac('eoPeriodH', f(H['period_years'], 0), 'kls_labour.json hopf.period_years')
mac('eoEta', f(A['eta'], 3), 'kls_labour.json orbits[chosen].eta')
mac('eoPeriod', f(A['period_years'], 0), 'kls_labour.json orbits[chosen].period_years')
mac('eoKlo', f(A['k_range'][0], 3), 'kls_labour.json orbits[chosen].k_range')
mac('eoKhi', f(A['k_range'][1], 3), 'kls_labour.json orbits[chosen].k_range')
mac('eoSub', pc(-A['tau_range'][0], 2), 'kls_labour.json orbits[chosen].tau_range')
mac('eoTax', pc(A['tau_range'][1], 2), 'kls_labour.json orbits[chosen].tau_range')
mac('eoHlo', f(A['hours_range'][0], 3), 'kls_labour.json orbits[chosen].hours_range')
mac('eoHhi', f(A['hours_range'][1], 3), 'kls_labour.json orbits[chosen].hours_range')
mac('eoMult', f(A['stable_multiplier'], 4), 'kls_labour.json orbits[chosen].stable_multiplier')
mac('eoKzero', f(pth['k0'], 3), 'kls_labour.json path.k0')
# concavity of H^0 on the rectangle of orbit and path enlarged on each side by 2 per cent of its width
# (kls_e1_checks.py; the smallest rectangle has the orbit's extreme points on its boundary)
X1 = J('kls_e1_checks.json'); BX = X1['box'][str(X1['box_frac'])]
assert BX['max_eig'] < 0, BX
mac('eoBoxPct', f(100 * X1['box_frac'], 0), 'kls_e1_checks.json box_frac')
mac('eoHmax', f(BX['max_eig'], 4), 'kls_e1_checks.json box[box_frac].max_eig (41 and 121 grids)')
mac('eoHmaxTight', f(X1['box']['0.0']['max_eig'], 4), 'kls_e1_checks.json box[0].max_eig (smallest rectangle)')
# global bound from k0: the candidate's distance from the upper bound V_rest + m*(k0 - k*) on every plan
GB = X1['global']; assert GB['best_below_bound'] and GB['gap_ce'] > 0, GB
mac('eoGlobalGap', pc(GB['gap_ce'], 4), 'kls_e1_checks.json global.gap_ce')
mac('eoExactCoarse', pc(GB['best_minus_exact'][0], 4), 'kls_e1_checks.json global.best_minus_exact (larger step)')
mac('eoExactFine', pc(GB['best_minus_exact'][1], 4), 'kls_e1_checks.json global.best_minus_exact (smaller step)')
mac('eoExactRatio', f(GB['best_minus_exact_ratio'], 1), 'kls_e1_checks.json global.best_minus_exact_ratio')
# bias close to one: the interval of R over which mu still changes sign on the orbit of E1 (and H^0 concave)
BI = X1['bias']
assert BI['H0_max_eig_where_mu_vanishes'] < 0, BI
mac('eoBiasLo', f(BI['R_lo'], 3), 'kls_e1_checks.json bias.R_lo')
mac('eoBiasHi', f(BI['R_hi'], 3), 'kls_e1_checks.json bias.R_hi')
mac('eoBiasHalf', f(BI['half_width'], 3), 'kls_e1_checks.json bias.half_width')
mac('eoBiasFirst', f(BI['first_order'], 3), 'kls_e1_checks.json bias.first_order')
mac('eoMuLo', f(-A['mu_range'][0], 4), 'kls_labour.json orbits[chosen].mu_range (minus the minimum, units m*/rho)')
mac('eoMuHi', f(A['mu_range'][1], 4), 'kls_labour.json orbits[chosen].mu_range (maximum, units m*/rho)')
# domination without spells of low consumption: the gain over the candidate with c >= 0.5 c* and 0.8 c*
FL = [J(f'kls_floor_{c}.json') for c in ('S1', 'Q')]
fg = [fine(x)['floors'][str(fl)]['gain_ce'] for x in FL for fl in (0.5, 0.8)]
assert min(fg) > 0
for x in FL:
    for r_ in x['runs'].values():
        for v in r_['floors'].values():
            assert abs(v['k0_err']) < 1e-8, v
mac('klsFloorGainLo', pc(min(fg), 2), 'kls_floor_S1/Q.json, smaller step, floors 0.5 and 0.8')
mac('klsFloorGainHi', pc(max(fg), 2), 'kls_floor_S1/Q.json, smaller step, floors 0.5 and 0.8')
mac('klsFloorQ', pc(min(fine(FL[1])['floors'][str(fl)]['gain_ce'] for fl in (0.5, 0.8)), 2),
    'kls_floor_Q.json, smaller step, the smaller of the two gains')
mac('klsFloorSOne', pc(min(fine(FL[0])['floors'][str(fl)]['gain_ce'] for fl in (0.5, 0.8)), 2),
    'kls_floor_S1.json, smaller step, the smaller of the two gains')
# E1: the best plan found falls short of the candidate on the same grid; the shortfall at the two step sizes and
# its ratio (four for a second-order discretization error)
rr = sorted(dE['runs'].items(), key=lambda z: -float(z[0]))
gc, gf = rr[0][1]['gain_ce_best_over_candidate'], rr[1][1]['gain_ce_best_over_candidate']
assert gc < 0 and gf < 0, (gc, gf)
mac('eoGapCoarse', pc(-gc, 4), 'kls_direct_E1.json, larger step: candidate minus best plan found')
mac('eoGapFine', pc(-gf, 4), 'kls_direct_E1.json, smaller step: candidate minus best plan found')
mac('eoGapRatio', f(gc / gf, 1), 'kls_direct_E1.json, ratio of the two shortfalls')
for d_ in (dS, dQ, dE):                      # every start reached the same plan, to 1e-9 in CE, at each step
    for h_, r_ in d_['runs'].items():
        gs = [v['gain_ce'] for v in r_['starts'].values() if v.get('gain_ce') is not None]
        assert len(gs) == 4 and max(gs) - min(gs) < 1e-8, (d_['case'], h_, gs)
zs = [fine(d_)['best_low_c_share'] for d_ in (dS, dQ)]
mac('klsZeroLo', pc(min(zs), 0), 'kls_direct_S1/Q.json best_low_c_share (smaller step)')
mac('klsZeroHi', pc(max(zs), 0), 'kls_direct_S1/Q.json best_low_c_share (smaller step)')
C = r['curves']
mac('docGzero', f(C['compliant']['G_0'], 2), 'kls_labour.json curves.compliant.G_0')
mac('docGinf', f(C['compliant']['G_inf'], 2), 'kls_labour.json curves.compliant.G_inf')
mac('docThetaGone', f(r['theta_G1_compliant'], 2), 'kls_labour.json theta_G1_compliant')
# the fall in G from fixed hours to perfectly elastic hours at the compliant parameters, by term of
# G = 1 + sigma k|F_k|/rho - (2 - sigma) F_r + (sigma/Gamma)(sqrt(1 + 4 det J/rho^4) - 1)  (closed forms of
# Proposition prop:examples(a): F_r = omega theta/(x + theta), k|F_k|/rho = (1 - theta) x/(x + theta))
def _terms(theta, sig, omega, eta):
    x = 1 / eta + omega
    t1 = sig * (1 - theta) * x / (x + theta)
    t2 = (2 - sig) * omega * theta / (x + theta)
    S_ = 1 / eta + omega + theta; P_ = (1 - theta) / (theta * omega * (1 / eta + theta))
    t3 = sig * (np.sqrt(1 + 4 * P_ * (1 - theta) * x * (1 - sig) / sig ** 2) - 1) / (P_ * S_)
    return t1, t2, t3, 1 + t1 - t2 + t3
_c = C['compliant']; a0 = _terms(_c['theta'], _c['sig'], _c['omega'], 1e-9); a1 = _terms(_c['theta'], _c['sig'], _c['omega'], 1e9)
assert abs(a0[3] - _c['G_0']) < 1e-6 and abs(a1[3] - _c['G_inf']) < 1e-6, (a0, a1, _c['G_0'], _c['G_inf'])
_fall = a0[3] - a1[3]
mac('docFrShare', pc((a1[1] - a0[1]) / _fall, 0), 'closed forms at the compliant parameters: share of the F_r term in the fall of G')
mac('docFrFall', f(a1[1] - a0[1], 2), 'closed forms: rise of (2 - sigma) F_r from fixed to perfectly elastic hours')
mac('docFkFall', f(a0[0] - a1[0], 2), 'closed forms: fall of sigma k|F_k|/rho')
mac('docDetFall', f(a0[2] - a1[2], 2), 'closed forms: fall of the determinant term of G')
mac('docGfall', f(_fall, 2), 'closed forms: fall of G')
# the limit of G as eta -> infinity falls with theta on a grid (sigma = 0.5, omega = 1): checked here
def _G(theta, sig=0.5, omega=1.0, eta=1e9):
    x = 1 / eta + omega; B = (x * (1 + sig * (1 - theta)) + theta * (1 - (2 - sig) * omega)) / (x + theta)
    S_ = 1 / eta + omega + theta; P_ = (1 - theta) / (theta * omega * (1 / eta + theta))
    return B + sig * (np.sqrt(1 + 4 * P_ * (1 - theta) * x * (1 - sig) / sig ** 2) - 1) / (P_ * S_)
_th = np.linspace(0.01, 0.99, 981)
assert np.all(np.diff([_G(t) for t in _th]) < 0), 'G(infinity) not monotone in theta on the grid'

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w') as fh:
    fh.write('% Generated by code/scripts/kls_macros.py. Do not edit.\n')
    for k, (v, src) in M.items():
        fh.write(f'\\newcommand{{\\{k}}}{{{v}}}% {src}\n')
print(open(OUT).read())
