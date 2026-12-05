"""Macros for the paper: every number of the text computed by the runs in code/runs/.

Reads the stored outputs of the runs in code/runs/ and the costate check of this folder; writes
code/out/macros/macros_runs.tex only, which the paper inputs.

Sources (each macro below names its own):
  code/runs/bias_labour/out/local.json          Proposition A, local thresholds R_loc and R_H (Table A of runs/bias_labour/out/tables.md)
  code/runs/bias_labour/out/bound.json          Proposition B1, the bound (Table B of runs/bias_labour/out/tables.md)
  code/runs/bias_labour/out/dbisect.log         R_Z, direct method (Table C of runs/bias_labour/out/tables.md)
  code/runs/bias_labour/out/cycle_direct.log
  code/runs/bias_labour/out/direct/*.npz        the computed cycles (Table D of runs/bias_labour/out/tables.md)
  code/runs/bias_labour/bound.py (rerun)        the bound at the bias of Table D
  code/runs/corners/out/pts/*.json              the paper's three parameter sets on the value-function grid
  code/runs/corners/out/direct/*.json           the corner with a subsistence level (direct method)
  code/runs/ces_crra/out/summary.json           isoelastic capitalists (convergent path against the best plan found)
  code/out/data/orbit_mu.json           mu along the periodic orbits of the paper (orbit_mu.py)
"""
import os, sys, json, glob, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))  # the paper's root: code/scripts -> RedistributionCycles
AU = os.path.join(ROOT, 'code', 'runs')
OUT = os.path.join(ROOT, 'code', 'out', 'macros', 'macros_runs.tex')
M = {}


def mac(name, val, src):
    assert name.isalpha(), name
    assert name not in M, name
    M[name] = (val, src)


f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'
f0 = lambda x: f'{x:.0f}'
pct = lambda x, n=2: f'{100 * x:.{n}f}'


def g(x):
    """A bias value as printed in the run outputs: shortest form, up to four decimals."""
    return f'{x:.4f}'.rstrip('0').rstrip('.')

# ------------------------------------------------------------------------------------------------
# Test (T) of the sufficient condition at the paper's three parameter sets (closed form,
# eps (R - 1) against 1 - sigma). The parameters are those of code/scripts/run_all.py.
SETS = dict(Compliant=dict(eps=1.0, R=1.9107, sig=0.5), Neutral=dict(eps=0.0, R=0.9, sig=0.25),
            Resist=dict(eps=-1.0, R=0.6, sig=0.75))
for k, s in SETS.items():
    mac(f'test{k}Lhs', f'{s["eps"] * (s["R"] - 1):.4f}'.rstrip('0').rstrip('.') if s['eps'] else '0', 'closed form')
    mac(f'test{k}Rhs', f'{1 - s["sig"]:g}', 'closed form')

# ------------------------------------------------------------------------------------------------
# Proposition A: local thresholds (exponential capitalists, eps = 1, theta = 0.3, omega = 1).
L = json.load(open(f'{AU}/bias_labour/out/local.json'))
def loc(theta, sig, eta):
    r = [x for x in L if x['theta'] == theta and x['sig'] == sig and x['eta'] == eta]
    assert len(r) == 1, (theta, sig, eta); return r[0]
for sig, tag in ((0.5, 'Half'), (0.75, 'ThreeQ')):
    for eta, et in ((0, 'Zero'), (5, 'Five')):
        r = loc(0.3, sig, eta)
        mac(f'Rloc{tag}{et}', f3(r['R_loc_eps+1']), 'bias_labour/out/local.json')
        mac(f'RH{tag}{et}', f3(r['R_H_eps+1']), 'bias_labour/out/local.json')
        mac(f'B{tag}{et}', f3(r['B']), 'bias_labour/out/local.json')

# ------------------------------------------------------------------------------------------------
# Proposition B1: the bound (exponential capitalists).
Bd = json.load(open(f'{AU}/bias_labour/out/bound.json'))
def bnd(sig, R):
    r = [x for x in Bd['table'] if x['sig'] == sig and x['R'] == R and x['eta'] == 0.0]
    assert len(r) == 1; return r[0]
for R, tag in ((1.2, 'OneTwo'), (1.5, 'OneFive')):
    mac(f'boundCE{tag}', f2(100 * bnd(0.5, R)['ce_bound']), 'bias_labour/out/bound.json')
mac('boundChecks', str(len(Bd['check'])), 'bias_labour/out/bound.json')
assert all(c['ok'] for c in Bd['check'])
# the bound at the bias of the computed cycles, by the study's own function (rerun)
sys.path.insert(0, f'{AU}/corners'); sys.path.insert(0, f'{AU}/bias_labour')
from hara import make
from bound import ce_bound
mac('boundCECycle', f2(100 * ce_bound(make(1, 0.5, 2.1, 0.0))['ce_bound']), 'bias_labour/bound.py, rerun')

# ------------------------------------------------------------------------------------------------
# R_Z: the bias at which the optimum from k* switches from convergence to a cycle through c = 0
# (direct method, better of two starts).
DB = {}
for l in open(f'{AU}/bias_labour/out/dbisect.log'):
    if l.startswith('{'):
        r = json.loads(l); c = r['chain']; DB[(c['sig'], c['eta'], c.get('theta', 0.3))] = r
for sig, tag in ((0.5, 'Half'), (0.75, 'ThreeQ')):
    for eta, et in ((0, 'Zero'), (5, 'Five')):
        r = DB[(sig, eta, 0.3)]
        mac(f'RZlo{tag}{et}', g(r['lo']), 'bias_labour/out/dbisect.log')
        mac(f'RZhi{tag}{et}', g(r['hi']), 'bias_labour/out/dbisect.log')
_rz = [DB[(sig, eta, 0.3)] for sig in (0.5, 0.75) for eta in (0, 5)]
mac('RZpctLo', '%d' % round(100 * (min(r['lo'] for r in _rz) - 1)), 'bias_labour/out/dbisect.log')
mac('RZpctHi', '%d' % round(100 * (max(r['hi'] for r in _rz) - 1)), 'bias_labour/out/dbisect.log')

# ------------------------------------------------------------------------------------------------
# The computed cycles (sigma(c*) = 0.5, R = 2.1, theta = 0.3), at eta = 0 and eta = 5.
tag_of = lambda spec: hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
rows = [json.loads(l) for l in open(f'{AU}/bias_labour/out/cycle_direct.log') if l.startswith('{')]
mac('cycSig', '0.5', 'design'); mac('cycR', '2.1', 'design')
for eta, et in ((0, 'Zero'), (5, 'Five')):
    grp = [d for d in rows if d['spec']['sig'] == 0.5 and d['spec']['R'] == 2.1 and d['spec']['eta'] == eta
           and d['spec'].get('theta', 0.3) == 0.3 and not d.get('cfloor')]
    best = max(grp, key=lambda d: d['W'])
    init = best['init'].split('/')[-1]
    P = np.load(f"{AU}/bias_labour/out/direct/{tag_of(best['spec'])}_{init}_800_1.npz")
    t = P['t']; m = (t > 300) & (t < 680); at = P['c'] < 0.01
    ent = t[1:][at[1:] & ~at[:-1]]; ent = ent[(ent > 100) & (ent < 700)]
    mac(f'cycPeriod{et}', f0(np.mean(np.diff(ent))), 'bias_labour direct npz')
    mac(f'cycShare{et}', f0(100 * np.mean(at[m])), 'bias_labour direct npz')
    mac(f'cycGain{et}', f2(100 * best['ce_vs_rest']), 'bias_labour/out/cycle_direct.log')
    mac(f'cycYmin{et}', f2(P['y'][m].min()), 'bias_labour direct npz')
    mac(f'cycTauZero{et}', f0(100 * np.median(P['tau'][m][at[m]])), 'bias_labour direct npz')
    mac(f'cycCmax{et}', f2(P['c'][m].max()), 'bias_labour direct npz')
    if eta == 5:
        lq = P['l'][m]
        mac('cycHoursAtZeroFive', f2(lq[at[m]].mean()), 'bias_labour direct npz')
        mac('cycHoursPosFive', f2(lq[~at[m]].mean()), 'bias_labour direct npz')

# ------------------------------------------------------------------------------------------------
# The paper's parameter sets on the grid of the corners study, and the subsistence corner.
pts = [json.load(open(f)) for f in glob.glob(f'{AU}/corners/out/pts/*.json')]
doc = sorted([d for d in pts if d['spec'].get('eps') == 1 and abs(d['spec']['R'] - 1.9107) < 1e-6 and 'kls' not in d['spec']],
             key=lambda d: d['spec'].get('eta', 0))
assert all(d['cls'] == 'cycle0' for d in doc)
sh = [d['share_at_floor'] for d in doc]
mac('docShareLo', f0(100 * min(sh)), 'corners/out/pts'); mac('docShareHi', f0(100 * max(sh)), 'corners/out/pts')
mac('docEtaMax', g(max(d['spec'].get('eta', 0) for d in doc)), 'corners/out/pts')
rec = {}
for d in pts:
    s = d['spec']
    if s.get('eps') == -1 and s['sig'] == 0.75 and abs(s['R'] - 0.6) < 1e-9:
        rec[s.get('eta', 0)] = d
assert all(d['cls'] == 'corner' for d in rec.values())
etas = sorted(rec)
mac('recTaxEtaZero', f0(100 * rec[etas[0]]['tau_end']), 'corners/out/pts')
mac('recTaxEtaMax', f0(100 * rec[etas[-1]]['tau_end']), 'corners/out/pts')
mac('recEtaMax', g(etas[-1]), 'corners/out/pts')
kls = [d for d in pts if 'kls' in d['spec']]
assert kls and all(d['cls'] == 'cycle0' for d in kls)
# subsistence family, direct method: largest R at which the best plan stays at the floor, smallest at which it is interior
dirs = [json.load(open(f)) for f in glob.glob(f'{AU}/corners/out/direct/*.json')]
byk = {}
for d in dirs:
    s = d['spec']
    if s['eps'] == -1 and s['sig'] in (0.5, 0.75):
        byk.setdefault((s['sig'], s['R']), []).append(d)
corner_R = [R for (sg, R), v in byk.items() if max(v, key=lambda x: x['W'])['share_floor_late'] > 0.5]
inter_R = [R for (sg, R), v in byk.items() if max(v, key=lambda x: x['W'])['share_floor_late'] < 0.05]
assert max(corner_R) < min(inter_R)
mac('subsCornerR', g(max(corner_R)), 'corners/out/direct'); mac('subsInteriorR', g(min(inter_R)), 'corners/out/direct')

# ------------------------------------------------------------------------------------------------
# Isoelastic capitalists (sigma < 1): every economy computed has the convergent path as the plan found.
S = json.load(open(f'{AU}/ces_crra/out/summary.json'))
iso = [d for d in S if d['econ']['kind'] == 'iso' and d['econ']['sig'] < 1]
assert all(d['verdict'] in ('I', 'I+', 'I?') for d in iso)
ip = [d for d in iso if d['verdict'] == 'I+']
mac('isoN', str(len(iso)), 'ces_crra/out/summary.json')
mac('isoNdirect', str(len(ip)), 'ces_crra/out/summary.json')
mac('isoGainMax', f'{100 * max(d["gain_over_conv"] for d in ip):.4f}', 'ces_crra/out/summary.json')

# ------------------------------------------------------------------------------------------------
# mu along the periodic orbits of Section 5 (orbit_mu.py).
O = json.load(open(os.path.join(ROOT, 'code', 'out', 'data', 'orbit_mu.json')))
for k, tag in (('compliant', 'Doc'), ('resistant', 'Rec')):
    ob = O[k]['orbits']
    mac(f'orbMuMin{tag}', f2(min(o['mu_min'] for o in ob)), 'code/out/data/orbit_mu.json')
    mac(f'orbMuMax{tag}', f2(max(o['mu_max'] for o in ob)), 'code/out/data/orbit_mu.json')

# ------------------------------------------------------------------------------------------------
# Design values of the computations quoted in the text.
mac('etaHigh', '5', 'design of bias_labour (largest Frisch elasticity)')
mac('sigHigh', '0.75', 'design of bias_labour (second value of sigma(c*))')
for R, tag in ((1.2, 'OneTwo'), (1.5, 'OneFive')):
    mac(f'boundR{tag}', g(R), 'design of bias_labour/bound.py')
# two values printed by Kemp, Long and Shimomura, quoted in the account of their misprints
mac('klsVppInv', '1.3125', 'KLS (A.6), as printed')
mac('klsPsiBar', '0.5', 'KLS p. 427, as printed')

# ------------------------------------------------------------------------------------------------
# The example of Kemp, Long and Shimomura (their (A.6), with v'' = -1/1.3125 and f'' = -0.5 as their
# printed roots require): the second derivative in k of the maximized Hamiltonian at the stationary
# state, v' f'' + s^2/(k^4 |v''|), with s = q c / beta and q* = beta (alpha u' - v')/(rho (beta - 1)).
rho, k, c, beta, vp, fpp, vpp, au = 1.0, 1.0, 1.0, 0.5, 1.0, -0.5, -1 / 1.3125, 1.9107
q = beta * (au - vp) / (rho * (beta - 1)); s = q * c / beta
mac('klsHkk', f3(vp * fpp + s ** 2 / (k ** 4 * abs(vpp))), 'closed form, KLS (A.6)')

with open(OUT, 'w') as f:
    f.write('% Generated by code/scripts/make_macros.py; do not edit by hand.\n')
    for k, (v, src) in M.items():
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}% {src}\n')
print(open(OUT).read())
