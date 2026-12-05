"""Tables of the global map. For each economy:
  grid   : finest grid run (class, CE vs rest, edge contact)
  conv   : the paper's convergent path from k* with mu(0) = 0 (conv.py), CE vs rest; 'none' if it does not exist
  direct : best plan of the direct method over its starts (gdirect.py), CE vs rest
Verdict (letter):
  I  interior: the optimum converges to x*. Either the direct method's best plan converges to x* (k range late < 8 per
     cent, c off its floor, or its CE equals the convergent path's within 0.01 per cent: slow monotone
     convergence), or no direct run and the grid plan rests at x* with a CE no more than the grid error
     (0.15 per cent) above the convergent path.
  Z  cycle through c = 0 (direct best plan or grid cycle0 confirmed by the direct method); K corner; C interior cycle.
  D  sigma > 1: the plan moves away from x* within the horizon of the direct method; its long run is not resolved.
  Z without +: cycle through c = 0 on the grid, not checked by the direct method.
  I? : grid at rest and no convergent path to compare with.
  ?  unresolved: grid interior cycle or other with no direct run.
  +  the direct method decided.
Gain over the paper's path = (1 + CE_best)/(1 + CE_conv) - 1, CE_best the best feasible plan (convergent path or direct).
Output: out/summary.json, out/summary_tables.md.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, glob, os
import numpy as np
sys.path.insert(0, _RUNS + '/ces_crra')
from conv_all import key

D = _RUNS + '/ces_crra/out/'
GRID_ERR = 0.0015
conv = json.load(open(D+'conv.json')) if os.path.exists(D+'conv.json') else {}
grid = {}
for f in glob.glob(D+'pts/*.json'):
    d = json.load(open(f)); sp = d['spec']
    if not sp.get('box') or (sp['kind'] == 'iso' and sp.get('coord') != 'ZY'): continue
    k = key(sp)
    if k not in grid or sp['n'] > grid[k]['spec']['n'] or (sp['n'] == grid[k]['spec']['n'] and sp.get('ctop', 0) > grid[k]['spec'].get('ctop', 0)):
        grid[k] = d
direct = {}
for f in glob.glob(D+'direct/*.json'):
    d = json.load(open(f)); direct.setdefault(key(d['spec']), []).append(d)


def dclass(d):
    if d['share_floor_late'] >= 0.9: return 'K'
    if d['share_floor_late'] >= 0.01 or d['share_floor_all'] >= 0.01: return 'Z'
    if d['k_late'][1]/d['k_late'][0]-1 > 0.08: return 'C'
    return 'I'


GL = {'rest': 'I', 'cycle0': 'Z', 'corner': 'K', 'cycle': 'C', 'other': '?'}
rows = []
for k in sorted(set(grid) | set(direct)):
    e = json.loads(k); g = grid.get(k); c = conv.get(k, {}); ds = direct.get(k, [])
    ce_conv = c.get('ce_vs_rest') if c.get('ok') else None
    best_d = max(ds, key=lambda d: d['W']) if ds else None
    ok_d = best_d is not None and best_d.get('cLmin_over_EPS', 0) > 1 and abs(best_d['k0_err']) < 1e-6
    feas = [x for x in [ce_conv, best_d.get('ce_vs_rest') if ok_d else None] if x is not None]
    ce_best = max(feas) if feas else None
    gl = GL[g['cls']] if g else '-'
    if ok_d:
        dc = dclass(best_d)
        if dc == 'C' and ce_conv is not None and best_d.get('ce_vs_rest') is not None and abs(best_d['ce_vs_rest']-ce_conv) < 1e-4: dc = 'I'   # slow monotone convergence
        v = dc+'+'
        if e['sig'] > 1: v = 'D+'      # sigma > 1: plan moves away from x*; the truncation T = 400 forces the return
        if g and gl != dc: v += '(grid ' + gl + ')'
    elif g:
        if gl == 'I' and ce_conv is not None and g['ce_vs_rest'] <= ce_conv+GRID_ERR: v = 'I'
        elif gl == 'I' and ce_conv is None: v = 'I?'
        elif gl == 'Z': v = 'Z'          # grid only (open marker)
        else: v = '?' + gl
    else: v = '?'
    rows.append(dict(econ=e, verdict=v, grid_cls=g['cls'] if g else None, grid_n=g['spec']['n'] if g else None,
                     ce_grid=g['ce_vs_rest'] if g else None, edge=g['near_edge'] if g else None,
                     ce_conv=ce_conv, conv_why=c.get('why'), ce_direct=best_d.get('ce_vs_rest') if best_d else None,
                     direct_inits=[d['init'] for d in ds], ce_best=ce_best,
                     gain_over_conv=((1+ce_best)/(1+ce_conv)-1) if (ce_best is not None and ce_conv is not None) else None,
                     grid_minus_conv=(g['ce_vs_rest']-ce_conv) if (g and ce_conv is not None) else None,
                     tau_late=best_d['tau_late'] if best_d else (g['tau_late'] if g else None),
                     floor_share=best_d['share_floor_late'] if best_d else (g['share_at_floor'] if g else None)))
json.dump(rows, open(D+'summary.json', 'w'), indent=1)


def cell(r):
    if r is None: return ' '
    s = r['verdict']
    if r['ce_conv'] is not None: s += f" {100*r['ce_conv']:.2f}"
    else: s += ' (no conv.)'
    if r['gain_over_conv'] is not None and r['gain_over_conv'] > 5e-5: s += f" [+{100*r['gain_over_conv']:.2f}]"
    elif r['ce_best'] is not None and r['ce_conv'] is None: s += f" [{100*r['ce_best']:.2f} vs rest]"
    elif r['ce_conv'] is None and r['ce_grid'] is not None: s += f" [grid {100*r['ce_grid']:.2f} vs rest]"
    return s


def find(**kw):
    for r in rows:
        e = r['econ']
        if all(abs(e.get(a, {'eta': 0.0, 'theta': 0.3, 'omega': 1.0}.get(a)) - b) < 1e-9 if isinstance(b, float) else e.get(a) == b
               for a, b in kw.items()):
            return r
    return None


SS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]; RI = [0.6, 0.8, 0.9, 1.1, 1.2, 1.5]; RE = [1.2, 1.5, 1.7, 1.9, 2.2]
M = ['Cell: verdict, CE of the paper\'s convergent path over rest (per cent), [gain of the best plan over that path, per cent] when '
     'above 0.005 per cent. Verdict letters in make_summary.py docstring.\n']
def table(title, rowvals, rowname, colvals, colname, fix):
    M.append(f'\n{title}\n\n| {rowname} | ' + ' | '.join(f'{colname} = {c:g}' for c in colvals) + ' |\n|---|' + '---|'*len(colvals))
    for rv in rowvals:
        M.append(f'| {rv:g} | ' + ' | '.join(cell(find(**fix, **{rowname: float(rv), colname: float(c)})) for c in colvals) + ' |')
table('Table G1. CRRA capitalists, sigma = 0.5, fixed hours: (s, R).', SS, 's', RI, 'R', dict(kind='iso', sig=0.5, eta=0.0, theta=0.3, omega=1.0))
table('Table G2. CRRA capitalists, sigma = 0.5, eta = 1: (s, R).', SS, 's', RI, 'R', dict(kind='iso', sig=0.5, eta=1.0, theta=0.3, omega=1.0))
table('Table G3. CRRA capitalists, s = 1 (Cobb-Douglas), fixed hours: (sigma, R).', [0.25, 0.5, 0.75, 0.9, 1.5], 'sig', RI, 'R', dict(kind='iso', s=1.0, eta=0.0, theta=0.3, omega=1.0))
table('Table G4. CRRA capitalists, s = 1, eta = 1: (sigma, R).', [0.25, 0.5, 0.9], 'sig', RI, 'R', dict(kind='iso', s=1.0, eta=1.0, theta=0.3, omega=1.0))
table('Table G5. CRRA capitalists, s = 0.25, fixed hours: (sigma, R).', [0.25, 0.5, 0.75, 0.9], 'sig', RI, 'R', dict(kind='iso', s=0.25, eta=0.0, theta=0.3, omega=1.0))
table('Table G6. Exponential capitalists, sigma(c*) = 0.5, fixed hours: (s, R).', SS, 's', RE, 'R', dict(kind='exp', sig=0.5, eta=0.0, theta=0.3, omega=1.0))
table('Table G7. Exponential capitalists, sigma(c*) = 0.5, eta = 1: (s, R).', SS, 's', [1.5, 1.9], 'R', dict(kind='exp', sig=0.5, eta=1.0, theta=0.3, omega=1.0))
table('Table G8. sigma = 1.5 (CRRA), fixed hours.', [0.5, 1.0, 2.0], 's', [0.8, 1.2], 'R', dict(kind='iso', sig=1.5, eta=0.0, theta=0.3, omega=1.0))
table('Table G9. theta = 0.5, CRRA sigma = 0.5, fixed hours.', [0.5, 1.0, 2.0], 's', [0.8, 1.2], 'R', dict(kind='iso', sig=0.5, eta=0.0, theta=0.5, omega=1.0))
table('Table G10. theta = 0.5, exponential sigma(c*) = 0.5, fixed hours.', [0.5, 1.0, 2.0], 's', [1.5, 1.9], 'R', dict(kind='exp', sig=0.5, eta=0.0, theta=0.5, omega=1.0))
table('Table G11. Workers\' omega, CRRA sigma = 0.5, s = 1, fixed hours.', [0.5, 1.0, 2.0, 4.0], 'omega', [0.8, 1.2], 'R', dict(kind='iso', s=1.0, sig=0.5, eta=0.0, theta=0.3))
table('Table G12. Workers\' omega, exponential sigma(c*) = 0.5, s = 1, R = 1.9, fixed hours.', [0.5, 1.0, 2.0, 4.0], 'omega', [1.9], 'R', dict(kind='exp', s=1.0, sig=0.5, eta=0.0, theta=0.3))
gm = [r['grid_minus_conv'] for r in rows if r['grid_minus_conv'] is not None and r['grid_cls'] == 'rest']
if gm:
    M.append(f"\nGrid error (n = 121, economies where the grid plan rests at x*): grid CE minus convergent-path CE from "
             f"{100*min(gm):.3f} to {100*max(gm):.3f} per cent (median {100*np.median(gm):.3f}), over {len(gm)} economies.")
open(D+'summary_tables.md', 'w').write('\n'.join(M)+'\n')
print('\n'.join(M))
