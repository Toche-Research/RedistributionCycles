"""Generates summary tables of the runs in this folder from the outputs: out/tables.md
  A: local thresholds (out/local.json)
  C: R_Z brackets, grid n = 201 (grid201_brackets.json, rz_bisect logs) and direct method (out/dbisect.log), beside
     R_loc and R_H (local.py closed forms)
  B: dual bound (out/bound.json)
  D: along the cycle (out/cycle_direct.log and the saved paths), years 300 to 680"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json, numpy as np, sys
sys.path.insert(0, _RUNS + '/bias_labour')
from local import B, G
D = _RUNS + '/bias_labour'
out = []
f = lambda x, n=3: f'{x:.{n}f}'

# A
L = json.load(open(f'{D}/out/local.json'))
out += ['Table A. Local thresholds, ε = 1 (bias toward capitalists) and ε = −1 (toward workers); ω = 1.', '',
        '| θ | σ(c\\*) | η | B | G | R\\_loc (ε=1) | R\\_H (ε=1) | R\\_loc (ε=−1) | R\\_H (ε=−1) |', '|---|---|---|---|---|---|---|---|---|']
for r in L:
    if r['sig'] == 0.25: continue
    eta = '∞' if r['eta'] > 1e5 else f"{r['eta']:g}"
    rm = lambda v: f(v) if v > 0 else 'none'
    out.append(f"| {r['theta']} | {r['sig']} | {eta} | {f(r['B'])} | {f(r['G'])} | {f(r['R_loc_eps+1'])} | {f(r['R_H_eps+1'])} | {rm(r['R_loc_eps-1'])} | {rm(r['R_H_eps-1'])} |")

# C
br = json.load(open(f'{D}/grid201_brackets.json'))
db = {}
for l in open(f'{D}/out/dbisect.log'):
    if l.startswith('{'):
        r = json.loads(l); c = r['chain']; db[(c['sig'], c['eta'], c.get('theta', 0.3))] = r
out += ['', 'Table C. The bias at which the optimum from k\\* switches from convergence to a cycle through c = 0 (exponential capitalists, ω = 1). Brackets [I, Z]: the larger value is the first at which the plan cycles. Grid: n = 201. Direct: the better of two starts, T = 800, h = 1. |ΔW|: largest gap in value between the two starts at the direct bracket ends, in units of the objective.', '',
        '| θ | σ(c\\*) | η | R\\_loc | R\\_Z grid | R\\_Z direct | R\\_H | CE gain at direct Z end, per cent | max ∣ΔW∣ |', '|---|---|---|---|---|---|---|---|---|']
for c in br:
    th = c.get('theta', 0.3); k = (c['sig'], c['eta'], th); r = db[k]
    Rl = 1+(1-c['sig'])*B(c['eta'], c['sig'], th, 1.0); Rh = 1+(1-c['sig'])*G(c['eta'], c['sig'], th, 1.0)
    ends = [x for x in r['log'] if x['R'] in (r['lo'], r['hi'])]
    dW = max(abs(x['W'][0]-x['W'][1]) for x in ends)
    zce = [max(x['ce']) for x in r['log'] if x['R'] == r['hi']][0]
    out.append(f"| {th} | {c['sig']} | {c['eta']:g} | {f(Rl)} | [{c['lo']:g}, {c['hi']:g}] | [{r['lo']:g}, {r['hi']:g}] | {f(Rh)} | {100*zce:.2f} | {dW:.1e} |")

# B
Bd = json.load(open(f'{D}/out/bound.json'))
out += ['', 'Table B. The bound of Proposition B1 (exponential capitalists; independent of η and θ in these units).', '',
        '| σ(c\\*) | R | g/(m\\*c\\*) | CE bound on any plan, per cent | bound on discounted share at c ≤ c\\*/2 | at c = 0 |', '|---|---|---|---|---|---|']
for r in Bd['table']:
    if r['eta'] != 0.0: continue
    out.append(f"| {r['sig']} | {r['R']} | {r['g_over_mc']:.4f} | {100*r['ce_bound']:.2f} | {r['share_bound_half']:.3f} | {r['share_bound_zero']:.3f} |")

# D
try:
    rows = [json.loads(l) for l in open(f'{D}/out/cycle_direct.log') if l.startswith('{')]
except FileNotFoundError:
    rows = []
import point
groups = {}
for d in rows:
    s = d['spec']; key = (s.get('theta', 0.3), s['sig'], s['R'], s['eta'])
    lab = 'conv' if d.get('cfloor') else ('file' if d['init'].startswith('file') else 'rest')
    groups.setdefault(key, {})[lab] = d
out += ['', 'Table D. Along the optimal plan in the cycle region, years 300 to 680 of the direct method (T = 800, h = 1). Plan: the better of the starts "file" (grid cycle) and "rest". Period: mean gap between entries to c = 0 in years 100 to 700. Hours l (l\\* = 1), output y/y\\*, tax τ = 1 − r̄/f₁ (median, and 10th to 90th percentiles), c/c\\*. corr(τ, l): correlation of the tax (clipped to [−5, 5]) with hours.', '',
        '| θ | σ(c\\*) | R | η | period, years | share at c = 0 | hours min / mean / max | output min / mean / max | τ median (p10, p90) | c max | CE over rest, per cent | best start | mean hours at c = 0 / c > 0 | median τ at c = 0 / c > 0 | corr(τ, l) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for key in sorted(groups):
    g = groups[key]
    if 'file' not in g or 'rest' not in g: continue
    best = max((g['file'], g['rest']), key=lambda d: d['W'])
    tag = point.tag_of(best['spec'])
    init = best['init'].split('/')[-1]
    lab = 'grid cycle' if best['init'].startswith('file') else 'rest'
    P = np.load(f"{D}/out/direct/{tag}_{init}_800_1.npz")
    t = P['t']; m = (t > 300) & (t < 680)
    at = P['c'] < 0.01
    ent = t[1:][at[1:] & ~at[:-1]]; ent = ent[(ent > 100) & (ent < 700)]
    per = f'{np.mean(np.diff(ent)):.0f}' if ent.size > 1 else '–'
    spell = t[1:][~at[1:] & at[:-1]]
    lq = P['l'][m]; yq = P['y'][m]; tq = P['tau'][m]
    ceconv = (1+best['ce_vs_rest'])/(1+g['conv']['ce_vs_rest'])-1 if 'conv' in g else float('nan')
    cfl = g['conv']['share_floor_300'] if 'conv' in g else float('nan')
    # conv floor share: at the raised floor 0.2 c*
    if 'conv' in g:
        tagc = point.tag_of(g['conv']['spec']); Pc = np.load(f"{D}/out/direct/{tagc}_rest_800_1_cfl0.2.npz")
        mc = (Pc['t'] > 300) & (Pc['t'] < 680); cfl = float(np.mean(Pc['c'][mc] < 0.21))
    out.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]:g} | {per} | {np.mean(at[m]):.2f} | {lq.min():.2f} / {lq.mean():.2f} / {lq.max():.2f} | "
               f"{yq.min():.2f} / {yq.mean():.2f} / {yq.max():.2f} | {np.median(tq):.2f} ({np.percentile(tq, 10):.2f}, {np.percentile(tq, 90):.2f}) | "
               f"{P['c'][m].max():.2f} | {100*best['ce_vs_rest']:.2f} | {lab} | {lq[at[m]].mean():.2f} / {lq[~at[m]].mean():.2f} | {np.median(tq[at[m]]):.2f} / {np.median(tq[~at[m]]):.2f} | {np.corrcoef(tq.clip(-5, 5), lq)[0, 1] if lq.std() > 0 else float('nan'):.2f} |")
M = {}
try:
    for l in open(f'{D}/out/manifold.log'):
        if l.startswith('{'):
            m = json.loads(l); M[(m['sig'], m['eta'], m['theta'], m['R'])] = m
except FileNotFoundError:
    pass
out += ['', 'Table E. Existence of the convergent path from k\\* (a solution of (6)-(9) on the stable manifold of x\\* with μ(0) = 0, k(0) = k\\*; 144 phases, refined by bisection) at the two ends of the direct R\\_Z bracket, and its welfare against the direct optimum (T = 800, h = 1, better of two starts) where it exists.', '',
        '| θ | σ(c\\*) | η | R (I end) | paths | CE path, per cent | CE direct, per cent | R (Z end) | paths | largest k/k\\* at μ = 0 on the manifold |', '|---|---|---|---|---|---|---|---|---|---|']
for c in br:
    th = c.get('theta', 0.3); r = db[(c['sig'], c['eta'], th)]
    lo = M.get((c['sig'], float(c['eta']), th, r['lo'])); hi = M.get((c['sig'], float(c['eta']), th, r['hi']))
    if lo is None or hi is None: continue
    dce = [max(x['ce']) for x in r['log'] if x['R'] == r['lo']][0]
    pce = ', '.join(f"{100*q['ce_vs_rest']:.3f}" for q in lo['sols']) or '–'
    kmax = max([x for x in hi['k_at_mu0'] if x is not None], default=float('nan'))
    out.append(f"| {th} | {c['sig']} | {c['eta']:g} | {r['lo']:g} | {len(lo['sols'])} | {pce} | {100*dce:.3f} | {r['hi']:g} | {len(hi['sols'])} | {kmax:.3f} |")
open(f'{D}/out/tables.md', 'w').write('\n'.join(out)+'\n')
print('\n'.join(out))
