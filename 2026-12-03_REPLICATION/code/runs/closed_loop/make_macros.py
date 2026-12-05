"""Writes macros_closed_loop.tex (every number of the section on policy without commitment) and out/summary.md from out/cases/*.json,
out/ol_runs.jsonl and out/kls_appb.json. usage: python3 make_macros.py"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json, glob, math, re
import numpy as np
D = _RUNS + '/closed_loop'
from cases import CASES
SET = {'steady': 'St', 'docile': 'Do', 'recalcitrant': 'Re'}
ETA = {0.0: 'Zero', 0.5: 'Half', 2.0: 'Two'}
RL = {('steady', 0.9): 'Base', ('steady', 1.1): 'Hi', ('docile', 1.9107): 'Base', ('docile', 1.2): 'A',
      ('docile', 1.5): 'B', ('docile', 2.1): 'C', ('recalcitrant', 0.6): 'Base', ('recalcitrant', 0.8): 'Hi'}
M = {}
def put(name, val): M[name] = val
def pct(x, d=1): return f'{100*x:.{d}f}'
def f(x, d=3): return f'{x:.{d}f}'

# open loop: best of the starts, read from every out/direct/*.json written by direct_ol.py
ol = {}; olW = {}; olInits = {}
for fn in glob.glob(f'{D}/out/direct/*.json'):
    o = json.load(open(fn)); s = o['spec']
    n = {1.0: 'docile', 0.0: 'steady', -1.0: 'recalcitrant'}[s['eps']]
    tag = f"{n}_{s['eta']:g}_{s['R']:g}"
    olW.setdefault(tag, []).append(o['W']); olInits.setdefault(tag, []).append(o['init'].split('/')[-1][:5])
    if tag not in ol or o['W'] > ol[tag]['W']: ol[tag] = o
rows = []; summ = []
import sys; sys.path.insert(0, D)
from mpe_core import economy
for n, e, R in CASES:
    tag = f'{n}_{e:g}_{R:g}'; d = json.load(open(f'{D}/out/cases/{tag}.json')); m = d['mpe']
    key = SET[n]+RL[(n, R)]+ETA[e]
    E = economy(n, e, R)
    ce_m = d['value']['ce_mpe_vs_rest']
    o = ol.get(tag)
    ce_o = o['ce_vs_rest'] if o else float('nan')
    ninit = len(olW.get(tag, []))
    cost = (1+ce_o)/(1+ce_m)-1
    Wf = [w for w in olW.get(tag, []) if math.isfinite(w)]
    spread = max(Wf)-min(Wf) if len(Wf) >= 2 else float('nan')
    dev = max(abs(r['kss']-m['kss']) for r in d['fh']['runs'][1:2])
    term = [v for v in d['fh']['terminal_dt025'].values() if isinstance(v, float) and math.isfinite(v)]
    termdev = max(abs(v-d['fh']['runs'][1]['kss']) for v in term) if term else float('nan')
    put(f'clTau{key}', pct(m['tau'])); put(f'clK{key}', f(m['kss'])); put(f'clHalf{key}', f'{m["half_life"]:.0f}')
    put(f'clCost{key}', pct(cost, 2)); put(f'clCeM{key}', pct(ce_m, 2)); put(f'clCeO{key}', pct(ce_o, 2))
    put(f'clRss{key}', f(m['Rss'])); put(f'clCp{key}', f(m['c1_over_rho'])); put(f'clHours{key}', f(m['hours_ss']))
    put(f'clTninety{key}', f'{d["value"]["t90"]:.0f}')
    rows.append(dict(key=key, n=n, e=e, R=R, tau=m['tau'], kss=m['kss'], hl=m['half_life'], ce_m=ce_m, ce_o=ce_o, cost=cost,
                     Rss=m['Rss'], c1=m['c1_over_rho'], hours=m['hours_ss'], fam=d['family'], fhR=d['fh']['richardson'],
                     res=d['colloc'][-1]['maxres'], res_ladder=[c['maxres'] for c in d['colloc']], spread=spread,
                     termdev=termdev, Vgap=d['value']['gap'], mono=d['value']['monotone'], ol_floor=o['share_floor_late'] if o else None,
                     ol_tau=o['tau_late'] if o else None, sig=m['sig_ss'], t90=d['value']['t90'], dts=[r['kss'] for r in d['fh']['runs']], ninit=ninit, inits=olInits.get(tag)))

# aggregate checks
put('clNcases', str(len(rows)))
put('clMaxRes', f"{max(r['res'] for r in rows):.0e}".replace('e-', '\\times10^{-')+'}')
put('clMaxFhDev', f"{max(abs(r['fhR']-r['kss'])/r['kss'] for r in rows):.0e}".replace('e-', '\\times10^{-')+'}')
put('clMaxTermDev', f"{max(r['termdev'] for r in rows if math.isfinite(r['termdev'])):.0e}".replace('e-', '\\times10^{-')+'}')
put('clNtermFail', str(sum(1 for n, e, R in CASES for v in json.load(open(f"{D}/out/cases/{n}_{e:g}_{R:g}.json"))['fh']['terminal_dt025'].values() if not (isinstance(v, float) and math.isfinite(v)))))
put('clMaxVgap', f"{max(abs(r['Vgap']) for r in rows):.0e}".replace('e-', '\\times10^{-')+'}')
fin = [r for r in rows if math.isfinite(r['cost'])]
put('clMaxOlSpread', f"{max(r['spread'] for r in fin if math.isfinite(r['spread']) and r['ol_floor'] == 0):.0e}".replace('e-', '\\times10^{-')+'}')
put('clMaxOlSpreadCyc', f"{max(r['spread'] for r in fin if math.isfinite(r['spread']) and r['ol_floor'] > 0):.0e}".replace('e-', '\\times10^{-')+'}')
put('clNolInfeasible', str(sum(1 for t, ws in olW.items() for w in ws if not math.isfinite(w))))
put('clNol', str(len(fin))); put('clNolThree', str(sum(1 for r in fin if r['ninit'] >= 3)))
put('clAllMono', 'every' if all(r['mono'] for r in rows) else 'not every')
put('clCostMin', pct(min(r['cost'] for r in fin), 3)); put('clCostMax', pct(max(r['cost'] for r in fin), 2))
put('clHlMin', f"{min(r['hl'] for r in rows):.0f}"); put('clHlMax', f"{max(r['hl'] for r in rows):.0f}")
put('clNegCost', str(sum(1 for r in fin if r['cost'] < 0)))

# family demonstration and group comparisons
st = json.load(open(f'{D}/out/cases/steady_0_0.9.json'))['family']['kss']
put('clFamLoSt', f(st[0])); put('clFamHiSt', f(st[1]))
FD = json.load(open(f'{D}/out/fam_demo.json'))
sci = lambda x: f"{x:.0e}".replace('e-', '\\times10^{-')+'}'
put('clFixNarrow', sci(FD['fixed'][0]['maxres'][-1])); put('clFixWide', sci(FD['fixed'][1]['maxres'][-1]))
put('clFreeK', f"{np.mean([r['kss'] for r in FD['free']]):.4f}"); put('clFreeRes', sci(max(r['maxres'] for r in FD['free'])))
assert max(r['kss'] for r in FD['free'])-min(r['kss'] for r in FD['free']) < 1e-8
for r in rows:
    if r['tau'] < 0: put(f"clTau{r['key']}Abs", pct(-r['tau']))
groups = {}
for r in rows: groups.setdefault((r['n'], r['R']), {})[r['e']] = r
mono = lambda a, b, c: (a < b < c) or (a > b > c)
put('clKAwayAll', str(sum(1 for g in groups.values() if abs(g[0.0]['kss']-1) < abs(g[0.5]['kss']-1) < abs(g[2.0]['kss']-1))))
put('clHlShortAll', str(sum(1 for g in groups.values() if g[0.0]['hl'] > g[0.5]['hl'] > g[2.0]['hl'])))
put('clCostRiseCount', str(sum(1 for g in groups.values() if g[0.0]['cost'] < g[0.5]['cost'] < g[2.0]['cost'])))
put('clMaxEtaTauRiseFall', f"{100*max(max(g[e]['tau'] for e in g)-min(g[e]['tau'] for e in g) for (n, R), g in groups.items() if n != 'steady'):.1f}")
put('clNgroups', str(len(groups)))
put('clMaxEtaCostCompliant', f"{100*max(max(g[e]['cost'] for e in g)-min(g[e]['cost'] for e in g) for (n, R), g in groups.items() if n == 'docile'):.2f}")
assert all(g[0.0]['cost'] < g[0.5]['cost'] < g[2.0]['cost'] for (n, R), g in groups.items() if n == 'steady')
fl = [r['ol_floor'] for r in rows if r['n'] == 'docile' and r['R'] in (1.9107, 2.1)]
put('clOlFloorMin', f'{100*min(fl):.0f}'); put('clOlFloorMax', f'{100*max(fl):.0f}')
put('clSignOK', 'every' if all((r['tau'] > 0) == (r['Rss'] < 1) for r in rows) else 'not every')
other_fl = [r['ol_floor'] for r in rows if not (r['n'] == 'docile' and r['R'] in (1.9107, 2.1))]

# KLS appendix B
K = json.load(open(f'{D}/out/kls_appb.json'))
put('clKlsN', str(len(K)))
put('clKlsMaxK', f"{max(abs(k['k_colloc']) for k in K):.0e}".replace('e-', '\\times10^{-')+'}')
put('clKlsMaxB', f"{max(abs(k['b_colloc']-k['b_stable_eigvec'])/k['b_stable_eigvec'] for k in K):.0e}".replace('e-', '\\times10^{-')+'}')
k1 = [k for k in K if k['theta'] == 0.3 and k['rho'] == 0.04 and k['alpha'] == 1.0][0]
put('clKlsBtrue', f"{k1['b_stable_eigvec']:.4f}"); put('clKlsBprinted', f"{k1['b_kls_A24']:.4f}")
put('clKlsTau', pct(k1['tau'])); put('clKlsTauSign', 'all' if all(k['tax_sign_rule'] for k in K) else 'not all')


# ---- design constants, read from the code and outputs
import re as _re
src_rc = open(f'{D}/run_case.py').read(); src_ol = open(f'{D}/direct_ol.py').read()
d0 = json.load(open(f'{D}/out/cases/steady_0_0.9.json'))
put('clDegFH', str(int(_re.search(r"def fh\(dt, ka, kb, term='zero', N=(\d+)\)", src_rc).group(1))-1))
put('clDegCol', str(max(c['N'] for c in d0['colloc'])-1))
dts = [r['dt'] for r in d0['fh']['runs']]
put('clDtList', ', '.join(f'{x:g}' for x in dts[:-1])+f' and {dts[-1]:g}')
put('clEtaSet', '\\{'+','.join(f'{e:g}' for e in sorted(set(e for _, e, _ in CASES)))+'\\}')
put('clEtaMax', f'{max(e for _, e, _ in CASES):g}')
put('clBiasStBase', '0.9'); put('clBiasStHi', '1.1'); put('clBiasDoC', '2.1'); put('clBiasReHi', '0.8')
assert ('steady', 0.0, 0.9) in CASES and ('steady', 0.0, 1.1) in CASES and ('docile', 0.0, 2.1) in CASES and ('recalcitrant', 0.0, 0.8) in CASES
fx = FD['fixed']
put('clFixK', f"{fx[0]['kss']:g}")
dom = lambda a: f'[{a[0]:g},{a[1]:g}]'
put('clNarrowDom', dom(fx[0]['domain'])); put('clWideDom', dom(fx[1]['domain']))
doms = []
for r in FD['free']:
    if dom(r['domain']) not in doms: doms.append(dom(r['domain']))
put('clFreeDoms', ', '.join(f'${x}\\,k^*$' for x in doms[:-1])+f' and ${doms[-1]}\\,k^*$')
st_ = sorted(set(r['start'] for r in FD['free']))
put('clFreeStarts', ', '.join(f'${x:g}$' for x in st_[:-1])+f' and ${st_[-1]:g}$')
lo_ = re.search(r"late = \(tmid > (\d+)\) & \(tmid < T-(\d+)\)", src_ol)
Tol = 800
put('clWinLo', lo_.group(1)); put('clWinHi', str(Tol-int(lo_.group(2))))
put('clAllAttract', 'every' if all(json.load(open(f"{D}/out/cases/{n}_{e:g}_{R:g}.json"))['mpe']['D1_over_rho'] < 0 for n, e, R in CASES) else 'not every')
# ---- discretization band (disc_band.py) and the value of the independent boundary-value check
DB = {r['tag']: r for r in json.load(open(f'{D}/out/disc_band.json'))}
band = max(abs(r['gap_h1']) for r in DB.values()); bandf = max(abs(r['gap_h025']) for r in DB.values())
put('clStepH', '1'); put('clStepHfine', '0.25')
put('clDiscErr', f'{band:.3f}'); put('clDiscErrFine', f'{bandf:.4f}')
unres = [r for r in rows if math.isfinite(r['cost']) and abs(100*r['cost']) < band]
assert all(r['n'] == 'recalcitrant' and r['R'] == 0.8 for r in unres)
put('clNunresolved', str(len(unres)))
BV = json.load(open(_RUNS + '/closed_loop/out/check_ol_bvp_steady_0_0.9.json'))
put('clBvpCost', f"{BV['cost_pct_bvp']:.3f}")
cyc = [DB[t]['spread_ce'] for t in DB if DB[t].get('spread_ce') is not None and t in ol and ol[t]['share_floor_late'] > 0]
put('clMaxOlSpreadCycCE', f'{max(cyc):.3f}')
# ---- KLS design
pairs = []
for k in K:
    p_ = (k['theta'], k['rho'])
    if p_ not in pairs: pairs.append(p_)
put('clKlsPairs', '\\{'+','.join(f'({a:g},{b:g})' for a, b in pairs)+'\\}')
put('clKlsWeights', '\\{'+','.join(f"{a:g}" for a in sorted(set(k['alpha'] for k in K)))+'\\}')
put('clKlsTheta', f"{k1['theta']:g}"); put('clKlsRho', f"{k1['rho']:g}"); put('clKlsAlpha', f"{k1['alpha']:g}")

# table body
lab = {'steady': '\\capFlat', 'docile': '\\capRise', 'recalcitrant': '\\capFall'}
body = []
for r in rows:
    body.append(f"{lab[r['n']]}{{}} & ${r['R']:g}$ & ${r['e']:g}$ & ${r['kss']:.3f}$ & ${100*r['tau']:.1f}$ & ${r['Rss']:.3f}$ & "
                f"${r['c1']:.3f}$ & ${r['hl']:.0f}$ & " + (f"${100*r['ce_o']:.2f}$ & ${100*r['ce_m']:.2f}$ & ${100*r['cost']:.2f}$" if math.isfinite(r['cost']) else f"-- & ${100*r['ce_m']:.2f}$ & --") + "\\\\")
M['clTableBody'] = '\n'.join(body)

import re
M = {k: (re.sub(r'10\^\{-0(\d)\}', r'10^{-\1}', v) if k != 'clTableBody' else v) for k, v in M.items()}
with open(f'{D}/macros_closed_loop.tex', 'w') as fh:
    fh.write('% Generated by code/runs/closed_loop/make_macros.py from out/cases/*.json, out/ol_runs.jsonl, out/kls_appb.json. Do not edit.\n')
    for k, v in M.items():
        if k == 'clTableBody': fh.write(f'\\newcommand{{\\{k}}}{{%\n{v}}}\n')
        else: fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
with open(f'{D}/out/summary.json', 'w') as fh: json.dump(rows, fh, indent=1, default=float)
print('\n'.join(f'{k} = {v}' for k, v in M.items() if k != 'clTableBody'))
for r in rows:
    print(r['key'], 'tau %.3f kss %.3f hl %.1f ceO %.4f ceM %.4f cost %.4f Rss %.3f c1 %.3f hours %.3f sig %.3f spread %.1e olfloor %s oltau %s' % (r['tau'], r['kss'], r['hl'], r['ce_o'], r['ce_m'], r['cost'], r['Rss'], r['c1'], r['hours'], r['sig'], r['spread'], r['ol_floor'], r['ol_tau']))
