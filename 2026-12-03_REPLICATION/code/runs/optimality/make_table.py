"""Ranking table: candidates (out/candidates.json) and HJB optima (out/h2_*.json, FD scheme), with first-order
Richardson extrapolation in the grid size (error proportional to 1/n). Writes out/ranking.md and out/ranking.json."""
import json, glob, numpy as np
from econ import Econ, SETS

cand = json.load(open('out/candidates.json'))
runs = [json.load(open(f)) for f in glob.glob('out/h2_*.json')]

def key(d): return (d['set'], round(d['eta'], 4))

def hjb_best(set_, eta, cmode=None, rbmin=None, scheme='fd'):
    rs = [d for d in runs if d['set'] == set_ and abs(d['eta']-eta) < 1e-4 and d['scheme'] == scheme and d['rbmin'] == rbmin
          and (cmode is None or d.get('cmode', 'hard' if set_ == 'docile' else 'na') == cmode)
          and (set_ != 'docile' or abs(d['Yr'][0]-(0.0 if cmode == 'hard' else -2.0)) < 1e-9)
          and (set_ != 'recalcitrant' or d['Yr'][0] < -13)]
    by_n = {}
    for d in rs: by_n[d['n']] = d
    ns = sorted(by_n)
    if not ns: return None
    out = dict(ns=ns, W={n: by_n[n]['W_hjb'] for n in ns}, last=by_n[ns[-1]])
    if len(ns) >= 2:
        n1, n2 = ns[-2], ns[-1]; W1, W2 = by_n[n1]['W_hjb'], by_n[n2]['W_hjb']
        out['W_extrap'] = W2+(W2-W1)*(n1/(n2-n1))
        out['err'] = abs(W2-W1)*(n1/(n2-n1))
    else:
        out['W_extrap'] = by_n[ns[-1]]['W_hjb']; out['err'] = None
    return out

rows = []
sets = [('steady', [0.0, 0.5, 2.0]), ('docile', [0.0, 0.1389085813577187, 0.25, 0.5]),
        ('recalcitrant', [0.0, 0.3464114464563821, 0.5478187991745344, 1.0, 2.0])]
for set_, etas in sets:
    for eta in etas:
        E = Econ(eta=eta, **SETS[set_])
        ce = lambda W: 100*E.ce_planner(W)
        cs = [c for c in cand if c['set'] == set_ and abs(c['eta']-eta) < 1e-4 and c['W'] == c['W']]
        for c in cs:
            rows.append(dict(set=set_, eta=eta, plan=c['candidate'], W=c['W'], ceP=ce(c['W']),
                             ceL=None if c.get('ce_workers') is None else 100*c['ce_workers'],
                             ceK=None if c.get('ce_capitalists') is None else 100*c['ce_capitalists'], src='canonical system'))
        modes = [('hard', None), ('kkt', None), ('free', None), ('hard', 0.0)] if set_ == 'docile' else [(None, None), (None, 0.0)]
        for cm, rb in modes:
            h = hjb_best(set_, eta, cm, rb)
            if h is None: continue
            L = h['last']
            lab = 'HJB optimum' + ({'hard': ', c >= 0 (government)', 'kkt': ", c >= 0 (capitalists' own)", 'free': ', c unrestricted'}.get(cm, '')) + (', tax <= 100%' if rb == 0.0 else '')
            rows.append(dict(set=set_, eta=eta, plan=lab, W=h['W_extrap'], err=h['err'], ns=h['ns'], Wn={str(k): v for k, v in h['W'].items()},
                             ceP=ce(h['W_extrap']), ceL=None if L.get('ce_workers') is None else 100*L['ce_workers'],
                             ceK=None if L.get('ce_capitalists') is None else 100*L['ce_capitalists'], src='HJB, FD, extrapolated in n',
                             tau0=L['tau0'], c0=L['c0'], late_k=L['late_k'], late_c=L['late_c'], late_tau=L['late_tau'],
                             share_low_c_after300=L['share_low_c_after300'], first_low_c=L['first_low_c']))
json.dump(rows, open('out/ranking.json', 'w'), indent=1)
with open('out/ranking.md', 'w') as f:
    f.write('| Set | eta | Plan | W | CE planner % | CE workers % | CE capitalists % | note |\n|---|---|---|---|---|---|---|---|\n')
    for set_, etas in sets:
        for eta in etas:
            rr = sorted([r for r in rows if r['set'] == set_ and r['eta'] == eta], key=lambda r: -r['W'])
            for r in rr:
                fm = lambda x: '' if x is None else f'{x:.2f}'
                note = ''
                if 'err' in r and r['err'] is not None: note = f"n={r['ns']}: " + ', '.join(f"{v:.4f}" for v in r['Wn'].values()) + f"; extrapolation step {r['err']:.4f}"
                f.write(f"| {set_} | {eta:.4g} | {r['plan']} | {r['W']:.4f} | {fm(r['ceP'])} | {fm(r['ceL'])} | {fm(r['ceK'])} | {note} |\n")
print(open('out/ranking.md').read())
