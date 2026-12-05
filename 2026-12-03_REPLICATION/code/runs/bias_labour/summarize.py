"""Collects the grid points (n = 121, 201) and the direct-method runs into one table per (sigma, eta, theta).
Direct verdict at R: the better of the 'hjb' and 'rest' starts (T = 800, h = 1); Z if its share of years 300 to 680
at c < 0.01 c* is at least 0.01, I otherwise; if the two starts are within 1e-6 in value but differ in class, 'tie'.
usage: summarize.py DIRECT_LOG [DIRECT_LOG ...]  -> out/summary.json and printed table"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, glob
D = _RUNS + '/bias_labour/out'
grid = {}
for fn in glob.glob(f'{D}/pts/*.json'):
    d = json.load(open(fn)); s = d['spec']
    key = (s['sig'], s.get('eta', 0), s.get('theta', 0.3), s['R'])
    c = '?' if d.get('unresolved') else ('Z' if d['cls'] in ('cycle0', 'corner') else ('I' if d['cls'] == 'rest' else 'c'))
    grid.setdefault(key, {})[s['n']] = (c, round(d['share_at_floor'], 3), round(100*d['ce_vs_rest'], 3))
direct = {}
for log in sys.argv[1:]:
    for l in open(log):
        if not l.startswith('{'): continue
        d = json.loads(l); s = d['spec']
        if d.get('cfloor') is not None: continue
        key = (s['sig'], s.get('eta', 0), s.get('theta', 0.3), s['R'])
        direct.setdefault(key, {})[d['init']] = d
rows = []
for key in sorted(set(grid) | set(direct)):
    r = dict(sig=key[0], eta=key[1], theta=key[2], R=key[3], grid=grid.get(key, {}))
    dd = direct.get(key, {})
    if dd:
        cl = {i: ('Z' if d['share_floor_300'] >= 0.01 else 'I') for i, d in dd.items()}
        best = max(dd, key=lambda i: dd[i]['W'])
        Ws = [d['W'] for d in dd.values()]
        verdict = cl[best]
        if len(set(cl.values())) > 1 and max(Ws)-min(Ws) < 1e-6: verdict = 'tie'
        r['direct'] = {i: dict(cls=cl[i], W=d['W'], ce=round(100*d['ce_vs_rest'], 3), fl300=round(d['share_floor_300'], 3),
                               k300=[round(x, 2) for x in d['k_300']], cLmin=round(d['cLmin_over_EPS'], 1)) for i, d in dd.items()}
        r['direct_verdict'] = verdict
    rows.append(r)
    print(key, {n: v for n, v in r['grid'].items()}, r.get('direct_verdict', ''),
          {i: (v['cls'], round(v['W'], 6), v['ce'], v['fl300'], v['k300']) for i, v in r.get('direct', {}).items()})
json.dump(rows, open(f'{D}/summary.json', 'w'), indent=1, default=str)
