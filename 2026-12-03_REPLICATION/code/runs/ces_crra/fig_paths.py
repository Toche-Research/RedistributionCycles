"""Optimal paths from k*: capital, tax rate and hours, for a representative cycle (best direct-method plan; grid plan if
none) and a representative interior case (the convergent path, which the grid and the direct method confirm there).
usage: fig_paths.py CYCLE_SPEC_JSON INTERIOR_SPEC_JSON   Output out/fig_paths.pdf."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, _RUNS + '/ces_crra')
import gpoint
from conv import conv_path

D = _RUNS + '/ces_crra/out/'
cyc = json.loads(sys.argv[1]); intr = json.loads(sys.argv[2])
tag = gpoint.tag_of(cyc)
best = None
for f in glob.glob(D+f'direct/{tag}_*.json'):
    d = json.load(open(f))
    if best is None or d['W'] > best[0]['W']: best = (d, f[:-5]+'.npz')
if best:
    P = np.load(best[1]); src_c = f"direct method, start '{best[0]['init']}'"
else:
    P = np.load(D+f'pts/{tag}_path.npz'); src_c = 'grid, n = %d' % cyc['n']
E, _ = gpoint.build(intr); o = conv_path(E); Q = {k: np.array(v) for k, v in o['path'].items()}
fig, ax = plt.subplots(3, 2, figsize=(9.5, 7), sharex='col')
for j, (t, k, tau, l, ttl) in enumerate([(P['t'], P['k'], P['tau'], P['l'], f"Cycle: exponential capitalists, s = {cyc['s']:g}, R = {cyc['R']:g}, $\\eta$ = {cyc.get('eta', 0):g}\n({src_c})"),
                                        (Q['t'], Q['k'], Q['tau'], Q['l'], f"Interior: CRRA capitalists $\\sigma$ = {intr['sig']:g}, s = {intr['s']:g}, R = {intr['R']:g}, $\\eta$ = {intr.get('eta', 0):g}\n(convergent path, $\\mu(0)=0$)")]):
    m = t <= 400
    ax[0, j].plot(t[m], k[m], color='#2a78d6', lw=1.6); ax[0, j].set_ylabel('$k/k^*$'); ax[0, j].set_title(ttl, fontsize=8.5)
    ax[1, j].plot(t[m], np.clip(tau[m], -2, 2), color='#eb6834', lw=1.6); ax[1, j].set_ylabel('tax rate on capital income')
    ax[1, j].axhline(0, color='0.6', lw=0.8)
    ax[2, j].plot(t[m], np.broadcast_to(l, t.shape)[m], color='#1baf7a', lw=1.6); ax[2, j].set_ylabel('hours $l$')
    ax[2, j].set_xlabel('years')
    for a in ax[:, j]: a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.25, lw=0.5)
if 'c' in P.files:
    z = P['c'][P['t'] <= 400] < 0.01
    for a in ax[:, 0]:
        tt = P['t'][P['t'] <= 400]; yl = a.get_ylim()
        a.fill_between(tt, yl[0], yl[1], where=z, color='0.88', zorder=0, step='mid'); a.set_ylim(yl)
fig.tight_layout(); fig.savefig(D+'fig_paths.pdf'); fig.savefig(D+'fig_paths.png', dpi=110)
print('cycle source:', src_c, 'clip of tax at +-200 per cent applied only to the plot; tax range',
      float(P['tau'].min()), float(P['tau'].max()))
