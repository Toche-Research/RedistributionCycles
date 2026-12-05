"""Figure: Hopf point R_H and first Lyapunov coefficient l1 against the elasticity of substitution s, exponential
capitalists (eps = 1), theta = 0.3, omega = 1. Data: out/local.json (L3), out/lyap.json. Output out/fig_local.pdf."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = _RUNS + '/ces_crra/out/'
L3 = json.load(open(D+'local.json'))['L3']; LY = json.load(open(D+'lyap.json'))['table']
COL = {0.25: '#2a78d6', 0.5: '#eb6834', 0.75: '#1baf7a'}
LS = {0.0: '-', 0.5: '--', 2.0: ':'}
MK = {0.25: 'o', 0.5: 's', 0.75: '^'}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for sig in (0.25, 0.5, 0.75):
    for eta in (0.0, 0.5, 2.0):
        r = sorted([x for x in L3 if x['theta'] == 0.3 and x['eta'] == eta and x['sig'] == sig], key=lambda x: x['s'])
        ax[0].plot([x['s'] for x in r], [x['R_H'] for x in r], LS[eta], color=COL[sig], marker=MK[sig], ms=4, lw=1.5)
        q = sorted([x for x in LY if x['theta'] == 0.3 and x['eta'] == eta and x['sig'] == sig], key=lambda x: x['s'])
        ax[1].plot([x['s'] for x in q], [x['l1'] for x in q], LS[eta], color=COL[sig], marker=MK[sig], ms=4, lw=1.5)
ax[0].set_xlabel('elasticity of substitution s'); ax[0].set_ylabel(r'Hopf point $R_H$')
ax[1].set_xlabel('elasticity of substitution s'); ax[1].set_ylabel(r'first Lyapunov coefficient $\ell_1$')
ax[1].axhline(0, color='0.6', lw=0.8)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=COL[s], marker=MK[s], label=fr'$\sigma(c^*)={s}$') for s in COL]
h += [Line2D([], [], color='0.3', ls=LS[e], label=fr'$\eta={e:g}$') for e in LS]
ax[1].legend(handles=h, fontsize=7, frameon=False, ncol=2)
for a in ax:
    a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.25, lw=0.5)
ax[0].set_title('Saddle below the curve, completely unstable above', fontsize=9)
ax[1].set_title(r'$\ell_1>0$: orbits on the side $R<R_H$', fontsize=9)
fig.tight_layout(); fig.savefig(D+'fig_local.pdf'); fig.savefig(D+'fig_local.png', dpi=130)
