"""Region maps from out/summary.json. fig_map_Rs.pdf: (R, s) for CRRA (sigma = 0.5) and exponential (sigma(c*) = 0.5)
capitalists at eta = 0 and 1; shaded: x* completely unstable (closed form, R > R_H(s)). fig_map_Rsig.pdf: (R, sigma) for
CRRA capitalists at s = 1 (eta = 0, 1) and s = 0.25 (eta = 0). Filled marker: decided by the direct method."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, _RUNS + '/ces_crra')
from cesecon import closed_form

D = _RUNS + '/ces_crra/out/'
rows = json.load(open(D+'summary.json'))
ST = {'D': ('#6250d6', 'v', 'drifts from x* (sigma > 1)'), 'I': ('#2a78d6', 'o', 'interior (converges to x*)'), 'Z': ('#eb6834', 's', 'cycle through c = 0'),
      'K': ('#eda100', 'D', 'corner'), 'C': ('#1baf7a', '^', 'interior cycle'), '?': ('#8a8984', 'X', 'unresolved')}


def sel(**kw):
    out = []
    for r in rows:
        e = r['econ']
        if all(abs(e[a]-b) < 1e-9 if not isinstance(b, str) else e[a] == b for a, b in kw.items()): out.append(r)
    return out


def draw(ax, rs, xk, yk):
    for r in rs:
        v = r['verdict']; L = v[0] if v[0] in ST else '?'
        if v.startswith('?'): L = '?'
        col, mk, _ = ST[L]; filled = '+' in v
        ax.plot(r['econ'][xk], r['econ'][yk], mk, ms=8, mfc=col if filled else 'white', mec=col, mew=1.8)


def frame(ax, title, xl, yl):
    ax.set_title(title, fontsize=9); ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=0.25, lw=0.5)


fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.5))
sg = np.linspace(0.2, 2.1, 200)
for j, eta in enumerate((0.0, 1.0)):
    draw(ax[0, j], sel(kind='iso', sig=0.5, eta=eta, theta=0.3, omega=1.0), 'R', 's')
    frame(ax[0, j], f'CRRA capitalists, $\\sigma=0.5$, $\\eta={eta:g}$ (saddle everywhere)', 'bias R', 'elasticity of substitution s')
    draw(ax[1, j], sel(kind='exp', sig=0.5, eta=eta, theta=0.3, omega=1.0), 'R', 's')
    RH = [closed_form(0.3, 1.0, 0.5, s, eta, 1.0, 1.0)['RH'] for s in sg]
    ax[1, j].fill_betweenx(sg, RH, 3.2, color='0.9', zorder=0); ax[1, j].plot(RH, sg, color='0.4', lw=1)
    ax[1, j].set_xlim(1.1, 2.35)
    frame(ax[1, j], f'Exponential capitalists, $\\sigma(c^*)=0.5$, $\\eta={eta:g}$; shaded: $R>R_H(s)$', 'bias R', 'elasticity of substitution s')
h = [Line2D([], [], ls='', marker=ST[k][1], mfc=ST[k][0], mec=ST[k][0], ms=7, label=ST[k][2]) for k in ST]
h.append(Line2D([], [], ls='', marker='o', mfc='white', mec='0.3', ms=7, label='open: grid only'))
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(D+'fig_map_Rs.pdf'); fig.savefig(D+'fig_map_Rs.png', dpi=110)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.9))
for a, (s, eta) in zip(ax, ((1.0, 0.0), (1.0, 1.0), (0.25, 0.0))):
    draw(a, sel(kind='iso', s=s, eta=eta, theta=0.3, omega=1.0), 'R', 'sig')
    frame(a, f'CRRA capitalists, s = {s:g}, $\\eta={eta:g}$', 'bias R', r'$\sigma$ (inverse intertemporal elasticity)')
fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, fontsize=7.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(D+'fig_map_Rsig.pdf'); fig.savefig(D+'fig_map_Rsig.png', dpi=110)
