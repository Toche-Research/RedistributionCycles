"""Region map (figure) and tables from out/pts/*.json (HJB) and out/direct/*.json (direct method).
Writes out/fig_corners.pdf/.png, out/table_map.md, out/table_sets.md, out/table_refine.md, out/table_direct.md."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, glob
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, _RUNS + '/corners')
from hara import make, condC

D = _RUNS + '/corners/out'
pts = [json.load(open(f)) for f in glob.glob(f'{D}/pts/*.json')]
def KEY(s):
    d = {k: v for k, v in s.items() if k not in ('n', 'scheme')}
    if 'kls' not in d:
        d.setdefault('eta', 0); d.setdefault('theta', 0.3); d.setdefault('omega', 1.0)
        d = {k: float(v) for k, v in d.items()}
    return json.dumps(d, sort_keys=True)
DIR = {}
for fn in glob.glob(f'{D}/direct/*.json'):
    d = json.load(open(fn)); DIR.setdefault(KEY(d['spec']), []).append(d)


def verdict(d):
    """Final class: the direct method decides where it was run (best of its starts); otherwise the finest HJB grid,
    with grid artefacts set to 'unresolved': grid value below rest by more than 0.1 per cent; more than 30 per cent of
    the time at the top or side edges of the grid; an interior 'cycle' on the grid (none was confirmed); a 'corner' in
    the isoelastic family (the reflecting lower edge holds c at 0.001 c* against the Euler equation)."""
    s = d['spec']; k = KEY(s)
    ce = d['ce_vs_rest'] if d['ce_vs_rest'] is not None else -1
    grid_floor_ok = (d['cls'] in ('corner', 'cycle0') and ce > 0 and not d['unresolved'] and d['near_edge'] <= 0.3
                     and s.get('eps') != 0)
    if k in DIR:
        b = max(DIR[k], key=lambda x: x['W'])
        if b['share_floor_late'] < 0.5 and b['share_floor_all'] < 0.05:
            # interior plan from the direct method; a resolved grid plan at the floor worth 0.1 point more still wins
            if grid_floor_ok and 100*ce > 100*b.get('ce_vs_rest', 0)+0.1: return 'unresolved', False   # grid and direct method disagree
            return 'rest', True
        return (d['cls'] if d['cls'] in ('corner', 'cycle0') else 'corner'), True
    if d['unresolved'] or d['near_edge'] > 0.3 or d['k_late'][1] > 3.5: return 'unresolved', False   # k reaches the 4 k* edge
    if d['cls'] in ('cycle', 'other'): return 'unresolved', False
    if d['cls'] in ('corner', 'cycle0') and not grid_floor_ok: return 'unresolved', False
    return d['cls'], False


def best(sel):
    out = {}
    for d in pts:
        s = d['spec']
        if not sel(s): continue
        k = KEY(s)
        if k not in out or (s['n'], s.get('scheme', 'fd') == 'fd') > (out[k]['spec']['n'], out[k]['spec'].get('scheme', 'fd') == 'fd'):
            out[k] = d
    return list(out.values())


STY = {'rest': ('o', '#2b6cb0', 'interior: no time at the floor, no cycle'),
       'corner': ('v', '#c53030', 'corner: c to its floor for ever'),
       'cycle0': ('D', '#d69e2e', 'cycle through c = 0')}
UNRES = dict(marker='o', facecolors='none', edgecolors='0.45', s=60, linewidths=1.0)


def mark(ax, x, y, d):
    v, conf = verdict(d)
    if v == 'unresolved': ax.scatter([x], [y], zorder=3, **UNRES)
    else:
        m, c, _ = STY[v]; ax.scatter([x], [y], marker=m, color=c, s=46, zorder=3)
    if conf: ax.scatter([x], [y], marker='+', color='k', s=70, zorder=4, linewidths=1.2)


Rf = np.geomspace(0.45, 2.1, 300)


def shadeC(ax, ys, yfun, hess=False):
    from arrow import local
    for y0, y1, y in ys:
        ok = []
        for R in Rf:
            E = yfun(R, y)
            if not hess: l, r = condC(E); ok.append(l <= r)
            else: ok.append(local(E)['eig_scaled'][-1] <= 1e-9)
        ax.fill_between(Rf, y0, y1, where=np.array(ok), color='#bee3f8', alpha=0.8, lw=0, step='mid')


def xfmt(ax):
    ax.set_xscale('log'); ax.set_xticks([0.5, 0.7, 1, 1.5, 2]); ax.set_xticklabels(['0.5', '0.7', '1', '1.5', '2'])
    ax.minorticks_off(); ax.axvline(1, color='0.6', lw=0.6); ax.set_xlim(0.45, 2.1)


fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
EPSL = [(1, 'exponential, ε = 1 ("docile" family)'), (-1, 'subsistence, ε = −1 ("recalcitrant")'),
        (0, 'isoelastic, ε = 0 ("steady" family)')]
SIG = [0.25, 0.5, 0.75]
for ax, (eps, title) in zip(axes[0], EPSL):
    shadeC(ax, [(s-0.125, s+0.125, s) for s in SIG], lambda R, s, e=eps: make(e, s, R))
    for d in best(lambda s: s.get('eps') == eps and s.get('eta', 0) == 0 and s.get('theta', .3) == .3
                  and s.get('omega', 1) == 1 and 'ctop' not in s):
        mark(ax, d['spec']['R'], d['spec']['sig'], d)
    xfmt(ax); ax.set_yticks(SIG); ax.set_ylim(0.1, 0.9)
    ax.set_title(title, fontsize=9); ax.set_xlabel('bias R = πu′(c*)/m*', fontsize=8)
    if eps == 1: ax.set_ylabel('σ(c*), fixed hours', fontsize=8)
ETA = [0.0, 0.5, 2.0]
for ax, (eps, title) in zip(axes[1][:2], EPSL[:2]):
    shadeC(ax, [(i-0.4, i+0.4, e) for i, e in enumerate(ETA)], lambda R, e, ep=eps: make(ep, 0.5, R, e), hess=True)
    for d in best(lambda s: s.get('eps') == eps and s.get('sig') == 0.5 and s.get('theta', .3) == .3
                  and s.get('omega', 1) == 1 and s.get('eta', 0) in ETA):
        mark(ax, d['spec']['R'], ETA.index(d['spec'].get('eta', 0)), d)
    xfmt(ax); ax.set_yticks(range(3)); ax.set_yticklabels(['0', '0.5', '2']); ax.set_ylim(-0.6, 2.6)
    ax.set_title(title.split(' (')[0]+', σ(c*) = 0.5', fontsize=9); ax.set_xlabel('bias R', fontsize=8)
    if eps == 1: ax.set_ylabel('Frisch elasticity η', fontsize=8)
ax = axes[1][2]; ax.axis('off')
for k, (m, c, lab) in STY.items(): ax.scatter([], [], marker=m, color=c, label=lab)
ax.scatter([], [], label='unresolved (grid artefact)', **UNRES)
ax.scatter([], [], marker='+', color='k', label='decided by the direct method')
ax.fill_between([], [], [], color='#bee3f8', label='(C) holds: H⁰ concave at x*')
ax.legend(loc='center', fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(f'{D}/fig_corners.pdf'); fig.savefig(f'{D}/fig_corners.png', dpi=130)


def ce(d): return '-' if d['ce_vs_rest'] is None else f"{100*d['ce_vs_rest']:.2f}"
def C(d): return '-' if 'C_lhs' not in d else ('holds' if d['C_lhs'] <= d['C_rhs'] else 'fails') + f" ({d['C_lhs']:.2f} vs {d['C_rhs']:.2f})"
def hess(d): return '-' if d['arrow_max_eig'] is None else f"{d['arrow_max_eig']:.2f}"
def side(d): return {2: 'saddle', 0: 'unstable'}.get(d['n_stable_roots'], f"{d['n_stable_roots']} stable")
def lab(d):
    v, conf = verdict(d)
    return f"**{v}**{' (direct)' if conf else ''}; grid: {d['cls']}"


rows = sorted(best(lambda s: 'kls' not in s and s.get('theta', .3) == .3 and s.get('omega', 1) == 1 and 'ctop' not in s),
              key=lambda d: (-d['spec']['eps'], d['spec'].get('eta', 0), d['spec']['sig'], d['spec']['R']))
with open(f'{D}/table_map.md', 'w') as f:
    f.write('| ε | η | σ(c*) | R | n | verdict; grid class | at floor | k/k\\*, years 400 to 800 | CE vs rest, per cent (grid) | (C) | top eig. of H⁰ | x\\* |\n|' + '---|'*12 + '\n')
    for d in rows:
        s = d['spec']
        f.write(f"| {s['eps']:g} | {s.get('eta', 0):g} | {s['sig']:g} | {s['R']:g} | {s['n']} | {lab(d)} | {d['share_at_floor']:.2f} | "
                f"{d['k_late'][0]:.2f} to {d['k_late'][1]:.2f} | {ce(d)} | {C(d)} | {hess(d)} | {side(d)} |\n")


def setname(s):
    if 'kls' in s: return f"KLS example ({s['kls']}), R = {s['R']}"
    return {1: 'docile', -1: 'recalcitrant', 0: 'steady'}[s['eps']] + f", η = {s.get('eta', 0):g}"


sets = best(lambda s: 'kls' in s or s.get('omega', 1) == 4.0 or (s.get('eps') == 1 and s.get('R') == 1.9107)
            or (s.get('eps') == -1 and s.get('R') == 0.6 and s.get('sig') == 0.75))
sets = sorted(sets, key=lambda d: (setname(d['spec']).split(',')[0], d['spec'].get('eta', 0), d['spec'].get('R', 0)))
with open(f'{D}/table_sets.md', 'w') as f:
    f.write('| Economy | n | x\\* | verdict; grid class | at floor | k/k\\*, years 400 to 800 | tax, per cent, years 400 to 800 | CE vs rest, per cent | (C) | top eig. of H⁰ |\n|' + '---|'*10 + '\n')
    for d in sets:
        f.write(f"| {setname(d['spec'])} | {d['spec']['n']} | {side(d)} | {lab(d)} | {d['share_at_floor']:.2f} | {d['k_late'][0]:.2f} to {d['k_late'][1]:.2f} | "
                f"{100*d['tau_late'][0]:.0f} to {100*d['tau_late'][1]:.0f} | {ce(d)} | {C(d)} | {hess(d)} |\n")
groups = {}
for d in pts: groups.setdefault(KEY(d['spec']), []).append(d)
with open(f'{D}/table_refine.md', 'w') as f:
    f.write('| Economy | grid | grid class | at floor | k/k\\* late | CE vs rest, per cent |\n|---|---|---|---|---|---|\n')
    for k, L in sorted(groups.items()):
        if len(L) < 2: continue
        for d in sorted(L, key=lambda d: d['spec']['n']):
            s = d['spec']
            name = setname(s) if 'kls' in s else f"ε={s['eps']:g}, σ={s['sig']:g}, R={s['R']:g}, η={s.get('eta', 0):g}" + (', ω=4' if s.get('omega', 1) == 4 else '')
            f.write(f"| {name} | n = {s['n']} | {d['cls']}{' (below rest)' if d['unresolved'] else ''} | {d['share_at_floor']:.2f} | {d['k_late'][0]:.2f} to {d['k_late'][1]:.2f} | {ce(d)} |\n")
with open(f'{D}/table_direct.md', 'w') as f:
    f.write('| Economy | start | value (feasible plan) | CE vs rest, per cent | share of t in 150 to 280 at floor | k/k\\*, t in 150 to 280 | min cL/EPS |\n|---|---|---|---|---|---|---|\n')
    for fn in sorted(glob.glob(f'{D}/direct/*.json'), key=lambda fn: json.dumps(json.load(open(fn))['spec'], sort_keys=True)):
        d = json.load(open(fn)); s = d['spec']
        f.write(f"| ε={s['eps']:g}, σ={s['sig']:g}, R={s['R']:g} | {d['init']} | {d['W']:.5f} | "
                f"{100*d.get('ce_vs_rest', float('nan')):.2f} | {d['share_floor_late']:.2f} | {d['k_late'][0]:.2f} to {d['k_late'][1]:.2f} | {d['cLmin_over_EPS']:.1f} |\n")
print('written')
