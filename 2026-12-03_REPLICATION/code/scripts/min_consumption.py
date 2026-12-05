"""Optimal plans when capitalists have a minimum level of consumption.

Capitalists' utility is exponential, or isoelastic, on consumption at or above a minimum cmin = x c*; marginal
utility at the minimum is finite. For exponential utility this is u(c) = -exp(-gamma (c - cmin))/gamma on c >= cmin:
the factor exp(gamma cmin) is absorbed by the welfare weight, and the bias R = pi u'(c*)/m* is unchanged.

Economy: example (i) of the paper, capital share 0.3, rho = 0.04, omega = 1, sigma(c*) = 0.5, R = 1.9107 (the
exponential set of the working paper). Method: the direct method of kls_direct.py, unchanged, with its lower bound
on consumption set to cmin (horizon 30/rho = 750 years, then the stationary state), started from two paths: the
stationary state ('rest') and an oscillation of period 130 years ('wave'). A plan found by the direct method is
feasible, so its welfare is a lower bound on the optimum. The method imposes the capitalists' Euler equation with
equality at the minimum, so the net return equals rho during a spell at the minimum.

What the method identifies. The gradient of welfare with respect to consumption at date t falls like exp(-rho t),
so the plan is identified only over the first centuries: the two starts give paths that agree closely before year
300 and differ after year 450 at welfare differences of 1e-9 (independent check). Spells at the
minimum are therefore counted over the first WINDOW = 450 years only, separately for each start, and the statistics
of a cycle (between the starts of the second and third spells, from the plan with the higher welfare) are reported
only when both starts have at least three spells in the window.

usage: min_consumption.py            runs every case and writes code/out/data/min_consumption.json
       min_consumption.py macros     writes code/out/macros/macros_min.tex, code/out/tables/tbl_min.tex and tbl_min_short.tex (five columns) from the json
"""
import os, sys, json, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import Econ, critical_real_part
from scipy.optimize import brentq
from kls_direct import Direct

OUT = os.path.join(HERE, '..', 'out', 'data'); MAC = os.path.join(HERE, '..', 'out', 'macros')
BASE = dict(theta=0.3, rho=0.04, omega=1.0, sig=0.5, R=1.9107)
CASES = ([('exp', 0.0, x, 1500) for x in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)] +
         [('exp', 0.5, x, 1500) for x in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)] +
         [('exp', 0.5, 0.7, 3000)] +
         [('iso', 0.0, 0.3, 1500), ('iso', 0.5, 0.7, 1500)])
WINDOW = 450.0                                # years over which spells are counted
TOL = 1e-3                                    # consumption within TOL c* of the minimum counts as at the minimum


def solve(util, eta, x, N):
    E = Econ(util=util, eta=eta, **BASE)
    T = 30 / E.rho; h = T / N
    D = Direct(E, E.ks, T, h); D.cmin = x * E.cs
    Wrest = D.welfare(np.full(D.N + 1, E.cs))[0]
    best = None; Ws = {}; sp = {}; paths = {}
    spells = lambda c: [float(a) for a in D.t[1:][(c[1:] <= (x + TOL) * E.cs) & ~(c[:-1] <= (x + TOL) * E.cs)] if a < WINDOW]
    for start in ('rest', 'wave'):
        c0 = np.full(D.N + 1, E.cs) if start == 'rest' else E.cs * (1 + 0.4 * np.cos(2 * np.pi * D.t / 130))
        c0 = np.maximum(c0, 1.01 * x * E.cs); c0[-1] = E.cs
        s = D.solve(c0); Ws[start] = s['W']; sp[start] = spells(s['c']); paths[start] = s['c']
        if best is None or s['W'] > best['W']:
            best = s
    c = best['c']; q, I, k, km, kd, cm, Tm, l, cL = D.forward(c)
    tau = 1 - (Tm / km) / E.f1(km, l)                          # tax on capital income, at the midpoints (Tm/km: net return)
    y = E.f(km, l)
    tm = D.t[:-1] + h / 2
    at = c <= (x + TOL) * E.cs
    starts = np.array(spells(c))
    dc = np.abs(paths['rest'] - paths['wave']) / E.cs
    init = lambda cc: float(D.t[int(np.argmax(cc > (x + TOL) * E.cs))]) if cc[0] <= (x + TOL) * E.cs else 0.0   # years at the minimum from date zero
    r = dict(util=util, eta=eta, x=x, N=N, W=best['W'], W_by_start=Ws, k0_err=best['k0_err'],
             gain_over_rest=float(E.ce(best['W']) - E.ce(Wrest)), spells_by_start=sp,
             n_spells_rest=len(sp['rest']), n_spells_wave=len(sp['wave']),
             c_min_in_window=float(c[D.t < WINDOW].min() / E.cs),
             initial_spell=init(c), initial_spell_by_start={k: init(v) for k, v in paths.items()}, c0=float(c[0] / E.cs),
             path_gap=dict(before_150=float(dc[D.t < 150].max()), y150_300=float(dc[(D.t >= 150) & (D.t < 300)].max()),
                           y300_450=float(dc[(D.t >= 300) & (D.t < 450)].max()), after_450=float(dc[D.t >= 450].max())))
    if min(len(sp['rest']), len(sp['wave'])) >= 3 and len(starts) >= 3:
        a, b = starts[1], starts[2]
        m = (D.t >= a) & (D.t < b); mm = (tm >= a) & (tm < b)
        r['cycle'] = dict(period=float(b - a), share_at_min=float(at[m].mean()),
                          c=[float(c[m].min() / E.cs), float(c[m].max() / E.cs)],
                          k=[float(k[m].min() / E.ks), float(k[m].max() / E.ks)],
                          tau=[float(tau[mm].min()), float(tau[mm].max())],
                          tau_at_min_median=float(np.median(tau[mm & at[:-1]])),
                          hours=[float(l[mm].min()), float(l[mm].max())] if eta > 0 else [1.0, 1.0],
                          output=[float(y[mm].min() / E.f(E.ks, 1.0)), float(y[mm].max() / E.f(E.ks, 1.0))])
    return r


def local():
    """Roots of the stationary state (units of rho) at the two elasticities, and the Hopf point in the Frisch elasticity."""
    out = {}
    for util in ('exp', 'iso'):
        for eta in (0.0, 0.5):
            r = np.linalg.eigvals(Econ(util=util, eta=eta, **BASE).jacobian())
            out[f'{util}_{eta}'] = dict(roots=[[float(z.real), float(z.imag)] for z in r], n_stable=int(np.sum(r.real < -1e-9)))
    out['hopf_eta_exp'] = float(brentq(lambda e: critical_real_part(Econ(util='exp', eta=e, **BASE)), 0.001, 0.5, xtol=1e-12))
    return out


def run():
    res = dict(base=BASE, tol=TOL, local=local(), runs=[])
    print(res['local'], flush=True)
    for util, eta, x, N in CASES:
        t0 = time.time(); r = solve(util, eta, x, N); r['seconds'] = time.time() - t0
        res['runs'].append(r)
        print(json.dumps({k: (v if not isinstance(v, float) else round(v, 6)) for k, v in r.items()}), flush=True)
        json.dump(res, open(os.path.join(OUT, 'min_consumption.json'), 'w'), indent=1)


def macros():
    d = json.load(open(os.path.join(OUT, 'min_consumption.json')))
    get = lambda u, e, x, N=1500: next(r for r in d['runs'] if (r['util'], r['eta'], r['x'], r['N']) == (u, e, x, N))
    pc = lambda v: f'{100 * v:.0f}'
    yr = lambda v: f'{np.floor(v + 0.5):.0f}'                 # years, halves rounded up
    L = ['% generated by code/scripts/min_consumption.py macros; do not edit']
    add = lambda name, val, src: L.append(f'\\newcommand{{\\{name}}}{{{val}}}% {src}')
    add('minR', f"{d['base']['R']:.2f}", 'design'); add('minSig', d['base']['sig'], 'design')
    for tag, eta, x in (('Fix', 0.0, 0.3), ('El', 0.5, 0.7)):
        r = get('exp', eta, x); cy = r['cycle']; src = f'min_consumption.json exp eta {eta} x {x}'
        add(f'min{tag}X', x, 'design'); add(f'min{tag}Eta', eta if eta else 0, 'design')
        add(f'min{tag}Period', yr(cy['period']), src); add(f'min{tag}Share', pc(cy['share_at_min']), src)
        add(f'min{tag}Cmax', f"{cy['c'][1]:.2f}", src)
        add(f'min{tag}Klo', f"{cy['k'][0]:.2f}", src); add(f'min{tag}Khi', f"{cy['k'][1]:.2f}", src)
        add(f'min{tag}TauLo', pc(cy['tau'][0]), src); add(f'min{tag}TauHi', pc(cy['tau'][1]), src)
        add(f'min{tag}Subsidy', pc(-cy['tau'][0]), src)
        add(f'min{tag}TauAtMin', pc(cy['tau_at_min_median']), src)
        add(f'min{tag}Gain', f"{100 * r['gain_over_rest']:.2f}", src)
        add(f'min{tag}Ylo', f"{cy['output'][0]:.2f}", src); add(f'min{tag}Yhi', f"{cy['output'][1]:.2f}", src)
        if eta: add(f'min{tag}Hlo', f"{cy['hours'][0]:.2f}", src); add(f'min{tag}Hhi', f"{cy['hours'][1]:.2f}", src)
    f = get('exp', 0.5, 0.7, 3000)
    add('minElPeriodFine', yr(f['cycle']['period']), 'step halved'); add('minElShareFine', pc(f['cycle']['share_at_min']), 'step halved')
    add('minElGainFine', f"{100 * f['gain_over_rest']:.2f}", 'step halved')
    el = [r for r in d['runs'] if r['util'] == 'exp' and r['eta'] == 0.5 and r['N'] == 1500]
    assert all('cycle' in r for r in el)
    add('minElXMin', min(r['x'] for r in el), 'smallest minimum run at eta 0.5'); add('minElXMax', max(r['x'] for r in el), 'largest minimum run at eta 0.5')
    fx = [r for r in d['runs'] if r['util'] == 'exp' and r['eta'] == 0.0 and r['N'] == 1500]
    both = [r['x'] for r in fx if 'cycle' in r]; one = [r['x'] for r in fx if max(r['n_spells_rest'], r['n_spells_wave']) <= 1]
    mixed = [r['x'] for r in fx if 'cycle' not in r and max(r['n_spells_rest'], r['n_spells_wave']) > 1]
    add('minFixXBothMax', max(both), 'fixed hours: largest minimum at which both starts have three spells in the window')
    add('minFixXOneSpellMin', min(one), 'fixed hours: smallest minimum at which both starts have at most one spell')
    add('minFixXMixed', ' and '.join(f'{v:g}' for v in mixed) if mixed else 'none', 'fixed hours: minimums at which the two starts differ')
    sp = get('exp', 0.5, 0.7)['spells_by_start']['rest']
    add('minElFirstGap', yr(sp[1] - sp[0]), 'years between the starts of the first and second spells')
    add('minElFirstSpell', yr(sp[0]), 'start of the first spell, years')
    ini = [r['x'] for r in el if r['initial_spell'] > 0]
    add('minElXInitialMin', min(ini) if ini else 'none', 'eta 0.5: smallest minimum at which the plan starts at the minimum')
    add('minElCzero', f"{get('exp', 0.5, 0.3)['c0']:.2f}", 'eta 0.5: c(0)/c* when the minimum does not bind at date zero')
    add('minFixCzero', f"{get('exp', 0.0, 0.3)['c0']:.2f}", 'fixed hours: c(0)/c* when the minimum does not bind at date zero')
    add('minInitialMax', f"{max(r['initial_spell'] for r in d['runs']):g}", 'longest stay at the minimum from date zero, years (one step)')
    add('minElInitial', yr(get('exp', 0.5, 0.7)['initial_spell']), 'eta 0.5, x 0.7: years at the minimum from date zero')
    add('minElSpellTwo', yr(sp[1]), 'start of the second spell'); add('minElSpellThree', yr(sp[2]), 'start of the third spell')
    g = get('exp', 0.5, 0.7)['path_gap']
    add('minElGapEarly', (lambda m, e: f"{m}\\times10^{{{int(e)}}}")(*f"{g['before_150']:.0e}".split('e')), 'largest gap in c/c* between the two starts before year 150')
    add('minElGapMid', f"{g['y300_450']:.2f}", 'years 300 to 450'); add('minElGapLate', f"{g['after_450']:.2f}", 'after year 450')
    for tag, eta, x in (('Fix', 0.0, 0.3), ('El', 0.5, 0.7)):
        add(f'minIso{tag}Cmin', f"{get('iso', eta, x)['c_min_in_window']:.2f}", 'isoelastic: lowest c/c* in the window')
    rows = ['% generated by code/scripts/min_consumption.py macros; do not edit', r'\begin{tblr}{ccccccccc}', r'\toprule',
            r'$\eta$ & $x$ & spells (i) & spells (ii) & interval & share & peak & tax & gain \\', r'\midrule']
    for r in d['runs']:
        if r['util'] != 'exp' or r['N'] != 1500: continue
        e = 'exogenous' if r['eta'] == 0 else f"{r['eta']:g}"
        head = f"{e} & ${r['x']:g}$ & ${r['n_spells_rest']}$ & ${r['n_spells_wave']}$"
        if 'cycle' in r:
            cy = r['cycle']
            rows.append(f"{head} & ${cy['period']:.0f}$ & ${100 * cy['share_at_min']:.0f}$ & ${cy['c'][1]:.2f}$ & "
                        f"${100 * cy['tau'][0]:.0f}$ to ${100 * cy['tau'][1]:.0f}$ & ${100 * r['gain_over_rest']:.2f}$ \\\\")
        else:
            rows.append(f"{head} & & & & & ${100 * r['gain_over_rest']:.2f}$ \\\\")
    rows += [r'\bottomrule', r'\end{tblr}']
    open(os.path.join(MAC, '..', 'tables', 'tbl_min.tex'), 'w').write('\n'.join(rows) + '\n')
    short = ['% generated by code/scripts/min_consumption.py macros; do not edit', r'\begin{tblr}{ccccc}', r'\toprule',
             r'$\eta$ & $x$ & spells (i) & spells (ii) & gain \\', r'\midrule']
    for r in d['runs']:
        if r['util'] != 'exp' or r['N'] != 1500: continue
        e = 'exogenous' if r['eta'] == 0 else f"{r['eta']:g}"
        short.append(f"{e} & ${r['x']:g}$ & ${r['n_spells_rest']}$ & ${r['n_spells_wave']}$ & ${100 * r['gain_over_rest']:.2f}$ \\\\")
    short += [r'\bottomrule', r'\end{tblr}']
    open(os.path.join(MAC, '..', 'tables', 'tbl_min_short.tex'), 'w').write('\n'.join(short) + '\n')
    print('\n'.join(rows))
    open(os.path.join(MAC, 'macros_min.tex'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    macros() if len(sys.argv) > 1 and sys.argv[1] == 'macros' else run()
