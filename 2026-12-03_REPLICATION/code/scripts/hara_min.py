"""Capitalists whose utility lies between isoelastic and exponential, with a minimum level of consumption.

Utility: u'(c) = (c + a)^(-sig0) with a > 0, on c >= cmin = x c*. The elasticity of marginal utility is
sigma(c) = sig0 c/(c + a), which rises with consumption, and eps = c sigma'(c)/sigma(c) = a/(c + a) lies between 0
(isoelastic, a = 0) and 1 (exponential, a -> infinity). Marginal utility is finite at every c >= 0. The parameters
are set by eps and sigma at the stationary state: a = c* eps/(1 - eps), sig0 = sigma(c*)/(1 - eps).

Economy: example (i) of the paper, capital share 0.3, rho = 0.04, omega = 1, sigma(c*) = 0.5.

  1. The critical bias: the lowest bias R = pi u'(c*)/m* at which the stationary state is completely unstable, for
     eps in EPS and Frisch elasticities in ETAS (the root in R of the smallest real part among the four roots).
  2. Plans by the direct method of kls_direct.py (its forward pass and objective unchanged; the two utility-specific
     derivatives are overridden here), with the conventions of min_consumption.py: two starting paths, spells at the
     minimum counted over the first 450 years for each starting path, statistics between the starts of the second and
     third spells when both starting paths give three spells.

usage: hara_min.py           runs and writes code/out/data/hara_min.json
       hara_min.py macros    writes code/out/macros/macros_hara.tex and code/out/tables/tbl_hara.tex
       hara_min.py test      checks the gradient and the limits eps -> 0 and eps -> 1 of the roots
"""
import os, sys, json, time, warnings
import numpy as np
from scipy.optimize import brentq
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kls_common import Econ
from kls_direct import Direct

OUT = os.path.join(HERE, '..', 'out', 'data'); MAC = os.path.join(HERE, '..', 'out', 'macros')
BASE = dict(theta=0.3, rho=0.04, omega=1.0, sig=0.5)
EPS = (0.25, 0.5, 0.75, 0.9); ETAS = (0.0, 0.5, 2.0)
EX = dict(eps=0.75, eta=0.5)                  # the example
WINDOW = 450.0; TOL = 1e-3


class HEcon(Econ):
    def __init__(s, eps, theta=0.3, rho=0.04, omega=1.0, eta=0.0, sig=0.5, R=2.0):
        cs = rho * (theta / rho) ** (1 / (1 - theta))
        s.eps0 = eps; s.a = cs * eps / (1 - eps); s.sig0 = sig / (1 - eps)
        Econ.__init__(s, theta=theta, rho=rho, omega=omega, eta=eta, util='hara', sig=sig, R=R)

    def u(s, c):
        x = c + s.a
        return np.log(x) if abs(s.sig0 - 1) < 1e-12 else (x ** (1 - s.sig0) - 1) / (1 - s.sig0)

    def up(s, c): return (c + s.a) ** (-s.sig0)
    def sfun(s, c): return (c + s.a) / s.sig0
    def dsfun(s, c): return 1 / s.sig0 + 0 * c
    def eps(s): return s.eps0
    def c_of_upsilon(s, ups): return ups ** (-1 / s.sig0) - s.a


class HDirect(Direct):
    def dq(s, c):
        E = s.E
        return (c + E.a) ** (-E.sig0) * (1 - E.sig0 * c / (c + E.a))

    def reverse(s, c, I, k, Gk, Gc):
        from scipy.signal import lfilter
        E, N, h, beta = s.E, s.N, s.h, s.beta
        Gk = Gk.copy(); Gc = Gc.copy()
        Gc += Gk * k * E.sig0 / (c + E.a); GI = Gk * (c + E.a) ** E.sig0     # k = I/u'(c)
        Gq = np.zeros(N + 1)
        acc = lfilter([1.0], [1.0, -beta], GI[:N])
        Gq[:N] += acc * h / 2; Gq[1:] += acc * h * beta / 2
        GIN = GI[N] + beta * acc[-1]
        Gq[N] += GIN / E.rho
        Gc += Gq * s.dq(c)
        return Gc


def make(eps, eta, R):
    if eps == 0: return Econ(util='iso', eta=eta, R=R, **BASE)
    if eps == 1: return Econ(util='exp', eta=eta, R=R, **BASE)
    return HEcon(eps, eta=eta, R=R, **BASE)


def min_real(eps, eta, R):
    return float(np.linalg.eigvals(make(eps, eta, R).jacobian()).real.min())


def critical_bias(eps, eta, lo=1.01, hi=12.0):
    f = lambda R: min_real(eps, eta, R)
    if f(hi) < 0: return None
    return float(brentq(f, lo, hi, xtol=1e-10))


def solve(eps, eta, R, x, N=1500):
    E = make(eps, eta, R)
    T = 30 / E.rho; h = T / N
    D = (HDirect if isinstance(E, HEcon) else Direct)(E, E.ks, T, h); D.cmin = x * E.cs
    Wrest = D.welfare(np.full(D.N + 1, E.cs))[0]
    spells = lambda c: [float(a) for a in D.t[1:][(c[1:] <= (x + TOL) * E.cs) & ~(c[:-1] <= (x + TOL) * E.cs)] if a < WINDOW]
    best = None; Ws = {}; sp = {}; paths = {}
    for start in ('rest', 'wave'):
        c0 = np.full(D.N + 1, E.cs) if start == 'rest' else E.cs * (1 + 0.4 * np.cos(2 * np.pi * D.t / 130))
        c0 = np.maximum(c0, 1.01 * x * E.cs + 1e-3 * E.cs); c0[-1] = E.cs
        s = D.solve(c0); Ws[start] = s['W']; sp[start] = spells(s['c']); paths[start] = s['c']
        if best is None or s['W'] > best['W']: best = s
    c = best['c']; q, I, k, km, kd, cm, Tm, l, cL = D.forward(c)
    tau = 1 - (Tm / km) / E.f1(km, l); tm = D.t[:-1] + h / 2
    at = c <= (x + TOL) * E.cs; starts = np.array(spells(c))
    dc = np.abs(paths['rest'] - paths['wave']) / E.cs
    init = lambda cc: float(D.t[int(np.argmax(cc > (x + TOL) * E.cs))]) if cc[0] <= (x + TOL) * E.cs else 0.0   # years at the minimum from date zero
    r = dict(eps=eps, eta=eta, R=R, x=x, N=N, W=best['W'], W_by_start=Ws, k0_err=best['k0_err'],
             gain_over_rest=float(E.ce(best['W']) - E.ce(Wrest)), spells_by_start=sp,
             c_min_in_window=float(c[D.t < WINDOW].min() / E.cs),
             initial_spell=init(c), c0=float(c[0] / E.cs), c_max=float(c.max() / E.cs), tau_range=[float(tau.min()), float(tau.max())],
             path_gap_before_300=float(dc[D.t < 300].max()))
    if min(len(sp['rest']), len(sp['wave'])) >= 3 and len(starts) >= 3:
        a, b = starts[1], starts[2]; m = (D.t >= a) & (D.t < b); mm = (tm >= a) & (tm < b)
        r['cycle'] = dict(period=float(b - a), share_at_min=float(at[m].mean()),
                          c=[float(c[m].min() / E.cs), float(c[m].max() / E.cs)],
                          k=[float(k[m].min() / E.ks), float(k[m].max() / E.ks)],
                          tau=[float(tau[mm].min()), float(tau[mm].max())])
    return r


def run():
    res = dict(base=BASE, example=EX, critical={}, runs=[])
    for eps in EPS + (1,):
        for eta in ETAS:
            res['critical'][f'{eps}_{eta}'] = critical_bias(eps, eta)
    print(res['critical'], flush=True)
    Rc = res['critical'][f"{EX['eps']}_{EX['eta']}"]
    R = round(Rc + 0.2, 1); res['example']['R'] = R; res['example']['R_critical'] = Rc
    for x in (0.3, 0.5, 0.7):
        t0 = time.time(); r = solve(EX['eps'], EX['eta'], R, x); r['seconds'] = time.time() - t0
        res['runs'].append(r); print(json.dumps(r)[:900], flush=True)
        json.dump(res, open(os.path.join(OUT, 'hara_min.json'), 'w'), indent=1)
    json.dump(res, open(os.path.join(OUT, 'hara_min.json'), 'w'), indent=1)


def test():
    # roots: eps -> 1 approaches exponential utility; eps -> 0 approaches isoelastic utility
    for eta in (0.0, 0.5):
        print('eta', eta, 'eps 0.99 vs exp', min_real(0.99, eta, 1.9107), min_real(1, eta, 1.9107),
              '| eps 0.01 vs iso', min_real(0.01, eta, 1.9107), min_real(0, eta, 1.9107))
    # gradient of the direct method's objective against central differences
    E = make(0.75, 0.5, 2.4); T = 30 / E.rho; D = HDirect(E, E.ks, T, T / 300)
    rng = np.random.default_rng(0); z = 0.05 * rng.standard_normal(D.N) / D.sc
    f0, g = D.fg(z, 0.3, 10.0); err = []
    for i in (0, 3, 10, 25, 40, 60):                       # early dates: later ones are below the rounding error of the difference
        d = np.zeros(D.N); d[i] = 1e-4
        fd = (D.fg(z + d, 0.3, 10.0)[0] - D.fg(z - d, 0.3, 10.0)[0]) / 2e-4
        err.append(abs(fd - g[i]) / max(abs(g[i]), 1e-12))
    print('gradient: largest relative error against central differences', max(err))


def macros():
    d = json.load(open(os.path.join(OUT, 'hara_min.json')))
    L = ['% generated by code/scripts/hara_min.py macros; do not edit']
    add = lambda name, val, src: L.append(f'\\newcommand{{\\{name}}}{{{val}}}% {src}')
    ex = d['example']; pc = lambda v: f'{100 * v:.0f}'; yr = lambda v: f'{np.floor(v + 0.5):.0f}'
    add('haraEps', ex['eps'], 'design'); add('haraEta', ex['eta'], 'design'); add('haraR', ex['R'], 'critical bias + 0.2, one decimal')
    add('haraRcrit', f"{ex['R_critical']:.2f}", 'critical bias of the example')
    add('haraAoverC', f"{ex['eps'] / (1 - ex['eps']):g}", 'a/c* = eps/(1-eps)'); add('haraSigZero', f"{d['base']['sig'] / (1 - ex['eps']):g}", 'sig0')
    r = next(r for r in d['runs'] if r['x'] == 0.7)
    if 'cycle' in r:
        cy = r['cycle']; src = 'hara_min.json x 0.7'
        add('haraX', 0.7, 'design'); add('haraPeriod', yr(cy['period']), src); add('haraShare', pc(cy['share_at_min']), src)
        add('haraCmax', f"{cy['c'][1]:.2f}", src); add('haraSubsidy', pc(-cy['tau'][0]), src); add('haraTauHi', pc(cy['tau'][1]), src)
        add('haraGain', f"{100 * r['gain_over_rest']:.2f}", src)
        sp = r['spells_by_start']['rest']
        add('haraSpellOne', yr(sp[0]), src); add('haraSpellTwo', yr(sp[1]), src); add('haraSpellThree', yr(sp[2]), src)
    add('haraInitial', yr(r['initial_spell']), 'x 0.7: years at the minimum from date zero')
    add('haraInitialAll', ', '.join(f"{yr(q['initial_spell'])} at $x={q['x']:g}$" for q in d['runs']), 'years at the minimum from date zero')
    g = [100 * q['gain_over_rest'] for q in d['runs']]; add('haraGainLo', f'{min(g):.2f}', 'gains at the three minimums'); add('haraGainHi', f'{max(g):.2f}', 'gains at the three minimums')
    add('haraCmaxAll', f"{r['c_max']:.2f}", 'x 0.7: peak of c/c* over the whole plan')
    add('haraCzero', f"{min(q['c0'] for q in d['runs']):.2f}", 'c(0)/c* (lowest of the three runs)')
    add('haraSpellCounts', ', '.join(f"{len(r['spells_by_start']['rest'])} and {len(r['spells_by_start']['wave'])} at $x={r['x']:g}$" for r in d['runs']), 'spells in 450 years, two starts')
    open(os.path.join(MAC, 'macros_hara.tex'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    rows = ['% generated by code/scripts/hara_min.py macros; do not edit', r'\begin{tblr}{ccccc}', r'\toprule',
            r'$\varepsilon$ & $a/c^*$ & fixed hours & $\eta=0.5$ & $\eta=2$ \\', r'\midrule']
    fmt = lambda v: '--' if v is None else f'${v:.2f}$'
    for eps in list(EPS) + [1]:
        ac = 'exponential' if eps == 1 else f'${eps / (1 - eps):.2f}$'
        rows.append(f"${eps:g}$ & {ac} & " + ' & '.join(fmt(d['critical'][f'{eps}_{eta}']) for eta in ETAS) + r' \\')
    rows += [r'\bottomrule', r'\end{tblr}']
    open(os.path.join(MAC, '..', 'tables', 'tbl_hara.tex'), 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))


if __name__ == '__main__':
    a = sys.argv[1] if len(sys.argv) > 1 else ''
    test() if a == 'test' else (macros() if a == 'macros' else run())
