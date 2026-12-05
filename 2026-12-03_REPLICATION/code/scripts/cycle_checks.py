"""Checks on the plans computed by the direct method (kls_direct.py), in example (i) with rho = 0.04 and omega = 1.

  part A  exponential utility, capital share 0.3, sigma(c*) = 0.5, bias 1.9107, minimum consumption 0, 0.3 and 0.7 of
          c*: the first-order conditions of the discrete problem at the plan found (sign of the multipliers at the
          lower bound; gradient at the nodes above the bound, within the first 450 years, relative to the largest
          multiplier); the loss from forbidding a return to within 0.02 c* or 0.05 c* of the minimum from 20 years
          before the second spell, at date zero and multiplied by exp(rho s), s the date the restriction starts; the dates of the spells at horizons rho T = 30, 40 and 50.
  part B  a search for spells at the lower bound: isoelastic utility with sigma = 0.5, 1.5 and 2, and exponential
          utility with sigma(c*) = 0.5, over capital shares, biases and Frisch elasticities.

Each case is solved from two starting paths, the stationary state ("rest") and an oscillation ("wave"); a start whose
plan is infeasible is reported as failed. Gains and losses are permanent proportional changes in the consumption of
both classes at the stationary state.

usage: cycle_checks.py A | B     writes code/out/data/cycle_checks_A.json or cycle_checks_B.json
       cycle_checks.py macros    writes code/out/macros/macros_checks.tex from the two files
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from scipy.optimize import minimize
import min_consumption as MC
from kls_direct import Direct
Econ = MC.Econ
WINDOW = 450.0; TOL = 1e-3
FTOL_EXP = 16; GTOL_EXP = 12                 # L-BFGS-B stopping rules, as in kls_direct.py: ftol = 1e-16, gtol = 1e-12
LEAD = 20                                   # years before the second spell at which the restriction starts
LATE = 300                                  # start of the late window of the search runs

def solve_full(D, c_init, lo=None, outer=12):
    """Direct.solve with the multiplier kept and optional node-wise lower bounds lo (in levels)."""
    z = D.pack(c_init); E = D.E
    lo = np.full(D.N, D.cmin) if lo is None else lo
    bounds = [((lo[i] / E.cs - 1) / D.sc[i], None) for i in range(D.N)]
    lam, pen = 0.0, 10.0
    for it in range(outer):
        res = minimize(D.fg, z, args=(lam, pen), jac=True, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=40000, maxfun=80000, ftol=10.0 ** -FTOL_EXP, gtol=10.0 ** -GTOL_EXP, maxcor=50))
        z = res.x; c = D.unpack(z); k = D.forward(c)[2]; g = (k[0] - D.k0) / D.k0
        lam += 2 * pen * g
        if abs(g) < 1e-10 and it >= 1: break
        pen *= 3
    c = D.unpack(z); W, k = D.welfare(c)
    f, gr = D.fg(z, lam, 0.0)                      # gradient of -(W/Sc - lam g) in z
    dW = -gr / (E.cs * D.sc)                       # d(W/Sc - lam g)/dc_i
    at = c[:D.N] <= lo + 1e-9 * E.cs
    scale = np.abs(dW).max() + 1e-300
    return dict(W=W, c=c, k=k, k0_err=float(g), lam=float(lam), at=at, dW=dW,
                foc_free=float(np.abs(dW[(~at) & (D.t[:D.N] < 450)]).max() / (np.abs(dW[at & (D.t[:D.N] < 450)]).max() + 1e-300)) if (at & (D.t[:D.N] < 450)).any() else float(np.abs(dW[D.t[:D.N] < 450]).max()),
                mult_wrong_sign=int(np.sum(dW[at] > 1e-12 * scale)), n_at=int(at.sum()))

def spells(D, c, x):
    E = D.E; m = c <= (x + TOL) * E.cs
    return [float(a) for a in D.t[1:][m[1:] & ~m[:-1]] if a < WINDOW]

def describe(D, s, x):
    E = D.E; c = s['c']; t = D.t
    w = (t >= 150) & (t < WINDOW)
    dev = c / E.cs - 1
    turns = int(np.sum(np.diff(np.sign(np.diff(c[t < WINDOW]))) != 0))
    return dict(spells=spells(D, c, x), amp_150_450=float(np.abs(dev[w]).max()), amp_300_450=float(np.abs(dev[(t >= LATE) & (t < WINDOW)]).max()), late_at_min=float(np.mean(c[(t >= LATE) & (t < WINDOW)] <= (x + TOL) * E.cs)),
                turning_points=turns, c0=float(c[0] / E.cs), foc_free=s['foc_free'], mult_wrong_sign=s['mult_wrong_sign'], n_at=s['n_at'], k0_err=s['k0_err'])

def starts(D, x):
    E = D.E
    out = {}
    for name in ('rest', 'wave'):
        c0 = np.full(D.N + 1, E.cs) if name == 'rest' else E.cs * (1 + 0.4 * np.cos(2 * np.pi * D.t / 130))
        c0 = np.maximum(c0, max(1.01 * x, 0.02) * E.cs); c0[-1] = E.cs; out[name] = c0
    return out

def run_case(util, eta, x, base, rhoT=30, N=1500, second=False):
    E = Econ(util=util, eta=eta, **base)
    T = rhoT / E.rho; h = T / N
    D = Direct(E, E.ks, T, h); D.cmin = max(x * E.cs, D.cmin if util != 'exp' else 0.0) if x > 0 else D.cmin
    Wrest = D.welfare(np.full(D.N + 1, E.cs))[0]
    r = dict(util=util, eta=eta, x=x, rhoT=rhoT, N=N, h=h, **base); best = None
    for name, c0 in starts(D, x).items():
        s = solve_full(D, c0)
        if not np.isfinite(s['W']) or abs(s['k0_err']) > 1e-6:
            r[name] = dict(failed=True, spells=[], amp_300_450=float('nan'), turning_points=-1, foc_free=float('nan'), mult_wrong_sign=-1, n_at=-1); continue
        r[name] = describe(D, s, x); r[name]['gain_pct'] = float(E.ce(s['W']) - E.ce(Wrest)); r[name]['W'] = s['W']
        if best is None or s['W'] > best['W']: best = s
    r['gain_pct'] = float(E.ce(best['W']) - E.ce(Wrest))
    if second:
        sp = spells(D, best['c'], x)
        if len(sp) >= 2:
            for margin in (0.02, 0.05):
                lo = np.full(D.N, D.cmin); lo[D.t[:D.N] >= sp[1] - LEAD] = (x + margin) * E.cs
                c0 = np.maximum(best['c'], 0); c0[:D.N] = np.maximum(c0[:D.N], lo * 1.001)
                s2 = solve_full(D, c0, lo=lo)
                r[f'no_second_spell_{margin}'] = dict(loss_pct=float(E.ce(best['W']) - E.ce(s2['W'])), spells=spells(D, s2['c'], x), k0_err=s2['k0_err'])
    return r

OUT = os.path.join(HERE, '..', 'out', 'data'); MAC = os.path.join(HERE, '..', 'out', 'macros')
B0 = dict(theta=0.3, rho=0.04, omega=1.0, sig=0.5, R=1.9107)


def part_a():
    runs = []
    for util, eta, x in [('exp', 0.0, 0.0), ('exp', 0.5, 0.0), ('exp', 0.0, 0.3), ('exp', 0.5, 0.3), ('exp', 0.5, 0.7)]:
        r = run_case(util, eta, x, B0, second=True); r['part'] = 'verify'; runs.append(r); print(json.dumps(r)[:200], flush=True)
    for eta in (0.0, 0.5):
        for rhoT, N in [(40, 2000), (50, 2500)]:
            r = run_case('exp', eta, 0.0, B0, rhoT=rhoT, N=N); r['part'] = 'horizon'; runs.append(r); print(json.dumps(r)[:200], flush=True)
    json.dump(dict(runs=runs), open(os.path.join(OUT, 'cycle_checks_A.json'), 'w'), indent=1)


def part_b():
    runs = []
    grid = ([('iso', s, 0.3, R, e) for s in (1.5, 2.0) for R in (1.0, 1.9107) for e in (0.0, 0.5)] +
            [('iso', 0.5, th, R, e) for th in (0.3, 0.5, 0.7) for R in (1.0, 1.9107) for e in (0.0, 0.5)] +
            [('exp', 0.5, th, R, 0.0) for th in (0.3, 0.5, 0.7) for R in (1.0, 1.25, 1.5)] +
            [('exp', 0.5, 0.3, R, 0.0) for R in (1.6, 1.7, 1.8)] + [('exp', 0.5, 0.3, R, 0.5) for R in (1.25, 1.5, 1.7)])
    for util, sig, th, R, eta in grid:
        r = run_case(util, eta, 0.0, dict(theta=th, rho=0.04, omega=1.0, sig=sig, R=R)); r['part'] = 'search'; runs.append(r)
        print(json.dumps(r)[:200], flush=True)
    json.dump(dict(runs=runs), open(os.path.join(OUT, 'cycle_checks_B.json'), 'w'), indent=1)


def _one_c(a):
    sig, th, R, eta, x = a
    r = run_case('iso', eta, x, dict(theta=th, rho=0.04, omega=1.0, sig=sig, R=R)); r['part'] = 'minimum'
    print(json.dumps(r)[:200], flush=True); return r


def part_c():
    """Isoelastic utility above a positive minimum level of consumption, capital share below one half."""
    from multiprocessing import Pool
    grid = [(sig, th, R, eta, x) for sig in (0.5, 1.5) for th in (0.3, 0.45) for R in (0.5, 1.9107, 3.0) for eta in (0.0, 0.5) for x in (0.3, 0.7)]
    with Pool(2) as p: runs = p.map(_one_c, grid, chunksize=1)
    json.dump(dict(runs=runs), open(os.path.join(OUT, 'cycle_checks_C.json'), 'w'), indent=1)


def _one_d(a):
    name, base, rhoT, N, second = a
    r = run_case('exp', 0.0, 0.0, base, rhoT=rhoT, N=N, second=second); r['completion'] = name; r['part'] = 'verify' if second else 'horizon'
    print(json.dumps(r)[:200], flush=True); return r


def part_d():
    """The checks of part A in the two completions of the example of Kemp, Long and Shimomura (capital share one half,
    fixed hours), from k*: the Cobb--Douglas completion (S1) and the modified completion (Q) of kls_run_direct.py."""
    from multiprocessing import Pool
    from kls_common import KLS_OMEGA
    o = json.load(open(os.path.join(OUT, 'kls_orbits.json')))['orbits']
    bases = dict(S1=dict(theta=0.5, rho=0.04, omega=KLS_OMEGA, sig=0.5, R=o['S1']['R']),
                 Q=dict(theta=0.5, rho=0.04, omega=KLS_OMEGA, sig=0.5, R=o['Q']['R'], delta=-25.0 + 1.875))
    jobs = [(n, b, 30, 1500, True) for n, b in bases.items()] + [(n, b, rT, N, False) for n, b in bases.items() for rT, N in ((40, 2000), (50, 2500))]
    with Pool(2) as p: runs = p.map(_one_d, jobs, chunksize=1)
    json.dump(dict(runs=runs), open(os.path.join(OUT, 'cycle_checks_D.json'), 'w'), indent=1)


def macros():
    A = json.load(open(os.path.join(OUT, 'cycle_checks_A.json')))['runs']; B = json.load(open(os.path.join(OUT, 'cycle_checks_B.json')))['runs']
    ok = lambda r: [r[n] for n in ('rest', 'wave') if not r[n].get('failed')]
    ver = [r for r in A if r['part'] == 'verify']; hor = [r for r in A if r['part'] == 'horizon']
    L = ['% generated by code/scripts/cycle_checks.py macros; do not edit']
    def m(name, val): L.append('\\newcommand{\\%s}{%s}' % (name, val))
    m('chkCases', len(ver))
    m('chkWrongSign', sum(s['mult_wrong_sign'] for r in ver for s in ok(r)))
    foc = max(s['foc_free'] for r in ver for s in ok(r)) * 100
    m('chkFocMax', '%.1f' % (np.ceil(foc * 10) / 10))
    loss = max(v['loss_pct'] for r in ver for k, v in r.items() if k.startswith('no_second')) * 100
    exp10 = int(np.ceil(np.log10(max(loss, 1e-12))))
    m('chkSecondLossBound', ('%.' + str(max(-exp10, 0)) + 'f') % 10.0 ** exp10)
    cont = []
    for r in ver:
        sp = ok(r)[0]['spells']
        for k, v in r.items():
            if k.startswith('no_second'):
                cont.append(v['loss_pct'] * 100 * np.exp(r['rho'] * (sp[1] - LEAD)))
    m('chkSecondLossContLo', '%.2f' % (np.floor(min(cont) * 100) / 100)); m('chkSecondLossContHi', '%.2f' % (np.ceil(max(cont) * 100) / 100))
    m('chkSecondLossPositive', sum(1 for r in ver for k, v in r.items() if k.startswith('no_second') and v['loss_pct'] > 0))
    m('chkSecondLossRuns', sum(1 for r in ver for k, v in r.items() if k.startswith('no_second')))
    npos = sum(1 for r in ver for k, v in r.items() if k.startswith('no_second') and v['loss_pct'] > 0); nrun = sum(1 for r in ver for k, v in r.items() if k.startswith('no_second'))
    m('chkSecondLossShare', ('each of the %d runs' % nrun) if npos == nrun else ('%d of the %d runs' % (npos, nrun)))
    shifts = []
    m('chkSecondSpells', max(len(v['spells']) for r in ver for k, v in r.items() if k.startswith('no_second')))
    for eta, tag in ((0.0, 'Fix'), (0.5, 'El')):
        base = next(r for r in ver if r['eta'] == eta and r['x'] == 0.0)
        sp = ok(base)[0]['spells']
        m('chkSpells' + tag, ', '.join('%d' % round(v) for v in sp[:-1]) + ' and %d' % round(sp[-1]))
        shift = max(abs(a - b) for r in hor if r['eta'] == eta for s in ok(r) for a, b in zip(s['spells'], sp))
        m('chkShift' + tag, '%d' % np.ceil(shift))
        shifts.append(int(np.ceil(shift)))
        m('chkGain' + tag, '%.2f' % (base['gain_pct'] * 100))
    m('chkShiftMax', '%d year%s' % (max(shifts), '' if max(shifts) == 1 else 's'))
    g = lambda v: 'zero' if v == 0 else '%g' % v
    def lst(vals, last='and'):
        v = [g(a) for a in sorted(set(vals))]
        return v[0] if len(v) == 1 else ', '.join(v[:-1]) + ' %s ' % last + v[-1]
    m('chkMinLevels', lst(r['x'] for r in ver)); m('chkEtaEl', lst(r['eta'] for r in ver if r['eta'] > 0))
    m('chkMargins', lst((float(k.rsplit('_', 1)[1]) for r in ver for k in r if k.startswith('no_second')), 'or'))
    m('chkLead', LEAD); m('chkWindow', '%d' % WINDOW); m('chkLate', LATE)
    second = min(ok(r)[0]['spells'][1] for r in ver); start = int(np.floor(second / 50) * 50); m('chkSecondStart', start)
    e10 = int(np.ceil(np.log10(np.exp(-max(r['rho'] for r in ver) * start)))); m('chkSecondDiscount', ('%.' + str(max(-e10, 0)) + 'f') % 10.0 ** e10)
    iso = [r for r in B if r['util'] == 'iso']; hi = [r for r in iso if r['sig'] > 1]; lo = [r for r in iso if r['sig'] < 1]
    m('chkIsoCases', len(iso)); m('chkIsoSpells', sum(len(s['spells']) for r in iso for s in ok(r)))
    m('chkIsoLowDev', '%d' % np.ceil(100 * max(s['amp_300_450'] for r in lo for s in ok(r))))
    m('chkIsoHighRestDev', '%.1f' % (np.ceil(1000 * max(s['amp_300_450'] for r in hi if r['R'] == 1.0 for s in ok(r))) / 10))
    m('chkIsoHighMult', '%.1f' % (np.floor(10 * (1 + min(s['amp_300_450'] for r in hi if r['R'] > 1 for s in ok(r)))) / 10))
    ex = [r for r in B if r['util'] == 'exp']
    m('chkExpCases', len(ex)); m('chkExpSpells', sum(len(s['spells']) for r in ex for s in ok(r)))
    m('chkExpBiasMax', '%.1f' % max(r['R'] for r in ex))
    m('chkIsoSigmas', lst((r['sig'] for r in iso), 'or')); m('chkIsoThetasLow', lst(r['theta'] for r in lo)); m('chkIsoThetaHigh', lst(r['theta'] for r in hi))
    m('chkSearchEta', lst(r['eta'] for r in B if r['eta'] > 0)); tb = min(r['theta'] for r in ex)
    m('chkExpThetaBase', g(tb)); m('chkExpThetasOther', lst(r['theta'] for r in ex if r['theta'] > tb))
    m('chkExpBiasMaxOther', '%.1f' % max(r['R'] for r in ex if r['theta'] > tb)); m('chkExpEtaOther', lst(r['eta'] for r in ex if r['theta'] > tb))
    Cr = json.load(open(os.path.join(OUT, 'cycle_checks_C.json')))['runs']
    m('chkMinIsoCases', len(Cr)); m('chkMinIsoMaxSpells', max(len(s['spells']) for r in Cr for s in ok(r)))
    m('chkMinIsoSigmas', lst((r['sig'] for r in Cr), 'or')); m('chkMinIsoThetas', lst((r['theta'] for r in Cr), 'or'))
    m('chkMinIsoBiases', lst((r['R'] for r in Cr), 'or')); m('chkMinIsoLevels', lst((r['x'] for r in Cr), 'or'))
    m('chkMinIsoEta', lst(r['eta'] for r in Cr if r['eta'] > 0)); m('chkMinIsoFailed', sum(1 for r in Cr for n in ('rest', 'wave') if r[n].get('failed')))
    m('chkMinIsoLowDev', '%d' % np.ceil(100 * max(s['amp_300_450'] for r in Cr if r['sig'] < 1 for s in ok(r))))
    share = min(s['late_at_min'] for r in Cr if r['sig'] > 1 and r['R'] < 1 for s in ok(r))
    m('chkMinIsoCorner', 'throughout' if share == 1 else 'for at least %d per cent of' % np.floor(100 * share))
    hb = [r for r in Cr if r['sig'] > 1 and r['R'] > 1]
    m('chkMinIsoHighSpells', sum(len(s['spells']) for r in hb for s in ok(r))); m('chkMinIsoHighMult', '%.1f' % (np.floor(10 * (1 + min(s['amp_300_450'] for r in hb for s in ok(r)))) / 10))
    Dr = json.load(open(os.path.join(OUT, 'cycle_checks_D.json')))['runs']; dv = [r for r in Dr if r['part'] == 'verify']; dh = [r for r in Dr if r['part'] == 'horizon']
    m('chkKlsWrongSign', sum(s['mult_wrong_sign'] for r in dv for s in ok(r))); m('chkKlsFocMax', '%.1f' % (np.ceil(1000 * max(s['foc_free'] for r in dv for s in ok(r))) / 10))
    dl = max(v['loss_pct'] for r in dv for k, v in r.items() if k.startswith('no_second')) * 100; e10 = int(np.ceil(np.log10(max(dl, 1e-12))))
    m('chkKlsSecondLossBound', ('%.' + str(max(-e10, 0)) + 'f') % 10.0 ** e10)
    m('chkKlsSecondSpells', max(len(v['spells']) for r in dv for k, v in r.items() if k.startswith('no_second')))
    for name, tag in (('S1', 'CD'), ('Q', 'Mod')):
        b = next(r for r in dv if r['completion'] == name); sp = ok(b)[0]['spells']
        assert all(s['spells'] == sp for s in ok(b))
        m('chkKlsSpells' + tag, ' and '.join('%g' % v for v in sp)); m('chkKlsGain' + tag, '%.2f' % (b['gain_pct'] * 100))
    sh = max(abs(a - b2) for r in dh for s in ok(r) for a, b2 in zip(s['spells'], ok(next(q for q in dv if q['completion'] == r['completion']))[0]['spells']))
    m('chkKlsShiftMax', '%g' % sh); m('chkKlsFailedStarts', sum(1 for r in Dr for n in ('rest', 'wave') if r[n].get('failed')))
    m('chkHorizon', '%d' % (ver[0]['rhoT'] / ver[0]['rho'])); m('chkHorizonsLong', lst(r['rhoT'] / r['rho'] for r in hor)); m('chkStep', g(ver[0]['h']))
    m('chkCaseList', '; '.join(('fixed hours' if e == 0 else 'a Frisch elasticity of %g' % e) + ' with a minimum of ' + lst(r['x'] for r in ver if r['eta'] == e) for e in sorted(set(r['eta'] for r in ver))))
    m('chkFtolExp', FTOL_EXP); m('chkGtolExp', GTOL_EXP)
    m('chkFailedStarts', sum(1 for r in A + B for n in ('rest', 'wave') if r[n].get('failed')))
    open(os.path.join(MAC, 'macros_checks.tex'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    dict(A=part_a, B=part_b, C=part_c, D=part_d, macros=macros)[sys.argv[1]]()
