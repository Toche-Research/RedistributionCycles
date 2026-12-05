"""Task C: bisection of the bias R_Z(eta) at which the grid optimum from k* switches from interior to a cycle
through c = 0. Exponential capitalists (eps = 1), Cobb-Douglas theta, omega = 1. Each grid point is
corners/point.run (HJB grid, unchanged), with its results written to bias_labour/out/pts.

Class of a grid point:  Z  = 'cycle0' or 'corner' (c at its floor 1 to 100 per cent of years 400 to 800);
                        I  = 'rest' (interior, capital range under 8 per cent);
                        ?  = anything else, or flagged unresolved.
Bisection: from a bracket [lo, hi] with class(lo) = I and class(hi) = Z, halve until hi - lo <= tol (0.05).
A '?' at a midpoint stops that chain and is reported. With ICYCLE_AS_I=1 (second stage, n = 201), an interior
oscillation counts as I, since it is not a cycle through c = 0; such points are listed and checked by the direct method.
usage: rz_bisect.py CHAINS_FILE n      (one JSON per line: {"sig":..,"eta":..,"theta":..,"lo":..,"hi":..})
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
from multiprocessing import Pool
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/bias_labour/out/pts'
TOL = 0.05
import os
INTERIOR_CYCLE_AS_I = os.environ.get('ICYCLE_AS_I') == '1'   # second stage: an interior oscillation (no time at c = 0) counts as 'not Z'


def cls_of(d):
    if d.get('unresolved'): return '?'
    if d['cls'] in ('cycle0', 'corner'): return 'Z'
    if d['cls'] == 'rest': return 'I'
    if d['cls'] == 'cycle' and INTERIOR_CYCLE_AS_I: return 'I'
    return '?'


def spec(ch, R, n):
    s = dict(eps=1, sig=ch['sig'], R=round(R, 4), eta=ch['eta'], n=n)
    if ch.get('theta', 0.3) != 0.3: s['theta'] = ch['theta']
    return s


def chain(args):
    ch, n = args
    log = []
    def ev(R):
        d = point.run(spec(ch, R, n), save_path=True); c = cls_of(d)
        log.append(dict(R=round(R, 4), cls=c, raw=d['cls'], floor=d['share_at_floor'], ce=d['ce_vs_rest'],
                        k=d['k_late'], tag=d['tag']))
        return c
    lo, hi = ch['lo'], ch['hi']
    clo, chi_ = ev(lo), ev(hi)
    status = 'ok'
    if clo != 'I' or chi_ != 'Z':
        status = f'bad bracket {clo}{chi_}'
    else:
        while hi-lo > TOL+1e-9:
            mid = 0.5*(lo+hi); c = ev(mid)
            if c == 'I': lo = mid
            elif c == 'Z': hi = mid
            else: status = f'? at {mid:.4f}'; break
    return dict(chain=ch, n=n, lo=round(lo, 4), hi=round(hi, 4), status=status, log=log)


if __name__ == '__main__':
    chains = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    n = int(sys.argv[2])
    with Pool(2) as P:
        for r in P.imap_unordered(chain, [(c, n) for c in chains]):
            print(json.dumps(r), flush=True)
    print('DONE', flush=True)
