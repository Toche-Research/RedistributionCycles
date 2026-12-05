"""Runs the global map (gpoint.run) on two processes. usage: drive.py LIST [n]   LIST = main | refine | <file of specs>
Grid settings: CRRA capitalists in ZY coordinates with every edge a state constraint (box), c/c* in [0.05, 4];
exponential capitalists in hjb2's ZY coordinates (Z in [-2, 0.5], c/c* in [0, 2.5]) with box edges."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
from multiprocessing import Pool
sys.path.insert(0, _RUNS + '/ces_crra')
import gpoint

SS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
RI = [0.6, 0.8, 0.9, 1.1, 1.2, 1.5]
RE = [1.2, 1.5, 1.7, 1.9, 2.2]


def iso(s, sig, R, eta=0.0, n=121, **kw):
    d = dict(kind='iso', s=s, sig=sig, R=R, eta=eta, n=n, box=1, coord='ZY', clo=0.05, ctop=4.0); d.update(kw); return d


def exp(s, sig, R, eta=0.0, n=121, **kw):
    d = dict(kind='exp', s=s, sig=sig, R=R, eta=eta, n=n, box=1); d.update(kw); return d


def lists(name, n):
    L = []
    if name == 'main':
        for s in SS:                                             # A: (R, s), CRRA sigma = 0.5, fixed hours
            for R in RI: L.append(iso(s, 0.5, R, 0.0, n))
        for s in SS:                                             # C: exponential across s
            for R in RE: L.append(exp(s, 0.5, R, 0.0, n))
        for sig in (0.25, 0.75, 0.9):                            # B: (R, sigma), CRRA, s = 1 and s = 0.25
            for R in RI: L.append(iso(1.0, sig, R, 0.0, n))
        for sig in (0.25, 0.75, 0.9):
            for R in RI: L.append(iso(0.25, sig, R, 0.0, n))
        for s in (0.25, 1.0, 2.0):                               # A, eta = 1
            for R in RI: L.append(iso(s, 0.5, R, 1.0, n))
        for s in SS:                                             # C, eta = 1
            for R in (1.5, 1.9): L.append(exp(s, 0.5, R, 1.0, n))
        for s in (0.5, 1.0, 2.0):                                # D: sigma > 1; E: theta = 0.5
            for R in (0.8, 1.2): L.append(iso(s, 1.5, R, 0.0, n))
            for R in (0.8, 1.2): L.append(iso(s, 0.5, R, 0.0, n, theta=0.5))
            for R in (1.5, 1.9): L.append(exp(s, 0.5, R, 0.0, n, theta=0.5))
        for om in (0.5, 2.0, 4.0):                               # F: workers' omega
            for R in (0.8, 1.2): L.append(iso(1.0, 0.5, R, 0.0, n, omega=om))
            L.append(exp(1.0, 0.5, 1.9, 0.0, n, omega=om))
        for sig in (0.25, 0.9):                                  # B, eta = 1
            for R in RI: L.append(iso(1.0, sig, R, 1.0, n))
    else:
        L = [json.loads(x) for x in open(name) if x.strip()]
    return L


def work(spec):
    try: return gpoint.line(gpoint.run(spec))
    except Exception as e: return f'FAILED {json.dumps(spec)}: {e!r}'


if __name__ == '__main__':
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 121
    L = lists(name, n)
    print('points', len(L), flush=True)
    with Pool(2) as P:
        for s in P.imap_unordered(work, L): print(s, flush=True)
    print('DONE', name, n, flush=True)
