"""Runs a list of map points (point.run) on two processes; each point is saved when it finishes.
usage: drive.py LIST [n]    LIST = main | sets | eta | <file of JSON specs, one per line>
(eps05_n121_eps0_n161.jsonl, epspm1_n201.jsonl, omega4_n201.jsonl; README.md of code/runs)"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
from multiprocessing import Pool
sys.path.insert(0, _RUNS + '/corners')
import point

RS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5, 1.9]


def lists(name, n):
    L = []
    if name == 'main':
        for eps in (1, -1, 0):
            for sig in (0.25, 0.5, 0.75):
                for R in RS: L.append(dict(eps=eps, sig=sig, R=R, n=n))
    elif name == 'sets':
        for R in (1.88, 1.9107, 1.96): L.append(dict(kls='S1', R=R, n=n))
        for eta in (0, 0.1, 0.25, 0.5): L.append(dict(eps=1, sig=0.5, R=1.9107, eta=eta, n=n))
        for eta in (0, 0.3, 1, 2): L.append(dict(eps=-1, sig=0.75, R=0.6, eta=eta, n=n))
        for eta in (0, 0.5, 2): L.append(dict(eps=0, sig=0.25, R=0.9, eta=eta, omega=4.0, n=n))
    elif name == 'eta':
        for eta in (0.5, 2.0):
            for eps in (1, -1):
                for R in (0.6, 0.8, 0.9, 1.2, 1.5, 1.9): L.append(dict(eps=eps, sig=0.5, R=R, eta=eta, n=n))
    else:
        L = [json.loads(x) for x in open(name) if x.strip()]
    return L


def work(spec):
    try: return point.line(point.run(spec))
    except Exception as e: return f'FAILED {spec}: {e!r}'


if __name__ == '__main__':
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 121
    with Pool(2) as P:
        for s in P.imap_unordered(work, lists(name, n)): print(s, flush=True)
    print('DONE', name, n, flush=True)
