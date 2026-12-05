"""Task C, along the cycle: at a fixed bias inside the cycle region (sigma = 0.5: R = 2.1; sigma = 0.75: R = 1.7;
theta = 0.5: R = 2.1), for each eta, three direct-method runs (T = 800, h = 1):
  'file'  : start from the n = 121 grid cycle path;
  'rest'  : start near x*;
  'conv'  : start near x* with the floor raised to c >= 0.2 c*, the best plan that keeps capitalists' consumption
            away from zero (the convergent comparison).
Prints the direct_eta.py JSON lines. usage: cycle_direct.py > out/cycle_direct.log"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, subprocess
from multiprocessing.pool import ThreadPool
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/bias_labour/out/pts'
D = _RUNS + '/bias_labour'
jobs = []
for sig, R, th, etas in ((0.5, 2.1, 0.3, (0, 0.25, 0.5, 1, 2, 5)), (0.75, 1.7, 0.3, (0, 0.25, 0.5, 1, 2, 5)), (0.5, 2.1, 0.5, (0, 1))):
    for eta in etas:
        s = dict(eps=1, sig=sig, R=R, eta=eta, n=121)
        if th != 0.3: s['theta'] = th
        f = f"file:{point.OUT}/{point.tag_of(s)}_path.npz"
        jobs += [(s, [f]), (s, ['rest']), (s, ['rest', '--cfloor', '0.2'])]

def run(job):
    s, a = job
    r = subprocess.run(['python3', f'{D}/direct_eta.py', json.dumps(s), a[0], '800', '1.0']+a[1:], capture_output=True, text=True, cwd='/tmp')
    return r.stdout.strip().split('\n')[-1] if r.returncode == 0 else f'FAILED {s} {a}: {r.stderr[-300:]}'

with ThreadPool(2) as P:
    for o in P.imap_unordered(run, jobs): print(o, flush=True)
print('DONE', flush=True)
