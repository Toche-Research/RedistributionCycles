"""Runs direct_eta.py (T = 800, h = 1) from the 'hjb' (n = 121 grid plan) and 'rest' starts for a list of specs,
one process per run, two at a time.  usage: direct_batch.py FILE [extra args for direct_eta.py]"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, subprocess
from multiprocessing.pool import ThreadPool
D = _RUNS + '/bias_labour'
L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
extra = sys.argv[2:]
jobs = [(s, i) for s in L for i in ('hjb', 'rest')]

def run(job):
    s, i = job
    r = subprocess.run(['python3', f'{D}/direct_eta.py', json.dumps(s), i, '800', '1.0']+extra, capture_output=True, text=True, cwd='/tmp')
    return r.stdout.strip().split('\n')[-1] if r.returncode == 0 else f'FAILED {s} {i}: {r.stderr[-300:]}'

with ThreadPool(2) as P:
    for out in P.imap_unordered(run, jobs): print(out, flush=True)
print('DONE', flush=True)
