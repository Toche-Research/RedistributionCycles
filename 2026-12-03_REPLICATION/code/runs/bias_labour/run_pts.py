"""Runs a list of grid points (corners/point.run, results in bias_labour/out/pts) on two processes.
usage: run_pts.py FILE   (one JSON spec per line)"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
from multiprocessing import Pool
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/bias_labour/out/pts'

def work(s):
    try: return point.line(point.run(s, save_path=True))
    except Exception as e: return f'FAILED {s}: {e!r}'

if __name__ == '__main__':
    L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    with Pool(2) as P:
        for r in P.imap_unordered(work, L): print(r, flush=True)
    print('DONE', flush=True)
