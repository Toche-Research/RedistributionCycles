"""Task C, arbiter: the direct method (direct_eta.py, T = 800, h = 1) decides the class at each R, from two starts:
'rest' and the n = 201 grid cycle path at the chain's upper end ('file:'). The better plan decides: Z if its share of
years 300 to 680 with c < 0.01 c* is at least 0.01, I otherwise. Starting from the grid bracket [lo, hi] (n = 201),
the bracket is moved by steps of 0.05 until direct(lo) = I and direct(hi) = Z, then halved to width <= 0.05.
usage: dbisect.py CHAINS_FILE   (JSON lines: sig, eta, theta, lo, hi)  -> JSON line per chain"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, subprocess
from multiprocessing.pool import ThreadPool
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/bias_labour/out/pts'
D = _RUNS + '/bias_labour'


def spec(ch, R, n=121):
    s = dict(eps=1, sig=ch['sig'], R=round(R, 4), eta=ch['eta'], n=n)
    if ch.get('theta', 0.3) != 0.3: s['theta'] = ch['theta']
    return s


def direct(s, init):
    r = subprocess.run(['python3', f'{D}/direct_eta.py', json.dumps(s), init, '800', '1.0'], capture_output=True, text=True, cwd='/tmp')
    if r.returncode: return None
    return json.loads(r.stdout.strip().split('\n')[-1])


def chain(ch):
    zfile = f"file:{point.OUT}/{point.tag_of(spec(ch, ch['hi'], 201))}_path.npz"
    log = []; cache = {}
    def cls(R):
        R = round(R, 4)
        if R in cache: return cache[R]
        s = spec(ch, R)
        runs = [d for d in (direct(s, 'rest'), direct(s, zfile)) if d is not None]
        best = max(runs, key=lambda d: d['W'])
        c = 'Z' if best['share_floor_300'] >= 0.01 else 'I'
        log.append(dict(R=round(R, 4), cls=c, W=[d['W'] for d in runs], fl300=[d['share_floor_300'] for d in runs],
                        ce=[d['ce_vs_rest'] for d in runs], k300=[d['k_300'] for d in runs], cLmin=[d['cLmin_over_EPS'] for d in runs]))
        cache[R] = c
        return c
    lo, hi = ch['lo'], ch['hi']
    n = 0
    while cls(hi) != 'Z' and n < 8: lo, hi = hi, hi+0.05; n += 1
    while cls(lo) != 'I' and n < 16: hi, lo = lo, lo-0.05; n += 1
    while hi-lo > 0.05+1e-9:
        m = 0.5*(lo+hi)
        if cls(m) == 'I': lo = m
        else: hi = m
    return dict(chain=ch, lo=round(lo, 4), hi=round(hi, 4), log=log)


if __name__ == '__main__':
    L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    with ThreadPool(2) as P:
        for r in P.imap_unordered(chain, L): print(json.dumps(r), flush=True)
    print('DONE', flush=True)
