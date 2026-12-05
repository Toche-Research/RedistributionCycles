"""Task C: statistics of the optimal cycle on the grid path (800 years, from k*, c(0) free), over years 400 to 800:
period (mean gap between entries to the floor), share of time at c = 0, ranges and means of hours, output y/y*,
tax and c/c*, capital range, and the grid CE gain over rest. Hours and output are workers' exact choice at the
path's (k, net return), econ.flow_workers.
usage: cycle_stats.py SPEC_JSON [SPEC_JSON ...]  -> prints one JSON per spec
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/bias_labour/out/pts'


def stats(spec):
    d = point.run(spec, save_path=True)
    E, _ = point.build(spec)
    P = np.load(f"{point.OUT}/{d['tag']}_path.npz")
    t, k, c, tau, rb = P['t'], P['k'], P['c'], P['tau'], P['rb']
    _, cL, l, f1 = E.flow_workers(k, rb)
    y = k**E.theta*l**(1-E.theta)/E.ks**E.theta
    late = t >= 400
    at = c/E.cs < 0.01
    ent = t[1:][at[1:] & ~at[:-1]]; ent = ent[ent >= 400]
    per = float(np.mean(np.diff(ent))) if ent.size > 2 else None
    rng = lambda x: [float(x[late].min()), float(x[late].max()), float(x[late].mean())]
    return dict(spec=spec, cls=d['cls'], ce_grid=d['ce_vs_rest'], period=per, n_entries=int(ent.size),
                share_floor=d['share_at_floor'], k=rng(k/E.ks), hours=rng(l), output=rng(y), tax=rng(tau), c=rng(c/E.cs),
                cL=rng(cL/E.cLs), corr_tax_hours=float(np.corrcoef(tau[late], l[late])[0, 1]) if E.eta > 0 else None)

if __name__ == '__main__':
    for a in sys.argv[1:]:
        print(json.dumps(stats(json.loads(a))), flush=True)
