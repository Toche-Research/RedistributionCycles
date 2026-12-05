"""Task C: welfare of the optimal cycle against the convergent path, at a bias R between R_Z and R_H (x* a saddle,
so the paper's convergent path exists). The convergent path is the solution of the canonical system (6)-(9) on the
stable manifold of x* with mu(0) = 0 and k(0) = k* (optimality/candidates.plan_mu0, backward integration carrying
the value). The optimum is the better direct-method plan (T = 800, h = 0.5) from the 'rest' start and from the
n = 201 grid cycle path of the chain's Z end ('file').
usage: conv_gain.py SIG ETA THETA R ZFILE  -> one JSON line"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, subprocess
import numpy as np
sys.path.insert(0, _RUNS + '/optimality')
sys.path.insert(0, _RUNS + '/corners')
from hara import make
import candidates as C
D = _RUNS + '/bias_labour'
sig, eta, th, R = map(float, sys.argv[1:5]); zfile = sys.argv[5]
E = make(1, sig, R, eta, th)
sols, ks = C.plan_mu0(E, 1.0, nphi=144, T=2500.0)
conv = [dict(W=float(z[4]), back_time=float(s), c0=float(z[1]/E.cs)) for (p, s, z, r) in sols]
spec = dict(eps=1, sig=sig, R=R, eta=eta, n=121)
if th != 0.3: spec['theta'] = th
runs = []
for init in ('rest', zfile):
    o = subprocess.run(['python3', f'{D}/direct_eta.py', json.dumps(spec), init, '800', '0.5'], capture_output=True, text=True, cwd='/tmp')
    if o.returncode == 0: runs.append(json.loads(o.stdout.strip().split('\n')[-1]))
best = max(runs, key=lambda d: d['W'])
Wr = E.rest()[0]+E.pi*E.rest()[1]
ce = lambda W: (1+E.ce_planner(W))/(1+E.ce_planner(Wr))-1
out = dict(sig=sig, eta=eta, theta=th, R=R, conv=conv, W_best=best['W'], best_init=best['init'][:4],
           best_floor300=best['share_floor_300'], runs=[(d['init'][:4], d['W'], d['share_floor_300']) for d in runs],
           ce_best=ce(best['W']), ce_conv=[ce(c['W']) for c in conv],
           ce_gain_over_conv=[(1+ce(best['W']))/(1+ce(c['W']))-1 for c in conv])
print(json.dumps(out), flush=True)
