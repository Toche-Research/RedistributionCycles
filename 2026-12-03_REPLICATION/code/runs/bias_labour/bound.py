"""Task B: the dual bound (Proposition B1 of the note). For every plan from k0 = k* (constant returns, any eta):
   J - V_rest <= g(R)/rho - int e^{-rho t} D(c(t)) dt,
   g = max_c [pi u(c) - m* c] - [pi u(c*) - m* c*],   D(c) = max_c' [pi u(c') - m* c'] - [pi u(c) - m* c].
Reports, per economy: g/rho as a consumption equivalent (upper bound on the CE gain of any plan over rest), and the
bound on the discounted share of time rho int e^{-rho t} 1{c <= x c*} dt <= g/D(x c*) for x = 0.5 and x = 0.1 (valid when
x c* <= c_hat, i.e. R >= 1). Exponential capitalists. Also checks the bound against the direct-method plans in
out/direct (every one must satisfy W <= V_rest + g/rho). Output: out/bound.json
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, glob
import numpy as np
sys.path.insert(0, _RUNS + '/corners')
from hara import make

def gD(E):
    ms, pi, cs = E.ms, E.pi, E.cs
    if E.kind == 'exp':
        chat = cs+np.log(E.R)/E.gam
    else:
        from scipy.optimize import brentq
        chat = brentq(lambda c: pi*E.up(c)-ms, max(E.cbar, 0)+1e-12*cs, 100*cs)
    phi = lambda c: pi*E.u(c)-ms*c
    return phi(chat)-phi(cs), (lambda c: phi(chat)-phi(c)), chat

def ce_bound(E):
    g, D, chat = gD(E)
    W = E.rest()[0]+E.pi*E.rest()[1]
    ce = (1+E.ce_planner(W+g/E.rho))/(1+E.ce_planner(W))-1
    return dict(g_over_mc=g/(E.ms*E.cs), ce_bound=ce, chat=chat/E.cs,
                share_bound_half=g/D(0.5*E.cs) if 0.5*E.cs <= chat else None,
                share_bound_tenth=g/D(0.1*E.cs) if 0.1*E.cs <= chat else None,
                share_bound_zero=g/D(0.0) if E.kind == 'exp' else None)

if __name__ == '__main__':
    out = dict(table=[], check=[])
    for sig in (0.5, 0.75):
        for R in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0):
            for eta in (0.0, 1.0):
                r = dict(sig=sig, R=R, eta=eta, **ce_bound(make(1, sig, R, eta))); out['table'].append(r); print(r)
    for fn in sorted(glob.glob(_RUNS + '/bias_labour/out/direct/*.json')):
        d = json.load(open(fn)); s = d['spec']
        if 'floor' in s: continue
        E = make(s['eps'], s['sig'], s['R'], s.get('eta', 0.0), s.get('theta', 0.3))
        g = gD(E)[0]
        out['check'].append(dict(file=fn.split('/')[-1], W_minus_rest=d['W']-d['W_rest'], g_over_rho=g/E.rho,
                                 ok=bool(d['W']-d['W_rest'] <= g/E.rho+1e-9)))
    print('checks', len(out['check']), 'all ok', all(c['ok'] for c in out['check']))
    json.dump(out, open(_RUNS + '/bias_labour/out/bound.json', 'w'), indent=1)
