"""Discretization of the welfare comparison. For every case, the Markov path from k*
(out/cases/<tag>_path.npz) is evaluated with the discretization of direct_ol.py (T = 800, step h; capital from
u'(c_i) k_i = int e^{-rho(s-t_i)} u'(c) c ds by the trapezoid rule, midpoint flows, workers' exact hours, the same
taper to c* and rest at x* after T). Outputs, in consumption-equivalent per cent:
  gap_h      = CE(W_disc_h(MPE path)) - CE(V_hjb), the discretization error of the direct method on this path;
  cost_grid  = CE(W_OL_disc) - CE(W_MPE_disc_h1): the cost with both values on the same grid (h = 1);
  spread_ce  = spread of the open-loop values over the starts, in CE points.
The CE convention is that of direct_ol.py and run_case.py: (1 + ce(W))/(1 + ce(W_rest)) - 1.
Output out/disc_band.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json, glob, math
import numpy as np
from mpe_core import economy
from cases import CASES
D = _RUNS + '/closed_loop'
olW = {}
for fn in glob.glob(f'{D}/out/direct/*.json'):
    o = json.load(open(fn)); s = o['spec']
    n = {1.0: 'docile', 0.0: 'steady', -1.0: 'recalcitrant'}[s['eps']]
    if math.isfinite(o['W']): olW.setdefault(f"{n}_{s['eta']:g}_{s['R']:g}", []).append(o['W'])


def Wdisc(E, P, h, T=800.0):
    N = int(T/h); t = np.arange(N+1)*h
    cc = np.interp(t, P['t'], P['c'])*E.cs
    taper = np.clip((T-60-t)/60, 0, 1); cc = cc*taper+E.cs*(1-taper); cc[-1] = E.cs
    U = E.up(cc); q = U*cc; beta = np.exp(-E.rho*h)
    I = np.empty(N+1); I[N] = q[N]/E.rho
    for i in range(N-1, -1, -1): I[i] = beta*I[i+1]+h/2*(q[i]+beta*q[i+1])
    k = I/U; km = 0.5*(k[1:]+k[:-1]); kd = np.diff(k)/h; cm = 0.5*(cc[1:]+cc[:-1]); rb = (kd+cm)/km
    VL = E.flow_workers(km, rb)[0]
    w = h*np.exp(-E.rho*(t[:-1]+h/2))
    L0, K0 = E.rest()
    return float(np.sum(w*(VL+E.pi*E.u(cm)))+np.exp(-E.rho*T)*E.rho*(L0+E.pi*K0)), float(k[0]/E.ks-1)


out = []
for n, e, R in CASES:
    tag = f'{n}_{e:g}_{R:g}'; E = economy(n, e, R)
    P = np.load(f'{D}/out/cases/{tag}_path.npz'); V = json.load(open(f'{D}/out/cases/{tag}.json'))['value']['V_hjb']
    L0, K0 = E.rest(); c0 = E.ce_planner(L0+E.pi*K0)
    CE = lambda W: 100*((1+E.ce_planner(W))/(1+c0)-1)
    W1, e1 = Wdisc(E, P, 1.0); W4, e4 = Wdisc(E, P, 0.25)
    row = dict(tag=tag, gap_h1=CE(W1)-CE(V), gap_h025=CE(W4)-CE(V), k0err_h1=e1, k0err_h025=e4, ce_mpe=CE(V))
    if tag in olW:
        Wo = max(olW[tag]); row['ce_ol'] = CE(Wo); row['cost_grid'] = CE(Wo)-CE(W1); row['cost_exact_mpe'] = CE(Wo)-CE(V)
        row['spread_ce'] = CE(max(olW[tag]))-CE(min(olW[tag])) if len(olW[tag]) > 1 else None
        row['n_starts'] = len(olW[tag])
    out.append(row); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
json.dump(out, open(f'{D}/out/disc_band.json', 'w'), indent=1)
