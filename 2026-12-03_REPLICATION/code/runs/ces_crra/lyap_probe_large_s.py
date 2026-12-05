"""Probe: l1 at sigma = 0.25, eta = 5 and 20 for s = 0.5, 1, 2; amplitude continuation at a point with l1 < 0
(orbit on the side R > R_H, found by Newton from the normal-form prediction, no backward integration).
Output out/lyap_probe_large_s.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
sys.path.insert(0, _RUNS + '/ces_crra')
from lyap_run import l1_at, make, orbit
from lyap_coefficient import scaled, jacobian
out = dict(table=[], amp=[])
for eta in (5.0, 20.0):
    for s in (0.5, 1.0, 2.0):
        RH, a, b, l1, w0 = l1_at(s, 0.25, eta)
        out['table'].append(dict(sig=0.25, eta=eta, s=s, R_H=RH, l1=l1)); print(out['table'][-1], flush=True)
s, sig, eta = 0.25, 0.25, 20.0
RH, a, b, l1v, w0 = l1_at(s, sig, eta)
for dR in (0.002, 0.001, 0.0005):
    R = RH+dR
    E = make(s, sig, R, eta)
    A = jacobian(scaled(E)); w, V = np.linalg.eig(A)
    i = np.argmin(np.abs(w.real)); beta = w[i].real
    if w[i].imag < 0: i = [j for j in range(4) if abs(w[j]-np.conj(w[i])) < 1e-9][0]
    q = V[:, i]/np.linalg.norm(V[:, i]); om = abs(w[i].imag)
    r_pred = np.sqrt(abs(beta)/(om*abs(l1v)))
    y0 = np.ones(4)+2*r_pred*np.real(q*np.exp(1j*(np.pi/2-np.angle(q[0]))))
    o = orbit(E, y0, om, 0.0)
    pr = 4*r_pred*abs(q[0])
    out['amp'].append(dict(s=s, sig=sig, eta=eta, R_H=RH, R=R, beta=beta, l1=l1v, pred_k_range=pr, **o))
    print(R, beta, o['resid'], o['k_range'], pr, o['k_range']/pr, flush=True)
json.dump(out, open(_RUNS + '/ces_crra/out/lyap_probe_large_s.json', 'w'), indent=1)
