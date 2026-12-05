"""CRRA capitalists (eps = 0): Hopf points in s where they exist (theta = 0.6, Table L4), and l1 there (Kuznetsov,
same normalization as lyap_run.py). R does not enter J at eps = 0; R = 1.2 is used (it moves mu* only).
Output out/crra_hopf.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, _RUNS + '/ces_crra')
from cesecon import CES, closed_form, num_jac
from lyap_coefficient import l1 as l1_fn
out = []
for th in (0.6,):
    for om in (4.0, 16.0):
        for eta in (2.0, 1e6):
            for sig in (0.25, 0.5):
                g = lambda s: (lambda c: c['Khat']-c['KH'])(closed_form(th, om, sig, s, eta))
                ss = np.geomspace(0.005, 3, 400); v = np.array([g(x) for x in ss])
                idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
                for i in idx:
                    sH = brentq(g, ss[i], ss[i+1], xtol=1e-14)
                    for R in (1.2, 0.8):
                        E = CES('iso', sH, theta=th, omega=om, sig=sig, R=R, eta=eta)
                        a = l1_fn(E, 2e-3)[0]; b, re, w0 = l1_fn(E, 1e-3)
                        # crossing direction in s: d Re xi / ds of the slower pair
                        ds = 1e-6*sH
                        r = lambda s: np.sort(np.linalg.eigvals(num_jac(CES('iso', s, theta=th, omega=om, sig=sig, R=R, eta=eta))).real)[0]/E.rho
                        dre = (r(sH+ds)-r(sH-ds))/(2*ds)
                        rec = dict(theta=th, omega=om, eta=eta, sig=sig, R=R, s_H=sH, l1=(4*b-a)/3, Re=re, omega0=w0, dRe_ds=dre)
                        out.append(rec); print(rec, flush=True)
json.dump(out, open(_RUNS + '/ces_crra/out/crra_hopf.json', 'w'), indent=1)
