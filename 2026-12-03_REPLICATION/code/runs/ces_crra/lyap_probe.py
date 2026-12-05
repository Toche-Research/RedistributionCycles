"""Probe: does l1 change sign at low s with elastic hours (exponential capitalists, theta = 0.3, omega = 1)?
Output out/lyap_probe.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
sys.path.insert(0, _RUNS + '/ces_crra')
from lyap_run import l1_at
out = []
for sig in (0.25, 0.5):
    for eta in (2.0, 5.0, 20.0):
        for s in (0.1, 0.15, 0.25):
            RH, a, b, l1, w0 = l1_at(s, sig, eta)
            out.append(dict(sig=sig, eta=eta, s=s, R_H=RH, l1=l1, l1_h2e3=a)); print(out[-1], flush=True)
json.dump(out, open(_RUNS + '/ces_crra/out/lyap_probe.json', 'w'), indent=1)
