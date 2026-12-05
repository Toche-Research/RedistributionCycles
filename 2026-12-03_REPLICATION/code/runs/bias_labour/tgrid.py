"""Observation check: sign of G(eta) - 1, i.e. whether test (T) of Corollary 2.1 fails at the Hopf point with elastic
hours, over a dense grid of (theta, sigma, omega, eta). Closed forms from local.py. Output: out/tgrid.json"""
import json, numpy as np
from local import B, G
res = {}
for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
    mins = []
    for sig in np.linspace(0.02, 0.98, 49):
        for om in (0.25, 0.5, 1, 2, 4, 8):
            for eta in np.r_[np.geomspace(1e-3, 1e4, 60)]:
                mins.append(G(eta, sig, th, om)-1)
    res[float(th)] = float(min(mins))
print(res)
json.dump(res, open('out/tgrid.json', 'w'), indent=1)
