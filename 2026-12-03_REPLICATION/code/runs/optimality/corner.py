"""The corner stationary state of the "recalcitrant" set: capitalists at subsistence (c -> cbar), the government
controls capital directly. Conditions: f_1(k,l) = rho (modified golden rule), k' = 0 so rb = cbar/k, hours from the
worker's condition chi l^(1/eta) = f_2 cL^(-omega) with cL = f(k,l) - cbar. Tax tau = 1 - rb/f_1 = 1 - cbar/(rho k).
Also: the rate at which c - cbar vanishes, (rho - rb)/sigma0, and the capitalists' transversality condition
e^(-rho t) u'(c) k -> 0, which holds iff (rho - rb) sigma0/sigma0 ... i.e. iff rb > 0 (u'(c) grows at rate rho - rb)."""
import numpy as np, json
from scipy.optimize import brentq
from econ import Econ, SETS
out = []
for eta in (0.0, 0.3464114464563821, 0.5478187991745344, 1.0, 2.0):
    E = Econ(eta=eta, **SETS['recalcitrant'])
    th = E.theta
    # at f_1 = rho the capital-labor ratio is k*/1, so k = l k*, f = l f(k*,1), f_2 = w* (fixed)
    fs = E.ks**th; ws = (1-th)*fs
    def foc(l):
        cL = l*fs-E.cbar
        return (np.log(E.chi)+np.log(l)/eta-np.log(ws)+E.omega*np.log(cL)) if eta > 0 else l-1
    l = 1.0 if eta == 0 else brentq(foc, E.cbar/fs+1e-9, 5.0, xtol=1e-14)
    k = l*E.ks; cL = l*fs-E.cbar; rb = E.cbar/k; tau = 1-rb/E.rho
    VL = E.v(cL)-(E.chi*l**(1+1/eta)/(1+1/eta) if eta > 0 else 0)
    W_rest_corner = (VL+E.pi*E.u(E.cbar))/E.rho
    L, K = E.rest()
    d = dict(eta=eta, k_over_kstar=k/E.ks, hours=l, cL_over_cLstar=cL/E.cLs, rb_over_rho=rb/E.rho, tax=tau,
             decay_rate_c_minus_cbar=(E.rho-rb)/E.sig0, capitalists_TVC_rate=-rb,
             W_rest_at_corner_from_k_c=W_rest_corner, W_rest_at_xstar=L+E.pi*K)
    out.append(d); print(json.dumps(d))
json.dump(out, open('out/corner_recalcitrant.json', 'w'), indent=1)
