"""Local thresholds with elastic hours.

Closed forms (example (i): Cobb-Douglas share theta, workers CRRA omega, Frisch eta; any capitalists' utility with
sigma = sigma(c*) in (0,1), eps = c sigma'/sigma at c*):
  B(eta)  = 1 + sigma k|F_k|/rho - (2-sigma) F_r
          = [x (1 + sigma(1-theta)) + theta (1 - (2-sigma) omega)] / (x + theta),   x = 1/eta + omega
  K > 0   iff  eps (R-1) > (1-sigma) B(eta)                         (R_loc: equality)
  G(eta)  = B(eta) + sigma (sqrt(1+4 D) - 1)/(P S),  D = det J/rho^4, P, S as in the paper's Prop. (examples)
  completely unstable iff eps (R-1) > (1-sigma) G(eta)               (R_H: equality)
Checks every closed form against the numerical Jacobian of the canonical system (hara.make, econ.Econ.G):
K from the eigenvalues (K = sum of pairwise products of roots - rho^2... computed as e2 - rho^2 where e2 is the
second elementary symmetric function), and the real parts at R_H.
Output: out/local.json
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
sys.path.insert(0, _RUNS + '/corners')
from hara import make

def B(eta, sig, th, om):
    x = 1/eta+om if eta > 0 else np.inf
    if not np.isfinite(x): return 1+sig*(1-th)
    return (x*(1+sig*(1-th))+th*(1-(2-sig)*om))/(x+th)

def G(eta, sig, th, om):
    S = (1/eta if eta > 0 else np.inf)+om+th
    if not np.isfinite(S):            # fixed hours: K_H/rho^2 = sqrt(1+4D)-1 with D = (1-th)^2 (1-sig)/(th om sig^2)
        D = (1-th)**2*(1-sig)/(th*om*sig**2)
        # fixed hours: K/rho^2 = Gamma0 [ -(1-th) - (1/sig)(1 - eps(R-1)/(1-sig)) ], Gamma0 = (1-th)/(th om)
        Gam = (1-th)/(th*om)
        return 1+sig*(1-th)+sig*(np.sqrt(1+4*D)-1)/Gam
    P = (1-th)/(th*om*(1/eta+th))
    D = P*(1-th)*(1/eta+om)*(1-sig)/sig**2
    return B(eta, sig, th, om)+sig*(np.sqrt(1+4*D)-1)/(P*S)

def R_of(eps, sig, val):
    return 1+(1-sig)*val/eps

def jac(E):
    """Five-point differences with a step floor (lambda* can vanish, e.g. eps = -1 at small R)."""
    x = E.xs; J = np.zeros((4, 4)); sc = np.array([E.ks, E.cs, E.ms, E.ms*E.ks])
    for j in range(4):
        d = np.zeros(4); d[j] = 1e-6*max(abs(x[j]), sc[j])
        J[:, j] = (-E.G(x+2*d)+8*E.G(x+d)-8*E.G(x-d)+E.G(x-2*d))/(12*d[j])
    return J

def K_num(E):
    r = np.linalg.eigvals(jac(E))               # roots in levels
    e2 = sum(r[i]*r[j] for i in range(4) for j in range(i+1, 4)).real
    det = np.prod(r).real
    return (e2-E.rho**2)/E.rho**2, det/E.rho**4, r/E.rho

if __name__ == '__main__':
    out = []
    for th in (0.3, 0.5):
        for sig in (0.25, 0.5, 0.75):
            for eta in (0, 0.25, 0.5, 1, 2, 5, 1e6):
                b, g = B(eta, sig, th, 1.0), G(eta, sig, th, 1.0)
                row = dict(theta=th, sig=sig, eta=eta, B=b, G=g)
                for eps in (1.0, -1.0):
                    Rl, Rh = R_of(eps, sig, b), R_of(eps, sig, g)
                    row[f'R_loc_eps{eps:+.0f}'] = Rl; row[f'R_H_eps{eps:+.0f}'] = Rh
                    if Rl > 0 and eta < 1e5:
                        try:
                            K, Dn, _ = K_num(make(eps, sig, Rl, eta, th))
                            row[f'K_at_Rloc_eps{eps:+.0f}'] = K
                        except Exception as e: row[f'K_err{eps:+.0f}'] = repr(e)
                    if Rh > 0 and eta < 1e5:
                        try:
                            _, _, r = K_num(make(eps, sig, Rh, eta, th))
                            row[f'minabsRe_at_RH_eps{eps:+.0f}'] = float(np.min(np.abs(r.real)))
                        except Exception as e: row[f'H_err{eps:+.0f}'] = repr(e)
                row['T_fails_at_RH'] = bool(g > 1)     # eps(R_H-1) > 1-sigma  iff  G > 1
                row['T_fails_at_Rloc'] = bool(b > 1)
                out.append(row)
                print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)
    json.dump(out, open(_RUNS + '/bias_labour/out/local.json', 'w'), indent=1)
