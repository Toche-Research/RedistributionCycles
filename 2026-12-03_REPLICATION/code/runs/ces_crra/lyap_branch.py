"""Hopf branch parametrized by amplitude (no collapse onto x*): unknowns (c0, lam0, mu0, T, R) in scaled variables with
y_k(0) = 1 and y_c(0) = 1 + a fixed; equations phi_T(y0) = y0. The normal form predicts R - R_H = -omega0 l1 r^2 / (dRe xi/dR),
r = a / (2 Re(q_c e^{i phi})) with phi such that Re(q_k e^{i phi}) = 0. Output out/lyap_branch.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, _RUNS + '/ces_crra')
from lyap_run import l1_at, make
from lyap_coefficient import scaled, jacobian

def branch(s, sig, eta, amps):
    RH, _, _, l1v, w0 = l1_at(s, sig, eta)
    E0 = make(s, sig, RH, eta); A = jacobian(scaled(E0)); w, V = np.linalg.eig(A)
    i = np.argmin(np.abs(w.real))
    if w[i].imag < 0: i = [j for j in range(4) if abs(w[j]-np.conj(w[i])) < 1e-9][0]
    q = V[:, i]/np.linalg.norm(V[:, i]); om = abs(w[i].imag)
    dR = 1e-5
    def bet(R):
        ww = np.linalg.eigvals(jacobian(scaled(make(s, sig, R, eta)))); return np.sort(ww.real)[0]
    dbeta = (bet(RH+dR)-bet(RH-dR))/(2*dR)
    out = []
    for phi in (np.pi/2-np.angle(q[0]), -np.pi/2-np.angle(q[0])):
        qc = np.real(q[1]*np.exp(1j*phi))
        if qc > 0: break
    for a in amps:
        r = a/(2*qc); dRp = -om*l1v*r**2/dbeta
        y0 = np.ones(4)+2*r*np.real(q*np.exp(1j*phi))
        z = np.r_[y0[2:], 2*np.pi/om, RH+dRp]
        def res(z):
            E = make(s, sig, z[3], eta); F = scaled(E)
            y = np.r_[1.0, 1.0+a, z[:2]]
            rr = solve_ivp(lambda t, y: F(y), (0, z[2]), y, method='DOP853', rtol=1e-11, atol=1e-13)
            return rr.y[:, -1]-y
        for it in range(25):
            r0 = res(z)
            if np.max(np.abs(r0)) < 1e-10: break
            Jm = np.zeros((4, 4))
            for j in range(4):
                dz = np.zeros(4); dz[j] = 1e-7*max(1e-2, abs(z[j])) if j != 3 else 1e-7; Jm[:, j] = (res(z+dz)-r0)/dz[j]
            st = np.linalg.solve(Jm, -r0); lam = 1.0
            while lam > 1e-3 and np.max(np.abs(res(z+lam*st))) > np.max(np.abs(r0)): lam /= 2
            z = z+lam*st
        rec = dict(s=s, sig=sig, eta=eta, R_H=RH, l1=l1v, a=a, R=float(z[3]), R_minus_RH=float(z[3]-RH), pred=float(dRp),
                   ratio=float((z[3]-RH)/dRp), T_years=float(z[2]/0.04), resid=float(np.max(np.abs(res(z)))))
        out.append(rec); print(rec, flush=True)
    return out

if __name__ == '__main__':
    res = []
    res += branch(1.0, 0.5, 0.0, [0.02, 0.01, 0.005])
    res += branch(0.25, 0.25, 20.0, [0.02, 0.01, 0.005])
    res += branch(0.15, 0.25, 5.0, [0.01, 0.005])
    json.dump(res, open(_RUNS + '/ces_crra/out/lyap_branch.json', 'w'), indent=1)
