"""First Lyapunov coefficient l1 at the Hopf point R_H, exponential capitalists (eps = 1), normalized CES.
Normalization (as in the computation for the KLS completion S1, +2.330): variables y = x/x*, time unit 1/rho, |q| = 1, <p,q> = 1; Kuznetsov's
projection formula, multilinear forms by finite differences (lyap_coefficient.py).
l1 reported at h = 2e-3, 1e-3 and Richardson-extrapolated (error O(h^2)).

Cross-check (amplitude continuation): periodic orbits found by Newton shooting at R = R_H -/+ dR on the side the sign of
l1 predicts (l1 > 0: R < R_H, since d Re xi/dR > 0), with the phase condition k(0) = k*. The normal form
r' = r(beta + l1 r^2), beta = Re xi(R), gives r^2 = -beta/l1 and a range of k/k* of about 4 r |q_k|; the ratio of the
computed range to this prediction should tend to one as dR -> 0. A search on the other side is also run and should
find no orbit near x*.
usage: lyap_run.py [amp | table]   (amp: only the amplitude continuation; table: only the table; each keeps the other part of out/lyap.json)
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, _RUNS + '/ces_crra')
from cesecon import CES, closed_form, num_jac
from lyap_coefficient import l1 as l1_fn, scaled, jacobian

SS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
OUT = _RUNS + '/ces_crra/out/lyap.json'


def make(s, sig, R, eta, th=0.3, om=1.0):
    return CES('exp', s, theta=th, omega=om, sig=sig, R=R, eta=eta)


def l1_at(s, sig, eta, th=0.3, om=1.0):
    RH = closed_form(th, om, sig, s, eta, 1.0, 1.0)['RH']
    E = make(s, sig, RH, eta, th, om)
    a = l1_fn(E, 2e-3)[0]; b, re, w0 = l1_fn(E, 1e-3)
    return RH, a, b, (4*b-a)/3, w0


def orbit(E, y0, w0, tb):
    """Periodic orbit: integrate backward for tb (time unit 1/rho) from y0 (the orbit attracts in backward time when
    l1 > 0), then Newton shooting with the phase condition y_k(0) = value at the start (k decreasing through it)."""
    F = scaled(E)
    rhs = lambda t, y: F(y)
    rb = solve_ivp(rhs, (0, -tb), y0, method='DOP853', rtol=1e-10, atol=1e-12)
    y = rb.y[:, -1]
    # pass to a point where k = 1 (crossing) by a short backward integration with an event
    ev = lambda t, y: y[0]-1.0
    rc = solve_ivp(rhs, (0, -4*np.pi/w0), y, method='DOP853', rtol=1e-11, atol=1e-13, events=ev)
    if len(rc.t_events[0]): y = rc.y_events[0][0]
    small = np.max(np.abs(y-1)) < 1e-6
    z = np.r_[y[1:], 2*np.pi/w0]
    def res(z):
        yy = np.r_[1.0, z[:3]]
        r = solve_ivp(rhs, (0, z[3]), yy, method='DOP853', rtol=1e-11, atol=1e-13)
        return r.y[:, -1]-yy
    if not small:
        for it in range(20):
            r0 = res(z)
            if np.max(np.abs(r0)) < 1e-10: break
            Jm = np.zeros((4, 4))
            for j in range(4):
                dz = np.zeros(4); dz[j] = 1e-7*max(1, abs(z[j])); Jm[:, j] = (res(z+dz)-r0)/dz[j]
            z = z+np.linalg.solve(Jm, -r0)
    yy = np.r_[1.0, z[:3]]
    r = solve_ivp(rhs, (0, z[3]), yy, method='DOP853', rtol=1e-11, atol=1e-13, dense_output=True)
    tt = np.linspace(0, z[3], 4001); Y = r.sol(tt)
    return dict(resid=float(np.max(np.abs(r.y[:, -1]-yy))), T_years=float(z[3]/E.rho),
                k_range=float(Y[0].max()-Y[0].min()), k_minmax=[float(Y[0].min()), float(Y[0].max())],
                c_min=float(Y[1].min()), mu_minmax=[float(Y[3].min()), float(Y[3].max())], collapsed=bool(small))


if __name__ == '__main__':
    import os
    res = json.load(open(OUT)) if os.path.exists(OUT) else dict(table=[], amp=[])
    if 'amp' not in sys.argv: res['table'] = []
    for th in (() if 'amp' in sys.argv else (0.3, 0.5)):
        for eta in (0.0, 0.5, 2.0):
            for sig in ((0.5,) if th == 0.5 else (0.25, 0.5, 0.75)):
                for s in SS:
                    RH, a, b, rich, w0 = l1_at(s, sig, eta, th)
                    res['table'].append(dict(theta=th, eta=eta, sig=sig, s=s, R_H=RH, l1_h2e3=a, l1_h1e3=b, l1=rich, omega0=w0))
                    print(f'th {th} eta {eta} sig {sig} s {s}: R_H {RH:.5f} l1 {a:.4f} {b:.4f} -> {rich:.4f}  w0 {w0:.4f}', flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    # amplitude continuation
    if 'table' in sys.argv: sys.exit()
    res['amp'] = []
    for (s, sig, eta) in [(0.25, 0.5, 0.0), (1.0, 0.5, 0.0), (2.0, 0.5, 0.0), (1.0, 0.5, 2.0)]:
        RH, a, b, l1v, w0 = l1_at(s, sig, eta)
        for dR in (0.004, 0.002, 0.001):
            for side in ('predicted', 'other'):
                R = RH-np.sign(l1v)*dR if side == 'predicted' else RH+np.sign(l1v)*dR
                E = make(s, sig, R, eta)
                A = jacobian(scaled(E)); w, V = np.linalg.eig(A)
                i = np.argmin(np.abs(w.real)); beta = w[i].real
                if w[i].imag < 0: i = [j for j in range(4) if abs(w[j]-np.conj(w[i])) < 1e-9][0]
                q = V[:, i]/np.linalg.norm(V[:, i]); om = abs(w[i].imag)
                r_pred = np.sqrt(abs(beta)/(om*abs(l1v)))
                ph = np.angle(q[0]); y0 = np.ones(4)+2*r_pred*np.real(q*np.exp(1j*(np.pi/2-ph)))
                o = orbit(E, y0, om, min(4/abs(beta), 1500.0))
                pred_range = 4*r_pred*abs(q[0])
                rec = dict(s=s, sig=sig, eta=eta, R_H=RH, R=R, side=side, beta=beta, l1=l1v, pred_k_range=pred_range, **o)
                res['amp'].append(rec)
                print(f"  s {s} eta {eta} R {R:.5f} ({side}): beta {beta:.2e} resid {o['resid']:.1e} T {o['T_years']:.2f}y "
                      f"k range {o['k_range']:.5f} pred {pred_range:.5f} ratio {o['k_range']/pred_range:.4f}", flush=True)
                json.dump(res, open(OUT, 'w'), indent=1)
