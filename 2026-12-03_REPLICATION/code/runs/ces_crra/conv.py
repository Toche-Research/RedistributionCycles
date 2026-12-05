"""The paper's convergent path from k(0) = k*: the solution of (5)-(9) with mu(0) = 0 on the stable manifold of x*.
Scaled variables y = x/sc, sc = (k*, c*, m*, m* k*), time unit 1/rho, horizon tau_T. Boundary conditions:
y_k(0) = 1, y_mu(0) = target, and at tau_T the projections of y - y* on the two unstable left eigenvectors vanish.
scipy solve_bvp, continuation in the target from y*_mu (the constant solution x*) to 0. Exists only where x* is a
saddle with two stable roots (sigma < 1 and below the Hopf frontier). Value by Simpson's rule plus the value of rest
after tau_T, consumption equivalent against rest (ce_planner of econ.py).
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys
import numpy as np
from scipy.integrate import solve_bvp, simpson
sys.path.insert(0, _RUNS + '/ces_crra')
from cesecon import CES, num_jac


def conv_path(E, tauT=40.0, nstep=12, verbose=False):
    sc = np.array([E.ks, E.cs, E.ms, E.ms*E.ks]); ys = E.xs/sc
    fun = lambda t, y: E.G(sc[:, None]*y)/(sc[:, None]*E.rho)
    J = num_jac(E)/E.rho*(1/sc)[:, None]*sc[None, :]       # Jacobian in scaled variables and time
    w, V = np.linalg.eig(J); Li = np.linalg.inv(V)
    uns = np.where(w.real > 1e-9)[0]
    if len(uns) != 2: return dict(ok=False, why=f'{4-len(uns)} stable roots')
    if np.iscomplexobj(w) and np.abs(w[uns].imag).max() > 1e-12:
        rows = np.vstack([Li[uns[0]].real, Li[uns[0]].imag])
    else:
        rows = np.real(Li[uns])
    t = np.linspace(0, tauT, 400)
    Y = np.repeat(ys[:, None], t.size, 1)
    targets = ys[3]*(1-np.linspace(0, 1, nstep+1)[1:])
    sol = None
    for tg in targets:
        bc = lambda ya, yb, tg=tg: np.r_[ya[0]-1.0, ya[3]-tg, rows@(yb-ys)]
        sol = solve_bvp(fun, bc, t, Y, tol=1e-8, max_nodes=200000)
        if not sol.success:
            if verbose: print('  bvp failed at target', tg, sol.message)
            return dict(ok=False, why='bvp: '+sol.message, at=float(tg/ys[3]))
        t, Y = sol.x, sol.y
    tt = np.linspace(0, tauT, 40001); Yt = sol.sol(tt); x = sc[:, None]*Yt
    m, cL, l, f, rb, f1 = E.aux(*x)
    V_ = E.v(cL)-(E.chi*l**(1+1/E.eta)/(1+1/E.eta) if E.eta > 0 else 0)
    flow = V_+E.pi*E.u(x[1])
    L, K = E.rest(); Wrest = L+E.pi*K
    W = simpson(np.exp(-tt)*flow, x=tt)/E.rho+np.exp(-tauT)*Wrest
    tau = 1-rb/f1
    out = dict(ok=True, W=float(W), W_rest=float(Wrest), c0=float(Yt[1, 0]), tau0=float(tau[0]),
               k_range=[float(Yt[0].min()), float(Yt[0].max())], c_min=float(Yt[1].min()), cL_min=float(cL.min()/E.cLs),
               end_dev=float(np.abs(Yt[:, -1]-ys).max()), nodes=int(sol.x.size))
    try:
        out['ce_vs_rest'] = float((1+E.ce_planner(W))/(1+E.ce_planner(Wrest))-1)
    except Exception as e:
        out['ce_err'] = repr(e)
    out['path'] = dict(t=(tt[::100]/E.rho).tolist(), k=Yt[0, ::100].tolist(), c=Yt[1, ::100].tolist(), tau=tau[::100].tolist(),
                       l=np.broadcast_to(l, tt.shape)[::100].tolist())
    return out


if __name__ == '__main__':
    import json
    for spec in [dict(kind='iso', s=1.0, sig=0.25, R=0.9, omega=4.0, eta=0.0), dict(kind='iso', s=0.5, sig=0.5, R=0.8),
                 dict(kind='iso', s=0.5, sig=0.5, R=1.2), dict(kind='exp', s=1.0, sig=0.5, R=1.5)]:
        E = CES(spec['kind'], spec['s'], omega=spec.get('omega', 1.0), sig=spec['sig'], R=spec['R'], eta=spec.get('eta', 0.0))
        o = conv_path(E, verbose=True); o.pop('path', None)
        print(spec, json.dumps(o))
        for T in (30.0, 50.0):
            o2 = conv_path(E, tauT=T)
            print('   tauT', T, o2.get('W'), 'diff', (o2.get('W', np.nan)-o.get('W', np.nan)))
