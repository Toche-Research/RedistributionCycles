"""Check against KLS (1993) Appendix B: u = log c, v = log w, f = k^theta, fixed labour, weight alpha.
(1) KLS closed forms: k** = [rho(2+alpha)/(alpha+theta)]^(1/(theta-1)) (A.20); tax > 0 iff theta > alpha/(1+alpha);
    b = w'(k**) is the positive root of the quadratic printed as (A.24).
(2) This folder: with log utility c(k) = rho k exactly, so the government's problem is a one-state control problem;
    its canonical system (k, w) gives k** and the slope w'(k**) of the stable manifold.
(3) The general solvers (finite-horizon limit, Chebyshev projection with kss free) of this folder, run on the KLS economy.
Output out/kls_appb.json."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json, numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import least_squares
import mpe_core
from econ import Econ
from fh import FH
from colloc import Colloc
import mpe_core


class LogEcon(Econ):
    def __init__(s, alpha, theta, rho):
        Econ.__init__(s, 'iso', theta=theta, rho=rho, omega=1.0, sig=0.5, R=1.0, eta=0.0)
        s.sig = 1.0; s.pi = alpha; s.kind = 'log'
    def u(s, c): return np.log(c)
    def up(s, c): return 1/c
    def sfun(s, c): return c


out = []
for theta, rho in [(0.3, 0.04), (0.3, 1.0), (0.5, 0.04)]:
    for alpha in [0.2, 0.4286, 1.0, 2.0]:
        E = LogEcon(alpha, theta, rho)
        kss = (rho*(2+alpha)/(alpha+theta))**(1/(theta-1)); f1 = theta*kss**(theta-1)
        Bq = rho+(theta+alpha)*kss**(theta-1)-alpha*rho; Dq = (kss**(theta-1)-rho)*(theta**2*kss**(theta-1)-2*rho)
        b_kls = max(np.roots([1, Bq, Dq]).real)
        # (2) canonical system: kdot = k^theta - rho k - w,  wdot from lam = 1/w:  lamdot = lam(2 rho - f') - alpha/k
        w0 = kss**theta-rho*kss
        def G(x):
            k, w = x; lam = 1/w
            lamdot = lam*(2*rho-theta*k**(theta-1))-alpha/k
            return np.array([k**theta-rho*k-w, -w**2*lamdot])
        J = np.zeros((2, 2)); x0 = np.array([kss, w0])
        for j in range(2):
            dx = np.zeros(2); dx[j] = 1e-6*x0[j]; J[:, j] = (G(x0+dx)-G(x0-dx))/(2*dx[j])
        ev, V = np.linalg.eig(J); i = np.argmin(ev.real); slope = float((V[1, i]/V[0, i]).real); ev = ev.real
        # own quadratic from the GEE at order one (derived in the note): b^2 - (2 f1 - 3 rho) b + w f11 - (2 rho - f1)^2/alpha = 0
        f11 = theta*(theta-1)*kss**(theta-2)
        b_own = np.roots([1, -(2*f1-3*rho), w0*f11-(2*rho-f1)**2/alpha])
        b_own = b_own[np.argmin(np.abs(b_own-slope))].real
        # (3) general solvers
        S = FH(E, 0.6*kss, 1.4*kss, N=40, dt=0.25*0.04/rho); S.uinv = lambda p: 1/p; S.solve('zero', T=6000/rho*0.04, tol=1e-11)
        k_fh = S.kss()
        Cc = Colloc(E, 0.6*kss, 1.4*kss, N=18)
        x = Cc.xc; kq = Cc.tok(x)
        lam0 = 1/(w0+slope*(kq-kss))
        p0 = np.r_[C.chebfit(x, rho*kq/E.cs, 17), C.chebfit(x, np.log(lam0/E.ms), 17)]
        def F(z):
            Cc.kss = z[-1]; return Cc.F(z[:-1])
        r = least_squares(F, np.r_[p0, kss*1.01], method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
        Cc.p = r.x[:-1]; Cc.kss = r.x[-1]; k_col = r.x[-1]
        kq2 = np.linspace(Cc.ka, Cc.kb, 1001)[1:-1]; r1, r2, Dd, rb = Cc.resid(Cc.p, kq2)
        h = 1e-6*k_col
        wfun = lambda k: 1/Cc.lam(k)
        b_col = (wfun(k_col+h)-wfun(k_col-h))/(2*h)
        cdev = float(np.max(np.abs(Cc.c(kq2)-rho*kq2))/(rho*k_col))
        d = dict(theta=theta, rho=rho, alpha=alpha, kss_A20=kss, f1_over_rho=f1/rho, tau=1-rho/f1,
                 tax_sign_rule=bool((theta > alpha/(1+alpha)) == (f1 > rho)), b_kls_A24=b_kls, b_own_quadratic=b_own,
                 b_stable_eigvec=slope, k_fh_dt=float(k_fh/kss-1), k_colloc=float(k_col/kss-1), b_colloc=float(b_col),
                 colloc_maxres=float(max(np.abs(r1).max(), np.abs(r2).max())), colloc_c_minus_rho_k=cdev,
                 roots_over_rho=(ev/rho).tolist())
        out.append(d)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items() if k != 'roots_over_rho'}, flush=True)
json.dump(out, open(_RUNS + '/closed_loop/out/kls_appb.json', 'w'), indent=1, default=float)
