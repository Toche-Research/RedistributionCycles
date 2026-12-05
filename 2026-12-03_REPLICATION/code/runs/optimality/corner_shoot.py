"""Does the HJB plan of the "recalcitrant" set (fixed hours) solve the paper's canonical system (5)-(9) with mu(0)=0?
Fit (c(0), lambda(0)) so that the canonical path from k(0)=k*, mu(0)=0 tracks the HJB closed-loop path over
[0, Tfit]; report the deviation and where the canonical path goes (c -> cbar, k -> k*, tax -> 50 per cent)."""
import numpy as np, json, sys, warnings
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from econ import Econ, SETS
warnings.filterwarnings('ignore')
f = sys.argv[1]; Tfit = float(sys.argv[2]); eta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
d = np.load(f)
E = Econ(eta=eta, **SETS['recalcitrant'])
t, k, c, tau, rb = d['path_t'], d['path_k'], d['path_c'], d['path_tau'], d['path_rb']
m = t <= Tfit
tt = t[m][::8]
kk = np.interp(tt, t, k); cc = np.interp(tt, t, c)
def dom(t, x):
    k_, c_, lam, mu = x
    v = min(lam+mu*E.sfun(c_)/k_, c_-E.cbar, k_)
    return v if np.isfinite(v) else -1.0
dom.terminal = True
def shoot(p, T, teval=None):
    c0, lam0 = p
    def rhs(t, x):
        g = E.G(x)
        return g if np.all(np.isfinite(g)) else np.zeros(4)
    return solve_ivp(rhs, [0, T], [E.ks, c0, lam0, 0.0], method='DOP853', rtol=1e-8, atol=1e-10, t_eval=teval, events=dom)
def res(p):
    r = shoot(p, tt[-1], tt)
    n = r.y.shape[1]
    out = np.full(2*len(tt), 1.0)
    out[:n] = (r.y[0]-kk[:n])/E.ks; out[len(tt):len(tt)+n] = np.log((r.y[1]-E.cbar)/(cc[:n]-E.cbar))/20
    return out
c0 = c[0]
cL0 = E.ks**E.theta-rb[0]*E.ks
p0 = [c0, cL0**(-E.omega)]
ls = least_squares(res, p0, x_scale=[E.cs, E.ms], xtol=1e-10, ftol=1e-10, diff_step=1e-6, max_nfev=80)
r = shoot(ls.x, 400.0, np.linspace(0, 400, 4001))
x = r.y
mm, cL, l, ff, rbs, f1 = E.aux(*x)
taus = 1-rbs/f1
out = dict(file=f, Tfit=Tfit, c0_hjb=float(c0/E.cs), lam0_from_hjb_over_m=float(p0[1]/E.ms), c0_fit=float(ls.x[0]/E.cs), lam0_fit_over_mstar=float(ls.x[1]/E.ms),
           max_dev_k=float(np.abs(ls.fun[:len(tt)]).max()), max_dev_logc=float(20*np.abs(ls.fun[len(tt):]).max()), t_end=float(r.t[-1]),
           path=[dict(t=float(r.t[i]), k=float(x[0, i]/E.ks), c=float(x[1, i]/E.cs), c_minus_cbar=float((x[1, i]-E.cbar)/E.cs), tau=float(taus[i]), mu_over_mustar=float(x[3, i]/E.mus))
                 for i in range(0, x.shape[1], 500)])
print(json.dumps(out, indent=0))
json.dump(out, open('out/corner_shoot_eta%g.json' % eta, 'w'), indent=1)
