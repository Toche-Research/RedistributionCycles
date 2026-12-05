"""One economy: the selected smooth Markov-perfect equilibrium by two methods (finite-horizon limit, fh.py; Chebyshev
projection with the steady state free, colloc.py), its checks, its value from k*, the stable local family
(mpe_core.local), and the MPE path from k* saved for the open-loop comparison. Output: out/cases/<name>_<eta>_<R>.json
usage: run_case.py NAME ETA R
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os, time
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import least_squares, brentq
from scipy.integrate import solve_ivp
from mpe_core import economy, local, from_lam
from fh import FH
from colloc import Colloc

name, eta, R = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
E = economy(name, eta, R); rho = E.rho
OUT = _RUNS + '/closed_loop/out/cases'; os.makedirs(OUT, exist_ok=True)
tag = f'{name}_{eta:g}_{R:g}'; t0 = time.time(); res = dict(name=name, eta=eta, R=R, ks=E.ks, pi=E.pi)

# ---- stable local family: steady states kss with D1 < 0 (a scan in kss/k*)
xs = np.linspace(0.3, 2.6, 4601)
with np.errstate(all='ignore'):
    loc = [local(E, x*E.ks) for x in xs]
st = [(x, d) for x, d in zip(xs, loc) if np.isfinite(d['D1']) and d['D1'] < 0]
res['family'] = dict(kss=[float(st[0][0]), float(st[-1][0])], tau=[float(st[0][1]['tau']), float(st[-1][1]['tau'])],
                     n=len(st), contiguous=bool(len(st) == 0 or abs((st[-1][0]-st[0][0])/(xs[1]-xs[0])+1-len(st)) < 0.5)) if st else None

# ---- method 1: finite-horizon limit on a wide domain, three time steps
def fh(dt, ka, kb, term='zero', N=40):
    S = FH(E, ka*E.ks, kb*E.ks, N=N, dt=dt); S.solve(term, T=3000.0, tol=1e-10)
    return S
fl, fh_ = res['family']['kss']
lo = 0.75*min(1.0, fl); hi = 1.2*max(1.0, fh_)
res['domain'] = [lo, hi]
fhr = []
for dt in [0.5, 0.25, 0.125]:
    S = fh(dt, lo, hi); fhr.append(dict(dt=dt, kss=float(S.kss()/E.ks), iters=S.iters, last_dc=float(S.last_dc)))
S_term = {}
for term in ['high', 'tilt']:
    try: S_term[term] = float(fh(0.25, lo, hi, term).kss()/E.ks)
    except Exception as e: S_term[term] = repr(e)
S_N = float(fh(0.25, lo, hi, 'zero', N=60).kss()/E.ks)
a, b, c_ = fhr[0]['kss'], fhr[1]['kss'], fhr[2]['kss']
res['fh'] = dict(runs=fhr, richardson=float(2*c_-b), terminal_dt025=S_term, N60_dt025=S_N)

# ---- method 2: Chebyshev projection, steady state free
p = None; xstar = 2*c_-b; ladder = []
for N in [6, 10, 14, 18, 22]:
    S = Colloc(E, lo*E.ks, hi*E.ks, N=N)
    if p is None: p = S.guess(xstar*E.ks)
    else:
        n0 = len(p)//2; q = np.zeros(2*N); q[:n0] = p[:n0]; q[N:N+n0] = p[n0:]; p = q
    def F(z):
        S.kss = z[-1]*E.ks; return S.F(z[:-1])
    r = least_squares(F, np.r_[p, xstar], method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
    p, xstar = r.x[:-1], r.x[-1]; S.kss = xstar*E.ks; S.p = p
    kq = np.linspace(S.ka, S.kb, 2001)[1:-1]; r1, r2, D, rb = S.resid(p, kq)
    ladder.append(dict(N=N, kss=float(xstar), maxres=float(max(np.abs(r1).max(), np.abs(r2).max())),
                       c=(S.c(kq)/E.cs).tolist()[::200], tau=None))
for i in range(len(ladder)-1, 0, -1):
    ladder[i]['dc_prev'] = float(np.max(np.abs(np.array(ladder[i]['c'])-np.array(ladder[i-1]['c']))))
for L_ in ladder: L_['c'] = None
res['colloc'] = ladder
SC = S; kss = xstar*E.ks
d = local(E, kss); h = 1e-6*kss
D1num = (SC.D(kss+h)-SC.D(kss-h))/(2*h)
lss, fss = d['l'], d['f1']
res['mpe'] = dict(kss=float(xstar), tau=float(d['tau']), D1_over_rho=float(D1num/rho), D1_local_over_rho=float(d['D1']/rho),
                  half_life=float(np.log(2)/abs(D1num)), c1_over_rho=float(d['c1']/rho), Rss=float(d['Rss']),
                  sig_ss=float(d['sig']), hours_ss=float(lss), transfer_share=float((fss-rho)*kss/(kss**E.theta*lss**(1-E.theta))),
                  fh_minus_colloc=float(res['fh']['richardson']-xstar))
# tau along the rule
kq = np.linspace(SC.ka, SC.kb, 9)
res['rule'] = dict(k=(kq/E.ks).tolist(), tau=(1-SC.rb(kq)/from_lam(E, kq, SC.lam(kq))[1]).tolist(), c=(SC.c(kq)/E.cs).tolist())

# ---- value from k*: HJB identity and direct integration along the MPE path
def flow(k):
    lam = SC.lam(k); rb, f1, l, cL, f = from_lam(E, k, lam)
    VL = E.v(cL)-(E.chi*l**(1+1/E.eta)/(1+1/E.eta) if E.eta > 0 else 0.0)
    return VL+E.pi*E.u(SC.c(k)), rb, f1, l
def Vhjb(k): return (flow(k)[0]+SC.lam(k)*SC.D(k))/rho
k0 = E.ks
sol = solve_ivp(lambda t, y: [SC.D(y[0]), np.exp(-rho*t)*flow(y[0])[0]], (0, 1500), [k0, 0.0], rtol=1e-11, atol=1e-12,
                dense_output=True, max_step=1.0)
kT = sol.y[0, -1]; Vint = sol.y[1, -1]+np.exp(-rho*1500)*Vhjb(kT)
VL_rest, UK_rest = E.rest(); Wrest = VL_rest+E.pi*UK_rest
ce = lambda W: E.ce_planner(W)
res['value'] = dict(V_hjb=float(Vhjb(k0)), V_int=float(Vint), gap=float(Vhjb(k0)-Vint), W_rest=float(Wrest),
                    ce_mpe_vs_rest=float((1+ce(Vhjb(k0)))/(1+ce(Wrest))-1))
# time to close 90 per cent of the gap from k*
tt = np.linspace(0, 1500, 150001); ky = sol.sol(tt)[0]
gap = np.abs(ky-kss)/abs(k0-kss) if abs(k0-kss) > 0 else np.zeros_like(tt)
res['value']['t90'] = float(tt[np.argmax(gap < 0.1)]) if np.any(gap < 0.1) else None
res['value']['monotone'] = bool(np.all(np.diff(ky) >= -1e-12) or np.all(np.diff(ky) <= 1e-12))
# path for the open-loop warm start (direct_ol.py file: init reads t and c/c*)
tm = np.arange(0, 800, 0.5); kp = sol.sol(tm)[0]
np.savez_compressed(f'{OUT}/{tag}_path.npz', t=tm, c=SC.c(kp)/E.cs, k=kp/E.ks,
                    tau=1-SC.rb(kp)/from_lam(E, kp, SC.lam(kp))[1])
np.save(f'{OUT}/{tag}_coef.npy', np.r_[SC.p, xstar, lo, hi, SC.N])
res['seconds'] = time.time()-t0
json.dump(res, open(f'{OUT}/{tag}.json', 'w'), indent=1)
print(tag, 'kss', round(xstar, 6), 'tau', round(d['tau'], 4), 'fh', round(res['fh']['richardson'], 5), 'res', ladder[-1]['maxres'],
      'D1/rho', round(D1num/rho, 4), 'ce', res['value']['ce_mpe_vs_rest'], 'Vgap', res['value']['gap'], f"{res['seconds']:.0f}s", flush=True)
