"""Grid-free direct method for the map's economies at fixed hours (generalizes a direct method for exponential utility
to HARA utility; Cobb-Douglas f = k^theta).

Unknowns c_0..c_{N-1} (c_N = c*: rest at x* after T, a feasible continuation). Capitalists' budget, Euler equation and
transversality condition give u'(c_i) k_i = I_i = int_{t_i}^inf e^{-rho(s-t_i)} u'(c) c ds (trapezoid), so the c path
fixes k and the net return rb = (kdot + c)/k. k_0 = k* by augmented Lagrangian; c_i >= floor by bounds (floor =
cbar + 1e-6 c* if cbar >= 0, else 0). Exact adjoint gradient, L-BFGS-B. Workers' utility is extended quadratically
below cL = EPS for the optimizer only; the reported value is the exact objective, and the plan is feasible if cL stays
above EPS (reported). The value is that of a feasible plan, hence a lower bound on the optimum.

usage: direct_gen.py SPEC_JSON INIT [T h]   INIT = hjb (the saved HJB plan, tapered to c* before T) | rest | floor
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, _RUNS + '/corners')
import point

spec = json.loads(sys.argv[1]); init = sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 400.0; h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
assert spec.get('eta', 0) == 0 and 'kls' not in spec
E, _ = point.build(spec)
rho, pi, cs, ks, th = E.rho, E.pi, E.cs, E.ks, E.theta
fl = 0.0 if E.kind == 'exp' else E.cbar+1e-6*cs     # 'exp' includes HARA with cbar < 0 (bound c >= 0)
if E.kind == 'exp' and not getattr(E, 'hara', False):
    up = lambda c: np.exp(-E.gam*c); upp = lambda c: -E.gam*np.exp(-E.gam*c)
else:
    up = lambda c: (c-E.cbar)**(-E.sig0); upp = lambda c: -E.sig0*(c-E.cbar)**(-E.sig0-1)
u = E.u
N = int(round(T/h)); t = np.arange(N+1)*h; beta = np.exp(-rho*h)
w = h*np.exp(-rho*(t[:-1]+h/2))
Wrest_tail = np.exp(-rho*T)*(E.v(E.cLs)+pi*u(cs))/rho
sc = np.exp(rho*t[:-1]/3)
om = E.omega; EPS = 0.05*E.cLs
v = (lambda x: np.log(x)) if om == 1 else (lambda x: (x**(1-om)-1)/(1-om))
dv = lambda x: x**(-om); d2v = lambda x: -om*x**(-om-1)


def sv(x):
    xe = np.maximum(x, EPS); d = x-EPS
    return (np.where(x > EPS, v(xe), v(EPS)+dv(EPS)*d+0.5*d2v(EPS)*d**2),
            np.where(x > EPS, dv(xe), dv(EPS)+d2v(EPS)*d))


def forward(c):
    U = up(c); q = U*c
    I = np.empty(N+1); I[N] = q[N]/rho
    for i in range(N-1, -1, -1): I[i] = beta*I[i+1]+h/2*(q[i]+beta*q[i+1])
    k = I/U
    km = 0.5*(k[1:]+k[:-1]); kd = (k[1:]-k[:-1])/h; cm = 0.5*(c[1:]+c[:-1])
    return U, q, I, k, km, kd, cm, km**th-kd-cm


def reverse(c, U, I, k, Gk, Gc):
    Gk = Gk.copy(); Gc = Gc.copy(); Upp = upp(c)
    Gc += Gk*(-I*Upp/U**2); GI = Gk/U
    Gq = np.zeros(N+1)
    for i in range(N):
        GI[i+1] += beta*GI[i]; Gq[i] += GI[i]*h/2; Gq[i+1] += GI[i]*h*beta/2
    Gq[N] += GI[N]/rho
    Gc += Gq*(U+Upp*c)
    return Gc


def unpack(z):
    c = np.empty(N+1); c[:N] = cs*(1+z*sc); c[N] = cs; return c


def fg(z, lam, pen):
    c = unpack(z)
    if np.any(c[:N] < fl-1e-12*cs): return 1e10, np.zeros_like(z)
    U, q, I, k, km, kd, cm, cL = forward(c)
    if np.any(k <= 0) or not np.all(np.isfinite(cL)): return 1e10, np.zeros_like(z)
    lv, dlv = sv(cL)
    W = np.sum(w*(lv+pi*u(cm)))+Wrest_tail
    g = (k[0]-ks)/ks
    a = w*dlv; dcLdkm = th*km**(th-1)
    Gk = np.zeros(N+1); Gk[:N] += a*(dcLdkm/2+1/h); Gk[1:] += a*(dcLdkm/2-1/h)
    Gc = np.zeros(N+1); dcm = -a/2+w*pi*up(cm)/2; Gc[:N] += dcm; Gc[1:] += dcm
    Gk[0] += -(lam+2*pen*g)/ks
    G = reverse(c, U, I, k, Gk, Gc)
    return -(W-lam*g-pen*g*g), -(G[:N]*cs*sc)


tm = t[:-1]
if init == 'hjb':
    d = point.run(spec, save_path=True)
    P = np.load(f"{point.OUT}/{d['tag']}_path.npz")
    cc = np.interp(tm, P['t'], P['c'])
elif init == 'rest':
    cc = cs*(1+0.02*np.exp(-tm/30))
else:
    cc = fl+(cs-fl)*np.clip(1-tm/50, 0.02, 1)
taper = np.clip((T-60-tm)/60, 0, 1)
cc = np.maximum(cc*taper+cs*(1-taper), fl+1e-6*cs)
z = (cc/cs-1)/sc
bounds = [((fl/cs-1)/s, None) for s in sc]
lam, pen = 0.0, 10.0
for it in range(12):
    res = minimize(fg, z, args=(lam, pen), jac=True, method='L-BFGS-B', bounds=bounds,
                   options=dict(maxiter=20000, maxfun=40000, ftol=1e-16, gtol=1e-11, maxcor=50))
    z = res.x; c = unpack(z); k = forward(c)[3]; g = (k[0]-ks)/ks
    lam += 2*pen*g
    print(f'  outer {it}: L {-res.fun:.8f} g {g:.2e} nit {res.nit}', flush=True)
    if abs(g) < 1e-9 and it >= 1: break
    pen *= 3
c = unpack(z); U, q, I, k, km, kd, cm, cL = forward(c)
W = np.sum(w*(v(np.maximum(cL, 1e-300))+pi*u(cm)))+Wrest_tail
r = (kd+cm)/km; tau = 1-r/(th*km**(th-1)); tmid = tm+h/2
gap = (cm-max(E.cbar, 0.0))/cs
late = (tmid > 150) & (tmid < T-120)
out = dict(spec=spec, init=init, T=T, h=h, W=float(W), k0_err=float(g), c0=float(c[0]/cs), tau0=float(tau[0]),
           share_floor_late=float(np.mean(gap[late] < 0.01)), share_floor_all=float(np.mean(gap[tmid < T-120] < 0.01)),
           k_late=[float(km[late].min()/ks), float(km[late].max()/ks)], tau_late=[float(tau[late].min()), float(tau[late].max())],
           cgap_late=[float(gap[late].min()), float(gap[late].max())],
           cLmin_over_EPS=float(cL.min()/EPS), W_rest=float(E.rest()[0]+E.pi*E.rest()[1]))
try: out['ce_vs_rest'] = float((1+E.ce_planner(W))/(1+E.ce_planner(out['W_rest']))-1)
except Exception: pass
tag = point.tag_of(spec)
base = f'{point.OUT}/../direct/{tag}_{init}_{T:g}_{h:g}'
np.savez_compressed(base+'.npz', t=tmid, k=km/ks, c=cm/cs, tau=tau)
json.dump(out, open(base+'.json', 'w'), indent=1)
print(json.dumps(out))
