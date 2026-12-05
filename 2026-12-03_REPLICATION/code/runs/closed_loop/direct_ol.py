"""Copy of runs/bias_labour/direct_eta.py with output paths moved to runs/closed_loop/out; otherwise unchanged.
Grid-free direct method with elastic hours (extends corners/direct_gen.py, which assumed fixed hours; that file
is unchanged). Exponential or HARA capitalists, Cobb-Douglas f = k^theta l^(1-theta), workers' utility
V = v(cL) - chi l^(1+1/eta)/(1+1/eta) of example (i).

Unknowns c_0..c_{N-1} on [0, T] (c_N = c*, rest at x* after T, a feasible continuation). As in direct_gen.py, the
capitalists' budget, Euler equation and transversality condition give u'(c_i) k_i = int e^{-rho(s-t_i)} u'(c) c ds,
so the c path fixes k, and the capitalists' income on each step is y = r k = kdot + c. Workers choose hours given
(k, y):  Phi(k, y) = max_l [ v(k^theta l^(1-theta) - y) - chi l^(1+1/eta)/(1+1/eta) ],  and by the envelope theorem
Phi_k = v'(cL) f_1(k, l), Phi_y = -v'(cL). With eta = 0, l = 1 and the method is direct_gen.py exactly.
k_0 = k* by augmented Lagrangian; c_i >= floor by bounds. Workers' v is extended quadratically below cL = EPS for the
optimizer only; the reported value is the exact objective at workers' exact hours (econ.flow_workers), and the plan
is feasible if cL stays above EPS (reported). The value is that of a feasible plan, hence a lower bound.

usage: direct_eta.py SPEC_JSON INIT [T h] [--cfloor x]   INIT = hjb (grid plan from bias_labour/out/pts) | rest | floor | file:PATH.npz
Output: out/direct/<tag>_<init>_<T>_<h>.json and .npz (t, k/k*, c/c*, tax, hours, output/y*, cL/cL*).
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, _RUNS + '/corners')
import point
point.OUT = _RUNS + '/closed_loop/out/pts'
DOUT = _RUNS + '/closed_loop/out/direct'

spec = json.loads(sys.argv[1]); init = sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 400.0; h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
E, _ = point.build(spec)
rho, pi, cs, ks, th, eta, chi = E.rho, E.pi, E.cs, E.ks, E.theta, E.eta, E.chi
fl = 0.0 if E.kind == 'exp' else E.cbar+1e-6*cs
CFL = float(sys.argv[sys.argv.index('--cfloor')+1]) if '--cfloor' in sys.argv else None
if CFL is not None: fl = CFL*cs     # a raised floor: the best plan that keeps c >= CFL c* (the 'convergent' comparison)
if E.kind == 'exp' and not getattr(E, 'hara', False):
    up = lambda c: np.exp(-E.gam*c); upp = lambda c: -E.gam*np.exp(-E.gam*c)
else:
    up = lambda c: (c-E.cbar)**(-E.sig0); upp = lambda c: -E.sig0*(c-E.cbar)**(-E.sig0-1)
u = E.u
N = int(round(T/h)); t = np.arange(N+1)*h; beta = np.exp(-rho*h)
w = h*np.exp(-rho*(t[:-1]+h/2))
VL_rest, UK_rest = E.rest()
Wrest_tail = np.exp(-rho*T)*rho*(VL_rest+pi*UK_rest)/rho
sc = np.exp(rho*t[:-1]/3)
om = E.omega; EPS = 0.05*E.cLs
v = (lambda x: np.log(x)) if om == 1 else (lambda x: (x**(1-om)-1)/(1-om))
dv = lambda x: x**(-om); d2v = lambda x: -om*x**(-om-1)
dis = (lambda l: chi*l**(1+1/eta)/(1+1/eta)) if eta > 0 else (lambda l: 0.0*l)


def sv(x):
    xe = np.maximum(x, EPS); d = x-EPS
    return (np.where(x > EPS, v(xe), v(EPS)+dv(EPS)*d+0.5*d2v(EPS)*d**2),
            np.where(x > EPS, dv(xe), dv(EPS)+d2v(EPS)*d))


def hours(km, y, smooth=True):
    """Workers' hours: chi l^(1/eta) = (1-th) k^th l^(-th) v'(k^th l^(1-th) - y), v' smoothed below EPS."""
    if eta == 0: return np.ones_like(km)
    a = np.full_like(km, -20.0); b = np.full_like(km, 8.0)
    for _ in range(80):
        m = 0.5*(a+b); l = np.exp(m)
        cL = km**th*l**(1-th)-y
        mu = sv(cL)[1] if smooth else np.where(cL > 0, dv(np.maximum(cL, 1e-300)), np.inf)
        F = np.log(chi)+(1/eta+th)*m-np.log(1-th)-th*np.log(km)-np.log(np.maximum(mu, 1e-300))
        a = np.where(F < 0, m, a); b = np.where(F < 0, b, m)
    return np.exp(0.5*(a+b))


def forward(c):
    U = up(c); q = U*c
    I = np.empty(N+1); I[N] = q[N]/rho
    for i in range(N-1, -1, -1): I[i] = beta*I[i+1]+h/2*(q[i]+beta*q[i+1])
    k = I/U
    km = 0.5*(k[1:]+k[:-1]); kd = (k[1:]-k[:-1])/h; cm = 0.5*(c[1:]+c[:-1])
    return U, q, I, k, km, kd, cm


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
    U, q, I, k, km, kd, cm = forward(c)
    if np.any(k <= 0): return 1e10, np.zeros_like(z)
    y = kd+cm
    l = hours(km, y)
    f = km**th*l**(1-th); cL = f-y
    if not np.all(np.isfinite(cL)): return 1e10, np.zeros_like(z)
    lv, dlv = sv(cL)
    W = np.sum(w*(lv-dis(l)+pi*u(cm)))+Wrest_tail
    g = (k[0]-ks)/ks
    a = w*dlv; f1 = th*f/km                    # envelope: Phi_k = v' f_1, Phi_y = -v'
    Gk = np.zeros(N+1); Gk[:N] += a*(f1/2+1/h); Gk[1:] += a*(f1/2-1/h)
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
elif init.startswith('file:'):          # a saved path: grid path (c in levels, has 'cs') or direct path (c/c*)
    P = np.load(init[5:]); cc = np.interp(tm, P['t'], P['c']/P['cs']*cs if 'cs' in P.files else P['c']*cs)
else:
    cc = fl+(cs-fl)*np.clip(1-tm/50, 0.02, 1)
taper = np.clip((T-60-tm)/60, 0, 1)
cc = np.maximum(cc*taper+cs*(1-taper), fl+1e-6*cs)
z = (cc/cs-1)/sc
if '--gradcheck' in sys.argv:
    rng = np.random.default_rng(0); z0 = z+1e-3*rng.standard_normal(z.size)/sc; z0 = np.maximum(z0, (fl/cs-1)/sc+1e-4)
    F0, G0 = fg(z0, 0.3, 10.0); dz = rng.standard_normal(z.size)*1e-7
    print('gradcheck', (fg(z0+dz, 0.3, 10.0)[0]-fg(z0-dz, 0.3, 10.0)[0])/2, G0@dz); sys.exit()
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
c = unpack(z); U, q, I, k, km, kd, cm = forward(c)
rb = (kd+cm)/km
VLx, cLx, lx, f1x = E.flow_workers(km, rb)               # workers' exact hours and utility
W = np.sum(w*(VLx+pi*u(cm)))+Wrest_tail
tau = 1-rb/f1x; tmid = tm+h/2
fx = km**th*lx**(1-th); fs = ks**th
gap = (cm-max(E.cbar, 0.0))/cs
late = (tmid > 150) & (tmid < T-120)
out = dict(spec=spec, init=init, T=T, h=h, W=float(W), k0_err=float(g), c0=float(c[0]/cs), tau0=float(tau[0]),
           share_floor_late=float(np.mean(gap[late] < 0.01)), share_floor_all=float(np.mean(gap[tmid < T-120] < 0.01)),
           k_late=[float(km[late].min()/ks), float(km[late].max()/ks)], tau_late=[float(tau[late].min()), float(tau[late].max())],
           l_late=[float(lx[late].min()), float(lx[late].max())], y_late=[float(fx[late].min()/fs), float(fx[late].max()/fs)],
           cgap_late=[float(gap[late].min()), float(gap[late].max())],
           share_floor_300=float(np.mean(gap[(tmid > 300) & (tmid < T-120)] < 0.01)) if T > 500 else None,
           k_300=[float(km[(tmid > 300) & (tmid < T-120)].min()/ks), float(km[(tmid > 300) & (tmid < T-120)].max()/ks)] if T > 500 else None,
           cLmin_over_EPS=float(cLx.min()/EPS), W_rest=float(VL_rest+pi*UK_rest),
           hours_gap_smooth=float(np.max(np.abs(hours(km, kd+cm)-lx))))
try: out['ce_vs_rest'] = float((1+E.ce_planner(W))/(1+E.ce_planner(out['W_rest']))-1)
except Exception as e: out['ce_err'] = repr(e)
os.makedirs(DOUT, exist_ok=True)
tag = point.tag_of(spec)
base = f'{DOUT}/{tag}_{init.split("/")[-1]}_{T:g}_{h:g}'+(f'_cfl{CFL:g}' if CFL is not None else '')
out['cfloor'] = CFL
np.savez_compressed(base+'.npz', t=tmid, k=km/ks, c=cm/cs, tau=tau, l=lx, y=fx/fs, cL=cLx/E.cLs)
json.dump(out, open(base+'.json', 'w'), indent=1)
print(json.dumps(out))
