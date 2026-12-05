"""Grid-free direct method for the CES economy, CRRA or exponential capitalists, fixed or elastic hours (adapted from
runs/bias_labour/direct_eta.py and runs/corners/direct_gen.py, which are unchanged; technology replaced by the
normalized CES of cesecon.py, capitalists' utility by econ.py's 'iso' or 'exp').

Unknowns c_0..c_{N-1} on [0, T]; c = c* after T (rest at x*, a feasible continuation). Capitalists' budget, Euler
equation and transversality condition give u'(c_i) k_i = int e^{-rho(s-t_i)} u'(c) c ds, so the c path fixes k and
capital income y = rb k = kdot + c. Workers: Phi(k, y) = max_l v(f(k,l) - y) - chi l^(1+1/eta)/(1+1/eta), with
Phi_k = v' f_1, Phi_y = -v' (envelope). k_0 = k* by augmented Lagrangian, c >= floor (0 for 'exp', 1e-6 c* for 'iso')
by bounds, L-BFGS-B with the exact adjoint gradient. v is extended quadratically below cL = 0.05 cL* for the optimizer
only; the reported value is the exact objective at workers' exact hours. The value is that of a feasible plan
(reported: cL_min/EPS > 1), hence a lower bound on the optimum.

usage: gdirect.py SPEC_JSON INIT [T h]   INIT = grid (the gpoint plan) | conv (the convergent path) | rest | floor | high
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, _RUNS + '/ces_crra')
import gpoint
from cesecon import CES
from conv import conv_path

DOUT = _RUNS + '/ces_crra/out/direct'
os.makedirs(DOUT, exist_ok=True)


def run(spec, init, T=400.0, h=0.5, verbose=True):
    E, _ = gpoint.build(spec)
    rho, pi, cs, ks, eta, chi, om = E.rho, E.pi, E.cs, E.ks, E.eta, E.chi, E.omega
    if E.kind == 'exp':
        fl = 0.0; up = lambda c: np.exp(-E.gam*c); upp = lambda c: -E.gam*np.exp(-E.gam*c)
    else:
        fl = 1e-6*cs; up = lambda c: c**(-E.sig); upp = lambda c: -E.sig*c**(-E.sig-1)
    u = E.u
    N = int(round(T/h)); t = np.arange(N+1)*h; beta = np.exp(-rho*h)
    w = h*np.exp(-rho*(t[:-1]+h/2))
    VL_rest, UK_rest = E.rest()
    Wrest_tail = np.exp(-rho*T)*(VL_rest+pi*UK_rest)
    sc = np.exp(rho*t[:-1]/3)
    EPS = 0.05*E.cLs
    v = (lambda x: np.log(x)) if om == 1 else (lambda x: (x**(1-om)-1)/(1-om))
    dv = lambda x: x**(-om); d2v = lambda x: -om*x**(-om-1)
    dis = (lambda l: chi*l**(1+1/eta)/(1+1/eta)) if eta > 0 else (lambda l: 0.0*l)

    def sv(x):
        xe = np.maximum(x, EPS); d = x-EPS
        return (np.where(x > EPS, v(xe), v(EPS)+dv(EPS)*d+0.5*d2v(EPS)*d**2),
                np.where(x > EPS, dv(xe), dv(EPS)+d2v(EPS)*d))

    def hours(km, y):
        if eta == 0: return np.ones_like(km)
        a = np.full_like(km, -20.0); b = np.full_like(km, 8.0)
        for _ in range(70):
            mid = 0.5*(a+b); l = np.exp(mid)
            f, _, _ = E.prod(km, l); cL = f-y
            mu_ = sv(cL)[1]
            lnf2, _ = E._lnf2_and_slope(km, mid)
            F = np.log(chi)+mid/eta-lnf2-np.log(np.maximum(mu_, 1e-300))
            a = np.where(F < 0, mid, a); b = np.where(F < 0, b, mid)
        return np.exp(0.5*(a+b))

    def forward(c):
        U = up(c); q = U*c
        I = np.empty(N+1); I[N] = q[N]/rho
        for i in range(N-1, -1, -1): I[i] = beta*I[i+1]+h/2*(q[i]+beta*q[i+1])
        k = I/U
        return U, q, I, k, 0.5*(k[1:]+k[:-1]), (k[1:]-k[:-1])/h, 0.5*(c[1:]+c[:-1])

    def reverse(c, U, I, Gk, Gc):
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
        if np.any(k <= 0) or not np.all(np.isfinite(k)): return 1e10, np.zeros_like(z)
        y = kd+cm
        l = hours(km, y)
        f, f1, _ = E.prod(km, l); cL = f-y
        if not np.all(np.isfinite(cL)): return 1e10, np.zeros_like(z)
        lv, dlv = sv(cL)
        W = np.sum(w*(lv-dis(l)+pi*u(cm)))+Wrest_tail
        g = (k[0]-ks)/ks
        a = w*dlv
        Gk = np.zeros(N+1); Gk[:N] += a*(f1/2+1/h); Gk[1:] += a*(f1/2-1/h)
        Gc = np.zeros(N+1); dcm = -a/2+w*pi*up(cm)/2; Gc[:N] += dcm; Gc[1:] += dcm
        Gk[0] += -(lam+2*pen*g)/ks
        G = reverse(c, U, I, Gk, Gc)
        return -(W-lam*g-pen*g*g), -(G[:N]*cs*sc)

    tm = t[:-1]
    if init == 'grid':
        d = gpoint.run(spec); P = np.load(f"{gpoint.OUT}/{d['tag']}_path.npz"); cc = np.interp(tm, P['t'], P['c'])*cs
    elif init == 'conv':
        o = conv_path(E); cc = np.interp(tm, o['path']['t'], o['path']['c'])*cs if o['ok'] else cs*(1+0.02*np.exp(-tm/30))
    elif init == 'rest':
        cc = cs*(1+0.02*np.exp(-tm/30))
    elif init == 'high':
        cc = cs*(1+1.5*np.exp(-tm/40))
    else:
        cc = fl+(cs-fl)*np.clip(1-tm/50, 0.02, 1)
    taper = np.clip((T-60-tm)/60, 0, 1)
    cc = np.maximum(cc*taper+cs*(1-taper), fl+1e-6*cs)
    z = (cc/cs-1)/sc
    bounds = [((fl/cs-1)/x, None) for x in sc]
    lam, pen = 0.0, 10.0
    for it in range(12):
        res = minimize(fg, z, args=(lam, pen), jac=True, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=20000, maxfun=40000, ftol=1e-16, gtol=1e-11, maxcor=50))
        z = res.x; c = unpack(z); k = forward(c)[3]; g = (k[0]-ks)/ks
        lam += 2*pen*g
        if verbose: print(f'  outer {it}: L {-res.fun:.8f} g {g:.2e} nit {res.nit}', flush=True)
        if abs(g) < 1e-9 and it >= 1: break
        pen *= 3
    c = unpack(z); U, q, I, k, km, kd, cm = forward(c)
    rb = (kd+cm)/km
    VLx, cLx, lx, f1x = E.flow_workers(km, rb)
    W = np.sum(w*(VLx+pi*u(cm)))+Wrest_tail
    tau = 1-rb/f1x; tmid = tm+h/2
    gap = (cm-fl)/cs
    late = (tmid > 150) & (tmid < T-120)
    out = dict(spec=spec, init=init, T=T, h=h, W=float(W), k0_err=float(g), c0=float(c[0]/cs), tau0=float(tau[0]),
               share_floor_late=float(np.mean(gap[late] < 0.01)), share_floor_all=float(np.mean(gap[tmid < T-120] < 0.01)),
               k_late=[float(km[late].min()/ks), float(km[late].max()/ks)], k_all=[float(km.min()/ks), float(km.max()/ks)],
               c_all=[float(cm.min()/cs), float(cm.max()/cs)],
               tau_late=[float(tau[late].min()), float(tau[late].max())], l_range=[float(lx.min()), float(lx.max())],
               cLmin_over_EPS=float(np.nanmin(cLx)/EPS), W_rest=float(VL_rest+pi*UK_rest))
    try: out['ce_vs_rest'] = float((1+E.ce_planner(W))/(1+E.ce_planner(out['W_rest']))-1)
    except Exception as e: out['ce_err'] = repr(e)
    tag = gpoint.tag_of(spec)
    base = f'{DOUT}/{tag}_{init}_{T:g}_{h:g}'
    np.savez_compressed(base+'.npz', t=tmid, k=km/ks, c=cm/cs, tau=tau, l=lx)
    json.dump(out, open(base+'.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    spec = json.loads(sys.argv[1]); init = sys.argv[2]
    T = float(sys.argv[3]) if len(sys.argv) > 3 else 400.0; h = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    print(json.dumps(run(spec, init, T, h)))
