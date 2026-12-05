"""The paper's economy (example (i) workers) with a normalized CES technology.

Technology (normalized CES, de La Grandville):
    f(k, l) = Y0 [theta (k/k0)^psi + (1-theta) l^psi]^(1/psi),  psi = (s-1)/s,  k0 = k* = (theta/rho)^(1/(1-theta)),
    Y0 = k0^theta.  s = 1 is Cobb-Douglas k^theta l^(1-theta).
At (k*, l* = 1): f = Y0, capital share f_1 k/f = theta, f_1 = rho. So k*, c*, cL*, m*, chi and pi are the same for every
s: economies with different s share the stationary state and differ only through second and higher derivatives,
f_12 = f_1 f_2/(s f), f_11 = -(l/k) f_12, f_22 = -(k/l) f_12.
Workers: V = v(cL) - chi l^(1+1/eta)/(1+1/eta), v CRRA with curvature omega (intertemporal elasticity 1/omega).
Capitalists: 'iso' (CRRA, sigma constant, intertemporal elasticity 1/sigma, eps = 0) or 'exp' (sigma(c) = gam c, eps = 1),
both from runs/optimality/econ.py, unchanged.
The class overrides only technology and hours; every other method (u, u', c_of_Y, rest, ce_planner, G) is econ.Econ's,
so the HJB solver runs/optimality/hjb2.py runs on it unchanged.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys
import numpy as np
sys.path.insert(0, _RUNS + '/optimality')
from econ import Econ


class CES(Econ):
    def __init__(s, kind='iso', s_ces=1.0, theta=0.3, rho=0.04, omega=1.0, sig=0.5, R=1.0, eta=0.0):
        Econ.__init__(s, kind, theta=theta, rho=rho, omega=omega, sig=sig, R=R, eta=eta)
        s.s_ces = float(s_ces); s.psi = (s.s_ces-1)/s.s_ces; s.k0 = s.ks; s.Y0 = s.ks**theta
        s.eps = 1.0 if kind == 'exp' else 0.0

    # ---------------- technology
    def prod(s, k, l):
        """(f, f_1, f_2)."""
        th, psi = s.theta, s.psi
        if abs(psi) < 1e-12:
            f = s.Y0*(k/s.k0)**th*l**(1-th)
            return f, th*f/k, (1-th)*f/l
        a = th*(k/s.k0)**psi; b = (1-th)*l**psi; B = a+b
        f = s.Y0*B**(1/psi)
        return f, f*a/(B*k), f*b/(B*l)

    def _lnf2_and_slope(s, k, y):
        """ln f_2(k, e^y) and its derivative in y."""
        th, psi = s.theta, s.psi
        l = np.exp(y)
        if abs(psi) < 1e-12:
            return np.log((1-th)*s.Y0)+th*np.log(k/s.k0)-th*y, -th+0*y
        a = th*(k/s.k0)**psi; b = (1-th)*l**psi; B = a+b
        lnf2 = np.log(s.Y0)+(1/psi)*np.log(B)+np.log(b)-np.log(B)-y
        return lnf2, -(1-psi)*a/B

    def l_of_km(s, k, m):
        """Hours given k and workers' marginal utility m: chi l^(1/eta) = f_2(k, l) m (safeguarded Newton in ln l)."""
        k, m = np.broadcast_arrays(np.asarray(k, float), np.asarray(m, float))
        if s.eta == 0: return np.ones_like(k)
        y = np.zeros_like(k)
        for _ in range(60):
            lnf2, sl = s._lnf2_and_slope(k, y)
            F = np.log(s.chi)+y/s.eta-lnf2-np.log(m)
            dF = 1/s.eta-sl
            st = np.clip(F/dF, -2, 2); y = y-st
            if np.all(np.abs(st) < 1e-15): break
        return np.exp(y)

    def hours(s, k, rb):
        """Hours from chi l^(1/eta) = f_2 v'(cL), cL = f(k,l) - rb k (bisection in ln l, then Newton polish).
        Where no l gives cL > 0 (possible with s < 1, output bounded in l), returns nan."""
        k, rb = np.broadcast_arrays(np.asarray(k, float), np.asarray(rb, float))
        if s.eta == 0: return np.ones_like(k)
        th, psi = s.theta, s.psi
        with np.errstate(all='ignore'):
            if abs(psi) < 1e-12:
                ylo = np.where(rb > 0, np.log(np.maximum(rb*k, 1e-300)/(s.Y0*(k/s.k0)**th))/(1-th), -30.0)
            else:
                a = th*(k/s.k0)**psi
                Bt = (np.maximum(rb*k, 1e-300)/s.Y0)**psi
                bb = Bt-a          # need (1-th) l^psi = bb at cL = 0
                ylo = np.where(rb > 0, np.log(np.maximum(bb, 1e-300)/(1-th))/psi, -30.0)
                feas = (rb <= 0) | (bb > 0) if psi > 0 else (rb <= 0) | (bb > 0)
                # psi < 0: cL > 0 possible iff rb k < f(k, inf) = Y0 a^(1/psi); i.e. Bt > a, bb > 0
                ylo = np.where(feas, ylo, np.nan)
        ylo = np.where(np.isfinite(ylo), np.maximum(ylo, -30.0), np.nan)
        lo = ylo+1e-13; hi = np.maximum(np.nan_to_num(ylo, nan=0.0), 0.0)+12.0
        def F(y):
            f, _, _ = s.prod(k, np.exp(y)); cL = f-rb*k
            lnf2, _ = s._lnf2_and_slope(k, y)
            with np.errstate(all='ignore'):
                return np.log(s.chi)+y/s.eta-lnf2+s.omega*np.log(np.maximum(cL, 1e-300))
        a_, b_ = lo, hi
        for _ in range(64):
            mid = 0.5*(a_+b_); fm = F(mid)
            a_ = np.where(fm < 0, mid, a_); b_ = np.where(fm < 0, b_, mid)
        return np.exp(0.5*(a_+b_))

    def flow_workers(s, k, rb):
        k, rb = np.broadcast_arrays(np.asarray(k, float), np.asarray(rb, float))
        # hours depend on (k, rb) only; in the XY grid k is constant along axis 1, so solve once per row
        if s.eta > 0 and k.ndim == 3 and k.shape[1] > 1 and np.all(k == k[:, :1, :]):
            V, cL, l, f1 = s.flow_workers(k[:, :1, :], rb[:, :1, :])
            sh = k.shape
            return (np.broadcast_to(V, sh), np.broadcast_to(cL, sh), np.broadcast_to(l, sh), np.broadcast_to(f1, sh))
        l = s.hours(k, rb)
        f, f1, _ = s.prod(k, l)
        cL = f-rb*k
        cL = np.where(np.isfinite(cL), cL, -1.0)
        V = s.v(cL)
        if s.eta > 0: V = V-s.chi*np.where(np.isfinite(l), l, 1.0)**(1+1/s.eta)/(1+1/s.eta)
        return V, cL, l, f1

    # ---------------- canonical system
    def aux(s, k, c, lam, mu):
        m = lam+mu*s.sfun(c)/k
        cL = m**(-1/s.omega)
        l = s.l_of_km(k, m)
        f, f1, _ = s.prod(k, l)
        rb = (f-cL)/k
        return m, cL, l, f, rb, f1


def closed_form(th, om, sig, s, eta, eps=0.0, R=1.0):
    """Closed forms at x* (derived for this note from the paper's (det) and (K), example (i), normalized CES):
       S_s = 1/eta + omega + theta/s,  F_r = theta omega/(s S_s),  k F_k/rho = -(1-theta)(1/eta+omega)/(s S_s),
       mk/Delta = cL* S_s/(omega(1/eta+theta/s)),  P_s = (1-theta)/(theta omega (1/eta+theta/s)),
       Dhat = det J/rho^4 = P_s (1-theta)(1/eta+omega)(1-sigma)/(s sigma^2),
       Khat = K/rho^2 = P_s S_s [k F_k/rho - (1/sigma)(1+(sigma-2)F_r+eps(R-1)/(sigma-1))].
    Written with eta multiplied through so that eta = 0 (fixed hours) is the limit."""
    G = (1-th)/(th*om*(1+eta*th/s))                       # = P_s/eta
    PS = (1-th)*(1+eta*(om+th/s))/(th*om*(1+eta*th/s))  # = P_s S_s
    Fr = th*om*eta/(s*(1+eta*(om+th/s)))
    kFk = -(1-th)*(1+eta*om)/(s*(1+eta*(om+th/s)))
    D = G*(1-th)*(1+eta*om)*(1-sig)/(s*sig**2)
    K0 = PS*(kFk-(1+(sig-2)*Fr)/sig)
    K = K0+PS*eps*(R-1)/(sig*(1-sig))
    out = dict(Fr=Fr, kFk_rho=kFk, Dhat=D, Khat=K, Khat0=K0, PS=PS)
    if D > 0:
        KH = -1+np.sqrt(1+4*D)
        out['KH'] = KH
        out['RH'] = (1+sig*(1-sig)*(KH-K0)/(eps*PS)) if eps != 0 else None
        out['unstable'] = bool(K > KH)
    return out


def num_jac(E, h=1e-6):
    x = E.xs; J = np.zeros((4, 4))
    for j in range(4):
        d = np.zeros(4); d[j] = h*abs(x[j])
        J[:, j] = (-E.G(x+2*d)+8*E.G(x+d)-8*E.G(x-d)+E.G(x-2*d))/(12*d[j])
    return J


def KD_of_J(J, rho):
    """K = sum of principal 2x2 minors - rho^2; det J."""
    M2 = 0.0
    for i in range(4):
        for j in range(i+1, 4):
            M2 += J[i, i]*J[j, j]-J[i, j]*J[j, i]
    return (M2-rho**2)/rho**2, np.linalg.det(J)/rho**4


if __name__ == '__main__':
    # check: s = 1 reproduces econ.Econ (Cobb-Douglas) exactly; residual at x*; closed form vs numerical Jacobian
    for kind, sig, om, eta, R in [('iso', 0.25, 4.0, 0.0, 0.9), ('iso', 0.25, 4.0, 0.5, 0.9), ('exp', 0.5, 1.0, 0.0, 1.9107),
                                  ('exp', 0.5, 1.0, 0.5, 1.9107)]:
        E0 = Econ(kind, omega=om, sig=sig, R=R, eta=eta); E1 = CES(kind, 1.0, omega=om, sig=sig, R=R, eta=eta)
        k = E0.ks*np.array([0.7, 1.0, 1.3]); rb = E0.rho*np.array([0.5, 1.0, 1.4])
        print(kind, sig, om, eta, 'flow diff', np.abs(E0.flow_workers(k, rb)[0]-E1.flow_workers(k, rb)[0]).max(),
              'G diff', np.abs(E0.G(E0.xs*1.01)-E1.G(E1.xs*1.01)).max())
    for s_ in (0.25, 0.5, 1.0, 2.0):
        for kind, sig, om, eta, R in [('iso', 0.5, 1.0, 0.0, 1.2), ('iso', 0.25, 4.0, 2.0, 0.9), ('exp', 0.5, 1.0, 1.0, 1.5)]:
            E = CES(kind, s_, omega=om, sig=sig, R=R, eta=eta)
            J = num_jac(E); K, D = KD_of_J(J, E.rho)
            cf = closed_form(E.theta, om, sig, s_, eta, E.eps, R)
            print(f's={s_} {kind} sig={sig} om={om} eta={eta} R={R}: resid {np.abs(E.G(E.xs)/E.xs).max():.1e} '
                  f'K {K:.6f} cf {cf["Khat"]:.6f}  D {D:.6f} cf {cf["Dhat"]:.6f}')
