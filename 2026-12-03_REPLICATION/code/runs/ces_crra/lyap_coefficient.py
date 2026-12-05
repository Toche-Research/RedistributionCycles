"""First Lyapunov coefficient of the Hopf point (Kuznetsov, Elements of Applied Bifurcation Theory, eq. (3.20)/(5.39)
for n dimensions):  l1 = Re[ <p,C(q,q,qb)> - 2<p,B(q,A^-1 B(q,qb))> + <p,B(qb,(2iw-A)^-1 B(q,q))> ] / (2w),
in scaled coordinates y = x/x*, time in units 1/rho. B, C by finite differences with polarization.
l1 > 0: subcritical (orbits on the side where the pair is stable); l1 < 0: supercritical."""
import numpy as np


def scaled(E):
    xs = E.xs.copy()
    return lambda y: E.G(xs*y)/(xs*E.rho)


def Dn(F, h=2e-3):
    y0 = np.ones(4)
    def d2(u):   # D2F[u,u]
        return (F(y0+h*u)-2*F(y0)+F(y0-h*u))/h**2
    def d3(u):   # D3F[u,u,u]
        return (F(y0+2*h*u)-2*F(y0+h*u)+2*F(y0-h*u)-F(y0-2*h*u))/(2*h**3)
    def B(u, v):   # symmetric bilinear, real u,v
        return 0.25*(d2(u+v)-d2(u-v))
    def C(u, v, w):  # symmetric trilinear by polarization
        s = 0
        for a in (1, -1):
            for b in (1, -1):
                s += a*b*d3(u+a*v+b*w)
        return s/24.0
    def Bc(u, v):
        return (B(u.real, v.real)-B(u.imag, v.imag))+1j*(B(u.real, v.imag)+B(u.imag, v.real))
    def Cc(u, v, w):
        out = 0
        for (pu, cu) in ((u.real, 1), (u.imag, 1j)):
            for (pv, cv) in ((v.real, 1), (v.imag, 1j)):
                for (pw, cw) in ((w.real, 1), (w.imag, 1j)):
                    out = out+cu*cv*cw*C(pu, pv, pw)
        return out
    return Bc, Cc


def jacobian(F, h=1e-6):
    J = np.zeros((4, 4)); y0 = np.ones(4)
    for j in range(4):
        d = np.zeros(4); d[j] = h; J[:, j] = (F(y0+d)-F(y0-d))/(2*h)
    return J


def l1(E, h=2e-3):
    F = scaled(E); A = jacobian(F)
    w, V = np.linalg.eig(A); i = np.argmin(np.abs(w.real)); om = abs(w[i].imag)
    if w[i].imag < 0: i = [j for j in range(4) if abs(w[j]-np.conj(w[i])) < 1e-9][0]
    q = V[:, i]/np.linalg.norm(V[:, i])
    wl, U = np.linalg.eig(A.T); j = np.argmin(np.abs(wl+1j*om))
    p = U[:, j]; p = p/np.conj(np.vdot(p, q))     # <p,q> = conj(p).q = 1
    Bc, Cc = Dn(F, h)
    qb = np.conj(q)
    t1 = np.vdot(p, Cc(q, q, qb))
    t2 = -2*np.vdot(p, Bc(q, np.linalg.solve(A, Bc(q, qb))))
    t3 = np.vdot(p, Bc(qb, np.linalg.solve(2j*om*np.eye(4)-A, Bc(q, q))))
    return float(np.real(t1+t2+t3)/(2*om)), w[i].real, om


def hopf_R(make, lo, hi):
    """R at which the near-imaginary pair crosses (bisection on the real part of the slower pair)."""
    from scipy.optimize import brentq
    def g(R):
        E = make(R); F = scaled(E); w = np.linalg.eigvals(jacobian(F))
        return np.sort(w.real)[0]
    return brentq(g, lo, hi, xtol=1e-12)
