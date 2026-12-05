"""Value function of the government's problem with the initial state given, in primal coordinates (Z, Y):

   A = u'(c) k  (capitalists' wealth in utils),   Z = ln(A/A*),   Y as in econ.py (a monotone transform of c),
   ln(k/k*) = Z - L(Y),  L(Y) = ln(u'(c)/u'(c*)),
   dZ/dt = rho - c/k            (no control: the capitalists' budget combined with their Euler equation)
   dY/dt = kappa (rb - rho)     (the Euler equation; rb is the control)

The control moves the state vertically only; a confiscation (rb -> -infinity) is a vertical move at constant A.
The capitalists' transversality condition lim e^(-rho t) A = 0 holds on every path that stays in a bounded set of Z.

HJB:  rho V = max_rb { V_L(k, rb) + pi u(c) + V_Z (rho - c/k) + V_Y kappa (rb - rho) }.

Scheme 'fd': implicit upwind finite differences with Howard policy iteration (Achdou, Han, Lasry, Lions, Moll).
Scheme 'sl': semi-Lagrangian (control held over a step dt, characteristic by RK4, bilinear interpolation), policy
iteration. The two are independent discretizations of the same equation.

Capitalists' consumption in the 'exp' case (cmode). 'hard': c >= 0 imposed by the government as a state constraint
with the Euler equation holding throughout (so rb >= rho whenever c = 0; the floor of the independent implementation). 'kkt':
capitalists' own constraint c >= 0, so Y is their marginal utility in consumption units (u'(c_v) = p, the shadow
value of wealth), c = max(c_v, 0), and the Euler equation holds for c_v (at c = 0 the government may set any rb and
capitalists save all their income). 'free': no constraint, negative c allowed (the paper's problem taken literally).
In the 'kkt' and 'free' modes the bottom edge Ymin (c_v = Ymin c*) is a constraint like c >= 0 in 'hard' mode: no
control may push Y below it. It restricts the problem (a lower bound on capitalists' shadow value of wealth in 'kkt',
on c in 'free'); its effect is measured by moving Ymin. (A reflecting edge here would be wrong in the ZY coordinates:
freezing Y while Z moves would let capital grow while the tax confiscates it.)

Coordinates. 'ZY' as above (used for 'exp'); 'XY' uses X = ln(k/k*) in place of Z, with dX/dt = rb - c/k (used for
'sub', where c -> cbar sends Z to infinity, and for 'iso'). Both are reported where both apply.

Edges. Y = 0 in the 'exp' case is the true constraint c >= 0 (no control may push c below zero). In the 'sub' case the
lower edge Ymin = ln(1e-6) stands for c -> cbar and is reflecting in Y (c is held there, k moves as dX/dt = rb - c/k).
An edge in the first coordinate is either absorbing at the value -1e3 ('absorb': the region beyond is treated as
infeasible) or reflecting ('reflect'). Defaults: 'ZY': both edges absorbing (Zmin: k -> 0 or a reflecting edge would let capitalists consume more than rho k
'for free'), Zmax absorbing (beyond Z = 0.19 in the 'exp'
case no feasible plan exists: c/k < rho on the whole vertical line, so Z rises for ever until hours or c >= 0 fail);
'XY': k = 0.05 k* absorbing (k -> 0 starves workers), k = 4 k* reflecting (capital is destroyed, a loss). The top edge
in Y is reflecting. A reflecting edge relaxes the problem only if the optimal path reaches it, which is
checked for every run.

The plan's value from k0 is W(k0) = max_c V(k0, c): c(0) is chosen by capitalists and so is free to the government.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, time
from econ import Econ


def default_controls():
    r = np.r_[np.linspace(-40, -10, 16), np.linspace(-9, -3, 13), np.linspace(-2.75, -0.5, 10),
              np.linspace(-0.4, 0.5, 19), np.linspace(0.5, 1.5, 101), np.linspace(1.5, 3.0, 31),
              np.linspace(3.25, 6, 12), np.linspace(7, 12, 6), 1.0]
    return np.unique(np.round(r, 10))


def Lfun(E, Y):
    if E.kind == 'exp': return -E.sig*(Y-1)
    if E.kind == 'iso': return -E.sig*Y
    return -E.sig0*(Y-np.log(1-E.share))


class Solver:
    def __init__(s, E, scheme='fd', nZ=151, nY=151, Zr=None, Yr=None, dt=0.5, RB=None, rbmin=None, coord=None,
                 zlo=None, zhi=None, cmode='hard', verbose=True):
        s.E, s.scheme, s.dt, s.verbose = E, scheme, dt, verbose
        s.cmode = cmode if E.kind == 'exp' else 'na'
        s.coord = coord or ('ZY' if E.kind == 'exp' else 'XY')
        s.zlo = zlo or 'absorb'
        s.zhi = zhi or ('absorb' if s.coord == 'ZY' else 'reflect')
        if Yr is None:
            Yr = {'exp': (0.0 if s.cmode == 'hard' else -2.0, 2.5), 'iso': (np.log(0.2), np.log(3.0)), 'sub': (np.log(1e-6), np.log(2.5))}[E.kind]
        if Zr is None:
            Zr = (-3.0, 1.0) if s.coord == 'ZY' else (np.log(0.05), np.log(4.0))
        s.Z = np.linspace(*Zr, nZ); s.Y = np.linspace(*Yr, nY); s.nZ, s.nY = nZ, nY
        s.hZ, s.hY = s.Z[1]-s.Z[0], s.Y[1]-s.Y[0]
        RB = default_controls() if RB is None else np.asarray(RB)
        s.RB = RB*E.rho
        if rbmin is not None: s.RB = s.RB[s.RB >= rbmin-1e-15]
        s.nQ = s.RB.size
        t0 = time.time(); s._build()
        if verbose: print(f'  {scheme} grid {nZ}x{nY}, {s.nQ} controls: built in {time.time()-t0:.1f}s', flush=True)

    def cact(s, Y):
        c = s.E.c_of_Y(Y)
        return np.maximum(c, 0.0) if s.cmode == 'kkt' else c

    def kc(s, Z, Y):
        E = s.E
        if s.coord == 'XY': return E.ks*np.exp(Z+0*Y), s.cact(Y)
        return E.ks*np.exp(Z-Lfun(E, Y)), s.cact(Y)

    def _build(s):
        E = s.E
        k, c = s.kc(s.Z[:, None], s.Y[None, :])                       # (nZ,nY), c = actual consumption
        s.k, s.c = k, c
        Vw, cL, l, f1 = E.flow_workers(k[..., None], s.RB[None, None, :])
        s.flowR = Vw+E.pi*E.u(c)[..., None]                            # (nZ,nY,nQ)
        if s.coord == 'ZY': s.bZ = (E.rho-c/k)[..., None]+0*s.flowR   # (nZ,nY,nQ)
        else: s.bZ = s.RB[None, None, :]-(c/k)[..., None]
        s.bYq = E.kappa*(s.RB-E.rho)                                   # (nQ,)
        ok = np.isfinite(s.flowR)
        if s.E.kind == 'exp':   # bottom edge: c >= 0 ('hard'), or c_v >= Ymin c* ('kkt', 'free'); no control may cross it
            ok[:, 0, :] &= (s.bYq >= -1e-15)[None, :]
        s.ok = ok
        if s.scheme == 'sl': s._build_sl()

    # ------------------------------------------------------------------ finite differences
    def _fd_improve(s, V):
        hZ, hY = s.hZ, s.hY
        DZf = np.zeros_like(V); DZb = np.zeros_like(V); DYf = np.zeros_like(V); DYb = np.zeros_like(V)
        DZf[:-1] = (V[1:]-V[:-1])/hZ; DZb[1:] = DZf[:-1]
        DYf[:, :-1] = (V[:, 1:]-V[:, :-1])/hY; DYb[:, 1:] = DYf[:, :-1]
        bY = s.bYq[None, None, :]
        bYp = np.maximum(bY, 0)+0*s.flowR; bYm = np.minimum(bY, 0)+0*s.flowR
        bYp[:, -1, :] = 0                                   # top edge reflecting
        if s.E.kind != 'exp': bYm[:, 0, :] = 0              # bottom edge reflecting ('iso', 'sub')
        bZp = np.maximum(s.bZ, 0); bZm = np.minimum(s.bZ, 0)
        if s.zlo == 'reflect': bZm[0] = 0
        if s.zhi == 'reflect': bZp[-1] = 0
        DZfa = DZf.copy(); DZba = DZb.copy()
        if s.zhi == 'absorb': DZfa[-1] = (-1e3-V[-1])/hZ
        if s.zlo == 'absorb': DZba[0] = (V[0]+1e3)/hZ
        Hq = s.flowR+bYp*DYf[..., None]+bYm*DYb[..., None]+bZp*DZfa[..., None]+bZm*DZba[..., None]
        Hq = np.where(s.ok, Hq, -np.inf)
        q = np.argmax(Hq, axis=2)
        return q

    def _fd_matrix(s, q):
        nZ, nY = s.nZ, s.nY; N = nZ*nY; E = s.E
        sel = lambda A: np.take_along_axis(A, q[..., None], 2)[..., 0]
        r = sel(s.flowR); ok = sel(s.ok)
        bY = s.bYq[q]; bZ = sel(s.bZ)
        I, J = np.meshgrid(np.arange(nZ), np.arange(nY), indexing='ij'); idx = I*nY+J
        zp = np.maximum(bZ, 0)/s.hZ; zm = -np.minimum(bZ, 0)/s.hZ
        yp = np.maximum(bY, 0)/s.hY; ym = -np.minimum(bY, 0)/s.hY
        yp[:, -1] = 0
        if s.E.kind != 'exp': ym[:, 0] = 0
        # an absorbing edge: a node whose drift leaves the grid there gets the value -1e3 (infeasible)
        absorb = np.zeros((nZ, nY), bool)
        if s.zhi == 'absorb': absorb[-1] = zp[-1] > 0
        if s.zlo == 'absorb': absorb[0] |= zm[0] > 0
        zp[-1] = 0; zm[0] = 0
        rows, cols, vals = [idx.ravel()], [idx.ravel()], [-(zp+zm+yp+ym).ravel()]
        for coef, di, dj in [(zp, 1, 0), (zm, -1, 0), (yp, 0, 1), (ym, 0, -1)]:
            m = coef != 0
            rows.append(idx[m]); cols.append((idx+di*nY+dj)[m]); vals.append(coef[m])
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        bad = ((~ok) | absorb).ravel()
        BIG = 1e3
        rhs = np.where(bad, -BIG*E.rho, r.ravel())
        A = sp.diags((~bad).astype(float))@A
        return (E.rho*sp.eye(N)-A).tocsc(), rhs

    # ------------------------------------------------------------------ semi-Lagrangian
    def _build_sl(s):
        E, dt = s.E, s.dt
        s.beta = np.exp(-E.rho*dt)
        Z0 = s.Z[:, None, None]+0*s.Y[None, :, None]+0*s.RB[None, None, :]
        Y0 = s.Y[None, :, None]+0*Z0
        dY = (s.bYq*dt)[None, None, :]
        n = 4; h = dt/n; Z = Z0.copy()
        rbZ = (s.RB[None, None, :]+0*Z0) if s.coord == 'XY' else E.rho
        def fZ(t, Z):
            Yt = Y0+dY*t/dt
            k, c = s.kc(Z, Yt)
            return rbZ-c/k
        with np.errstate(all='ignore'):
            for i in range(n):
                t = i*h
                a = fZ(t, Z); b = fZ(t+h/2, Z+h/2*a); c = fZ(t+h/2, Z+h/2*b); d = fZ(t+h, Z+h*c)
                Z = Z+h/6*(a+2*b+2*c+d)
        Ye = Y0+dY
        ok = s.ok & np.isfinite(Z)
        if E.kind == 'exp': ok &= Ye >= s.Y[0]-1e-12
        s.absorb_sl = np.zeros(Z.shape, bool)
        if s.zhi == 'absorb': s.absorb_sl |= Z > s.Z[-1]
        if s.zlo == 'absorb': s.absorb_sl |= Z < s.Z[0]
        Zc = np.clip(Z, s.Z[0], s.Z[-1]); Yc = np.clip(Ye, s.Y[0], s.Y[-1])
        fz = (Zc-s.Z[0])/s.hZ; fy = (Yc-s.Y[0])/s.hY
        s.i0 = np.minimum(np.floor(fz).astype(np.int32), s.nZ-2); s.j0 = np.minimum(np.floor(fy).astype(np.int32), s.nY-2)
        s.wz = fz-s.i0; s.wy = fy-s.j0
        s.ok = ok

    def _interp_all(s, V):
        i0, j0, wz, wy = s.i0, s.j0, s.wz, s.wy
        return (1-wz)*(1-wy)*V[i0, j0]+wz*(1-wy)*V[i0+1, j0]+(1-wz)*wy*V[i0, j0+1]+wz*wy*V[i0+1, j0+1]

    def _sl_improve(s, V):
        Q = (1-s.beta)/s.E.rho*s.flowR+s.beta*np.where(s.absorb_sl, -1e3, s._interp_all(V))
        Q = np.where(s.ok, Q, -np.inf)
        return np.argmax(Q, axis=2)

    def _sl_matrix(s, q):
        nZ, nY = s.nZ, s.nY; N = nZ*nY; E = s.E
        sel = lambda A: np.take_along_axis(A, q[..., None], 2)[..., 0]
        i0, j0, wz, wy, ok, ab = sel(s.i0), sel(s.j0), sel(s.wz), sel(s.wy), sel(s.ok), sel(s.absorb_sl)
        r = (1-s.beta)/E.rho*sel(s.flowR)
        I, J = np.meshgrid(np.arange(nZ), np.arange(nY), indexing='ij'); rows = (I*nY+J).ravel()
        idx = lambda a, b: (a*nY+b).ravel()
        cols = np.r_[idx(i0, j0), idx(i0+1, j0), idx(i0, j0+1), idx(i0+1, j0+1)]
        w = np.r_[((1-wz)*(1-wy)).ravel(), (wz*(1-wy)).ravel(), ((1-wz)*wy).ravel(), (wz*wy).ravel()]
        P = sp.csr_matrix((w, (np.tile(rows, 4), cols)), shape=(N, N))
        bad = (~ok).ravel(); abf = ab.ravel() & ~bad
        rhs = np.where(bad, -1e3*(1-s.beta), r.ravel()+np.where(abf, -1e3*s.beta, 0.0))
        P = sp.diags((~(bad | abf)).astype(float))@P+sp.diags(bad.astype(float))
        return (sp.eye(N)-s.beta*P).tocsc(), rhs

    # ------------------------------------------------------------------ policy iteration
    def solve_ms(s, nmin=81):
        """Solve on a grid of half the size first (recursively) and start policy iteration from its value."""
        if s.nZ <= nmin: return s.solve()
        kw = dict(Zr=(s.Z[0], s.Z[-1]), Yr=(s.Y[0], s.Y[-1]), dt=s.dt, coord=s.coord, zlo=s.zlo, zhi=s.zhi,
                  cmode=s.cmode if s.cmode != 'na' else 'hard', verbose=False)
        C = Solver(s.E, s.scheme, (s.nZ-1)//2+1, (s.nY-1)//2+1, RB=s.RB/s.E.rho, **kw)
        C.solve_ms(nmin)
        ZZ, YY = np.meshgrid(s.Z, s.Y, indexing='ij')
        V0 = C.Vat(ZZ, YY)
        if s.verbose: print(f'  warm start from {C.nZ}x{C.nY} ({C.iters} iterations there)', flush=True)
        return s.solve(V0=np.where(np.isfinite(V0), V0, -1e3))

    def solve(s, maxit=150, tol=1e-10, V0=None):
        E = s.E
        V = np.full((s.nZ, s.nY), E.rest()[0]+E.pi*E.rest()[1]) if V0 is None else V0
        t0 = time.time(); qold = None
        imp = s._fd_improve if s.scheme == 'fd' else s._sl_improve
        mat = s._fd_matrix if s.scheme == 'fd' else s._sl_matrix
        for it in range(maxit):
            q = imp(V)
            M, rhs = mat(q)
            Vn = spla.spsolve(M, rhs).reshape(s.nZ, s.nY)
            dV = np.abs(Vn-V).max(); nchg = -1 if qold is None else int((q != qold).sum())
            V, qold = Vn, q
            if s.verbose and (it < 2 or it % 10 == 0 or dV < tol or nchg == 0):
                print(f'    PI {it}: max|dV| {dV:.2e}, policy changes {nchg}', flush=True)
            if dV < tol or nchg == 0: break
        s.V, s.q = V, q
        s.iters = it+1; s.final_dV = float(dV)
        if s.verbose: print(f'  solved in {time.time()-t0:.1f}s, {it+1} policy iterations', flush=True)
        return V

    # ------------------------------------------------------------------ use of the solution
    def Vat(s, Z, Y):
        Z = np.asarray(Z, float); Y = np.asarray(Y, float)
        fz = np.clip((Z-s.Z[0])/s.hZ, 0, s.nZ-1-1e-12); fy = np.clip((Y-s.Y[0])/s.hY, 0, s.nY-1-1e-12)
        i0 = np.floor(fz).astype(int); j0 = np.floor(fy).astype(int); wz = fz-i0; wy = fy-j0
        V = s.V
        out = (1-wz)*(1-wy)*V[i0, j0]+wz*(1-wy)*V[i0+1, j0]+(1-wz)*wy*V[i0, j0+1]+wz*wy*V[i0+1, j0+1]
        inside = (Z >= s.Z[0]-1e-12) & (Z <= s.Z[-1]+1e-12)
        return np.where(inside, out, -np.inf)

    def ZY_of_kc(s, k, c):
        Y = s.E.Y_of_c(c)
        if s.coord == 'XY': return np.log(k/s.E.ks)+0*Y, Y
        return np.log(k/s.E.ks)+Lfun(s.E, Y), Y

    def best_c0(s, k0rel=1.0, n=6001):
        Ys = np.linspace(s.Y[0], s.Y[-1], n)
        Zs = np.log(k0rel)+(Lfun(s.E, Ys) if s.coord == 'ZY' else 0*Ys)
        W = s.Vat(Zs, Ys); j = int(np.argmax(W))
        return Zs[j], Ys[j], W[j]

    def V_kc(s, k, c):
        Z, Y = s.ZY_of_kc(k, c); return s.Vat(Z, Y)

    def step(s, Z, Y, dt):
        """One step of the closed-loop path: control chosen by one-step look-ahead on the computed V."""
        E = s.E; rb = s.RB; beta = np.exp(-E.rho*dt)
        n = 4; h = dt/n; Zs = np.full(rb.shape, Z, float); dY = E.kappa*(rb-E.rho)*dt
        rbZ = rb if s.coord == 'XY' else E.rho
        def fZ(t, z):
            k, c = s.kc(z, Y+dY*t/dt); return rbZ-c/k
        with np.errstate(all='ignore'):
            for i in range(n):
                t = i*h
                a = fZ(t, Zs); b = fZ(t+h/2, Zs+h/2*a); c = fZ(t+h/2, Zs+h/2*b); d = fZ(t+h, Zs+h*c)
                Zs = Zs+h/6*(a+2*b+2*c+d)
        Ye = Y+dY
        k, c = s.kc(Z, Y)
        Vw = E.flow_workers(np.full(rb.shape, k), rb)[0]
        R = Vw+E.pi*E.u(c)
        ok = np.isfinite(R) & np.isfinite(Zs)
        if E.kind == 'exp': ok &= Ye >= s.Y[0]-1e-12
        Ye = np.clip(Ye, s.Y[0], s.Y[-1]); Zs = np.clip(Zs, s.Z[0]-1, s.Z[-1]+1)
        Q = np.where(ok, (1-beta)/E.rho*R+beta*s.Vat(Zs, Ye), -np.inf)
        q = int(np.argmax(Q))
        return rb[q], Zs[q], Ye[q]

    def simulate(s, Z0, Y0, T=600.0, dt=0.25):
        E = s.E; n = int(round(T/dt)); beta = np.exp(-E.rho*dt); a = (1-beta)/E.rho
        out = dict(t=[], k=[], c=[], rb=[], tau=[], l=[], cL=[], Z=[], Y=[])
        Z, Y = Z0, Y0; W = WL = WK = 0.0; disc = 1.0
        for i in range(n):
            rb, Zn, Yn = s.step(Z, Y, dt)
            k, c = s.kc(Z, Y)
            Vw, cL, l, f1 = E.flow_workers(np.array([k]), np.array([rb]))
            for key, val in (('t', i*dt), ('k', k), ('c', c), ('rb', rb), ('tau', 1-rb/f1[0]), ('l', l[0]), ('cL', cL[0]), ('Z', Z), ('Y', Y)):
                out[key].append(val)
            W += disc*a*(Vw[0]+E.pi*E.u(c)); WL += disc*a*Vw[0]; WK += disc*a*E.u(c)
            disc *= beta; Z, Y = Zn, Yn
        for key in list(out): out[key] = np.array(out[key])
        out.update(W=W, WL=WL, WK=WK, V0=float(s.Vat(Z0, Y0)))
        return out
