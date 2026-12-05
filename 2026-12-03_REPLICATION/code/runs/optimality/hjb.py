"""Value function of the government's problem with the initial state (k, c) given, on a grid, by a semi-Lagrangian
(Falcone) scheme with policy iteration:

  V(x) = max_{rb in U(x)}  (1-beta)/rho * [V_L(k, rb) + pi u(c)]  +  beta * V(x + flow over Delta),   beta = exp(-rho Delta)

State x = (X, Y), X = ln(k/k*), Y as in econ.py; control rb (net return), held constant over a step of length Delta.
dY/dt = kappa (rb - rho) exactly; X follows dX/dt = rb - c(Y(t))/k by RK4 with 4 substeps. Bilinear interpolation.

Constraints. An end point that leaves the grid through an artificial edge is projected back onto the grid (checked a
posteriori: the optimal paths stay away from those edges). In the 'exp' case Y >= 0 (c >= 0) is a true state
constraint: a control that takes c below zero is not admissible. The control set is the grid RB (in units of rho), optionally cut to rb >= rbmin
(rbmin = 0 is a tax of at most 100 per cent).

The plan's value from k0 is  W(k0) = max_c V(k0, c)  (c(0) is chosen by capitalists, hence free to the government).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, time
from econ import Econ


def default_controls():
    r = np.r_[np.linspace(-40, -10, 16), np.linspace(-9, -3, 13), np.linspace(-2.75, -0.5, 10),
              np.linspace(-0.4, 0.5, 19), np.linspace(0.5, 1.5, 101), np.linspace(1.5, 3.0, 31),
              np.linspace(3.25, 6, 12), np.linspace(7, 12, 6), 1.0]
    return np.unique(np.round(r, 10))


class HJB:
    def __init__(s, E, nX=121, nY=121, Xr=(np.log(0.1), np.log(4.0)), Yr=None, dt=0.5, RB=None, rbmin=None,
                 clampY=None, verbose=True):
        s.E, s.dt, s.verbose = E, dt, verbose
        if Yr is None:
            Yr = {'exp': (0.0, 3.0), 'iso': (np.log(0.2), np.log(3.0)), 'sub': (np.log(1e-5), np.log(2.5))}[E.kind]
        s.clampY = (E.kind == 'sub') if clampY is None else clampY
        s.X = np.linspace(*Xr, nX); s.Y = np.linspace(*Yr, nY); s.nX, s.nY = nX, nY
        s.hX, s.hY = s.X[1]-s.X[0], s.Y[1]-s.Y[0]
        RB = default_controls() if RB is None else np.asarray(RB)
        s.RB = RB*E.rho
        if rbmin is not None: s.RB = s.RB[s.RB >= rbmin-1e-15]
        s.nQ = s.RB.size
        s.beta = np.exp(-E.rho*dt)
        t0 = time.time()
        s._build()
        if verbose: print(f'  grid {nX}x{nY}, {s.nQ} controls, dt {dt}: built in {time.time()-t0:.1f}s', flush=True)

    def _build(s):
        E, dt = s.E, s.dt
        k = E.ks*np.exp(s.X)                                     # (nX,)
        Vw, cL, l, f1 = E.flow_workers(k[:, None], s.RB[None, :])  # (nX,nQ)
        s.Vw = Vw
        uc = E.u(E.c_of_Y(s.Y))                                  # (nY,)
        s.flowR = Vw[:, None, :]+E.pi*uc[None, :, None]           # (nX,nY,nQ)
        # characteristics
        X0 = s.X[:, None, None]+0*s.Y[None, :, None]+0*s.RB[None, None, :]
        Y0 = s.Y[None, :, None]+0*X0
        rb = s.RB[None, None, :]+0*X0
        n = 4; h = dt/n; X = X0.copy()
        def Yt(t): return Y0+E.kappa*(rb-E.rho)*t
        def fX(t, X):
            with np.errstate(all='ignore'):
                return rb-E.c_of_Y(Yt(t))/(E.ks*np.exp(X))
        for i in range(n):
            t = i*h
            a = fX(t, X); b = fX(t+h/2, X+h/2*a); c = fX(t+h/2, X+h/2*b); d = fX(t+h, X+h*c)
            X = X+h/6*(a+2*b+2*c+d)
        Yend = Yt(dt)
        if s.clampY: Yend = np.maximum(Yend, s.Y[0])
        tol = 1e-12
        # artificial edges (k bounds, upper bound on c, lower bound on Y for 'iso'/'sub'): end points are projected
        # back onto the grid. True constraint: c >= 0 in the 'exp' case.
        ok = np.isfinite(s.flowR) & np.isfinite(X)
        if E.kind == 'exp':   # c must stay >= 0 along the step (c linear in t, so the end point suffices)
            ok &= (Yend >= -tol)
        s.ok = ok
        Xc = np.clip(X, s.X[0], s.X[-1]); Yc = np.clip(Yend, s.Y[0], s.Y[-1])
        fx = (Xc-s.X[0])/s.hX; fy = (Yc-s.Y[0])/s.hY
        i0 = np.minimum(np.floor(fx).astype(np.int32), s.nX-2); j0 = np.minimum(np.floor(fy).astype(np.int32), s.nY-2)
        s.i0, s.j0 = i0, j0
        s.wx = (fx-i0).astype(np.float64); s.wy = (fy-j0).astype(np.float64)
        s.Xend, s.Yend = X, Yend

    def interp_all(s, V):
        i0, j0, wx, wy = s.i0, s.j0, s.wx, s.wy
        return ((1-wx)*(1-wy)*V[i0, j0]+wx*(1-wy)*V[i0+1, j0]+(1-wx)*wy*V[i0, j0+1]+wx*wy*V[i0+1, j0+1])

    def improve(s, V):
        Q = (1-s.beta)/s.E.rho*s.flowR+s.beta*s.interp_all(V)
        Q = np.where(s.ok, Q, -np.inf)
        q = np.argmax(Q, axis=2)
        return q, np.take_along_axis(Q, q[..., None], 2)[..., 0]

    def evaluate(s, q):
        nX, nY = s.nX, s.nY; N = nX*nY
        I, J = np.meshgrid(np.arange(nX), np.arange(nY), indexing='ij')
        sel = lambda A: np.take_along_axis(A, q[..., None], 2)[..., 0]
        i0, j0, wx, wy = sel(s.i0), sel(s.j0), sel(s.wx), sel(s.wy)
        ok = sel(s.ok); r = (1-s.beta)/s.E.rho*sel(s.flowR)
        rows = (I*nY+J).ravel()
        idx = lambda a, b: (a*nY+b).ravel()
        cols = np.r_[idx(i0, j0), idx(i0+1, j0), idx(i0, j0+1), idx(i0+1, j0+1)]
        w = np.r_[((1-wx)*(1-wy)).ravel(), (wx*(1-wy)).ravel(), ((1-wx)*wy).ravel(), (wx*wy).ravel()]
        P = sp.csr_matrix((w, (np.tile(rows, 4), cols)), shape=(N, N))
        okf = ok.ravel()
        # nodes with no admissible control: value -BIG, absorbing
        BIG = 1e4
        rhs = np.where(okf, r.ravel(), -BIG*(1-s.beta))
        P = sp.diags(okf.astype(float))@P+sp.diags((~okf).astype(float))
        A = sp.eye(N)-s.beta*P
        V = spla.spsolve(A.tocsc(), rhs)
        return V.reshape(nX, nY)

    def solve(s, V0=None, maxit=200, tol=1e-10):
        E = s.E
        if V0 is None:
            Wss = (E.rest()[0]+E.pi*E.rest()[1])
            V = np.full((s.nX, s.nY), Wss)
            for _ in range(30):
                q, V = s.improve(V)
                V = np.where(np.isfinite(V), V, -1e4)
        else:
            V = V0
        t0 = time.time(); qold = None
        for it in range(maxit):
            q, _ = s.improve(V)
            Vn = s.evaluate(q)
            dV = np.abs(Vn-V).max(); nchg = -1 if qold is None else int((q != qold).sum())
            V, qold = Vn, q
            if s.verbose and (it < 3 or it % 5 == 0 or dV < tol): print(f'    PI {it}: max|dV| {dV:.2e}, policy changes {nchg}', flush=True)
            if dV < tol or nchg == 0: break
        s.V, s.q = V, q
        if s.verbose: print(f'  solved in {time.time()-t0:.1f}s, {it+1} policy iterations', flush=True)
        return V

    # ---------- interpolation of V at arbitrary points
    def Vat(s, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        fx = np.clip((X-s.X[0])/s.hX, 0, s.nX-1-1e-12); fy = np.clip((Y-s.Y[0])/s.hY, 0, s.nY-1-1e-12)
        i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int); wx = fx-i0; wy = fy-j0
        V = s.V
        return (1-wx)*(1-wy)*V[i0, j0]+wx*(1-wy)*V[i0+1, j0]+(1-wx)*wy*V[i0, j0+1]+wx*wy*V[i0+1, j0+1]

    def best_c0(s, k0rel=1.0, n=4001):
        X0 = np.log(k0rel)
        Ys = np.linspace(s.Y[0], s.Y[-1], n)
        W = s.Vat(np.full(n, X0), Ys)
        j = int(np.argmax(W))
        return Ys[j], W[j]

    def step_point(s, X, Y):
        """Greedy control at an arbitrary state (same objective as the scheme); returns rb, end point."""
        E, dt = s.E, s.dt
        rb = s.RB
        n = 4; h = dt/n; Xs = np.full(rb.shape, X, float)
        Yt = lambda t: Y+E.kappa*(rb-E.rho)*t
        fX = lambda t, x: rb-E.c_of_Y(Yt(t))/(E.ks*np.exp(x))
        with np.errstate(all='ignore'):
            for i in range(n):
                t = i*h
                a = fX(t, Xs); b = fX(t+h/2, Xs+h/2*a); c = fX(t+h/2, Xs+h/2*b); d = fX(t+h, Xs+h*c)
                Xs = Xs+h/6*(a+2*b+2*c+d)
        Ye = Yt(dt)
        if s.clampY: Ye = np.maximum(Ye, s.Y[0])
        k = E.ks*np.exp(X)
        Vw = E.flow_workers(np.full(rb.shape, k), rb)[0]
        R = Vw+E.pi*E.u(E.c_of_Y(Y))
        ok = np.isfinite(R) & np.isfinite(Xs)
        if E.kind == 'exp': ok &= Ye >= -1e-12
        Xs = np.clip(Xs, s.X[0], s.X[-1]); Ye = np.clip(Ye, s.Y[0], s.Y[-1])
        Q = np.where(ok, (1-s.beta)/E.rho*R+s.beta*s.Vat(np.clip(Xs, s.X[0], s.X[-1]), np.clip(Ye, s.Y[0], s.Y[-1])), -np.inf)
        q = int(np.argmax(Q))
        return rb[q], Xs[q], Ye[q], Q[q]

    def simulate(s, X0, Y0, T=600.0):
        """Closed-loop path under the greedy policy; returns arrays and the realised discounted values
        (planner, workers, capitalists) computed with the same step rule, plus the tail at V."""
        E = s.E; n = int(round(T/s.dt))
        out = dict(t=[], k=[], c=[], rb=[], tau=[], l=[], cL=[])
        X, Y = X0, Y0; W = WL = WK = 0.0; disc = 1.0; a = (1-s.beta)/E.rho
        for i in range(n):
            rb, Xn, Yn, _ = s.step_point(X, Y)
            k = E.ks*np.exp(X); c = E.c_of_Y(Y)
            Vw, cL, l, f1 = E.flow_workers(np.array([k]), np.array([rb]))
            out['t'].append(i*s.dt); out['k'].append(k); out['c'].append(c); out['rb'].append(rb)
            out['tau'].append(1-rb/f1[0]); out['l'].append(l[0]); out['cL'].append(cL[0])
            W += disc*a*(Vw[0]+E.pi*E.u(c)); WL += disc*a*Vw[0]; WK += disc*a*E.u(c)
            disc *= s.beta; X, Y = Xn, Yn
        for kk in out: out[kk] = np.array(out[kk])
        out['W'], out['WL'], out['WK'], out['disc_end'] = W, WL, WK, disc
        out['V0'] = float(s.Vat(X0, Y0))
        return out
