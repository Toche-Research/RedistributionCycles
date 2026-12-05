"""Second scheme for the same value function: implicit upwind finite differences on the HJB equation
(the method of Achdou, Han, Lasry, Lions and Moll for a deterministic problem), with Howard policy iteration.

  rho V = max_{rb in U(x)} { V_L(k,rb) + pi u(c) + V_X (rb - c/k) + V_Y kappa (rb - rho) },   X = ln(k/k*)

Forward differences where the drift is positive, backward where it is negative. A control whose drift points out of
the grid at Y = 0 in the 'exp' case is not admissible (the state constraint c >= 0). The other edges of the grid are
artificial and reflecting (the outward drift is cut to zero); the optimal paths are checked not to come near them.
In the 'sub' case (Y = ln((c-cbar)/c*)) the lower edge Ymin is treated as reflecting (drift below it is cut to 0),
an approximation of c -> cbar whose effect is checked by moving Ymin.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, time
from hjb import HJB, default_controls
from econ import Econ


class FD(HJB):
    def _build(s):
        E = s.E
        k = E.ks*np.exp(s.X)
        Vw, cL, l, f1 = E.flow_workers(k[:, None], s.RB[None, :])
        uc = E.u(E.c_of_Y(s.Y))
        s.flowR = Vw[:, None, :]+E.pi*uc[None, :, None]
        c = E.c_of_Y(s.Y)
        s.bX = s.RB[None, None, :]-c[None, :, None]/k[:, None, None]       # (nX,nY,nQ)
        s.bY = np.broadcast_to(E.kappa*(s.RB-E.rho)[None, None, :], s.bX.shape).copy()
        ok = np.isfinite(s.flowR)
        # artificial edges of the grid (k bounds, upper bound on c): reflecting, the outward drift is cut to zero;
        # whether the optimal path comes near them is checked a posteriori
        s.bX[0] = np.maximum(s.bX[0], 0.0); s.bX[-1] = np.minimum(s.bX[-1], 0.0)
        s.bY[:, -1] = np.minimum(s.bY[:, -1], 0.0)
        if s.clampY:
            s.bY[:, 0, :] = np.maximum(s.bY[:, 0, :], 0.0)
        else:                     # 'exp': c >= 0 is a true state constraint, the control must keep c >= 0
            ok[:, 0, :] &= s.bY[:, 0] >= -1e-15
        s.ok = ok

    def improve(s, V):
        hX, hY = s.hX, s.hY
        DXf = np.zeros_like(V); DXb = np.zeros_like(V); DYf = np.zeros_like(V); DYb = np.zeros_like(V)
        DXf[:-1] = (V[1:]-V[:-1])/hX; DXb[1:] = (V[1:]-V[:-1])/hX
        DYf[:, :-1] = (V[:, 1:]-V[:, :-1])/hY; DYb[:, 1:] = (V[:, 1:]-V[:, :-1])/hY
        bX, bY = s.bX, s.bY
        Hq = (s.flowR+np.maximum(bX, 0)*DXf[..., None]+np.minimum(bX, 0)*DXb[..., None]
              +np.maximum(bY, 0)*DYf[..., None]+np.minimum(bY, 0)*DYb[..., None])
        Hq = np.where(s.ok, Hq, -np.inf)
        q = np.argmax(Hq, axis=2)
        return q, np.take_along_axis(Hq, q[..., None], 2)[..., 0]

    def evaluate(s, q):
        nX, nY = s.nX, s.nY; N = nX*nY; E = s.E
        sel = lambda A: np.take_along_axis(A, q[..., None], 2)[..., 0]
        bX, bY, r, ok = sel(s.bX), sel(s.bY), sel(s.flowR), sel(s.ok)
        I, J = np.meshgrid(np.arange(nX), np.arange(nY), indexing='ij')
        idx = (I*nY+J)
        xp = np.maximum(bX, 0)/s.hX; xm = -np.minimum(bX, 0)/s.hX
        yp = np.maximum(bY, 0)/s.hY; ym = -np.minimum(bY, 0)/s.hY
        xp[-1] = 0; xm[0] = 0; yp[:, -1] = 0; ym[:, 0] = 0
        rows, cols, vals = [idx.ravel()], [idx.ravel()], [-(xp+xm+yp+ym).ravel()]
        for coef, di, dj in [(xp, 1, 0), (xm, -1, 0), (yp, 0, 1), (ym, 0, -1)]:
            m = coef != 0
            rows.append(idx[m]); cols.append((idx+di*nY+dj)[m]); vals.append(coef[m])
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
        okf = ok.ravel()
        BIG = 1e4
        rhs = np.where(okf, r.ravel(), -BIG*E.rho)
        A = sp.diags(okf.astype(float))@A
        M = E.rho*sp.eye(N)-A
        return spla.spsolve(M.tocsc(), rhs).reshape(nX, nY)

    def solve(s, V0=None, maxit=300, tol=1e-9):
        E = s.E
        if V0 is None:
            V = np.full((s.nX, s.nY), E.rest()[0]+E.pi*E.rest()[1])
        else:
            V = V0
        t0 = time.time(); qold = None
        for it in range(maxit):
            q, _ = s.improve(V)
            Vn = s.evaluate(q)
            dV = np.abs(Vn-V).max(); nchg = -1 if qold is None else int((q != qold).sum())
            V, qold = Vn, q
            if s.verbose and (it < 2 or it % 10 == 0 or dV < tol or nchg == 0): print(f'    PI {it}: max|dV| {dV:.2e}, policy changes {nchg}', flush=True)
            if dV < tol or nchg == 0: break
        s.V, s.q = V, q
        if s.verbose: print(f'  FD solved in {time.time()-t0:.1f}s, {it+1} policy iterations', flush=True)
        return V
