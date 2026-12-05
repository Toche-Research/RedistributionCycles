"""Driver: value function on a grid for one economy; saves V, the policy and W(k0) = max_c V(k0,c) in out/.
usage: run_hjb.py SET ETA SCHEME N [k0rel] [rbmin|-] [Xlo Xhi Ylo Yhi] [dt]"""
import numpy as np, sys, json, time
from econ import Econ, SETS
from hjb import HJB
from hjb_fd import FD
a = sys.argv
name, eta, scheme, n = a[1], float(a[2]), a[3], int(a[4])
k0rel = float(a[5]) if len(a) > 5 else (0.9 if name == 'steady' else 1.0)
rbmin = None if len(a) <= 6 or a[6] == '-' else float(a[6])
dom = [float(x) for x in a[7:11]] if len(a) > 10 else None
dt = float(a[11]) if len(a) > 11 else 0.5
E = Econ(eta=eta, **SETS[name])
kw = {}
if dom: kw = dict(Xr=(np.log(dom[0]), np.log(dom[1])), Yr=(dom[2], dom[3]))
else:
    kw = dict(Xr=(np.log(0.5), np.log(2.0)), Yr=(np.log(0.4), np.log(2.5))) if name == 'steady' else dict(Xr=(np.log(0.1), np.log(4.0)))
Cls = FD if scheme == 'fd' else HJB
t0 = time.time()
H = Cls(E, nX=n, nY=n, dt=dt, rbmin=rbmin, **kw); H.solve()
Y0, W0 = H.best_c0(k0rel)
L, K = E.rest()
o = H.simulate(np.log(k0rel), Y0, T=600)
tag = f"{name}_eta{eta:g}_{scheme}_n{n}_k{k0rel:g}_rb{'none' if rbmin is None else f'{rbmin:g}'}" + (f"_dom{'_'.join(f'{x:g}' for x in dom)}" if dom else '') + (f'_dt{dt:g}' if scheme == 'sl' else '')
# where does the closed-loop path go
def at(t): i = min(int(round(t/H.dt)), len(o['t'])-1); return dict(t=t, k=o['k'][i]/E.ks, c=o['c'][i]/E.cs, tau=o['tau'][i], l=o['l'][i])
cfloor = (o['c'] <= E.c_of_Y(H.Y[0])+1e-9*E.cs) if E.kind == 'exp' else (o['c']-E.cbar < 1e-3*E.cs)
summ = dict(tag=tag, set=name, eta=eta, scheme=scheme, n=n, k0rel=k0rel, rbmin=rbmin, W_hjb=float(W0), c0=float(E.c_of_Y(Y0)/E.cs),
            W_rest=float(L+E.pi*K), W_sim=float(o['W']), WL_sim=float(o['WL']), WK_sim=float(o['WK']),
            V_k0_cstar=float(H.Vat(np.log(k0rel), E.Y_of_c(E.cs))), path=[at(t) for t in (0, 1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300, 400, 500)],
            first_floor=float(o['t'][cfloor][0]) if cfloor.any() else None, share_floor_last300=float(cfloor[o['t'] > 300].mean()),
            k_range_last200=[float(o['k'][o['t'] > 400].min()/E.ks), float(o['k'][o['t'] > 400].max()/E.ks)],
            c_range_last200=[float(o['c'][o['t'] > 400].min()/E.cs), float(o['c'][o['t'] > 400].max()/E.cs)],
            tau_range_last200=[float(o['tau'][o['t'] > 400].min()), float(o['tau'][o['t'] > 400].max())],
            edge_X=float(np.mean((np.abs(np.log(o['k']/E.ks)-H.X[0]) < 2*H.hX) | (np.abs(np.log(o['k']/E.ks)-H.X[-1]) < 2*H.hX))),
            edge_Ytop=float(np.mean(np.abs(E.Y_of_c(o['c'])-H.Y[-1]) < 2*H.hY)), seconds=time.time()-t0,
            ce_planner=float(E.ce_planner(o['W'])), ce_workers=float(E.ce_workers(o['WL'])), ce_capitalists=float(E.ce_capitalists(o['WK'])))
json.dump(summ, open(f'out/hjb_{tag}.json', 'w'), indent=1)
np.savez_compressed(f'out/hjb_{tag}.npz', V=H.V, q=H.q, X=H.X, Y=H.Y, RB=H.RB, t=o['t'], k=o['k'], c=o['c'], tau=o['tau'], l=o['l'], rb=o['rb'])
print(json.dumps({k: v for k, v in summ.items() if k != 'path'}))
for p in summ['path']: print('   t %5.0f k/k* %.4f c/c* %.4f tau %8.2f%% l %.4f' % (p['t'], p['k'], p['c'], 100*p['tau'], p['l']))
