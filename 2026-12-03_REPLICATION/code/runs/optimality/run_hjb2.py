"""Driver for hjb2.Solver: one economy, one grid; writes out/h2_<tag>.json and .npz.
usage: run_hjb2.py SET ETA SCHEME N [k0rel] [rbmin|-] [coord|-] [Zlo Zhi Ylo Yhi|-] [zlo zhi|-] [dt|-] [cmode]"""
import numpy as np, sys, json, time
from econ import Econ, SETS
from hjb2 import Solver
a = sys.argv + ['-']*12
name, eta, scheme, n = a[1], float(a[2]), a[3], int(a[4])
k0rel = float(a[5]) if a[5] != '-' else (0.9 if name == 'steady' else 1.0)
rbmin = None if a[6] == '-' else float(a[6])
coord = None if a[7] == '-' else a[7]
if a[8] != '-':
    Zr = (float(a[8]), float(a[9])); Yr = (float(a[10]), float(a[11])); rest = a[12:]
else:
    Zr = Yr = None; rest = a[9:]
zlo = zhi = None
if rest[0] != '-': zlo, zhi = rest[0], rest[1]; rest = rest[2:]
else: rest = rest[1:]
dt = float(rest[0]) if rest and rest[0] != '-' else 0.5
cmode = rest[1] if len(rest) > 1 and rest[1] != '-' else 'hard'
E = Econ(eta=eta, **SETS[name])
t0 = time.time()
S = Solver(E, scheme, n, n, Zr=Zr, Yr=Yr, dt=dt, rbmin=rbmin, coord=coord, zlo=zlo, zhi=zhi, cmode=cmode); S.solve_ms()
Z0, Y0, W0 = S.best_c0(k0rel)
L, K = E.rest()
o = S.simulate(Z0, Y0, T=600, dt=0.25)
tag = f"{name}_eta{eta:g}_{scheme}_{S.coord}_n{n}_k{k0rel:g}_rb{'none' if rbmin is None else f'{rbmin:g}'}_Z{S.Z[0]:g}_{S.Z[-1]:g}_Y{S.Y[0]:.3g}_{S.Y[-1]:.3g}_{S.zlo[0]}{S.zhi[0]}_{S.cmode}" + (f'_dt{dt:g}' if scheme == 'sl' else '')
def at(t): i = min(int(round(t/0.25)), len(o['t'])-1); return dict(t=t, k=o['k'][i]/E.ks, c=o['c'][i]/E.cs, tau=o['tau'][i], l=o['l'][i])
low = (o['c'] <= 1e-3*E.cs+0*o['c']) if E.kind == 'exp' else (o['c']-E.cbar < 1e-3*E.cs)
late = o['t'] > 300
summ = dict(tag=tag, cmode=S.cmode, set=name, eta=eta, scheme=scheme, coord=S.coord, n=n, k0rel=k0rel, rbmin=rbmin, Zr=[S.Z[0], S.Z[-1]], Yr=[S.Y[0], S.Y[-1]],
            zlo=S.zlo, zhi=S.zhi, iters=S.iters, final_dV=S.final_dV, W_hjb=float(W0), c0=float(E.c_of_Y(Y0)/E.cs), W_rest=float(L+E.pi*K),
            V_kstar_cstar=float(S.V_kc(E.ks, E.cs)), W_sim=float(o['W']), WL_sim=float(o['WL']), WK_sim=float(o['WK']),
            tau0=float(o['tau'][0]), path=[at(t) for t in (0, 1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300, 400, 500)],
            first_low_c=float(o['t'][low][0]) if low.any() else None, share_low_c_after300=float(low[late].mean()),
            late_k=[float(o['k'][late].min()/E.ks), float(o['k'][late].max()/E.ks)], late_c=[float(o['c'][late].min()/E.cs), float(o['c'][late].max()/E.cs)],
            late_tau=[float(o['tau'][late].min()), float(o['tau'][late].max())],
            near_Zedge=float(np.mean((o['Z'] < S.Z[0]+3*S.hZ) | (o['Z'] > S.Z[-1]-3*S.hZ))), near_Ytop=float(np.mean(o['Y'] > S.Y[-1]-3*S.hY)), near_Ybot=float(np.mean(o['Y'] < S.Y[0]+3*S.hY)),
            seconds=time.time()-t0)
for key, f in (('ce_planner', lambda: E.ce_planner(o['W'])), ('ce_workers', lambda: E.ce_workers(o['WL'])), ('ce_capitalists', lambda: E.ce_capitalists(o['WK'])), ('ce_planner_hjb', lambda: E.ce_planner(W0))):
    try: summ[key] = float(f())
    except Exception as e: summ[key] = None
json.dump(summ, open(f'out/h2_{tag}.json', 'w'), indent=1)
np.savez_compressed(f'out/h2_{tag}.npz', V=S.V, q=S.q, Z=S.Z, Y=S.Y, RB=S.RB, **{'path_'+k: o[k] for k in ('t', 'k', 'c', 'tau', 'l', 'rb', 'cL', 'Z', 'Y')})
print(json.dumps({k: v for k, v in summ.items() if k != 'path'}))
for p in summ['path']: print('   t %5.0f k/k* %.4f c/c* %.4f tau %8.2f%% l %.4f' % (p['t'], p['k'], p['c'], 100*p['tau'], p['l']))
