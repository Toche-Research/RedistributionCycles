"""Describe a closed-loop HJB path: phases, visits to c = 0 (or c near cbar), peaks of k, tax ranges."""
import numpy as np, sys, json
from econ import Econ, SETS
f = sys.argv[1]; name = sys.argv[2]; eta = float(sys.argv[3])
E = Econ(eta=eta, **SETS[name])
d = np.load(f)
t, k, c, tau = d['path_t'], d['path_k']/E.ks, d['path_c']/E.cs, d['path_tau']
low = c < 1e-3 if E.kind == 'exp' else (c-E.cbar/E.cs) < 1e-3
# episodes at the floor
ep = []; i = 0
while i < len(t):
    if low[i]:
        j = i
        while j+1 < len(t) and low[j+1]: j += 1
        ep.append((t[i], t[j], k[i], k[j], tau[i:j+1].min(), tau[i:j+1].max())); i = j+1
    else: i += 1
pk = [i for i in range(1, len(t)-1) if k[i] > k[i-1] and k[i] >= k[i+1] and k[i] > 1.0]
print(f)
print('episodes with c at zero/subsistence (start, end, k start, k end, tax min, tax max):')
for e in ep[:12]: print('   %.1f-%.1f  k %.3f->%.3f  tax %.1f%%..%.1f%%' % (e[0], e[1], e[2], e[3], 100*e[4], 100*e[5]))
print('peaks of k above k*: ', [(round(t[i], 1), round(k[i], 3)) for i in pk][:15])
print('tax: max %.1f%%, min %.1f%%; share of time with tax > 100%%: %.3f' % (100*tau.max(), 100*tau.min(), (tau > 1).mean()))
for T in (0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200):
    i = int(T/0.25); print('  t %4.0f k %.3f c %.3f tax %8.1f%%' % (T, k[i], c[i], 100*tau[i]))
