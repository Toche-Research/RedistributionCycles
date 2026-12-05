"""Figure fig_kls of the paper: the path that Kemp, Long and Shimomura describe, in
completion Q of their example; the optimal path into a closed orbit with elastic hours and a bias of one
(economy E1); the threshold G of Proposition 11 against the Frisch elasticity.
Reads code/out/data/kls_orbits.json, kls_orbit_Q.npz, kls_labour.json, kls_labour.npz.
Writes code/out/figures/fig_kls.pdf.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from rediscycles import style          # selects the pgf backend; must precede pyplot
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, HERE)
from kls_common import Econ

D = os.path.join(HERE, '..', 'out', 'data'); FIG = os.path.join(HERE, '..', 'out', 'figures')
style.setup()
o = json.load(open(os.path.join(D, 'kls_orbits.json'))); q = np.load(os.path.join(D, 'kls_orbit_Q.npz'))
r = json.load(open(os.path.join(D, 'kls_labour.json'))); e = np.load(os.path.join(D, 'kls_labour.npz'))

fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), constrained_layout=True)
# (a) completion Q
ax = axes[0]
ks = float(q['ks'])
ax.plot(q['X'][0] / ks, 100 * q['tau'], color=style.BLUE, lw=0.8)
mq = q['path_t'] <= 8 * o['orbits']['Q']['period']          # the first eight periods of the path
ax.plot(q['path_X'][0, mq] / ks, 100 * q['path_tau'][mq], color=style.BLUE, lw=1.6)
ax.plot(1, 0, 'o', color=style.INK2, ms=3)
ax.annotate('', xy=(q['path_X'][0, 40] / ks, 100 * q['path_tau'][40]),
            xytext=(q['path_X'][0, 0] / ks, 100 * q['path_tau'][0]),
            arrowprops=dict(style.MOTION, color=style.BLUE))
ax.set_xlabel('capital $k/k^*$'); ax.set_ylabel('tax rate (per cent)')
ax.set_title('(a) The KLS example')
# (b) economy E1
ax = axes[1]
E = Econ(**dict(r['params'], eta=r['path']['eta']))
X = e['orbit_X']; ks = float(e['ks'])
ax.plot(X[0] / ks, 100 * e['orbit_tau'], color=style.ORANGE, lw=0.8)
T = float(e['period']); m = e['path_t'] <= 2 * T
ax.plot(e['path_X'][0, m] / ks, 100 * e['path_tau'][m], color=style.ORANGE, lw=1.6)
ax.plot(1, 0, 'o', color=style.INK2, ms=3)
ax.plot(e['path_X'][0, 0] / ks, 100 * e['path_tau'][0], 's', color=style.ORANGE, ms=3.5)
ax.annotate(r'$\mu(0)=0$', (e['path_X'][0, 0] / ks, 100 * e['path_tau'][0]), xytext=(-38, -16),
            textcoords='offset points', fontsize=style.ANNOT, bbox=style.LABELBOX, arrowprops=style.LEADER)
ax.set_xlabel('capital $k/k^*$'); ax.set_ylabel('tax rate (per cent)')
ax.set_title('(b) Elastic hours, bias of one')
# (c) G against the Frisch elasticity
ax = axes[2]
for name, ls in (('compliant', '-'), ('E1', '--')):
    c = r['curves'][name]
    ax.plot(c['eta'], c['G'], color=style.INK, lw=1.3, ls=ls)
ax.axhline(1, color=style.BENCH, lw=0.7, ls=':'); ax.axhline(0, color=style.BENCH, lw=0.7, ls=':')
ax.set_xscale('log'); ax.set_xlabel(r'Frisch elasticity $\eta$'); ax.set_ylabel('$G$')
ax.set_title('(c) The threshold $G$')
style.save(fig, 'fig_kls', FIG)
print('wrote fig_kls.pdf')
