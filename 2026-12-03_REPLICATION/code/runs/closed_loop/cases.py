"""The economies computed: the paper's three parameter sets, eta in {0, 0.5, 2}, several biases R = pi u'(c*)/m*
(R measured at the open-loop stationary state x*; the paper's own R is the first of each list)."""
from mpe_core import SETS, FAMILY
RS = {'steady': [0.9, 1.1], 'docile': [1.9107, 1.2, 1.5, 2.1], 'recalcitrant': [0.6, 0.8]}
ETAS = [0.0, 0.5, 2.0]
CASES = [(n, e, R) for n in RS for R in RS[n] for e in ETAS]


def spec(n, e, R):
    return {'eps': FAMILY[n], 'sig': SETS[n]['sig'], 'R': R, 'eta': e, 'omega': SETS[n]['omega'], 'theta': 0.3, 'n': 0}
