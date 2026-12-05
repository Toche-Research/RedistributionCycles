"""The paper's convergent path (conv.conv_path) for every economy of the main list; out/conv.json keyed by economy."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os
sys.path.insert(0, _RUNS + '/ces_crra')
import drive, gpoint
from conv import conv_path

FN = _RUNS + '/ces_crra/out/conv.json'


def key(spec):
    return json.dumps({k: (float(spec.get(k, d)) if k != 'kind' else spec[k]) for k, d in (('kind', None), ('s', None), ('sig', None), ('R', None), ('eta', 0.0),
                                                       ('theta', 0.3), ('omega', 1.0))}, sort_keys=True)


if __name__ == '__main__':
    out = json.load(open(FN)) if os.path.exists(FN) else {}
    L = drive.lists(sys.argv[1] if len(sys.argv) > 1 else 'main', 121)
    for spec in L:
        kk = key(spec)
        if kk in out: continue
        E, _ = gpoint.build(spec)
        try: o = conv_path(E)
        except Exception as e: o = dict(ok=False, why=repr(e))
        o.pop('path', None); out[kk] = o
        print(kk, o.get('ok'), o.get('ce_vs_rest'), o.get('why', ''), flush=True)
        json.dump(out, open(FN, 'w'), indent=1)
