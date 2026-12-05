"""Retry the convergent path where conv_all failed with a bvp error: tau_T in {80, 150}, 40 continuation steps.
Updates out/conv.json (field 'retry')."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
sys.path.insert(0, _RUNS + '/ces_crra')
import gpoint
from conv import conv_path
FN = _RUNS + '/ces_crra/out/conv.json'
out = json.load(open(FN))
for kk, o in list(out.items()):
    if o.get('ok') or 'bvp' not in o.get('why', ''): continue
    e = json.loads(kk); spec = dict(e, n=0)
    E, _ = gpoint.build(spec)
    for T in (80.0, 150.0):
        try: r = conv_path(E, tauT=T, nstep=40)
        except Exception as ex: r = dict(ok=False, why=repr(ex))
        r.pop('path', None)
        print(kk, T, r.get('ok'), r.get('ce_vs_rest'), r.get('why', ''), r.get('at', ''), flush=True)
        if r.get('ok'): r['retry'] = T; out[kk] = r; break
        out[kk]['retry_fail'] = out[kk].get('retry_fail', [])+[dict(T=T, why=r.get('why'), at=r.get('at'))]
    json.dump(out, open(FN, 'w'), indent=1)
