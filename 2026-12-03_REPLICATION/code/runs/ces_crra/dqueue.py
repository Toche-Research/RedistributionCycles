"""Sequential queue of direct-method runs: usage dqueue.py FILE  (lines: SPEC_JSON<TAB>INIT). Skips runs already saved."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, os, traceback
sys.path.insert(0, _RUNS + '/ces_crra')
import gdirect, gpoint
for line in open(sys.argv[1]):
    if not line.strip(): continue
    sp, init = line.rstrip('\n').split('\t'); spec = json.loads(sp)
    fn = f"{gdirect.DOUT}/{gpoint.tag_of(spec)}_{init}_400_0.5.json"
    if os.path.exists(fn): continue
    try:
        o = gdirect.run(spec, init, verbose=False)
        print(json.dumps(spec), init, 'CE', o.get('ce_vs_rest'), 'floor', o['share_floor_late'], 'k_late', o['k_late'], 'c', o['c_all'], flush=True)
    except Exception as e:
        print('FAILED', sp, init, repr(e), flush=True)
