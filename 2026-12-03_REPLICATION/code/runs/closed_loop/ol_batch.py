"""Open-loop (commitment) optimum from k* for every case, by the direct method of runs/bias_labour (copied as
direct_ol.py), from three starts: 'rest', 'floor' and the MPE path of run_case.py. The best value is kept.
usage: ol_batch.py i0 i1   (indices into cases.CASES)"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json, subprocess, os
from cases import CASES, spec
D = _RUNS + '/closed_loop'
for n, e, R in CASES[int(sys.argv[1]):int(sys.argv[2])]:
    s = json.dumps(spec(n, e, R)); tag = f'{n}_{e:g}_{R:g}'
    for init in ['rest', 'floor', f'file:{D}/out/cases/{tag}_path.npz']:
        if init.startswith('file') and not os.path.exists(init[5:]): continue
        r = subprocess.run(['python3', f'{D}/direct_ol.py', s, init, '800', '1'], capture_output=True, text=True, cwd=D)
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
        with open(f'{D}/out/ol_runs.jsonl', 'a') as fh:
            fh.write(json.dumps(dict(tag=tag, init=init.split('/')[-1], out=line))+'\n')
        print(tag, init.split('/')[-1], line[:160], flush=True)
