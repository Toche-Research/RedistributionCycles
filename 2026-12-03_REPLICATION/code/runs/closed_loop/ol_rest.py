"""Remaining open-loop runs for the "recalcitrant" economies with elastic hours (each run takes 20 minutes or more):
two at a time, after the runs already in progress. Results are read from out/direct/*.json by make_macros.py."""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import json, subprocess, time
from cases import spec
D = _RUNS + '/closed_loop'
Q = [('recalcitrant', 0.5, 0.6, 'floor'), ('recalcitrant', 2.0, 0.6, 'floor'),
     ('recalcitrant', 0.5, 0.8, 'mpe'), ('recalcitrant', 2.0, 0.8, 'mpe')]
def busy(): return int(subprocess.run("pgrep -fc direct_ol.py", shell=True, capture_output=True, text=True).stdout.strip() or 0)
procs = []
for n, e, R, init in Q:
    while busy() >= 2: time.sleep(10)
    tag = f'{n}_{e:g}_{R:g}'
    arg = f'file:{D}/out/cases/{tag}_path.npz' if init == 'mpe' else init
    procs.append(subprocess.Popen(['python3', f'{D}/direct_ol.py', json.dumps(spec(n, e, R)), arg, '800', '1'], cwd=D,
                                  stdout=open(f'{D}/out/olrest_{tag}_{init}.log', 'w'), stderr=subprocess.STDOUT))
    time.sleep(5)
for p in procs: p.wait()
print('RESTDONE')
