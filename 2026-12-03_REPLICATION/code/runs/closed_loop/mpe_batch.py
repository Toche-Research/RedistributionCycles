import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, subprocess
from cases import CASES
D = _RUNS + '/closed_loop'
for n, e, R in CASES[int(sys.argv[1]):int(sys.argv[2])]:
    r = subprocess.run(['python3', f'{D}/run_case.py', n, str(e), str(R)], capture_output=True, text=True, cwd=D)
    out = [l for l in (r.stdout+r.stderr).splitlines() if 'Warning' not in l and 'return' not in l]
    print(n, e, R, '|', out[-1] if out else '', flush=True)
