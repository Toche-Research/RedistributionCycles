cd code/runs/optimality
export PYTHONDONTWRITEBYTECODE=1
for n in 101 201 301 401; do python3 run_hjb2.py docile 0 fd $n - - - -2.0 0.5 0 2.5 2>&1 | grep -v Warn | grep '^{'; done
for n in 101 201 301; do python3 run_hjb2.py docile 0 sl $n - - - -2.0 0.5 0 2.5 - 0.5 2>&1 | grep -v Warn | grep '^{'; done
