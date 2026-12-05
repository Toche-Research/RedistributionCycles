cd code/runs/optimality
export PYTHONDONTWRITEBYTECODE=1
R="python3 run_hjb2.py"
S="-0.693147 0.693147 -0.916291 0.916291"
for e in 0.5 2.0; do $R steady $e fd 201 - - - $S; done
$R steady 0 fd 301 - - - $S &
for e in 0.5 2.0; do $R steady $e fd 301 - - - $S; done
wait
echo BATCH_C_DONE
