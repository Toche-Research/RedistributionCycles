cd code/runs/optimality
export PYTHONDONTWRITEBYTECODE=1
R="python3 run_hjb2.py"
for n in 201 301 401; do $R recalcitrant 0 fd $n; done
for n in 201 301; do $R recalcitrant 0 sl $n - - - -2.995732 1.386294 -13.815511 0.916291 - 0.5; done
$R recalcitrant 0 fd 301 - - - -2.995732 1.386294 -9.210340 0.916291
$R recalcitrant 0 fd 301 - 0
for e in 0.3464114464563821 0.5478187991745344 1.0 2.0; do for n in 201 301; do $R recalcitrant $e fd $n; done; done
S="-0.693147 0.693147 -0.916291 0.916291"
for n in 201 301 401; do $R steady 0 fd $n - - - $S; done
for e in 0.5 2.0; do for n in 201 301; do $R steady $e fd $n - - - $S; done; done
$R steady 0 fd 301 - - ZY -0.6 0.6 -0.916291 0.916291 a a
echo BATCH_B_DONE
