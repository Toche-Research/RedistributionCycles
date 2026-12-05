cd code/runs/optimality
export PYTHONDONTWRITEBYTECODE=1
R="python3 run_hjb2.py"
D="-2.0 0.5 -2 2.5"
D4="-2.0 0.5 -4 2.5"
$R docile 0 fd 301 - - - -2.0 0.5 0 2.5 - - hard
for n in 201 301 401; do $R docile 0 fd $n - - - $D - - kkt; done
$R docile 0 fd 301 - - - $D4 - - kkt
for n in 201 301; do $R docile 0 fd $n - - - $D - - free; done
$R docile 0 fd 301 - 0 - $D - - kkt
$R docile 0 fd 301 - 0 - -2.0 0.5 0 2.5 - - hard
for e in 0.1389085813577187 0.25 0.5; do
  for n in 201 301; do $R docile $e fd $n - - - -2.0 0.5 0 2.5 - - hard; done
  $R docile $e fd 301 - - - $D - - kkt
done
$R docile 0 sl 301 - - - $D - 0.5 kkt
echo BATCH_A_DONE
