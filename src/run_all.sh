#!/bin/bash
# Trains the three models for seeds 1-3. Runs resume from their last checkpoint if restarted.
C="--clients ptbxl,chapman,ningbo --rounds 40 --mb 128 --lam 0.5"
for s in 1 2 3; do
  t=$([ $s = 1 ] && echo "" || echo "_s$s")
  python fl.py $C --eps 0 --lr 2 --seed $s --tag nodp_s$s
  python fl.py $C --eps 5 --lr 1 --seed $s --tag full_dpfedavg$t
  python fl.py $C --eps 5 --lr 1 --seed $s --method cam --tag full_cam$t
done
