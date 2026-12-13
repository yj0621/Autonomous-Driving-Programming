#!/usr/bin/env bash
# 재실행: CPU 간섭 없는 상태에서 장애물 0개(3모델) + frenet 1/3/5
C=el_cmp
SEED=${SEED:-601512}
CMP=$HOME/el_final/compare
echo "# rerun(clean CPU) seed=$SEED $(date '+%F %T')" >> $CMP/results.txt
for spec in "frenet frenet-mlp - 0 1" "tln1 student /compare/tln1_moe96.keras 0 0" "drive student /compare/drive_best_regression.keras 0 0" \
            "frenet frenet-mlp - 1 1" "frenet frenet-mlp - 3 1" "frenet frenet-mlp - 5 1"; do
  set -- $spec
  R=$(docker exec -u misys $C bash /compare/run_one.sh $1 $2 $3 $4 $SEED $5 | tail -1)
  echo "$1|obs$4|$R" | tee -a $CMP/results.txt
done
echo "DONE2 $(date '+%T')" | tee -a $CMP/results.txt
