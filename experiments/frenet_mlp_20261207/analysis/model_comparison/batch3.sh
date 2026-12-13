#!/usr/bin/env bash
# frenet 장애물 5개 정체가 seed 601512 고유인지 확인 (건님 5시드 비교에서 7랩이던 seed)
CMP=$HOME/el_final/compare
echo "# obs5 seed check $(date '+%F %T')" >> $CMP/results.txt
for S in 601526 601531; do
  R=$(docker exec -u misys el_cmp bash /compare/run_one.sh frenet_s$S frenet-mlp - 5 $S 0 | tail -1)
  echo "frenet_s$S|obs5|$R" | tee -a $CMP/results.txt
done
echo "DONE3 $(date '+%T')" | tee -a $CMP/results.txt
