#!/usr/bin/env bash
# 연주님 요청 성능 비교: 3개 모델 x 장애물 0/1/3/5, Berlin, 헤드리스, 180초 (WSL 호스트에서 실행)
C=el_cmp
SEED=${SEED:-601512}
NS=${NS:-"0 1 3 5"}
CMP=$HOME/el_final/compare
SUB=/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/submission
if ! docker ps --format '{{.Names}}' | grep -qx $C; then
  docker rm -f $C >/dev/null 2>&1
  docker run --name $C -dit --network none \
    -v $HOME/el_final/install_final_demo.sh:/tmp/install_final_demo.sh:ro \
    -v $CMP:/compare:ro --entrypoint bash misys:forza_full || exit 1
  docker exec -u 0 $C bash /tmp/install_final_demo.sh 2>&1 | tail -1
  docker exec -u 0 $C python3 /compare/compare_setup.py || exit 1
  docker exec -u 0 $C chown misys:misys $SUB/run_compare.py
  docker exec -u misys $C bash -c 'source /opt/ros/humble/setup.bash; python3 -c "import tensorflow as tf; print(\"TF\", tf.__version__)" 2>&1 | tail -1; ros2 bag --help >/dev/null 2>&1 && echo rosbag-ok'
fi
echo "# seed=$SEED $(date '+%F %T')  name|obs|laps|best|obstacle_hits|wall_hits|end" >> $CMP/results.txt
for N in $NS; do
  for spec in "frenet frenet-mlp - 1" "tln1 student /compare/tln1_moe96.keras 0" "drive student /compare/drive_best_regression.keras 0"; do
    set -- $spec
    R=$(docker exec -u misys $C bash /compare/run_one.sh $1 $2 $3 $N $SEED $4 | tail -1)
    echo "$1|obs$N|$R" | tee -a $CMP/results.txt
  done
done
echo "DONE $(date '+%T')" | tee -a $CMP/results.txt
