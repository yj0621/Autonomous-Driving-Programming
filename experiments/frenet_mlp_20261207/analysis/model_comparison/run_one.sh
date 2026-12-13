#!/usr/bin/env bash
# 컨테이너 안(misys)에서 1회 주행. 사용법: run_one.sh NAME MODE MODEL(-=없음) N SEED BAG(0/1)
NAME=$1; MODE=$2; MODEL=$3; N=$4; SEED=$5; BAG=$6
SUB=/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/submission
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 ROS_LOCALHOST_ONLY=1
OUT=/home/misys/cmp/${NAME}_obs${N}
mkdir -p /home/misys/cmp /home/misys/bags
rm -rf "$OUT"
BP=
if [ "$BAG" = 1 ]; then
  rm -rf /home/misys/bags/${NAME}_obs${N}
  ros2 bag record -a -o /home/misys/bags/${NAME}_obs${N} > /home/misys/bags/${NAME}_obs${N}.log 2>&1 &
  BP=$!
  sleep 2
fi
ARGS=(--obstacles "$N" --seed "$SEED" --output "$OUT" --mode "$MODE")
if [ "$MODEL" != - ]; then ARGS+=(--model "$MODEL"); fi
timeout 420 python3 "$SUB/run_compare.py" "${ARGS[@]}" > /home/misys/cmp/${NAME}_obs${N}.log 2>&1
if [ -n "$BP" ]; then kill -INT "$BP"; wait "$BP" 2>/dev/null; fi
python3 - "$OUT" <<'PY'
import json, sys, pathlib
o = pathlib.Path(sys.argv[1])
try:
    r = json.load(open(o / 'evaluation_result.json')); c = r['collisions']
    print(r['highest_consecutive_conflict_free_lap_count'], r['best_lap_time_within_highest_count'],
          c['obstacle'], c['wall'], r['termination_reason'], sep='|')
except Exception as e:
    f = o / 'runner_error.txt'
    print('ERROR|' + (f.read_text()[:200].replace('\n', ' ') if f.exists() else repr(e)))
PY
