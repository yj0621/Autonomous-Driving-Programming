#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export ROS_LOCALHOST_ONLY=1
exec python3 "$(dirname "$(readlink -f "$0")")/run_final_demo.py" "$@"
