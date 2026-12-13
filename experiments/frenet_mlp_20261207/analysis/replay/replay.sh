#!/usr/bin/env bash
# rosbag 재생 + RViz + 공식 기록판(피더). 컨테이너 안 misys로 실행.
# 사용법: replay.sh <bag 폴더> <주행 결과 폴더>   (/tmp/go_<이름> 생기면 재생 시작, /tmp/stop_<이름> 생기면 종료)
BAG=$1; RES=$2; TAG=$(basename "$BAG")
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
export ROS_LOCALHOST_ONLY=1 QT_X11_NO_MITSHM=1
EXP=/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207
STACK=/home/misys/forza_ws/race_stack
cleanup() {  # 이전 재생의 손자 프로세스까지 정리 (대괄호 패턴: 자기 자신은 매칭 안 됨)
  for p in "[m]ap_server" "[l]ifecycle_manager" "[r]obot_state_publisher" "[r]viz2" "[r]viz_safe" "[r]viz_scan_projection" "[r]eport_feeder" "[r]ace_manager/report" "[r]os2 bag play"; do pkill -INT -f "$p"; done
  sleep 2
  for p in "[m]ap_server" "[l]ifecycle_manager" "[r]obot_state_publisher" "[r]viz2" "[r]viz_safe" "[r]viz_scan_projection" "[r]eport_feeder" "[r]ace_manager/report" "[r]os2 bag play"; do pkill -9 -f "$p"; done
}
cleanup
W=/tmp/replay_$TAG; rm -rf "$W" /tmp/go_$TAG /tmp/stop_$TAG; mkdir -p "$W"
JSON=$(ls "$RES"/race_result/race_result_*.json | head -1)
OFF=$(python3 - "$BAG" "$JSON" "$W" "$EXP" "$STACK" <<'PY'
import sys, json, yaml, subprocess, re
bag, js, w, exp, stack = sys.argv[1:]
bundle = exp + '/project/team_materials/tln_first_run'
mp = exp + '/project/maps/berlin'
view = yaml.safe_load(open(bundle + '/tln_random_demo.rviz'))
pts = json.load(open(mp + '/global_waypoints.json'))['global_traj_wpnts_iqp']['wpnts']
xs = [p['x_m'] for p in pts]; ys = [p['y_m'] for p in pts]
cam = view['Visualization Manager']['Views']['Current']
cam['Focal Point'] = {'X': (min(xs)+max(xs))/2, 'Y': (min(ys)+max(ys))/2, 'Z': 0.0}
cam['Distance'] = 1.7*max(max(xs)-min(xs), max(ys)-min(ys)) + 5
open(w + '/berlin.rviz', 'w').write(yaml.safe_dump(view, sort_keys=False))
robot = subprocess.check_output(['xacro', stack + '/base_system/f110_simulator/f1tenth_gym_ros/config/ego_racecar.xacro'], text=True)
open(w + '/robot.yaml', 'w').write(yaml.safe_dump({'robot_state_publisher': {'ros__parameters': {'robot_description': robot, 'use_sim_time': True}}}, sort_keys=False))
info = subprocess.check_output(['ros2', 'bag', 'info', bag], text=True)
start = float(re.search(r'Start:.*\((\d+\.\d+)\)', info).group(1))
t0 = json.load(open(js))['timing_started_epoch']
print(max(0.0, round(t0 - start - 4.0, 2)))
PY
)
MAP=$EXP/project/maps/berlin/berlin.yaml
ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$MAP -p use_sim_time:=true > $W/map.log 2>&1 &
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -p autostart:=true -p "node_names:=['map_server']" -p use_sim_time:=true > $W/lc.log 2>&1 &
ros2 run robot_state_publisher robot_state_publisher --ros-args --params-file $W/robot.yaml -r /robot_description:=/ego_robot_description > $W/rsp.log 2>&1 &
python3 $EXP/project/rviz_safe.py run --fullscreen off -- rviz2 -d $W/berlin.rviz --ros-args -p use_sim_time:=true > $W/rviz.log 2>&1 &
python3 /compare/report_feeder.py "$JSON" $W/live.json > $W/feeder.log 2>&1 &
sleep 2
ros2 run race_manager report $W/live.json --watch 0.5 > $W/report.log 2>&1 &
echo "READY $TAG offset=$OFF"
while [ ! -e /tmp/go_$TAG ]; do sleep 0.3; done
echo "PLAY $(date +%T)"
ros2 bag play "$BAG" --clock 100 --start-offset "$OFF" > $W/play.log 2>&1 &
PLAYPID=$!
# 재생 시작 시 RViz가 시간 점프로 화면을 초기화하면 맵이 지워진다 → 맵 서버를 다시 띄워 맵을 재발행
sleep 3
pkill -INT -f "[l]ifecycle_manager"; pkill -INT -f "[m]ap_server"; sleep 1
pkill -9 -f "[l]ifecycle_manager"; pkill -9 -f "[m]ap_server"
ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=$MAP -p use_sim_time:=true > $W/map2.log 2>&1 &
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -p autostart:=true -p "node_names:=['map_server']" -p use_sim_time:=true > $W/lc2.log 2>&1 &
wait $PLAYPID
echo "PLAYED $(date +%T)"
while [ ! -e /tmp/stop_$TAG ]; do sleep 0.5; done
cleanup
echo "STOPPED $TAG"
