# Frenet MLP — 2026-12-11 강사 최신 설정 반영 제출 후보

> 강사 제공 `final_setting.tar.gz`(2026-12-11)을 그대로 설치했다.
> 원본 GymBridge 클래스의 외부 ROS 2 SingleThreadedExecutor 사용 허용 여부와
> 실습실 Rootless Docker 검증은 아직 확인 필요하다. 제출 완료를 의미하지 않는다.

## 목차

- [레이스 스택 사용법]
- [변경 사항들]
- [내부 조사가 요구되는 파일들]
- [자체 평가 결과]

## [레이스 스택 사용법]

### Rootless Docker PC

일반 사용자 터미널에서 전송 받은 이미지 및 체크섬을 확인하고 설치한다.

```bash
sha256sum -c final_demo.tar.gz.sha256
docker load -i final_demo.tar.gz
docker images misys:final_demo
```

### Headless 개발 검증 (공식 출발 설정 + 기존 고정 개발 노이즈)

```bash
docker run --rm -it --network none --entrypoint bash misys:final_demo
cd /home/misys
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
bash ./run_final_demo.sh --stress --obstacles 1 --seed 601512 --output /home/misys/eval_1
```

3·5 장애물도 같은 고정 모델과 파라미터로 실행하고, 각 run마다 새 출력 폴더를
지정한다. 출력 저장이 필요하면 `--rm` 대신 이름을 지정해 컨테이너 종료 후
`docker cp <container>:/home/misys/eval_1 .`를 사용한다.

### 공식 주행

기존 `--development-start`/외부 sim.yaml 옵션은 사용하지 않는다.
실행기가 설치된 강사 공식 sim.yaml과 패키지 해시를 확인하고 알려진 출발점
(6.082, -10.535, -1.7291)으로 초기화한다. 아래 seed 숫자는 실습실에서 전달받은
실제 seed로 바꾼다. 공식 외부 센서 노이즈가 적용되므로 `--stress`는 사용하지 않는다.

```bash
cd /home/misys
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
bash ./run_final_demo.sh --rviz --obstacles 1 --seed 601512 --output /home/misys/eval_official_1
```

한 실행기에서 제공된 원본 GymBridge 클래스를 표준 ROS 2
SingleThreadedExecutor에 직접 등록하고, 센서 localization, 고정 MLP,
원본(강사 최신 배포본) Race Manager, RViz 및 공식 report 창을 함께 구동한다.
시뮬레이터 subclass, callback/timer override, physics step 변경 및 추가 GT
발행은 없다. 강사 확인 후 외부 executor 사용 방식을 공식 채택한다.

**새 세션 규칙**: 기존 2026-11-27 안내의 최초 충돌 종료/전체 최대 10랩
방식 대신 최신 제공 scorer에 따라 첫 결승선 통과부터 총 180초, 각각
최대 10랩인 무충돌 세션을 기록한다. 충돌 시 전체 모니터는 종료하지 않는다.
운영자는 충돌 위치보다 레이스 진행거리 s 기준 엄격히 3m 이상 뒤쪽
(공급된 코드 조건 s_new < s_hit - 3.0)에 RViz의 **2D Pose Estimate**로
재배치할 수 있다. 재출발 후 partial lap은 세션 집계에 포함되지 않으며
180초 시계는 초기화되지 않는다. 자동 후진, 자동 reset, 장애물 위치의
운영자 조절은 없다. 앞쪽 재배치로 새 세션을 얻을 수 없다.

최종 결과는 출력 폴더의 `evaluation_result.json`에 기록한다. 가장 높은
lap_count를 달성한 동일 session의 best_lap만 선택하고, 동률은 더 빠른
best_lap으로 선택한다. 원본 scorer의 전체 세션 간 글로벌 fastest lap은
다른 세션의 lap_count와 섞지 않는다.

### RViz GUI (실습실 X11 터미널)

유효한 DISPLAY와 xauth가 있을 때 별도 권한 파일을 전달한다.
다른 사용자에게 전체 X 서버 접근을 열어 주는 `xhost +`는 사용하지 않는다.

```bash
AUTHDIR=$(mktemp -d)
touch "$AUTHDIR/Xauthority"
xauth nlist "$DISPLAY" | sed -e 's/^..../ffff/' | xauth -f "$AUTHDIR/Xauthority" nmerge -
chmod 644 "$AUTHDIR/Xauthority"
docker run --rm -it --network none \
  -e DISPLAY="$DISPLAY" -e XAUTHORITY=/tmp/frenet.Xauthority \
  -e QT_X11_NO_MITSHM=1 -e LIBGL_ALWAYS_SOFTWARE=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$AUTHDIR/Xauthority:/tmp/frenet.Xauthority:ro" \
  --entrypoint bash misys:final_demo
# 컨테이너에서 --rviz 옵션으로 실행.
# exit 후 호스트에서 임시 Xauthority 삭제
rm -f "$AUTHDIR/Xauthority"
rmdir "$AUTHDIR"
```

실제 실습실 Rootless/X11 환경에서 표시를 확인해야 한다.

### 깨끗한 강사 이미지에 설치

`install_final_demo.sh`는 압축 Git checkout, 가중치, 강사 tar.gz를 포함한
자체 포함 설치 스크립트다. 원본 `misys:forza_full` 컨테이너 내부 root로 실행한다.

```bash
docker run --name frenet_install_check -dit --network none --entrypoint bash misys:forza_full
docker cp install_final_demo.sh frenet_install_check:/tmp/install_final_demo.sh
docker exec -u 0 frenet_install_check bash /tmp/install_final_demo.sh
docker exec frenet_install_check bash /home/misys/run_final_demo.sh --help
```

기존 타인 컨테이너에는 적용하지 않는다.

## [변경 사항들]

- `/home/misys/frenet_mlp_source`: 독립 Git checkout, 고정 모델 및 실행기.
- Berlin 공개 지도 자산을 source/설치 경로에 추가.
- 강사 배포 `final_setting.tar.gz`를 byte-for-byte 적용. SHA-256
  `261cfdabd44afb909d8901828b94cf36db66651fb43f18a10dcc7fda30ac342a`.
  다섯 파일은 source/설치 경로 양쪽 동일:
  - `stack_master/config/SIM/sim.yaml`
  - `utilities/nodes/race_manager/config/race_manager_params.yaml`
  - `race_manager/{obstacle_spawner,report,scorer}.py`
- 우리 측 `submission/session_evaluation_monitor.py`: 공식 scorer JSON의
  동일 세션 지표를 읽는 외부 monitor. 내부 scorer 수정 없음.
- `submission/native_single_executor.py`: 원본 GymBridge 클래스만 표준 단일
  Executor에 등록. 기존 TimedBridge는 역사적 코드이며 실제 실행되지 않는다.
- `project/sensor_localization_core.py`: 위치 추정의 자유 공간 유효성과
  기존 차량 footprint 안전 검사 분리.
- `/home/misys/run_final_demo.sh`, README, 설치 스크립트, Git 이력.

F1Tenth Gym 내부와 강사 제공 Race Manager 내용을 우리 스스로 수정하지 않는다.

## [내부 조사가 요구되는 파일들]

소스 루트 `/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/`.

- `project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5/`:
  Frenet MLP, weights, planner, inputs, motion/clearance projection, live.
- `project/sensor_localization.py`, `project/sensor_localization_core.py`.
- `submission/run_final_demo.py`, `submission/native_single_executor.py`,
  `submission/session_evaluation_monitor.py`, `submission/sensor_relay.py`,
  `submission/installer_header.sh`, `submission/apply_instructor_settings.sh`,
  `submission/instructor_release.py`.
- `tests/test_localization_center_clearance.py`, `tests/test_session_eval.py`.
- `training/`, `submission/validation/`: 과거 학습/실험 근거.
- 강사 제공 tar 안의 코드 파일은 팀 기여 코드가 아니다.

팀원별 실제 작성자·기여내역은 팀원들이 확인하여 최종 보고서에 반영한다.
이력은 `/home/misys/git_commit_history.txt`에 포함된다.

## [자체 평가 결과]

이전 개선 이미지에서 공개 개발 seed 601512, 구버전 시작 설정으로 얻은
참고 결과는 1/3/5개 조건 각각 8/7/7랩, 17.331/18.910/19.931초였다.
이 수치는 최신 강사 설정의 공식 평가 또는 영상 결과가 아니다.
새 출발점와 session scoring 조건의 이미지 검증 결과를 별도 기록하고,
제출 전 실제 final_demo.mp4 및 발표 PDF와 동일한 자체평가 수치로 갱신한다.
