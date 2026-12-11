# Frenet MLP — 제출 후보 (검증 중)

> **주의:** 강사 배포 Berlin 출발 포즈 고정 `sim.yaml`이 아직 미수령 상태다.
> 이 이미지의 개발용 검증은 기존 공개 Berlin 지도 출발점만 사용한다.
> 원본 GymBridge 클래스의 외부 단일 Executor 실행에 대한 강사 확인도 아직 없다.
> 최종 제출 준비 완료를 의미하지 않는다.

## 목차

- [레이스 스택 사용법]
- [변경 사항들]
- [내부 조사가 요구되는 파일들]
- [자체 평가 결과]

## [레이스 스택 사용법]

### Rootless Docker PC

완성 이미지 아카이브를 전달받아 일반 사용자 계정에서 실행한다.
`sudo docker`는 사용하지 않는다.

```bash
docker load -i final_demo.tar.gz
docker image ls misys:final_demo
```

### Headless 개발 검증 (강사 공식 sim.yaml 미수령 시)

```bash
docker run --rm -it --network none --entrypoint bash misys:final_demo
cd /home/misys
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
bash ./run_final_demo.sh --development-start --stress --obstacles 1 --seed 601512 --output /home/misys/eval_1
```

3개, 5개 장애물에도 동일한 모드와 고정 모델 사용. 결과는 각 지정 폴더의
`evaluation_result.json`, `sensor_input_audit.json`, `live.jsonl`에 남는다.

### 공식 주행 (강사 sim.yaml 수령 및 재검증 후)

공식 설정 파일을 컨테이너 안의 `/home/misys/official_sim.yaml`에 배치한다.
실습실에서 제공한 seed와 장애물 개수만 변경한다.
```bash
cd /home/misys
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
bash ./run_final_demo.sh --sim-config /home/misys/official_sim.yaml --obstacles 1 --seed <강사_seed> --output /home/misys/eval_1
```
(위 꺾쇠 표현은 실제 seed 값으로 바꾼다.) `--stress`는 개발 검증에서만 허용한다.
공식 시험의 센서 노이즈는 외부 제공 센서에 적용된 상태로 사용한다.
위치 추정 결과에 사용된 LiDAR 스캔을 같은 센서 stamp로 재전달해 MLP의 관측 쌍을 동기화한다.
한 실행기에서 원본 설치 패키지의 `GymBridge` 클래스를 표준 ROS 2
`SingleThreadedExecutor`에 직접 등록하고, 센서 localization, 고정 MLP,
원본 Race Manager 및 평가 모니터를 실행한다. 실행기는 simulator의 subclass,
callback/timer override, physics step 변경, 추가 GT 발행을 하지 않는다.
강사가 외부 executor 사용을 허용하는지 확인한 후 공식 주행에 사용한다.
기존 `timed_bridge.py`는 역사적 실험 기록이며 제출 후보 실행기에 사용되지 않는다.
### RViz GUI (실습실 PC의 X11 터미널에서 실행)

호스트에 `xauth`가 있고 DISPLAY가 유효한 경우, X11 인증을 별도 임시 파일로
전달한다. 다른 사용자에게 전체 X 서버 접근을 개방하는 `xhost +`는 사용하지 않는다.
저장된 결과를 재사용하지 말고 각 주행에서 새 출력 폴더를 지정한다.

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
# 컨테이너에서 위 레이스 실행기에 --rviz 옵션 추가.
# exit로 컨테이너 종료 후 호스트에서:
rm -f "$AUTHDIR/Xauthority"
rmdir "$AUTHDIR"
```

서버의 headless 검증과 별도로 실습실 Rootless Docker/X11에서 표시를 확인해야 한다.

### 깨끗한 강사 이미지에 같은 코드 설치

`install_final_demo.sh`는 압축 소스 및 Git 이력을 포함한 자체 포함 설치 스크립트다.
강사 원본 `misys:forza_full` 컨테이너의 내부 root로 실행한다.

```bash
# 호스트: 새 원본 컨테이너 생성
docker run --name frenet_install_check -dit --network none --entrypoint bash misys:forza_full
docker cp install_final_demo.sh frenet_install_check:/tmp/install_final_demo.sh
docker exec -u 0 frenet_install_check bash /tmp/install_final_demo.sh
docker exec frenet_install_check bash /home/misys/run_final_demo.sh --help
```

기존 팀/타인 컨테이너를 건드리지 않는다.

## [변경 사항들]

- `/home/misys/frenet_mlp_source`: 팀 코드의 독립 Git checkout과 모델/설정/실험 기록.
- `.../race_stack/stack_master/maps/berlin` 및 설치 경로: Berlin 공개 지도 자산 추가.
- `/home/misys/run_final_demo.sh`: 컨테이너 내 실행기.
- `submission/native_single_executor.py`: 제공된 원본 GymBridge 클래스를 그대로
  실행하는 표준 단일 Executor. 원본 패키지 파일, 타이머, 스텝은 건드리지 않는다.
- `project/sensor_localization_core.py`: map-consistent pose의 자유 공간 여부와
  controller의 footprint 안전 검사를 분리. 기존 12cm center 조건 제거;
  점유 중심과 낮은 LiDAR 정합 품질은 거부하며 controller 안전 검사 변경 없음.
- `/home/misys/README.md`, `install_final_demo.sh`, `git_commit_history.txt`: 설치 및 이력.
- 원본 F1Tenth Gym 및 Race Manager 코드/설치 파일은 수정하지 않는다.

## [내부 조사가 요구되는 파일들]

소스 루트: `/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/`.

- `project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5/`
  (`frenet_mlp.py`, `frenet_mlp_weights.npz`, `frenet_guide.py`,
  `sampled_mpcc.py`, `inputs.py`, `geometry_from_scan.py`, `motion_decoder.py`,
  `collision_geometry.py`, `command_projection.py`, `forward_connector.py`, `live.py`).
- `project/sensor_localization.py`, `project/sensor_localization_core.py`
- `submission/run_final_demo.py`, `submission/native_single_executor.py`,
  `submission/sensor_relay.py`, `submission/installer_header.sh`
- `tests/test_localization_center_clearance.py`: 정적 지도 근접/점유 중심 회귀 검사.
- `training/`: 학습 기록 및 코드 (주행에는 미사용).

Git 이력은 별도 파일에 전체 출력한다. 함수별 진짜 작성자 및 다른 팀원의
기여 내역은 팀원들이 직접 확인하고 보완해야 한다. 역사적 코드의 보존은
원 작성자에 대한 새로운 저작 표시가 아니다.

## [자체 평가 결과] — 개발 검증 참고값

동일 고정 모델, seed 601512, 공개 Berlin 시작점, 기존 개발용 IMU/odom noise,
원본 GymBridge + 단일 Executor + 개선 Localization 소스의 읽기 전용 overlay
검증(2026-12-11), 3개 장애물 조건 각각 180초 한 번:

| 장애물 | 최고 연속 무충돌 랩 수 | 같은 주행의 최고 랩타임 |
|---|---:|---:|
| 1 | 8 | 16.739 s |
| 3 | 7 | 18.601 s |
| 5 | 7 | 21.059 s |

- obs1_highest_lap_count=8, obs1_best_lap_time=16.739 s
- obs3_highest_lap_count=7, obs3_best_lap_time=18.601 s
- obs5_highest_lap_count=7, obs5_best_lap_time=21.059 s

세 주행 충돌 0건 및 위치 정합 10803/10803 성공. 비교 및 원인:

- `validation/executor_diagnostic/`: 원본 멀티스레드 센서 공백 원인 분리.
- `validation/localization_development/`: 12cm 근접 clearance 때문에 거부된
  정합 339건, 저장 스캔 96개 재생 검증, 세 조건 회복 기록.

위 수치는 이미지 자체에서 공식 평가를 진행한 것이 아니다. 이미지 재검증
결과 및 공식 설정/최종 영상과 일치하는 수치로 최종 README와 발표 자료를
갱신해야 한다. `final_demo.mp4`와 발표자별 스크립트를 포함한 최종 PDF는
아직 미완료이다. 실습실 Rootless Docker 직접 확인 및 강사 승인도 미완료이다.
