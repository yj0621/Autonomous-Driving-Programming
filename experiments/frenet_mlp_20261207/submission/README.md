# Frenet MLP — 제출 후보 (검증 중)

> **주의:** 강사 배포 Berlin 출발 포즈 고정 `sim.yaml`이 아직 미수령 상태다.
> 이 이미지의 개발용 검증은 기존 공개 Berlin 지도 출발점만 사용한다.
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
한 실행기에서 원본 `f1tenth_gym_ros/gym_bridge`, 센서 localization, 고정 MLP,
원본 Race Manager 및 평가 모니터를 실행한다.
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
- `/home/misys/README.md`, `install_final_demo.sh`, `git_commit_history.txt`: 설치 및 이력.
- 원본 F1Tenth Gym 및 Race Manager 코드/설치 파일은 수정하지 않는다.

## [내부 조사가 요구되는 파일들]

소스 루트: `/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/`.

- `project/team_materials/tln_first_run/experiments/tln_fresh/revision_dynamic_v5/`
  (`frenet_mlp.py`, `frenet_mlp_weights.npz`, `frenet_guide.py`,
  `sampled_mpcc.py`, `inputs.py`, `geometry_from_scan.py`, `motion_decoder.py`,
  `collision_geometry.py`, `command_projection.py`, `forward_connector.py`, `live.py`).
- `project/sensor_localization.py`, `project/sensor_localization_core.py`
- `submission/run_final_demo.py`, `submission/sensor_relay.py`, `submission/installer_header.sh`
- `training/`: 학습 기록 및 코드 (주행에는 미사용).

Git 이력은 별도 파일에 전체 출력한다. 함수별 진짜 작성자 및 다른 팀원의
기여 내역은 팀원들이 직접 확인하고 보완해야 한다. 역사적 코드의 보존은
원 작성자에 대한 새로운 저작 표시가 아니다.

## [자체 평가 결과]

기존 2026-12-07 개발 평가에서 최고 랩 수를 기록했던 주행의 참고 수치:

| 장애물 | 최고 연속 무충돌 랩 수 | 그 주행의 best lap time |
|---|---:|---:|
| 1 | 9 | 17.90 s |
| 3 | 7 | 20.30 s |
| 5 | 7 | 18.96 s |

이는 이전 실험용 런타임 결과이며, 이 제출 후보의 공식 결과로 주장하지 않는다.

첫 원본 브리지 통합 버전의 개발 검증(동일 seed 601512)은 1개 장애물 1랩/93.657초,
3개 및 5개 장애물 0랩이었다. 3회 충돌 및 GT 구독 위반은 기록되지 않았으나,
센서 메시지 공백과 긴 정체가 발생했다. 원본 브리지를 바꾸지 않고 정확히 같은
관측 스캔과 추정 pose를 짝지어 전달하도록 수정했으며, 이 파일의 수치는 수정 전
버전의 결과이다. `initial_native_bridge_validation.json`에서 로그 요약을 확인한다.
공식 sim.yaml 및 최종 런타임 검증·영상과 일치하는 수치로 갱신해야 한다.
`final_demo.mp4`와 팀원별 발표 스크립트를 포함한 최종 발표 PDF는
아직 필수 제출 미완료 항목이다.
