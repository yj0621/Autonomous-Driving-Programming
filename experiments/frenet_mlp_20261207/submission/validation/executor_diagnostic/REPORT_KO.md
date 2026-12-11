# TimedBridge 통제 A/B 및 원본 실행기 원인 분해 — 2026-12-11

## 조건과 범위

고정된 `misys:final_demo` 이미지(65766c98515b…), Berlin 공개 지도 시작점,
seed 601512, 장애물 1개, 180초, 고정 MLP SHA-256
`4bf7aed332a019c7b9c9eaa64039cb38a0fd20925edd719dd7a57a2095280e9f`,
reliable registered LiDAR/estimated odometry pair, CPU, 추가 synthetic noise 없음.
모든 실험은 순차 실행했으며 처음 5개는 동일 CPU affinity 0–3 (4 physical cores).
6번째는 CPU affinity 제한만 제거한 보완 진단이다.

원본/TimedBridge A/B는 브리지 선택을 제외한 run_info와 선택된 Docker host
설정의 일치, 모든 시작 장애물 배치 일치까지 검증했다. 6회 모두 외부 평가
센서 관찰자만 추가했고, 주행 노드의 simulator GT 구독 감사와 비후진 명령은
통과했다. 6개의 종료 컨테이너에서 원본 gym_bridge.py와 scorer.py 해시가
기반 이미지와 동일했다. TimedBridge는 공식 제출용이 아닌 기존 개발 재현이다.

## 결과

| 방법 | 무충돌 랩 | 최고 랩타임 (s) | raw LiDAR Hz | 최대 LiDAR 수신 공백 (s) | 추정 odom Hz | 제어 횟수 | 충돌 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 원본 GymBridge (MultiThreaded) | 0 | — | 10.87 | 3.705 | 1.07 | 110 | 0 |
| 기존 TimedBridge | 9 | 16.970 | 100.00 | 0.014 | 19.98 | 1799 | 0 |
| 기존 TimedBridge, pacing/synchronous 비활성화 | 9 | 16.980 | 100.00 | 0.014 | 20.00 | 1800 | 0 |
| 원본 GymBridge 클래스 + SingleThreadedExecutor | 8 | 16.871 | 100.00 | 0.014 | 20.00 | 1800 | 0 |
| 원본 실행 파일 + DDS async pub | 0 | — | 13.71 | 3.208 | 1.46 | 158 | 0 |
| 원본 실행 파일 + CPU affinity 제한 없음 | 1 | 65.368 | 34.23 | 5.395 | 6.37 | 594 | 0 |

센서 메시지율은 평가 시작 이후 읽기 전용 진단 구독자가 실제로 받은 메시지 수/시간이다.
원본 실행기의 /drive 출력 9,003개 중 8,170개(90.75%)는 정지 명령(속도 절댓값
0.05m/s 이하)이고, 위치 정합 시도 450회는 모두 accepted였다. raw scan/IMU
수신 공백으로 추정 odom이 드물게 발행되어 안전 guard 때문에 정지한 증거다.
정확한 GIL/락 등 내부 저수준 원인은 별도 프로파일링 없이 단정하지 않는다.

## 실행기 원인과 규정

설치된 ROS Humble의 MultiThreadedExecutor 기본 worker 수는
multiprocessing.cpu_count()로 정하며 본 서버는 32개를 반환한다(CPU affinity
0–3이어도 동일). 원본 GymBridge는 두 10ms 타이머를 ReentrantCallbackGroup에서
돌린다. 관측한 원본 bridge process OS thread는 44개, 단일 executor는 12개
(DDS 등 포함)였다. 물리 페이싱이 없어도 9랩이고, 원본 클래스 자체를 상속/수정
없이 표준 단일 executor에 등록한 별도 실험에서 8랩이므로 성능 저하의 주요
분리 요인은 테스트 환경에서 executor 실행 방식이다. CPU 수만 늘리거나 DDS
비동기 발행을 쓰는 것만으로는 충분하지 않았다.

가장 작은 해결책은 제공된 GymBridge 클래스를 그대로 로딩해 표준
SingleThreadedExecutor에 등록하는 외부 실행기이다.
[진단 코드](diagnostics/native_single_executor.py)는 callback override, timer
override, 물리 스텝 변경, 추가 GT 토픽 발행이 전혀 없다. 제공 패키지 내용도
변경하지 않는다. 하지만 원본 패키지의 기본 entry point와 executor가 다르므로
공식 평가에서 외부 executor 사용이 허용되는지는 강사 확인이 필요하다.
승인되지 않으면 이 방식을 공식 제출에 넣지 않는다.

실습실 PC는 논리 CPU 16개(사용자 실측). 따라서 서버 결과만으로 실습실의
원본 실행기 동작을 보장하지 않는다. 공식 sim.yaml과 실제 Rootless Docker
환경에서 동일한 1/3/5 검증이 남아 있다. 이번 결과는 한 시드, 한 장애물 조건
원인 진단이며 제출 준비 완료나 다중 시드 성능을 주장하지 않는다.

## 재현·감사 아티팩트

- [요약 JSON](summary.json): 센서, 제어, 랩, 고정 설정, 해시
- [실험 manifest](manifest.json): 시드·이미지·조건·실행 순서
- [원본 실행기 증거](runtime_evidence.txt)
- 각 모드 폴더의 `delivery.csv`, `live.jsonl`, `evaluation_result.json`,
  `sensor_input_audit.json`, `diagnostic_sim_command.json`
- 표준 DDS 발행 모드 문서: https://raw.githubusercontent.com/ros2/rmw_fastrtps/humble/README.md

최종 이미지 `misys:final_demo` 및 기존 가중치/배포 아카이브는 변경하지 않았다.
