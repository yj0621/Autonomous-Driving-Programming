# Localization 근접 벽 유효성 검사 수정 및 1·3·5 개발 검증

## 1. 원인 검증

이전 단일 Executor 3장애물 run은 3랩, 평가 시작 85.36s 이후 94.69초간
추정 odom/MLP 제어가 끊겼다. raw LiDAR/IMU는 100Hz로 정상이었다.
마지막 저장 스캔의 map 정합 재생에서도 자유 공간 중심 clearance가 약
0.13m까지 감소했다.

동일 seed/노이즈/출발점으로 기존 Localization 코드에 관측 기록만 추가하여
3장애물 run을 반복했다. 이 repeat는 정체를 회복하여 7랩/19.169s를 기록했으므로
이전 95초 정체가 반드시 재현되는 deterministic failure라고 주장하지 않는다.
그러나 339건의 정합 거부를 재현했고, **339/339건이 오직 clearance > 0.12m
조건에 의해 거부**되었다. 모두 map 일치율 ≥0.55, median error <0.16m를
충족했고 추정 중심도 signed-field 기준 양의 clearance를 가졌다.

첫 거부의 예: inlier fraction 0.70677, median map distance 0.12739m,
center clearance 0.02131m. 실제 저장된 LiDAR points/prediction 96개를
오프라인 재생하자 기존 거부 결정이 모두 재현되었고, 수정 후 96개 모두
수용됐다. 정합 pose 계산값은 모두 동일했다.

## 2. 수정

`sensor_localization_core.py`에서 정합 품질 기준은 그대로 두고
signed-field center clearance > 0.0 (자유 공간)을 위치 추정 유효성 기준으로
사용한다. 임의의 12cm clearance를 pose validity에서 제거했다.
이것은 차량의 전체 footprint가 안전하게 주행 가능하다는 의미가 아니다.
Frenet/MLP의 기존 footprint clearance, 경로 및 제동 projection, 센서 freshness
guard는 모두 변경하지 않았다. 음수/0 clearance(지도 내 점유/경계) 또는
부정확한 정합은 여전히 거부한다.

회귀 테스트 4개(근접 자유공간, 점유 중심, 기존 정상 pose, 불충분/잘못된 scan)
통과. 일반 합성 지도를 사용하며 Berlin 좌표나 구간별 조건은 없다.
진단 로깅은 외부 읽기 전용 테스트 복사본에만 추가했다.
작업 브랜치에는 검증된 core 수정과 회귀 테스트가 반영됐다.

## 3. 결과

Seed 601512, provisional public Berlin start, 역사적 fixed sensor noise,
원본 GymBridge 클래스 + SingleThreadedExecutor, 동일 MLP/설정/CPU affinity,
180초/10랩 제한, 서로 다른 장애물 수 1/3/5만 바꾸어 순차 실행.
실습실 공식 시드/공식 sim.yaml은 미사용.

| 장애물 | 기존 TimedBridge (랩/최고 s) | 이전 원본 SingleThreaded (랩/최고 s) | 수정 후 (랩/최고 s) | 충돌 |
|---|---:|---:|---:|---:|
| 1 | 8 / 16.720 | 8 / 17.901 | 8 / 16.739 | 0 |
| 3 | 7 / 20.730 | 3 / 22.441 | 7 / 18.601 | 0 |
| 5 | 7 / 19.760 | 7 / 18.653 | 7 / 21.059 | 0 |
| 총 랩 | 22 | 18 | 22 | 0 |

3개 장애물의 개선 전 진단 반복은 7랩/19.169s로, 이전 3랩 run과
결과에 변동이 있었음(후자만 골라 개선 효과를 과장하지 말 것).
수정 후 세 run에서 각 3601회 위치 정합 모두 수용(합계 10803/10803),
3개 조건에서는 clearance 0.11955m, inlier 0.8593, median 0.0378m인
기존 threshold 거부 대상이 실제 주행에서 정상 수용됐다.
3개 조건 추정 odom terminal gap은 0.047s이며 장기 정체가 재현되지 않았다.
5개 조건은 기존보다 최고 랩타임이 1.299초 느렸지만 랩 수와 무충돌은 유지했다.
하나의 개발 seed만을 테스트했으므로 다른 장애물 배치 및 비공개 노이즈
일반화나 모든 localisation failure 해결을 확정하지 않는다.

## 4. 불변성 감사

- 3회 모두 원본 simulator 및 race manager 관련 source/install 542개
  SHA-256 전수 확인, 원본 기반 이미지와 일치.
- 3회 모두 frozen MLP/planner manifest 7개 파일 SHA-256 일치, 동일 MLP weight.
- 동일 candidate localizer/core SHA, fixed run config, GT 구독 감사 통과,
  음수 목표 속도 0, 충돌 0. 역사적 공통 랩 obstacle signature 일치.
- 기존 `misys:final_demo` Docker 태그/아카이브는 변경하지 않았다.
- 강사 공식 sim.yaml 및 외부 executor 승인, 실제 실습실 Rootless Docker,
  최종 제출물 여전히 미확인. 개발 검증 결과이며 제출 준비 완료 증거 아님.

## 아티팩트

- `clearance_diagnosis.json`, `replay_clearance.py`: 재현 및 오프라인 반사실
- `summary.json`, `diagnostic_summary.json`: candidate 결과 및 rejection
- `candidate_obs{1,3,5}/`: 주행, 로그, localization_diagnostics, GT audit
- `protected_verification.json`, `frozen_verification.json`, `layout_verification.json`
- `baseline/`: 수정 전 계측 반복 run
