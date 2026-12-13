# analysis — 재현 검증·모델 비교·주행 기록 분석 (김태호)

깨끗한 `misys:forza_full` 컨테이너에 `install_final_demo.sh`를 설치한 뒤, 같은 Berlin·교수님 final_setting 조건에서
돌린 검증 실험과 분석 도구. 제출 주행 코드(`submission/`, `project/`)는 수정하지 않는다.

## model_comparison/ — 3개 모델 비교 (2026-12-13)
- `compare_setup.py`: 컨테이너 안에서 `submission/run_final_demo.py`의 **비교 전용 복사본** `run_compare.py`를 만든다
  (`--mode`/`--model` 옵션, 장애물 0개 허용, TLN은 `--raw`). 원본 실행기는 그대로 둔다.
- `run_one.sh NAME MODE MODEL N SEED BAG`: 1회 주행(헤드리스 180초) 후 공식 scorer 결과 한 줄 출력, 선택적으로 rosbag 기록.
- `batch*.sh`: 실제로 돌린 실행 순서(1차 12회 → CPU 간섭 없는 재측정 6회 → 장애물 5개 seed 확인 2회 → 녹화용 1회).
- `results.txt`: 원본 결과 기록. `3모델_성능비교_보고서_v2.pdf`: 정리본.
- 결론: frenet만 장애물 1·3개에서 7~8랩 무충돌. TLN 두 모델은 장애물 조건에서 모두 첫 바퀴 전 충돌.
  리스크: CPU 부하에 따른 제어 지연(100~250ms) 시 벽 충돌, 장애물 5개 출발 구간 간헐적 정체.

## replay/ — rosbag 재생 + 공식 기록판 재현
- `replay.sh BAG RESULT_DIR`: 맵·차량 모델·RViz·공식 `race_manager report`를 띄우고 `/tmp/go_<이름>` 생성 시 재생.
- `report_feeder.py`: 원래 주행의 race_result JSON을 `/clock`에 맞춰 랩 단위로 다시 써서 기록판이 실제 주행처럼 갱신되게 한다.
  값은 원본 JSON에서만 가져온다.
- 용도: 노트북(i7-1360P)에서는 RViz를 켠 실시간 주행 시 제어 지연이 커져, 헤드리스 주행을 기록한 뒤 재생으로 녹화했다.

## corner_slowdown/ — 코너 진입 감속 분석
- `slow_zone.py`: `live.jsonl`을 레이스라인 s 1m 구간으로 묶어 체류시간·실제 속도·MLP 원명령·안전 투영·예측 여유 집계.
- `side.py`: 감속 구간에서 차량의 횡방향 위치와 가까운 벽(안쪽/바깥쪽) 판정.
- `export_corner.py`, `corner_figs.py`: 그림 데이터 추출과 그림 생성.
- `코너감속_분석.pdf`: 결과. s 9~12m 우회전 진입부에서 랩당 약 3.4초, 안전 투영 개입 0%(MLP 출력 자체가 저속),
  차량이 바깥쪽으로 0.15m 밀리며 예측 벽 여유 0.16~0.29m로 최저.
