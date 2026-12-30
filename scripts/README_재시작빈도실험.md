# 재시작 빈도 실험 (2026-12-30)

검토 의견 P0-08(빈도 혼입)과 P0-13(단일 지표)에 답하려고 돌린 실험이다.

## 왜 돌렸나

- **P0-08**: 중앙값 규칙은 2× 규칙보다 훨씬 자주 재시작한다. 그러면 성능 향상이
  "불확실도를 본 시점 선택" 때문인지 "그냥 자주 끊어서"인지 구분되지 않는다.
  불확실도를 보지 않고 같은 빈도로 끊는 대조군이 필요하다.
- **P0-13**: 지표가 최종 최고 성능 하나뿐이다. 라운드별 누적 최고 곡선을 같이 기록한다.

## 반드시 지킬 것: 스레드 수

**`OMP_NUM_THREADS=12` (와 OPENBLAS/MKL/NUMEXPR 동일) 로 돌려야 한다.**

GP가 푸는 800x800 행렬 분해는 스레드 수에 따라 덧셈 순서가 달라지고, 부동소수점
마지막 자리가 바뀐다. 그 차이가 후보 8개의 argmax를 뒤집으면 사슬 전체가 다른 길로 간다.
실제로 스레드를 1개로 묶고 돌렸더니 저장된 논문 값과 K=25에서 50개 중 6개,
K=100에서 4개 시드가 달라졌다. 같은 시드 하나로 확인한 결과:

    기본/12 스레드 : 7.312656   <- 노트북 저장값과 일치
    1 스레드       : 8.761966   <- 갈라짐

노트북(Jupyter)은 기본값(코어 수 12)으로 돌았으므로 12로 맞춘다. 이 값을 바꾸면
기존 결과와 비교할 수 없는 숫자가 나온다. **첫 실행분은 이 이유로 폐기했다.**

## 파일

    scripts/boevo.py         BO-EVO 본체. paper2_reversal_embedding_v8 의 bo_evo_faithful 과
                             같은 코드 + (1) reset_rule="random" (2) 라운드별 곡선 기록
                             (3) picks/restarts 계수. 기존 조건의 수치는 그대로 재현된다.
    scripts/boevo_sweep.py   위에 reset_rule="every_n" (정확히 n걸음마다 끊기) 추가
    scripts/run_ctrl.py      본 실험 450회 (faithful / median+all / random+all x K25,100,400 x 50시드)
    scripts/run_sweep.py     스윕 600회 (n=1,2,4,8,16,64 x K25,100 x 50시드)
    scripts/export_results.py  체크포인트 -> CSV 4종

    results/gen_freqmatched_control_gb1esm_b800_n50_K25-100-400_*.csv
    results/gen_restart_interval_sweep_gb1esm_b800_n50_K25-100_*.csv
        _perseed  시드별 원값 (최종 성능, picks, restarts)
        _curves   라운드별 누적 최고 (P0-13 곡선용)
        _summary  조건별 평균, 전역최적 도달률, 선택당 재시작
        _paired   모든 쌍의 짝지은 t 검정 (diff, p, d_z)

## 설정

    지형        GB1 149,361개 측정값 (gb1_full.csv)
    표현        ESM 임베딩 20차원 (esm_embed_table.pkl)
    예산        총 800 (초기 무작위 96 + 신규 704)
    시드        0~49, 세 조건이 같은 시드를 쓴다 (초기 96개 집합이 동일 -> 짝지은 비교)
    전역 최적   8.76196565571

    faithful    reset_rule=2x,     pool_mode=last_batch   (원저자 설정)
    median+all  reset_rule=median, pool_mode=all          (논문 제안)
    random+all  reset_rule=random, pool_mode=all, p=0.47  (대조군. 불확실도를 보지 않음)
    everyN+all  reset_rule=every_n, pool_mode=all         (스윕. 정확히 n걸음마다)

p=0.47 은 중앙값 규칙의 실측 발동률(선택 2.13회당 1회)에 맞춘 값이다.

## 다시 돌리는 법

    cd scripts
    python -I run_ctrl.py      # 체크포인트가 있으면 남은 것만 이어서 돌린다
    python -I run_sweep.py     # 돌리기 전에 기존 결과 재현 검산을 먼저 한다
    python -I export_results.py

run_ctrl.py 는 15회마다, run_sweep.py 는 20회마다 체크포인트를 저장한다.
중간에 멈춰도 다시 실행하면 남은 것부터 이어서 돌린다.

## 소요 시간 (6워커, 12스레드, 12코어 PC)

    본 실험 450회   약 65분
    스윕 600회      약 90~120분
