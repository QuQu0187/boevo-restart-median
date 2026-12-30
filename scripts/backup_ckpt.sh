#!/bin/sh
# 실행 중인 체크포인트와 로그를 10분마다 영구 폴더로 복사한다 (스크래치패드가 지워져도 잃지 않도록)
S="C:/Users/PC/AppData/Local/Temp/claude/s/802759186792/scratchpad/ctrl"
R="C:/Users/PC/1.SEOAH-YU/repo_boevo_restart_median/results"
while :; do
  [ -f "$S/ctrl_ckpt.pkl" ]  && cp "$S/ctrl_ckpt.pkl"  "$R/gen_freqmatched_control_gb1esm_b800_n50_K25-100-400_ckpt.pkl"
  [ -f "$S/sweep_ckpt.pkl" ] && cp "$S/sweep_ckpt.pkl" "$R/gen_restart_interval_sweep_gb1esm_b800_n50_K25-100_ckpt.pkl"
  [ -f "$S/run.log" ]   && cp "$S/run.log"   "$R/../scripts/run_ctrl.log"
  [ -f "$S/sweep.log" ] && cp "$S/sweep.log" "$R/../scripts/run_sweep.log"
  sleep 600
done
