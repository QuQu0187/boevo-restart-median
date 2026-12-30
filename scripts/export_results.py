# -*- coding: utf-8 -*-
"""체크포인트(.pkl)를 사람이 읽을 수 있는 CSV로 내보낸다. 파이썬 버전이 바뀌어도 숫자가 남도록."""
import sys, pickle, csv
from pathlib import Path
import numpy as np
from scipy import stats

CTRL = Path(r"C:/Users/PC/AppData/Local/Temp/claude/s/802759186792/scratchpad/ctrl")
OUT = Path(r"C:/Users/PC/1.SEOAH-YU/repo_boevo_restart_median/results")
GMAX = 8.76196565571          # GB1 149k 측정 지형의 전역 최적 (정규화 fitness)
BUDGET, N0, NSEED = 800, 96, 50


def dump(ckpt, tag):
    res = pickle.load(open(ckpt, "rb"))
    Ks = sorted({k for k, _, _ in res})
    arms = sorted({a for _, a, _ in res})

    # 1) 시드별 원값
    with open(OUT / f"{tag}_perseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["K", "arm", "seed", "best_fitness", "picks", "restarts", "picks_per_restart", "sec"])
        for (K, a, s), r in sorted(res.items()):
            ppr = r["picks"] / r["restarts"] if r["restarts"] else ""
            w.writerow([K, a, s, f"{r['best']:.10f}", r["picks"], r["restarts"], ppr, f"{r['sec']:.1f}"])

    # 2) 라운드별 누적 최고 곡선
    with open(OUT / f"{tag}_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["K", "arm", "seed", "round", "evaluations", "cumulative_max"])
        for (K, a, s), r in sorted(res.items()):
            for i, (ev, cm) in enumerate(r["curve"]):
                w.writerow([K, a, s, i, ev, f"{cm:.10f}"])

    # 3) 조건별 요약
    def arr(K, a, key="best"):
        return np.array([res[(K, a, s)][key] for s in range(NSEED)])
    with open(OUT / f"{tag}_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["K", "arm", "n", "mean_best", "sd_best", "global_optimum_rate",
                    "mean_picks", "mean_restarts", "picks_per_restart_pooled", "mean_chain_len"])
        for K in Ks:
            for a in arms:
                v, p, rr = arr(K, a), arr(K, a, "picks"), arr(K, a, "restarts")
                w.writerow([K, a, NSEED, f"{v.mean():.6f}", f"{v.std(ddof=1):.6f}",
                            f"{(v >= GMAX - 1e-9).mean():.3f}", f"{p.mean():.1f}", f"{rr.mean():.1f}",
                            f"{p.sum()/rr.sum():.4f}" if rr.sum() else "inf",
                            f"{p.sum()/rr.sum():.4f}" if rr.sum() else "inf"])

    # 4) 짝지은 비교 전부
    with open(OUT / f"{tag}_paired.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["K", "arm_a", "arm_b", "mean_a", "mean_b", "diff", "p_twosided", "d_z"])
        for K in Ks:
            for i, a in enumerate(arms):
                for b in arms[i+1:]:
                    x, y = arr(K, a), arr(K, b); d = x - y
                    t, p = stats.ttest_rel(x, y)
                    dz = d.mean()/d.std(ddof=1) if d.std(ddof=1) > 0 else 0.0
                    w.writerow([K, a, b, f"{x.mean():.6f}", f"{y.mean():.6f}", f"{d.mean():+.6f}", f"{p:.3e}", f"{dz:+.4f}"])
    print(f"{tag}: {len(res)}회 -> perseed / curves / summary / paired CSV 4개", flush=True)


if __name__ == "__main__":
    jobs = [(CTRL/"ctrl_ckpt.pkl", "gen_freqmatched_control_gb1esm_b800_n50_K25-100-400"),
            (CTRL/"sweep_ckpt.pkl", "gen_restart_interval_sweep_gb1esm_b800_n50_K25-100")]
    for ck, tag in jobs:
        if ck.exists():
            dump(ck, tag)
        else:
            print(f"{tag}: 체크포인트 아직 없음", flush=True)
