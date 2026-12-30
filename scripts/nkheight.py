# -*- coding: utf-8 -*-
"""NK 지형의 봉우리 '높이'를 측정한다. 원고 4.3절의 기전 문장(가설)을 검증하기 위한 것.
지형 생성은 paper2_reanchor_nk_peaks_v1.ipynb의 make_nk_dataset과 같은 난수 순서를 그대로 따른다
(문자열/딕셔너리 생성만 생략). 봉우리 수를 저장된 결과와 대조해 동일성을 검산한다."""
import sys, pickle, itertools, numpy as np
sys.stdout.reconfigure(encoding="utf-8")

N, A, SCALE, DEAD = 4, 20, 8.0, 0.197
X = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int64)
CODE = np.arange(len(X))
W = [A ** (N - 1 - j) for j in range(N)]


def landscape(kint, seed):
    """make_nk_dataset과 동일한 난수 소비 순서: choice×4 -> exponential×4 -> permutation."""
    rng = np.random.default_rng(seed)
    sets = []
    for i in range(N):
        others = [j for j in range(N) if j != i]
        nbrs = [int(n) for n in rng.choice(others, size=kint, replace=False)]
        sets.append(tuple(sorted([i] + nbrs)))
    tables = [rng.exponential(scale=1.0, size=A ** (kint + 1)) for _ in range(N)]
    ranks = rng.permutation(N) + 1
    zw = 1.0 / ranks
    zw = zw / zw.sum()
    f = np.zeros(len(X))
    for i, S in enumerate(sets):
        idx = np.zeros(len(X), dtype=np.int64)
        for pos, j in enumerate(S):
            idx += X[:, j] * (A ** pos)
        f += zw[i] * tables[i][idx]
    f = np.where(f <= np.quantile(f, DEAD), 0.0, f)
    return (f - f.min()) / (f.max() - f.min()) * SCALE


def peaks_mask(f):
    """이웃 76개보다 모두 높은 칸 (원 노트북 nk_peak_count와 같은 strict > 규칙)."""
    is_max = np.ones(len(f), bool)
    for j in range(N):
        xj = X[:, j]
        for b in range(A):
            m = xj != b
            is_max[m] &= f[m] > f[CODE[m] + (b - xj[m]) * W[j]]
    return is_max


def climb(f, starts):
    """최급상승 등반: 이웃 76개 중 가장 높은 곳으로, 더 오를 데 없을 때까지."""
    cur = starts.copy()
    for _ in range(200):
        bv, bn = f[cur], cur
        for j in range(N):
            xj = (cur // W[j]) % A
            for b in range(A):
                nb = cur + (b - xj) * W[j]
                v = f[nb]
                better = v > bv
                bv = np.where(better, v, bv)
                bn = np.where(better, nb, bn)
        if not (bn != cur).any():
            break
        cur = bn
    return f[cur]


if __name__ == "__main__":
    STORE = ("C:/Users/PC/1.SEOAH-YU/paper1_gb1/jupy/paper1_gb1_data/paper1_gb1/data/processed/"
             "gen_reanchor_nk_peaks_N4A20_Kint0-1-2-3_K100_esm-onehot_b800_n50_ckpt.pkl")
    res = pickle.load(open(STORE, "rb"))
    out, bad = {}, 0
    for n, (kint, inst) in enumerate(sorted(res)):
        f = landscape(kint, 9000 * kint + inst)
        pm = peaks_mask(f)
        ph = np.sort(f[pm])[::-1] / SCALE          # 봉우리 높이, 전역최댓값 대비
        if int(pm.sum()) != res[(kint, inst)]["peaks"]:
            bad += 1
        top = CODE[f >= np.quantile(f, 0.90)]      # 상위 10%에서 출발 (BO-EVO는 좋은 서열을 부모로 삼는다)
        hc = climb(f, top) / SCALE
        out[(kint, inst)] = dict(
            peaks=int(pm.sum()),
            peak_med=float(np.median(ph)), peak_p90=float(np.quantile(ph, 0.90)),
            peak_iqr=float(np.quantile(ph, .75) - np.quantile(ph, .25)),
            near_top=float((ph >= 0.99).mean()),   # 전역최댓값의 99% 이상인 봉우리 비율
            hc_med=float(np.median(hc)), hc_p90=float(np.quantile(hc, 0.90)),
            hc_sd=float(hc.std()), hc_hit=float((hc >= 1 - 1e-9).mean()),
            gain=float(np.quantile(hc, 0.90) - np.median(hc)),  # 운 좋은 재시작이 사 주는 높이
        )
        if n % 20 == 0:
            print(f"  [{n+1}/200] Kint={kint} inst={inst} 봉우리 {int(pm.sum())}", flush=True)
    print(f"봉우리 수 저장값과 불일치: {bad}개 / 200")
    pickle.dump(out, open("nk_height.pkl", "wb"))
    print("저장: nk_height.pkl")
