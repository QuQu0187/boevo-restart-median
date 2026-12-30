# -*- coding: utf-8 -*-
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "12"
import sys, time, pickle, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
sys = __import__("sys"); sys.stdout.reconfigure(encoding="utf-8")

OUT = Path(r"C:/Users/PC/AppData/Local/Temp/claude/s/802759186792/scratchpad/ctrl")
CKPT = OUT / "sweep_ckpt.pkl"
KS = [25, 100]
SEEDS = list(range(50))


def one(job):
    import boevo_sweep as B
    K, arm, s = job
    t0 = time.time()
    r = B.bo_evo(B.FULL, B.ESM, 800, random.Random(s), K=K, **B.ARMS[arm])
    r["sec"] = time.time() - t0
    return job, r


RAW = Path(r"C:/Users/PC/1.SEOAH-YU/paper1_gb1/jupy/paper1_gb1_data/paper1_gb1/data/processed"
            ) / "gen_reanchor_2x2_esm_budget800_n50_K25-100-400_raw.pkl"


def check(K, kw, stored_name, seed=2):
    """손으로 옮겨 적은 상수가 아니라 저장된 원본 파일과 직접 대조한다."""
    import boevo_sweep as B
    want = float(pickle.load(open(RAW, "rb"))["res"][K][stored_name][seed])
    got = B.bo_evo(B.FULL, B.ESM, 800, random.Random(seed), K=K, **kw)["best"]
    ok = abs(got - want) < 1e-9
    print(f"  check K={K} {kw['reset_rule']}: {got!r} vs stored {want!r} -> {'OK' if ok else 'MISMATCH'}", flush=True)
    return ok


if __name__ == "__main__":
    sys.path.insert(0, str(OUT))
    import boevo_sweep as B
    print("verify: 규칙 추가본이 저장된 원본과 같은 값을 내는가", flush=True)
    okay = all([
        check(25, dict(reset_rule="2x", pool_mode="last_batch"), "BO-EVO faithful"),
        check(100, dict(reset_rule="median", pool_mode="all"), "median+all"),
        check(400, dict(reset_rule="2x", pool_mode="last_batch"), "BO-EVO faithful"),
    ])
    if not okay:
        sys.exit("재현 실패: 중단")
    jobs = [(K, a, s) for K in KS for a in B.ARMS for s in SEEDS]
    res = pickle.load(open(CKPT, "rb")) if CKPT.exists() else {}
    todo = [j for j in jobs if j not in res]
    print(f"\n스윕 {len(jobs)}회 중 {len(todo)}회 실행 (n = {B.NS})", flush=True)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for f in as_completed(futs):
            job, r = f.result(); res[job] = r; n += 1
            if n % 20 == 0 or n == len(todo):
                pickle.dump(res, open(CKPT, "wb"))
                el = time.time() - t0
                print(f"[{n}/{len(todo)}] 경과 {el/60:.1f}분, 잔여 약 {el/n*(len(todo)-n)/60:.1f}분", flush=True)
    pickle.dump(res, open(CKPT, "wb"))
    print(f"SWEEP_DONE {(time.time()-t0)/60:.1f}min", flush=True)
