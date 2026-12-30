# -*- coding: utf-8 -*-
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v] = "12"
import sys, time, pickle, random
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

OUT = Path(r"C:/Users/PC/AppData/Local/Temp/claude/s/802759186792/scratchpad/ctrl")
CKPT = OUT / "ctrl_ckpt.pkl"
KS = [25, 100, 400]
ARM_NAMES = ["faithful", "median+all", "random+all"]
SEEDS = list(range(50))


def one(job):
    import boevo
    K, arm, s = job
    t0 = time.time()
    r = boevo.bo_evo(boevo.FULL, boevo.ESM, 800, random.Random(s), K=K, **boevo.ARMS[arm])
    r["sec"] = time.time() - t0
    return job, r


if __name__ == "__main__":
    sys.path.insert(0, str(OUT))
    jobs = [(K, a, s) for K in KS for a in ARM_NAMES for s in SEEDS]
    res = pickle.load(open(CKPT, "rb")) if CKPT.exists() else {}
    todo = [j for j in jobs if j not in res]
    print(f"전체 {len(jobs)}회 중 {len(todo)}회 실행", flush=True)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for f in as_completed(futs):
            job, r = f.result()
            res[job] = r; n += 1
            if n % 15 == 0 or n == len(todo):
                pickle.dump(res, open(CKPT, "wb"))
                el = time.time() - t0
                print(f"[{n}/{len(todo)}] 경과 {el/60:.1f}분, 잔여 약 {el/n*(len(todo)-n)/60:.1f}분", flush=True)
    pickle.dump(res, open(CKPT, "wb"))
    print(f"완료 {(time.time()-t0)/60:.1f}분", flush=True)
