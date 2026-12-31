"""GP sigma saturation diagnostics for the trigger analysis of Section 4.4.

Extends paper2_gp_hyperparam_diag_v1.ipynb with the two quantities the RBF
argument needs: the distance from an unmeasured neighbour to its nearest
training sequence in units of the length scale, and the posterior sigma of
those neighbours divided by the prior standard deviation s_y * sqrt(1 + noise).
Everything else, including the seeds, is unchanged, so the columns of the
earlier run are reproduced exactly.

Run with OMP_NUM_THREADS=12; a different thread count changes the numbers.
"""
import random, time, pickle, itertools, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(r"C:\Users\PC\1.SEOAH-YU")
GB1_DIR = ROOT / "paper1_gb1" / "jupy" / "paper1_gb1_data" / "paper1_gb1" / "data" / "processed"
OUT_DIR = GB1_DIR
AA = "ACDEFGHIKLMNPQRSTVWY"


class BudgetExceededError(RuntimeError):
    pass


class Oracle:
    def __init__(self, full_dataset, budget=384):
        self._answers = full_dataset
        self.budget = budget
        self.spent = 0

    def query(self, xs):
        n = len(xs)
        if self.spent + n > self.budget:
            raise BudgetExceededError(f"예산 초과: 이미 {self.spent}/{self.budget} 사용, {n}개 더 요청함")
        missing = [x for x in xs if x not in self._answers]
        if missing:
            raise KeyError(f"오라클 정답지에 없는 후보 {len(missing)}개 (예: {missing[:3]})")
        self.spent += n
        return [self._answers[x] for x in xs]

    def remaining(self):
        return self.budget - self.spent


def cummax(ys):
    return np.maximum.accumulate(ys)


# ===== cell 3 =====
def make_gp():
    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 20)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 2))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)


def bo_evo_faithful(full_dataset, embed_table, budget, rng, n0=96, K=24,
                    n_children=8, beta=0.2, temp=10.0, reset_factor=2.0,
                    pool_mode="last_batch",  # last_batch=저자 / all=지금까지 측정 전체
                    reset_rule="2x",         # 2x=저자(불확실도 2배 초과) / median=ours식(러닝 중앙값 초과)
                    unseen_children=False):
    """GB1 v8의 bo_evo_faithful을 그대로 가져온 것 (한 글자도 안 바꿈)."""
    N = len(ALL_X[0])
    alphabet = sorted(set("".join(ALL_X)))
    oracle = Oracle(full_dataset, budget=budget)
    span = G_MAX - G_MIN

    def mutate(x):
        while True:
            chars = list(x)
            changed = False
            for i in range(N):
                if rng.random() < 1.0 / N:
                    chars[i] = rng.choice([a for a in alphabet if a != chars[i]])
                    changed = True
            if changed:
                return "".join(chars)

    seed = rng.sample(ALL_X, min(n0, oracle.remaining()))
    seed_y = oracle.query(seed)
    D = dict(zip(seed, seed_y))
    history = list(seed_y)
    last_x, last_y = list(seed), list(seed_y)

    while oracle.remaining() > 0:
        train_x = list(D.keys())
        gp = make_gp()
        gp.fit(np.stack([embed_table[x] for x in train_x]), [D[x] for x in train_x])

        w = np.exp(temp * (np.array(last_y) - G_MIN) / span)
        w = (w / w.sum()).tolist()

        def thompson():
            return last_x[rng.choices(range(len(last_x)), weights=w, k=1)[0]]

        k_this = min(K, oracle.remaining())
        seen = set(D.keys())
        batch, batch_set = [], set()
        state = thompson()
        init_unc = None
        tries, max_tries = 0, 80 * k_this
        uncs_round = []
        while len(batch) < k_this and tries < max_tries:
            tries += 1
            children, cset, c_tries = [], set(), 0
            while len(children) < n_children and c_tries < n_children * 30:
                c = mutate(state)
                c_tries += 1
                if c in embed_table and c not in cset and not (unseen_children and (c in seen or c in batch_set)):
                    cset.add(c)
                    children.append(c)
            if not children:
                state = thompson()
                init_unc = None
                continue
            means, stds = gp.predict(np.stack([embed_table[c] for c in children]), return_std=True)
            j = int(np.argmax(means + beta * stds))
            winner, unc = children[j], stds[j]
            state = winner
            if winner not in seen and winner not in batch_set:
                batch.append(winner)
                batch_set.add(winner)
            if init_unc is None:
                init_unc = unc
            uncs_round.append(unc)
            if (reset_rule == "median" and unc > np.median(uncs_round)) or \
               (reset_rule == "2x" and unc > reset_factor * init_unc):
                state = thompson()
                init_unc = None

        if len(batch) < k_this:
            for x in rng.sample(ALL_X, min(len(ALL_X), 40 * k_this)):
                if len(batch) >= k_this:
                    break
                if x not in seen and x not in batch_set:
                    batch.append(x)
                    batch_set.add(x)
        if not batch:
            break
        ys = oracle.query(batch)
        for x, y in zip(batch, ys):
            D[x] = y
        history.extend(ys)
        if pool_mode == "all":
            last_x, last_y = list(D.keys()), list(D.values())
        else:
            last_x, last_y = list(batch), list(ys)
    return D, history


make_gp_original = make_gp


NK_N, NK_A = 4, 20
NK_SCALE = 8.0
NK_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
DEAD_FRAC = 0.197  # GB1 실측 dead variant 비율 (BO-EVO 논문의 '컷오프'를 이 값으로 재현)


def make_nk_dataset(N, A, Kint, seed):
    """BO-EVO 원논문(Hu et al. 2023) Figure 5 방식으로 재구성: 지수분포 테이블 + Zipf 자리 가중 + dead cutoff.
    v1~v4의 균일분포 make_nk_dataset과 이름만 같고 내용은 새로 작성함 (이 셀 안에서만 유효)."""
    rng_np = np.random.default_rng(seed)
    sets = []
    for i in range(N):
        others = [j for j in range(N) if j != i]
        nbrs = [int(n) for n in rng_np.choice(others, size=Kint, replace=False)]
        sets.append(tuple(sorted([i] + nbrs)))
    # ① 지수분포 테이블 (논문: '균일분포 대신 지수분포에서 샘플')
    tables = [rng_np.exponential(scale=1.0, size=A ** (Kint + 1)) for _ in range(N)]
    # ② Zipf 가중 (논문: '자리별 기여도를 Zipf 분포로 가중' -- 정확한 순위 배정 방식은 논문에 명시 안 됨,
    #    여기서는 무작위 순열로 자리에 Zipf 순위를 배정하는 가장 단순한 가정을 씀)
    ranks = rng_np.permutation(N) + 1
    zipf_w = 1.0 / ranks
    zipf_w = zipf_w / zipf_w.sum()

    X = np.array(list(itertools.product(range(A), repeat=N)), dtype=np.int8)
    f = np.zeros(len(X))
    for i, S in enumerate(sets):
        idx = np.zeros(len(X), dtype=np.int64)
        for pos, j in enumerate(S):
            idx += X[:, j].astype(np.int64) * (A ** pos)
        f += zipf_w[i] * tables[i][idx]
    # ③ dead cutoff (논문: '저적합도 변이체를 기능 없음(0)으로 컷오프')
    thresh = np.quantile(f, DEAD_FRAC)
    f = np.where(f <= thresh, 0.0, f)
    f = (f - f.min()) / (f.max() - f.min()) * NK_SCALE
    strings = ["".join(NK_LETTERS[a] for a in row) for row in X]
    onehot = np.eye(A, dtype=np.float32)[X].reshape(len(X), N * A)
    return dict(zip(strings, f)), dict(zip(strings, onehot)), sets


# ===== cell 5 =====
LOG = []


class RecordingGP(GaussianProcessRegressor):
    def fit(self, X, y):
        super().fit(X, y)
        k = self.kernel_
        LOG.append({"n": len(y), "length_scale": float(np.atleast_1d(k.k1.length_scale)[0]),
                    "noise_level": float(k.k2.noise_level), "kernel": k})
        return self


def make_gp():
    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 20)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 2))
    return RecordingGP(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)


def single_mutant(v, r):
    i = r.randrange(len(v))
    a = r.choice([c for c in AA if c != v[i]])
    return v[:i] + a + v[i + 1:]


def step_distance(emb, keys, n=2000, seed=0):
    r = random.Random(seed)
    d = []
    for _ in range(n):
        v = r.choice(keys)
        u = single_mutant(v, r)
        if u in emb:
            d.append(float(np.linalg.norm(np.asarray(emb[v], float) - np.asarray(emb[u], float))))
    return float(np.median(d))


def sigma_contrast(D, emb, kernel, n=200, seed=0):
    r = random.Random(seed)
    xs = list(D.keys())
    X = np.stack([emb[x] for x in xs])
    y = np.array([D[x] for x in xs])
    gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True).fit(X, y)
    meas = r.sample(xs, min(n, len(xs)))
    nbrs, tries = [], 0
    seen = set(xs)
    while len(nbrs) < n and tries < 50 * n:
        u = single_mutant(r.choice(xs), r)
        tries += 1
        if u in emb and u not in seen:
            nbrs.append(u)
    _, s_meas = gp.predict(np.stack([emb[x] for x in meas]), return_std=True)
    Xnb = np.stack([emb[x] for x in nbrs])
    _, s_nb = gp.predict(Xnb, return_std=True)
    # 사전 사후 비교: 학습 전 표준편차는 y 척도 x sqrt(k(x,x)) = y_std x sqrt(1+noise)
    prior = float(gp._y_train_std) * float(np.sqrt(kernel(Xnb[:1], Xnb[:1])[0, 0]))
    # 후보에서 가장 가까운 학습 데이터까지의 거리 (한 걸음 거리와는 다른 양)
    dmin = np.sqrt(np.maximum(((Xnb[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0)).min(1)
    ell = float(np.atleast_1d(kernel.k1.length_scale)[0])
    return {"sigma_measured": float(np.median(s_meas)), "sigma_neighbor": float(np.median(s_nb)),
            "contrast": float(np.median(s_nb) / max(np.median(s_meas), 1e-12)),
            "neighbor_spread_p95_p5": float(np.percentile(s_nb, 95) / max(np.percentile(s_nb, 5), 1e-12)),
            "prior_sd": prior,
            "sat_neighbor": float(np.median(s_nb) / max(prior, 1e-12)),
            "sat_measured": float(np.median(s_meas) / max(prior, 1e-12)),
            "sat_nb_p05": float(np.percentile(s_nb, 5) / max(prior, 1e-12)),
            "dmin_median": float(np.median(dmin)),
            "dmin_over_ls": float(np.median(dmin) / max(ell, 1e-12)),
            "kcorr_nearest": float(np.exp(-(np.median(dmin) / max(ell, 1e-12)) ** 2 / 2))}


gb1 = pd.read_csv(GB1_DIR / "gb1_full.csv")
GB1_DS = dict(zip(gb1["variant"], gb1["fitness"]))
with open(GB1_DIR / "esm_embed_table.pkl", "rb") as f:
    GB1_ESM = pickle.load(f)
with open(GB1_DIR / "esm_embed_table_full160k.pkl", "rb") as f:
    ESM160 = pickle.load(f)
_eye = np.eye(20, dtype=np.float32)


def onehot_table(keys):
    return {s: _eye[[AA.index(c) for c in s]].reshape(-1) for s in keys}


GB1_OH = onehot_table(GB1_DS.keys())
print(f"GB1 {len(GB1_DS):,} / ESM149k {len(GB1_ESM):,} / ESM160k {len(ESM160):,}")

# 검산: 기록용 GP가 원본 GP와 같은 궤적을 내는가
ALL_X = list(GB1_DS.keys()); G_MIN = min(GB1_DS.values()); G_MAX = max(GB1_DS.values())
_mk = make_gp
make_gp = make_gp_original
_, h0 = bo_evo_faithful(GB1_DS, GB1_OH, 800, random.Random(3), K=100, reset_rule="2x", pool_mode="last_batch")
make_gp = _mk
LOG.clear()
_, h1 = bo_evo_faithful(GB1_DS, GB1_OH, 800, random.Random(3), K=100, reset_rule="2x", pool_mode="last_batch")
assert list(h0) == list(h1), "MISMATCH"
print(f"검산 통과: 기록용 GP = 원본 궤적 (라운드 {len(LOG)}개 기록)")


# ===== cell 7 =====
K = 100
BUDGET = 800
SEEDS = list(range(5))
NK_KINTS = [0, 1, 2, 3]
RUN_TAG = f"gb1_nkKint{'-'.join(map(str, NK_KINTS))}_K{K}_b{BUDGET}_s{len(SEEDS)}"

conditions = [("GB1", None)] + [("NK", k) for k in NK_KINTS]
rows = []
t_start = time.time()
for land, kint in conditions:
    for emb_name in ["esm", "onehot"]:
        per_seed = []
        for s in SEEDS:
            if land == "GB1":
                ds = GB1_DS
                emb = GB1_ESM if emb_name == "esm" else GB1_OH
            else:
                ds, oh, _ = make_nk_dataset(NK_N, NK_A, kint, 9000 * kint + s)
                emb = ESM160 if emb_name == "esm" else oh
            ALL_X = list(ds.keys()); G_MIN = min(ds.values()); G_MAX = max(ds.values())
            LOG.clear()
            D, _ = bo_evo_faithful(ds, emb, BUDGET, random.Random(s), K=K, reset_rule="2x", pool_mode="last_batch")
            ls = np.array([e["length_scale"] for e in LOG])
            nz = np.array([e["noise_level"] for e in LOG])
            con = sigma_contrast(D, emb, LOG[-1]["kernel"], seed=s)
            per_seed.append(dict(ls_median=float(np.median(ls)), noise_median=float(np.median(nz)),
                                 ls_last=float(ls[-1]), noise_last=float(nz[-1]), **con))
        keys = list(ds.keys())
        d_step = step_distance(emb, keys)
        agg = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]}
        label = "GB1" if land == "GB1" else f"NK Kint={kint}"
        row = dict(landscape=label, embedding=emb_name, d_step=d_step, step_over_ls=d_step / agg["ls_median"], **agg)
        rows.append(row)
        print(f"{label:10s} {emb_name:7s} | l={agg['ls_median']:.3f}  d_step={d_step:.3f}  d_step/l={row['step_over_ls']:.2f}"
              f"  noise={agg['noise_median']:.3f}  | sigma meas={agg['sigma_measured']:.3f} nbr={agg['sigma_neighbor']:.3f}"
              f"  contrast={agg['contrast']:.2f}  nbr spread(p95/p5)={agg['neighbor_spread_p95_p5']:.2f}"
              f"  [{(time.time()-t_start)/60:.1f} min]", flush=True)

summary = pd.DataFrame(rows)
# 2x trigger counts come from the trigger-diagnostic run on the same seeds
TRIG = pd.read_csv(Path(__file__).resolve().parents[1] / "results" /
                   "gen_gp_hyperparam_diag_gb1_nkKint0-1-2-3_K100_b800_s5_summary.csv")
summary["trigger_per_run"] = TRIG["trigger_per_run"].values
summary.to_csv(f"gen_gp_saturation_diag_{RUN_TAG}_summary.csv", index=False, encoding="utf-8")

from scipy import stats
for col in ["sat_neighbor", "sat_nb_p05", "dmin_over_ls", "neighbor_spread_p95_p5"]:
    r, p = stats.spearmanr(summary[col], summary["trigger_per_run"])
    print(f"{col:24s} vs 2x triggers  rho={r:+.2f}  p={p:.3f}")
r, p = stats.spearmanr(summary["sat_neighbor"], summary["neighbor_spread_p95_p5"])
print(f"saturation vs neighbour spread  rho={r:+.2f}  p={p:.3f}")
print("saved csv")
