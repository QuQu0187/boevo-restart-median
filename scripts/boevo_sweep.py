# -*- coding: utf-8 -*-
"""P0-08 빈도 대조군 + P0-13 라운드별 누적 최고 곡선.
bo_evo_faithful 은 paper2_reversal_embedding_v8 의 것을 그대로 쓰고,
(1) reset_rule="random" 추가, (2) 라운드별 누적 최고 기록, (3) 발동 횟수 계수만 덧붙였다."""
import random, pickle, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

GB1_DIR = Path(r"C:/Users/PC/1.SEOAH-YU/paper1_gb1/jupy/paper1_gb1_data/paper1_gb1/data/processed")
_df = pd.read_csv(GB1_DIR / "gb1_full.csv")
FULL = dict(zip(_df["variant"], _df["fitness"]))
with open(GB1_DIR / "esm_embed_table.pkl", "rb") as f:
    ESM = pickle.load(f)
ALL_X = list(FULL.keys())
G_MIN, G_MAX = min(FULL.values()), max(FULL.values())


class BudgetExceededError(RuntimeError):
    pass


class Oracle:
    def __init__(self, full_dataset, budget=384):
        self._answers = full_dataset; self.budget = budget; self.spent = 0
    def query(self, xs):
        n = len(xs)
        if self.spent + n > self.budget:
            raise BudgetExceededError(f"예산 초과: {self.spent}/{self.budget}, {n}개 요청")
        self.spent += n
        return [self._answers[x] for x in xs]
    def remaining(self):
        return self.budget - self.spent


def make_gp():
    kernel = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 20)) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 2))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)


def bo_evo(full_dataset, embed_table, budget, rng, n0=96, K=24,
           n_children=8, beta=0.2, temp=10.0, reset_factor=2.0,
           pool_mode="last_batch", reset_rule="2x", unseen_children=False,
           p_restart=0.47, every_n=2):
    N = len(ALL_X[0])
    alphabet = sorted(set("".join(ALL_X)))
    oracle = Oracle(full_dataset, budget=budget)
    span = G_MAX - G_MIN

    def mutate(x):
        while True:
            chars = list(x); changed = False
            for i in range(N):
                if rng.random() < 1.0 / N:
                    chars[i] = rng.choice([a for a in alphabet if a != chars[i]]); changed = True
            if changed:
                return "".join(chars)

    seed = rng.sample(ALL_X, min(n0, oracle.remaining()))
    seed_y = oracle.query(seed)
    D = dict(zip(seed, seed_y))
    history = list(seed_y)
    last_x, last_y = list(seed), list(seed_y)
    picks = restarts = 0
    since = 0
    curve = [(oracle.spent, float(np.max(history)))]   # P0-13: 라운드 끝마다 (평가 수, 누적 최고)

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
        state = thompson(); init_unc = None; since = 0
        tries, max_tries = 0, 80 * k_this
        uncs_round = []
        while len(batch) < k_this and tries < max_tries:
            tries += 1
            children, cset, c_tries = [], set(), 0
            while len(children) < n_children and c_tries < n_children * 30:
                c = mutate(state); c_tries += 1
                if c in embed_table and c not in cset and not (unseen_children and (c in seen or c in batch_set)):
                    cset.add(c); children.append(c)
            if not children:
                state = thompson(); init_unc = None; continue
            means, stds = gp.predict(np.stack([embed_table[c] for c in children]), return_std=True)
            j = int(np.argmax(means + beta * stds))
            winner, unc = children[j], stds[j]
            picks += 1; since += 1
            state = winner
            if winner not in seen and winner not in batch_set:
                batch.append(winner); batch_set.add(winner)
            if init_unc is None:
                init_unc = unc
            uncs_round.append(unc)
            if (reset_rule == "median" and unc > np.median(uncs_round)) or \
               (reset_rule == "2x" and unc > reset_factor * init_unc) or \
               (reset_rule == "random" and rng.random() < p_restart) or \
               (reset_rule == "every_n" and since >= every_n):
                restarts += 1; since = 0
                state = thompson(); init_unc = None
        if len(batch) < k_this:
            for x in rng.sample(ALL_X, min(len(ALL_X), 40 * k_this)):
                if len(batch) >= k_this:
                    break
                if x not in seen and x not in batch_set:
                    batch.append(x); batch_set.add(x)
        if not batch:
            break
        ys = oracle.query(batch)
        for x, y in zip(batch, ys):
            D[x] = y
        history.extend(ys)
        curve.append((oracle.spent, float(np.max(history))))
        if pool_mode == "all":
            last_x, last_y = list(D.keys()), list(D.values())
        else:
            last_x, last_y = list(batch), list(ys)
    return dict(best=float(np.max(history)), picks=picks, restarts=restarts, curve=curve)


NS = [1, 2, 4, 8, 16, 64]
ARMS = {f"every{n}+all": dict(reset_rule="every_n", pool_mode="all", every_n=n) for n in NS}
