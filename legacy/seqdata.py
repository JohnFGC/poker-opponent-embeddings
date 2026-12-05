"""Token arrays, episode sampling and batching for the GRU opponent-style model.

Table rows = decisions, ordered by file then hand, so any run of consecutive hands is one
contiguous row range. An EPISODE = (observed bot e, window of K hands, block of L target hands):
  window  : both players' decisions in K consecutive hands -> GRU -> style embedding
  targets : e's own decisions in the L target hands (what the model must predict)
Token (20 numbers) = state(15) + is_obs(1: did the OBSERVED bot act?) + action(3 one-hot) + a(1).
"""
import numpy as np
import pandas as pd
import torch

import b01
import splits as sp

NUM_COLS = ["pot_bb", "to_call_bb", "stack_bb", "n_raises_street", "n_act_street", "n_act_hand",
            "n_board", "board_paired", "board_max_suit", "board_high", "cur_bet_bb",
            "min_raise_to_bb", "max_raise_to_bb"]
LOG_COLS = {"pot_bb", "to_call_bb", "stack_bb", "cur_bet_bb", "min_raise_to_bb", "max_raise_to_bb"}
D_STATE = len(NUM_COLS) + 2          # + is_sb, first_in_hand
D_EXTRA = 10                         # eq_win, eq_tie, last_own(3), last_opp(3), last_own_a, last_opp_a
D_TOK = D_STATE + 1 + 4              # + is_obs + (fold, call, raise, a)
OBS_IDX = D_STATE


class Data:
    pass


def prepare(df, train_entities):
    """df: table with b01.LOAD_COLS. Standardization stats come from TRAIN entities only."""
    df = b01.add_targets_and_history(df.reset_index(drop=True))
    fcode, fnames = pd.factorize(df["file"].astype(str))
    hand = df["hand_idx"].to_numpy(np.int64)
    order = np.lexsort((np.arange(len(df)), hand, fcode))
    if not np.array_equal(order, np.arange(len(df))):
        df = df.iloc[order].reset_index(drop=True)
        fcode, hand = fcode[order], hand[order]
    d = Data()
    ecode, enames = pd.factorize(df["entity"].astype(str))
    mcode = pd.factorize(df["match_id"].astype(str))[0]
    d.enames, d.ent = list(enames), ecode.astype(np.int32)
    d.team = [sp.team_key(n) for n in d.enames]
    # hand table (hands are contiguous row runs; hand numbers must be 1..n per file)
    key = fcode.astype(np.int64) * 100_000 + hand
    start = np.nonzero(np.r_[True, key[1:] != key[:-1]])[0]
    d.h_start, d.h_end = start, np.r_[start[1:], len(df)]
    h_file, h_no = fcode[start], hand[start]
    F = int(fcode.max()) + 1
    d.f_first = np.searchsorted(h_file, np.arange(F))
    d.f_n = np.bincount(h_file, minlength=F)
    assert (h_no == np.arange(len(start)) - d.f_first[h_file] + 1).all(), "hand numbers not 1..n"
    d.file_match = mcode[d.h_start[d.f_first]]
    d.file_names = list(fnames)
    pairs = pd.DataFrame({"f": fcode, "e": ecode}).drop_duplicates()
    d.ent_files = [np.sort(pairs.f[pairs.e == e].to_numpy()) for e in range(len(enames))]
    # features
    X = np.stack([np.log1p(df[c].to_numpy(float)) if c in LOG_COLS else df[c].to_numpy(float)
                  for c in NUM_COLS], 1)
    tr = np.isin(ecode, [i for i, n in enumerate(enames) if n in set(train_entities)])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    d.S = np.concatenate([X, df[["is_sb"]].to_numpy(float),
                          (df["n_act_hand"].to_numpy() == 0)[:, None].astype(float)], 1).astype(np.float32)
    lo, lp = np.eye(3)[df["last_own3"].to_numpy()], np.eye(3)[df["last_opp3"].to_numpy()]
    d.E = np.concatenate([df[["eq_win", "eq_tie"]].to_numpy(float), lo, lp,
                          np.maximum(df["last_own_a"].to_numpy(float), 0)[:, None],
                          np.maximum(df["last_opp_a"].to_numpy(float), 0)[:, None]], 1).astype(np.float32)
    d.y = df["y3"].to_numpy().astype(np.int64)
    d.a = df["a"].to_numpy().astype(np.float32)
    d.tokact = np.concatenate([np.eye(3)[d.y], np.nan_to_num(d.a)[:, None]], 1).astype(np.float32)
    d.a_var = float(np.nanvar(d.a[tr]))
    assert d.S.shape[1] == D_STATE and d.E.shape[1] == D_EXTRA
    return d


class TrainSampler:
    """Team uniformly -> bot uniformly within team -> a random file -> a block of L hands.
    Window: K hands (K log-uniform in [1,kmax], K=0 with prob p0) from a DIFFERENT match of the
    same bot. With prob p_same the window is instead the K hands just before the block."""

    def __init__(self, d, train_teams, seed=0, L=20, kmax=100, p0=0.1, p_same=0.0,
                 k_mode="loguniform", k_fixed=0):
        self.d, self.L, self.kmax, self.p0, self.p_same = d, L, kmax, p0, p_same
        self.k_mode, self.k_fixed = k_mode, k_fixed
        self.rng = np.random.default_rng(seed)
        self.teams = sorted(set(train_teams))
        self.team_ents = {t: [e for e in range(len(d.enames)) if d.team[e] == t] for t in self.teams}
        self.teams = [t for t in self.teams if self.team_ents[t]]

    def sample_K(self):
        if self.k_mode == "zero":
            return 0
        if self.k_mode == "fixed":
            return self.k_fixed
        if self.rng.random() < self.p0:
            return 0
        return int(np.clip(round(np.exp(self.rng.uniform(0, np.log(self.kmax)))), 1, self.kmax))

    def episode(self):
        d, r = self.d, self.rng
        t = self.teams[r.integers(len(self.teams))]
        ents = self.team_ents[t]
        e = ents[r.integers(len(ents))]
        f = d.ent_files[e][r.integers(len(d.ent_files[e]))]
        s = int(r.integers(0, d.f_n[f] - self.L + 1))
        K = self.sample_K()
        ep = dict(e=e, tf=f, ts=s, L=self.L, K=K, went=e, wf=f, ws=0)
        if K > 0:
            if r.random() < self.p_same and s >= K:
                ep["ws"] = s - K
            else:
                other = [g for g in d.ent_files[e] if d.file_match[g] != d.file_match[f]]
                wf = other[r.integers(len(other))]
                ep["wf"], ep["ws"] = wf, int(r.integers(0, d.f_n[wf] - K + 1))
        return ep

    def batch(self, B):
        return make_batch(self.d, [self.episode() for _ in range(B)])


def online_episodes(d, entities, K, starts=None, L=200, source="same", seed=0, min_L=20,
                    other_pool=None):
    """Dev/test episodes. For each file of each entity and each block start s (default hands
    101, 301, ...): targets = entity's decisions in hands [s, s+L); window = the K hands just
    before s in the SAME file (source='same'), or K hands of another bot (source='other_bot',
    the shuffle control)."""
    rng = np.random.default_rng(seed)
    pool = list(other_pool) if other_pool is not None else list(range(len(d.enames)))
    eps = []
    for e in entities:
        for f in d.ent_files[e]:
            nh = int(d.f_n[f])
            for s in (starts if starts is not None else range(100, nh, 200)):
                Ls = min(L, nh - s)
                if Ls < min_L or s < K:
                    continue
                ep = dict(e=e, tf=int(f), ts=int(s), L=int(Ls), K=K, went=e, wf=int(f), ws=s - K)
                if source == "other_bot" and K > 0:
                    e2 = e
                    while e2 == e:
                        e2 = pool[rng.integers(len(pool))]
                    wf = d.ent_files[e2][rng.integers(len(d.ent_files[e2]))]
                    ep.update(went=e2, wf=int(wf), ws=int(rng.integers(0, d.f_n[wf] - K + 1)))
                eps.append(ep)
    return eps


def make_batch(d, eps):
    B = len(eps)
    wins, lens, kf = [], np.zeros(B, np.int64), np.zeros((B, 2), np.float32)
    S_t, E_t, y_t, a_t, ep_t, ent_t, k_t = [], [], [], [], [], [], []
    for i, ep in enumerate(eps):
        K, nobs, w = ep["K"], 0, None
        if K > 0:
            g0 = d.f_first[ep["wf"]] + ep["ws"]
            r0, r1 = d.h_start[g0], d.h_end[g0 + K - 1]
            isobs = d.ent[r0:r1] == ep["went"]
            w = np.concatenate([d.S[r0:r1], isobs[:, None].astype(np.float32), d.tokact[r0:r1]], 1)
            lens[i], nobs = len(w), int(isobs.sum())
        wins.append(w)
        kf[i] = [np.log1p(K) / np.log1p(100), np.log1p(nobs) / np.log1p(300)]
        g0 = d.f_first[ep["tf"]] + ep["ts"]
        a0, a1 = d.h_start[g0], d.h_end[g0 + ep["L"] - 1]
        idx = a0 + np.nonzero(d.ent[a0:a1] == ep["e"])[0]
        S_t.append(d.S[idx]); E_t.append(d.E[idx]); y_t.append(d.y[idx]); a_t.append(d.a[idx])
        ep_t.append(np.full(len(idx), i)); ent_t.append(d.ent[idx]); k_t.append(np.full(len(idx), K))
    T = max(1, int(lens.max()))
    X = np.zeros((B, T, D_TOK), np.float32)
    for i, w in enumerate(wins):
        if w is not None:
            X[i, :len(w)] = w
    cat = np.concatenate
    return dict(X=torch.from_numpy(X), lens=torch.from_numpy(lens), kf=torch.from_numpy(kf),
                S=torch.from_numpy(cat(S_t)), E=torch.from_numpy(cat(E_t)),
                y=torch.from_numpy(cat(y_t)), a=torch.from_numpy(cat(a_t)),
                ep=torch.from_numpy(cat(ep_t)), ent=cat(ent_t), K=cat(k_t))
