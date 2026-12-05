"""B0 (prior) and B1 (state-only) for the new output space.

Outputs per decision: P(fold), P(call/check), P(raise) and, on raise rows, a in [0,1] with
a = ln(inc/min_inc) / ln(max_inc/min_inc)  (0 = min raise, 1 = effective stack / all-in).
Inputs: public state + equity vs random hand (no history, no hole cards of the bot itself).
Eval rows: held-out teams' decisions in hands >= 101 (the earliest hand a 100-hand window
can precede), both halves, all blocks. Training: teams sampled EQUALLY (equal rows per team).

  python b01.py decisions_v2.parquet --split fixed            # dev + test numbers
  python b01.py decisions_v2.parquet --split cv                # 5-fold leave-teams-out
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import splits as sp

EVAL_MIN_HAND = 101
LOAD_COLS = ["entity", "match_id", "file", "hand_idx", "seat", "cls", "is_sb", "pot_bb",
             "to_call_bb", "stack_bb", "n_raises_street", "n_act_street", "n_act_hand",
             "n_board", "board_paired", "board_max_suit", "board_high", "last_own_class",
             "last_opp_class", "cur_bet_bb", "min_raise_to_bb", "max_raise_to_bb",
             "raise_to_bb", "eq_win", "eq_tie"]
FEATURES = ["is_sb", "pot_bb", "to_call_bb", "stack_bb", "n_raises_street", "n_act_street",
            "n_act_hand", "n_board", "board_paired", "board_max_suit", "board_high",
            "cur_bet_bb", "min_raise_to_bb", "max_raise_to_bb", "eq_win", "eq_tie",
            "last_own3", "last_opp3", "last_own_a", "last_opp_a"]
CFGS = [dict(leaves=15, msl=400, iters=120), dict(leaves=31, msl=250, iters=160)]


def a_log(df):
    """Aggressiveness on the log scale; NaN on non-raise rows; all-in = 1."""
    cls = df["cls"].to_numpy()
    cur, to = df["cur_bet_bb"].to_numpy(float), df["raise_to_bb"].to_numpy(float)
    mn, mx = df["min_raise_to_bb"].to_numpy(float), df["max_raise_to_bb"].to_numpy(float)
    inc, mi, ma = to - cur, mn - cur, mx - cur
    degen = (ma - mi) <= 1e-6
    ratio = np.clip(inc / np.maximum(mi, 1e-9), 1.0, None)
    den = np.log(np.where(degen, 2.0, ma / np.maximum(mi, 1e-9)))
    a = np.clip(np.log(ratio) / den, 0, 1)
    a = np.where(degen | (cls == 6), 1.0, a)
    return np.where(cls >= 2, a, np.nan)


def add_targets_and_history(df):
    cls = df["cls"].to_numpy()
    df["y3"] = np.where(cls == 0, 0, np.where(cls == 1, 1, 2)).astype(np.int8)
    df["a"] = a_log(df)
    for side in ("own", "opp"):                   # none=0, call/check=1, raise=2
        c = df[f"last_{side}_class"].to_numpy()
        df[f"last_{side}3"] = np.where(c < 0, 0, np.where(c <= 1, 1, 2)).astype(np.int8)
    hid = pd.factorize(df["file"].astype(str) + "_" + df["hand_idx"].astype(str))[0]
    seat = df["seat"].to_numpy()
    a = pd.Series(df["a"].to_numpy())
    la = {}
    for s in (0, 1):                              # most recent raise-a by seat s, strictly before row
        col = a.where(seat == s)
        la[s] = col.groupby(hid).ffill().groupby(hid).shift(1).to_numpy()
    df["last_own_a"] = np.where(seat == 0, la[0], la[1])
    df["last_opp_a"] = np.where(seat == 0, la[1], la[0])
    df[["last_own_a", "last_opp_a"]] = df[["last_own_a", "last_opp_a"]].fillna(-1.0)
    return df


def balanced_sample(team, n_total, rng):
    """Equal number of rows per team (with replacement if a team has fewer)."""
    idx = []
    teams = np.unique(team)
    per = n_total // len(teams)
    for t in teams:
        rows = np.nonzero(team == t)[0]
        idx.append(rng.choice(rows, per, replace=len(rows) < per))
    return np.concatenate(idx)


def logloss(P, y):
    return -np.log(np.maximum(P[np.arange(len(y)), y], 1e-9))


def proba3(m, X):
    p = m.predict_proba(X)
    out = np.full((len(X), 3), 1e-6)
    out[:, m.classes_] = p
    return out / out.sum(1, keepdims=True)


def cluster_ci(loss, match, n_boot=300, seed=0):
    """95% CI of mean loss, resampling whole matches (rows within a match are correlated)."""
    codes, uniq = pd.factorize(match)
    s = np.bincount(codes, weights=loss)
    c = np.bincount(codes)
    rng = np.random.default_rng(seed)
    b = [(s[i].sum() / c[i].sum()) for i in (rng.integers(0, len(uniq), len(uniq)) for _ in range(n_boot))]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def evaluate(name, P3, Pa, d, extreme, a_var, split, tag):
    rows = []
    y, a = d["y3"].to_numpy(), d["a"].to_numpy()
    ll = logloss(P3, y)
    ent_ext = d["entity"].isin(extreme).to_numpy()
    for g, m in (("all", np.ones(len(d), bool)), ("extreme", ent_ext), ("near_eq", ~ent_ext)):
        if m.sum() == 0:
            continue
        r = m & (y == 2)
        lo, hi = cluster_ci(ll[m], d["match_id"].to_numpy()[m])
        rows.append(dict(**tag, model=name, split=split, group=g, logloss=ll[m].mean(),
                         ll_lo=lo, ll_hi=hi, acc=float((P3[m].argmax(1) == y[m]).mean()),
                         nmse_a=float(np.mean((Pa[r] - a[r]) ** 2) / a_var) if r.sum() else np.nan,
                         mae_a=float(np.mean(np.abs(Pa[r] - a[r]))) if r.sum() else np.nan,
                         n=int(m.sum()), n_raise=int(r.sum())))
    for e in d["entity"].unique():
        m = (d["entity"] == e).to_numpy()
        rows.append(dict(**tag, model=name, split=split, group="ent:" + e, logloss=ll[m].mean(),
                         ll_lo=np.nan, ll_hi=np.nan, acc=float((P3[m].argmax(1) == y[m]).mean()),
                         nmse_a=np.nan, mae_a=np.nan, n=int(m.sum()), n_raise=int((y[m] == 2).sum())))
    return rows


def run_split(df, split_teams, extreme, tag, max_train_rows=600_000, seed=0, log=print):
    rng = np.random.default_rng(seed)
    emap = {e: sp.team_key(e) for e in df["entity"].unique()}      # map unique names only (fast)
    team = df["entity"].map(emap).to_numpy()
    in_ = {k: np.isin(team, list(v)) for k, v in split_teams.items()}
    tr = np.nonzero(in_["train"])[0]
    pick = tr[balanced_sample(team[tr], max_train_rows, rng)]
    Xall = df[FEATURES].to_numpy(np.float32)
    y3, a = df["y3"].to_numpy(), df["a"].to_numpy()
    Xtr, ytr, atr = Xall[pick], y3[pick], a[pick]
    ev = {k: np.nonzero(in_[k] & (df["hand_idx"].to_numpy() >= EVAL_MIN_HAND))[0]
          for k in ("dev", "test")}
    log(f"  train sample {len(pick)} rows ({len(np.unique(team[tr]))} teams); "
        f"eval rows dev {len(ev['dev'])} test {len(ev['test'])}")
    # B0: training-sample class frequencies and mean a
    p0 = np.bincount(ytr, minlength=3) / len(ytr)
    a0 = float(np.nanmean(atr))
    a_var = float(np.nanvar(atr))
    # B1: pick settings on dev
    rr = ytr == 2
    best = None
    for c in CFGS:
        t0 = time.time()
        clf = HistGradientBoostingClassifier(max_iter=c["iters"], learning_rate=0.08,
              max_leaf_nodes=c["leaves"], min_samples_leaf=c["msl"], l2_regularization=1.0,
              random_state=0).fit(Xtr, ytr)
        reg = HistGradientBoostingRegressor(max_iter=c["iters"], learning_rate=0.08,
              max_leaf_nodes=c["leaves"], min_samples_leaf=c["msl"], l2_regularization=1.0,
              random_state=0).fit(Xtr[rr], atr[rr])
        dd = ev["dev"]
        v = logloss(proba3(clf, Xall[dd]), y3[dd]).mean()
        log(f"  cfg {c}: dev logloss {v:.4f} ({time.time() - t0:.0f}s)")
        if best is None or v < best[0]:
            best = (v, clf, reg, c)
    _, clf, reg, c = best
    rows = []
    for k in ("dev", "test"):
        d = df.iloc[ev[k]]
        X = Xall[ev[k]]
        n = len(d)
        rows += evaluate("B0_prior", np.tile(p0, (n, 1)), np.full(n, a0), d, extreme, a_var, k, tag)
        rows += evaluate("B1_state", proba3(clf, X), np.clip(reg.predict(X), 0, 1), d, extreme,
                         a_var, k, tag)
    return rows


def summarize(res, split="test"):
    r = res[(res.split == split) & ~res.group.str.startswith("ent:")]
    w = r.assign(w=r.logloss * r.n)
    g = w.groupby(["group", "model"])
    out = pd.DataFrame({"logloss": g.w.sum() / g.n.sum(), "acc": (r.assign(w=r.acc * r.n)
                        .groupby(["group", "model"]).w.sum() / g.n.sum())})
    ra = r.dropna(subset=["nmse_a"]).assign(w=lambda x: x.nmse_a * x.n_raise)
    gr = ra.groupby(["group", "model"])
    out["nmse_a"] = gr.w.sum() / gr.n_raise.sum()
    print(f"\n{split} results (pooled over folds; nmse_a = MSE / training variance of a)")
    print(out.round(4).to_string())
    one = r[(r.group == "all")]
    if one.fold.nunique() == 1:
        print("\n95% CI (resampling matches) for log-loss, all bots:")
        print(one[["model", "logloss", "ll_lo", "ll_hi"]].round(4).to_string(index=False))


def main(path_or_df, split="fixed", seed=0, out_csv="b01_results.csv", extreme=sp.FROZEN_EXTREME,
         max_train_rows=600_000):
    df = pd.read_parquet(path_or_df, columns=LOAD_COLS) if isinstance(path_or_df, str) else path_or_df
    df = add_targets_and_history(df.reset_index(drop=True))
    ents = sorted(df["entity"].unique())
    if split == "fixed":
        plans = [sp.make_fixed_split(ents, extreme, seed)]
    else:
        plans = sp.make_cv_folds(ents, extreme, 5, seed)
    res = []
    for i, p in enumerate(plans):
        print(f"== {split} {i} ==", flush=True)
        sp.describe(p, ents, extreme)
        res += run_split(df, p, extreme, dict(fold=i), max_train_rows, seed)
        pd.DataFrame(res).to_csv(out_csv, index=False)        # saved after every fold
    res = pd.DataFrame(res)
    for k in ("dev", "test"):
        summarize(res, k)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--split", default="fixed", choices=["fixed", "cv"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="b01_results.csv")
    ap.add_argument("--max_train_rows", type=int, default=600_000)
    a = ap.parse_args()
    main(a.table, a.split, a.seed, a.out, max_train_rows=a.max_train_rows)
