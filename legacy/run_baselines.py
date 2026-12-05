"""Baselines for next-action prediction on unseen teams.

  prior        : class frequencies from train (floor)
  state_only   : gradient boosting on public game state
  state+stats  : same + hand-crafted style stats of a K-hand window of the entity

Usage:  python run_baselines.py decisions.parquet --seeds 0 1 2 --Ks 5 20 50 200
"""
from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from phh_parse import N_CLASSES
from style_stats import (STATE_COLS, STAT_NAMES, StyleStats, assemble, build_episodes,
                         entity_stats, hand_counts, label_style_groups)

# Heuristic bot-name -> team. CHECK the printed groups by hand and add overrides.
TEAM_OVERRIDES: dict[str, str] = {   # merged by judgment: possibly the same group (HIT)
    "hitcz_2pn_2016": "hit", "HITSZ_CS_14": "hit", "HITSZ_2pn_2017": "hit"}


def team_key(entity: str) -> str:
    bot = entity.split("/", 1)[1]
    if bot in TEAM_OVERRIDES:
        return TEAM_OVERRIDES[bot]
    return re.sub(r"\d+$", "", bot.lower().split("_")[0])


def split_teams(teams, seed, frac=(0.6, 0.2, 0.2)):
    teams = sorted(teams)
    np.random.default_rng(seed).shuffle(teams)
    n = len(teams)
    n_val, n_test = max(1, round(frac[1] * n)), max(1, round(frac[2] * n))
    return {"test": set(teams[:n_test]), "val": set(teams[n_test:n_test + n_val]),
            "train": set(teams[n_test + n_val:])}


def fold_splits(team_extreme: dict, n_folds: int, seed: int):
    """Leave-teams-out CV. team_extreme: team -> contains an 'extreme' entity.
    Teams with extreme bots are dealt round-robin first so every fold gets some.
    Fold i: test = fold i, val = fold i+1, train = the rest."""
    rng = np.random.default_rng(seed)
    ext = sorted(t for t, x in team_extreme.items() if x)
    oth = sorted(t for t, x in team_extreme.items() if not x)
    rng.shuffle(ext)
    rng.shuffle(oth)
    folds = [set() for _ in range(n_folds)]
    for i, t in enumerate(ext + oth):
        folds[i % n_folds].add(t)
    out = []
    for i in range(n_folds):
        j = (i + 1) % n_folds
        out.append({"test": folds[i], "val": folds[j],
                    "train": set().union(*[folds[k] for k in range(n_folds) if k not in (i, j)])})
    return out


def proba_full(model, X):
    p = model.predict_proba(X)
    out = np.full((len(X), N_CLASSES), 1e-6)
    out[:, model.classes_] = p
    return out / out.sum(1, keepdims=True)


def logloss(P, y):
    return float(-np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 1e-9))))


CFGS = [dict(leaves=4, msl=1000, iters=60), dict(leaves=7, msl=500, iters=100), dict(leaves=15, msl=200, iters=150),
        dict(leaves=31, msl=100, iters=200)]


def fit_best(Xtr, ytr, Xva, yva):
    best = None
    for c in CFGS:
        m = HistGradientBoostingClassifier(
            max_iter=c["iters"], learning_rate=0.08, max_leaf_nodes=c["leaves"],
            min_samples_leaf=c["msl"], l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
        v = logloss(proba_full(m, Xva), yva)
        if best is None or v < best[0]:
            best = (v, m, c)
    return best[1], best[2], best[0]


def score(P, y, ents, groups, **tags):
    rows = []
    for g in ("all", "extreme", "near_eq"):
        mask = np.ones(len(y), bool) if g == "all" else np.array([groups[e] == g for e in ents])
        if mask.sum() == 0:
            continue
        rows.append(dict(**tags, group=g, logloss=logloss(P[mask], y[mask]),
                         acc=float((P[mask].argmax(1) == y[mask]).mean()), n=int(mask.sum())))
    ents = np.asarray(ents)
    for e in np.unique(ents):
        m = ents == e
        rows.append(dict(**tags, group="ent:" + str(e), logloss=logloss(P[m], y[m]),
                         acc=float((P[m].argmax(1) == y[m]).mean()), n=int(m.sum())))
    return rows


def run_split(dec, hands, groups, sp, seed, Ks, n_ep, n_q, m_smooth, fold=-1, verbose=True):
    ent_team = {e: team_key(e) for e in dec["entity"].unique()}
    ents = {k: {e for e, t in ent_team.items() if t in v} for k, v in sp.items()}
    if verbose:
        for k in ("train", "val", "test"):
            g = pd.Series({e: groups[e] for e in ents[k]}).value_counts().to_dict()
            print(f"  seed {seed} fold {fold} {k}: {len(ents[k])} entities {g}")
        print("  test entities:", sorted(ents["test"]))
    Xs_all = dec[STATE_COLS].to_numpy(float)
    y_all = dec["cls"].to_numpy(int)
    style = StyleStats(m_smooth).fit(hands[hands.entity.isin(ents["train"])])

    eps = {}
    for k, nep, sd in (("train", n_ep, 1), ("val", max(n_ep // 2, 5), 2), ("test", n_ep, 3)):
        d = dec[dec.entity.isin(ents[k])]
        h = hands[hands.entity.isin(ents[k])]
        # build_episodes returns positions into the frame it was given -> keep that frame
        eps[k] = (d, build_episodes(d, h, Ks, nep, n_q, seed * 100 + sd))
        if not eps[k][1]:
            raise RuntimeError(f"no episodes for split {k}: lower max(Ks) or add matches")
    data = {k: (Xs_all[dec.index.get_indexer(d.index)], d["cls"].to_numpy(int), e)
            for k, (d, e) in eps.items()}

    out = []
    # prior + state-only use K-independent rows (same as the stats model's rows)
    def rows_for(k, K):
        Xs, y, e = data[k]
        r, ep_id, Xst, Sst = assemble(Xs, e, K, style)
        return y[r], Xst, Sst, np.array([e_["entity"] for e_ in e])[ep_id]

    K0 = Ks[0]
    ytr, Xtr, _, _ = rows_for("train", K0)
    yva, Xva, _, _ = rows_for("val", K0)
    yte, Xte, _, ente = rows_for("test", K0)
    freq = np.bincount(ytr, minlength=N_CLASSES) + 1.0
    Pprior = np.tile(freq / freq.sum(), (len(yte), 1))
    m_state, c_state, v_state = fit_best(Xtr, ytr, Xva, yva)
    Pstate = proba_full(m_state, Xte)
    for K in Ks:                      # K-independent models repeated for plotting
        out += score(Pprior, yte, ente, groups, seed=seed, fold=fold, model="prior", K=K)
        out += score(Pstate, yte, ente, groups, seed=seed, fold=fold, model="state_only", K=K)
    for K in Ks:
        ytr, Xtr, Str, _ = rows_for("train", K)
        yva, Xva, Sva, _ = rows_for("val", K)
        yte, Xte, Ste, ente = rows_for("test", K)
        m, c, v = fit_best(np.hstack([Xtr, Str]), ytr, np.hstack([Xva, Sva]), yva)
        P = proba_full(m, np.hstack([Xte, Ste]))
        out += score(P, yte, ente, groups, seed=seed, fold=fold, model="state+stats", K=K)
        if verbose:
            print(f"  seed {seed} fold {fold} K={K}: val {v:.4f} cfg {c}")
    return out


def load_table(path):
    """Read only the columns the baselines need (saves ~2/3 of the memory)."""
    cols = list(dict.fromkeys(STATE_COLS + [
        "entity", "other_entity", "match_id", "hand_idx", "cls", "is_sb", "n_act_street",
        "n_raises_street", "facing_bet", "street", "raise_to_bb"]))
    return pd.read_parquet(path, columns=cols)


def _append(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def load_table(path):
    """Read only the columns the baselines need (about 1 GB instead of 1.8 GB)."""
    cols = list(dict.fromkeys(STATE_COLS + ["entity", "other_entity", "match_id", "hand_idx",
            "cls", "is_sb", "n_act_street", "n_raises_street", "facing_bet", "street",
            "raise_to_bb"]))
    return pd.read_parquet(path, columns=cols)


def _append(path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main(table, seeds=(0,), Ks=(5, 20, 50, 200), n_ep=40, n_q=60, m_smooth=5.0, out_csv=None,
         folds=0, resume=True):
    """Results are appended to out_csv after EVERY fold; with resume=True, folds already
    in the file are skipped, so a dropped connection or a restart costs at most one fold."""
    dec = load_table(table) if isinstance(table, str) else table
    dec = dec.reset_index(drop=True)
    hands = hand_counts(dec)
    style_all = StyleStats(m_smooth).fit(hands)
    est = entity_stats(hands, style_all)
    groups = label_style_groups(est).to_dict()
    print("style groups (heuristic, check!):")
    print(est.assign(group=pd.Series(groups)).round(2).to_string(), flush=True)
    ent_team = {e: team_key(e) for e in dec["entity"].unique()}
    team_ext = {}
    for e, t in ent_team.items():
        team_ext[t] = team_ext.get(t, False) or groups[e] == "extreme"
    done = set()
    if out_csv and resume and os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.seed, prev.fold))
        print("already done (seed, fold):", sorted(done), flush=True)
    res = []
    for s in seeds:
        if folds:
            splits = fold_splits(team_ext, folds, s)
        else:
            splits = [split_teams(set(ent_team.values()), s)]
        for i, sp in enumerate(splits):
            fold = i if folds else -1
            if (s, fold) in done:
                print(f"skip seed {s} fold {fold} (already in {out_csv})", flush=True)
                continue
            t0 = time.time()
            rows = run_split(dec, hands, groups, sp, s, list(Ks), n_ep, n_q, m_smooth, fold=fold)
            res += rows
            if out_csv:
                _append(out_csv, rows)
            print(f"== seed {s} fold {fold} finished in {time.time() - t0:.0f}s, saved ==",
                  flush=True)
    res = pd.read_csv(out_csv) if out_csv and os.path.exists(out_csv) else pd.DataFrame(res)
    summarize(res)
    return res


def summarize(res):
    coarse = res[~res.group.str.startswith("ent:")]
    # pool test rows over folds/seeds weighted by n
    coarse = coarse.assign(w=coarse.logloss * coarse.n)
    g = coarse.groupby(["group", "model", "K"])
    piv = (g.w.sum() / g.n.sum()).rename("logloss").round(4)
    print(piv.unstack("K").to_string())
    ent = res[res.group.str.startswith("ent:")]
    if len(ent):
        Kmax = ent.K.max()
        e = ent[ent.K == Kmax].assign(w=lambda d: d.logloss * d.n)
        t = e.groupby(["group", "model"]).apply(lambda d: d.w.sum() / d.n.sum()).unstack("model")
        t["stats_gain"] = t["state_only"] - t["state+stats"]
        print(f"\nper-entity test log-loss at K={Kmax} (stats_gain > 0 means stats helped):")
        print(t.round(3).sort_values("stats_gain").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--Ks", type=int, nargs="+", default=[5, 20, 50, 200])
    ap.add_argument("--n_ep", type=int, default=40)
    ap.add_argument("--n_q", type=int, default=60)
    ap.add_argument("--out", default="baseline_results.csv")
    ap.add_argument("--folds", type=int, default=0)
    a = ap.parse_args()
    main(a.table, a.seeds, a.Ks, a.n_ep, a.n_q, out_csv=a.out, folds=a.folds)