"""Hand-crafted style statistics + episode sampling for the K-hand-window protocol.

Protocol: an *episode* = one entity (year, bot), one query match, a random subset of
that match's hands as QUERY hands (their decisions are the prediction targets), and a
disjoint WINDOW of K observed hands (from other matches of the same entity when it has
several, otherwise from the same match minus the query hands). Query rows are fixed
across K, so results are comparable across K.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from phh_parse import ALLIN, CALL, FOLD, RAISE_S

STAT_BASE = ["open_raise", "limp", "open_allin", "fold_to_raise", "call_vs_raise",
             "reraise", "bet_post", "agg_post", "fold_to_bet_post", "allin_rate",
             "fold_rate"]
STAT_NAMES = STAT_BASE + ["open_size_bb"]
COUNT_COLS = [c for n in STAT_NAMES for c in (f"{n}__n", f"{n}__d")]  # n0,d0,n1,d1,...

STATE_COLS = ["street", "is_sb", "pot_bb", "to_call_bb", "to_call_pot", "stack_bb", "spr",
              "n_raises_street", "n_act_street", "n_act_hand", "n_board", "board_paired",
              "board_max_suit", "board_high", "last_own_class", "last_opp_class"]


def decision_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Numerator/denominator indicator columns per decision.
    'raise' = any cbr incl. all-in and postflop bets. 'facing_raise' = n_raises_street>=1
    (blinds don't count as a raise; postflop it means facing a bet)."""
    cls = df["cls"].to_numpy()
    pre = df["street"].to_numpy() == 0
    post = ~pre
    is_raise = cls >= RAISE_S
    first_in = pre & (df["is_sb"].to_numpy() == 1) & (df["n_act_street"].to_numpy() == 0)
    fr = df["n_raises_street"].to_numpy() >= 1
    fb = df["facing_bet"].to_numpy() == 1
    allr = np.ones(len(df), bool)
    sized = is_raise & (cls != ALLIN)
    defs = {
        "open_raise": (first_in & is_raise, first_in),
        "limp": (first_in & (cls == CALL), first_in),
        "open_allin": (first_in & (cls == ALLIN), first_in),
        "fold_to_raise": (fr & (cls == FOLD), fr),
        "call_vs_raise": (fr & (cls == CALL), fr),
        "reraise": (fr & is_raise, fr),
        "bet_post": (post & ~fb & is_raise, post & ~fb),
        "agg_post": (post & is_raise, post & (is_raise | (fb & (cls == CALL)))),
        "fold_to_bet_post": (post & fb & (cls == FOLD), post & fb),
        "allin_rate": (cls == ALLIN, allr),
        "fold_rate": (cls == FOLD, allr),
    }
    out = {}
    for k, (n, d) in defs.items():
        out[f"{k}__n"], out[f"{k}__d"] = n.astype(float), d.astype(float)
    m = first_in & sized
    out["open_size_bb__n"] = np.where(m, df["raise_to_bb"].to_numpy(), 0.0)
    out["open_size_bb__d"] = m.astype(float)
    return pd.DataFrame(out, index=df.index)[COUNT_COLS]


def hand_counts(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (entity, match, hand) the entity PLAYED (including hands where it
    never had to act, e.g. big blind after a fold), with summed indicator counts."""
    ind = decision_indicators(df).assign(entity=df["entity"].to_numpy(),
                                         match_id=df["match_id"].to_numpy(),
                                         hand_idx=df["hand_idx"].to_numpy())
    keys = ["entity", "match_id", "hand_idx"]
    g = ind.groupby(keys, sort=False).sum().reset_index()
    part = pd.concat([df[keys],
                      df[["other_entity", "match_id", "hand_idx"]]
                      .rename(columns={"other_entity": "entity"})]).drop_duplicates()
    return part.merge(g, how="left", on=keys).fillna(0.0)


class StyleStats:
    """Smoothed rates: (n + m*prior) / (d + m). Fit the prior on TRAIN entities only."""

    def __init__(self, m: float = 5.0):
        self.m = m
        self.prior = None

    def fit(self, hands_train: pd.DataFrame):
        tot = hands_train[COUNT_COLS].sum()
        self.prior = np.array([tot[f"{n}__n"] / max(tot[f"{n}__d"], 1.0) for n in STAT_NAMES])
        return self

    def transform(self, sums: np.ndarray) -> np.ndarray:
        n, d = sums[..., 0::2], sums[..., 1::2]
        return (n + self.m * self.prior) / (d + self.m)


def entity_stats(hands: pd.DataFrame, style: StyleStats) -> pd.DataFrame:
    s = hands.groupby("entity")[COUNT_COLS].sum()
    return pd.DataFrame(style.transform(s.to_numpy()), index=s.index, columns=STAT_NAMES)


def label_style_groups(est: pd.DataFrame, thr: float = 3.0) -> pd.Series:
    """'extreme' if any stat is > thr robust-sigmas from the cross-entity median.
    HEURISTIC, used only to split the reporting; eyeball the result."""
    med = est.median()
    mad = 1.4826 * (est - med).abs().median()
    scale = np.maximum(mad, 0.02 * np.maximum(med.abs(), 1.0))
    z = ((est - med) / scale).abs().max(axis=1)
    return pd.Series(np.where(z > thr, "extreme", "near_eq"), index=est.index)


def build_episodes(dec: pd.DataFrame, hands: pd.DataFrame, Ks, n_episodes: int,
                   n_query_hands: int, seed: int = 0, cross_match: bool = True) -> list[dict]:
    """dec / hands must already be restricted to the entities of one split.
    Episodes lacking enough window hands for ALL Ks are skipped."""
    rng = np.random.default_rng(seed)
    C = hands[COUNT_COLS].to_numpy(float)
    h_hand = hands["hand_idx"].to_numpy()
    d_hand = dec["hand_idx"].to_numpy()
    h_idx = hands.groupby(["entity", "match_id"], sort=False).indices
    d_idx = dec.groupby(["entity", "match_id"], sort=False).indices
    by_entity = defaultdict(list)
    for (e, m) in h_idx:
        by_entity[e].append(m)
    kmax = max(Ks)
    eps = []
    for e in sorted(by_entity):
        ms = sorted(by_entity[e])
        for _ in range(n_episodes):
            qm = ms[rng.integers(len(ms))]
            q_rows_h = h_idx[(e, qm)]
            qh = h_hand[q_rows_h]
            take = rng.choice(qh, size=min(n_query_hands, len(qh)), replace=False)
            rows = d_idx.get((e, qm))
            if rows is None:
                continue
            rows = rows[np.isin(d_hand[rows], take)]
            if len(rows) == 0:
                continue
            others = [m for m in ms if m != qm]
            if cross_match and others:
                pool = np.concatenate([h_idx[(e, m)] for m in others])
            else:
                pool = q_rows_h[~np.isin(h_hand[q_rows_h], take)]
            if len(pool) < kmax:
                continue
            windows = {K: C[rng.choice(pool, size=K, replace=False)].sum(0) for K in Ks}
            eps.append(dict(entity=e, match=qm, rows=rows, windows=windows))
    return eps


def assemble(Xstate: np.ndarray, eps: list[dict], K: int, style: StyleStats):
    """Decision-level matrices for window size K.
    Returns (row positions into dec, episode id per row, X_state, X_stats)."""
    rows = np.concatenate([e["rows"] for e in eps])
    ep_id = np.concatenate([np.full(len(e["rows"]), i) for i, e in enumerate(eps)])
    S = style.transform(np.stack([e["windows"][K] for e in eps]))
    return rows, ep_id, Xstate[rows], S[ep_id]
