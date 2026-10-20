"""Synthetic .phhs generator + end-to-end test (no network needed).

Generates heads-up NL matches in the same layout as the ACPC PHH files (p2 = small
blind acts first, players[] swaps every hand, cbr = raise-to on the street), with bots
of known style, then checks that the parser recovers those styles and that the
baselines run.   python test_pipeline.py
"""
import random
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

import phh_parse as pp
import style_stats as ss
from run_baselines import main

CARDS = [r + s for r in "23456789TJQKA" for s in "cdhs"]
EQ = dict(fold=0.30, raise_=0.30, allin=0.02, sizes=[0.5, 0.75, 1.0])
BOTS = {
    "Shover": dict(fold=0.05, raise_=0.85, allin=0.90, sizes=[1.0]),
    "Station": dict(fold=0.08, raise_=0.03, allin=0.00, sizes=[0.5]),
    "Maniac": dict(fold=0.10, raise_=0.70, allin=0.03, sizes=[1.0, 1.5]),
    "Nit": dict(fold=0.65, raise_=0.10, allin=0.01, sizes=[0.75]),
    "EqA_iro": {**EQ}, "EqA_tbr": {**EQ, "raise_": 0.32},
    "EqB_iro": {**EQ, "fold": 0.34}, "EqB_tbr": {**EQ, "fold": 0.36, "sizes": [0.5, 1.0]},
    "EqC": {**EQ, "raise_": 0.26, "allin": 0.04}, "EqD": {**EQ, "fold": 0.28, "raise_": 0.34},
}


def gen_hand(rng, names):
    stacks, sb = [20000, 20000], 1
    deck = rng.sample(CARDS, 9)
    acts = [f"d dh p1 {deck[0]}{deck[1]}", f"d dh p2 {deck[2]}{deck[3]}"]
    pc, bet = [0, 0], [0, 0]
    bet[sb], bet[1 - sb] = 50, 100
    bi, street, to_act = 4, 0, sb
    while True:
        acted = set()
        while True:
            s, o = to_act, 1 - to_act
            cur = max(bet)
            tc = cur - bet[s]
            left = stacks[s] - pc[s] - bet[s]
            oleft = stacks[o] - pc[o] - bet[o]
            pot = sum(pc) + sum(bet)
            P = BOTS[names[s].split("@")[0]]
            if tc > 0 and rng.random() < P["fold"]:
                acts.append(f"p{s+1} f")
                return acts
            if oleft > 0 and left > tc and rng.random() < P["raise_"]:
                if rng.random() < P["allin"]:
                    to = bet[s] + left
                else:
                    to = min(cur + max(100, int(rng.choice(P["sizes"]) * (pot + tc))),
                             bet[s] + left)
                acts.append(f"p{s+1} cbr {to}")
                bet[s] = to
            else:
                acts.append(f"p{s+1} cc")
                bet[s] += min(tc, left)
            acted.add(s)
            to_act = o
            if len(acted) == 2 and bet[0] == bet[1]:
                break
        for i in (0, 1):
            pc[i] += bet[i]
            bet[i] = 0
        if street == 3:
            return acts
        allin = stacks[0] - pc[0] == 0 or stacks[1] - pc[1] == 0
        while True:
            street += 1
            n = 3 if street == 1 else 1
            acts.append("d db " + "".join(deck[bi:bi + n]))
            bi += n
            if not allin or street == 3:
                break
        if allin:
            return acts
        to_act = 1 - sb


def gen_match(rng, A, B, n_hands):
    out = []
    for i in range(n_hands):
        names = [A, B] if i % 2 == 0 else [B, A]
        acts = gen_hand(rng, names)
        out.append(f"[{i+1}]\nvariant = 'NT'\nblinds_or_straddles = [50, 100]\n"
                   f"starting_stacks = [20000, 20000]\n"
                   f"actions = [{', '.join(repr(a) for a in acts)}]\n"
                   f"players = [{names[0]!r}, {names[1]!r}]\n")
    return "\n".join(out)


def write_corpus(root, n_hands=400, seed=0):
    rng = random.Random(seed)
    years = {2014: ["Shover", "Station", "EqA_iro", "EqA_tbr", "EqB_iro"],
             2016: ["Nit", "Maniac", "EqB_tbr", "EqC", "EqD"]}
    for y, bots in years.items():
        d = Path(root) / str(y)
        d.mkdir(parents=True, exist_ok=True)
        for (A, B) in combinations(bots, 2):
            for m in range(2):
                for half in (0, 1):
                    (d / f"{A}.{B}.m{m}.{half}.phhs").write_text(
                        gen_match(rng, A, B, n_hands))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        write_corpus(tmp)
        df = pp.build_table(pp.local_items(tmp), lambda p: p.read_text(), Path(tmp) / "cache")
        print(pp.check_amount_mode(next(pp.local_items(tmp))[2].read_text()))

        # ---- parser sanity ----
        assert set(df.cls.unique()) <= set(range(7))
        assert df.groupby(["entity", "match_id", "hand_idx"]).size().min() >= 1
        sbshare = df[df.n_act_hand == 0].groupby("entity").is_sb.mean()
        print("first decision of hand is SB share (expect 1.0):", sbshare.min(), sbshare.max())
        hands = ss.hand_counts(df)
        est = ss.entity_stats(hands, ss.StyleStats(5.0).fit(hands))
        print(est.round(2).loc[["2014/Shover", "2014/Station", "2016/Nit", "2016/Maniac",
                                "2014/EqA_iro"], ["open_raise", "open_allin", "limp",
                                                  "fold_to_raise", "allin_rate"]])
        assert est.loc["2014/Shover", "open_allin"] > 0.6
        assert est.loc["2014/Station", "limp"] > est.loc["2014/EqA_iro", "limp"]
        assert est.loc["2016/Nit", "fold_to_raise"] > est.loc["2016/Maniac", "fold_to_raise"]
        # hands table covers hands where entity never acted
        assert len(hands) >= df.groupby(["entity", "match_id", "hand_idx"]).ngroups

        res = main(df, seeds=(0,), Ks=(5, 25, 100), n_ep=15, n_q=40)
        print("\nOK")
