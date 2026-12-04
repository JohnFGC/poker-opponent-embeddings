"""Team-level train/dev/test splits (fixed split + stratified K-fold CV) and sampling weights.

A TEAM is never split across train/dev/test (entries like Hyperborean iro/tbr or Slumbot
2014/16/17 are near-copies). The extreme/near-equilibrium labels are FROZEN below (taken from
the heuristic run on the full 218-file sample) so splits do not change when code changes.
Teams that contain an extreme bot are dealt out first, so every dev/test set contains some.
"""
import re
from collections import defaultdict

import numpy as np

TEAM_OVERRIDES = {"hitcz_2pn_2016": "hit", "HITSZ_CS_14": "hit", "HITSZ_2pn_2017": "hit"}

FROZEN_EXTREME = {
    "2014/HITSZ_CS_14", "2014/KEmpfer", "2014/Lucifer", "2014/PijaiBot", "2014/Rembrant3",
    "2014/SartreNLExp", "2016/hitcz_2pn_2016", "2016/kempfer_2pn_2016",
    "2016/rembrant5_2pn_2016", "2017/ASHE_2pn_2017", "2017/ElDonatoro_2pn_2017",
    "2017/PPPIMC_2pn_2017", "2017/PokerBot5_2pn_2017", "2017/Rembrant6_2pn_2017",
    "2017/SimpleRule_2pn_2017"}

FORCE_TRAIN_TEAMS = ("lucifer",)      # the only heavy shover: keep it learnable


def team_key(entity: str) -> str:
    bot = entity.split("/", 1)[1]
    if bot in TEAM_OVERRIDES:
        return TEAM_OVERRIDES[bot]
    return re.sub(r"\d+$", "", bot.lower().split("_")[0])


def _info(entities, extreme):
    teams = defaultdict(list)
    for e in entities:
        teams[team_key(e)].append(e)
    return dict(teams), {t: any(e in extreme for e in es) for t, es in teams.items()}


def _cost(assign, teams, extreme, fracs):
    """How far each bin is from its target share of entities, extreme entities and years."""
    ents = [e for es in teams.values() for e in es]
    tot, tot_x = len(ents), sum(e in extreme for e in ents)
    years = sorted({e.split("/")[0] for e in ents})
    tot_y = {y: sum(e.startswith(y) for e in ents) for y in years}
    c = 0.0
    for b, f in fracs.items():
        es = [e for t, bb in assign.items() if bb == b for e in teams[t]]
        c += ((len(es) - f * tot) / (f * tot)) ** 2
        c += ((sum(e in extreme for e in es) - f * tot_x) / max(f * tot_x, 1)) ** 2
        for y in years:
            c += ((sum(e.startswith(y) for e in es) - f * tot_y[y]) / max(f * tot_y[y], 1)) ** 2
    return c


def _search(teams, has_ext, forced, quotas_ext, quotas_non, fracs, extreme, rng):
    ext = sorted(t for t, x in has_ext.items() if x and t not in forced)
    non = sorted(t for t, x in has_ext.items() if not x and t not in forced)
    bins = list(fracs)
    assign = dict(forced)
    for pool, quotas in ((ext, quotas_ext), (non, quotas_non)):
        p = list(rng.permutation(pool))
        for b in bins:
            for _ in range(quotas[b]):
                assign[p.pop()] = b
        assert not p
    return assign, _cost(assign, teams, extreme, fracs)


def _best(teams, has_ext, forced, qe_fn, qn_fn, fracs, extreme, seed, n_cand):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_cand):
        qe, qn = qe_fn(rng), qn_fn(rng)
        a, c = _search(teams, has_ext, forced, qe, qn, fracs, extreme, rng)
        if best is None or c < best[1]:
            best = (a, c)
    return best[0]


def make_fixed_split(entities, extreme=FROZEN_EXTREME, seed=0, n_cand=4000,
                     force_train=FORCE_TRAIN_TEAMS):
    teams, has_ext = _info(entities, extreme)
    n = len(teams)
    n_eval = max(1, round(0.2 * n))
    n_ext = sum(has_ext.values())
    e_eval = max(1, round(0.2 * n_ext))
    forced = {t: "train" for t in force_train if t in teams}
    f_ext = sum(has_ext[t] for t in forced)
    qe = {"train": n_ext - 2 * e_eval - f_ext, "dev": e_eval, "test": e_eval}
    qn = {"train": (n - n_ext) - 2 * (n_eval - e_eval), "dev": n_eval - e_eval,
          "test": n_eval - e_eval}
    assert min(qe.values()) >= 0 and min(qn.values()) >= 0, (qe, qn)
    fracs = {"train": 1 - 2 * n_eval / n, "dev": n_eval / n, "test": n_eval / n}
    a = _best(teams, has_ext, forced, lambda r: qe, lambda r: qn, fracs, extreme, seed, n_cand)
    return {b: {t for t, bb in a.items() if bb == b} for b in fracs}


def make_cv_folds(entities, extreme=FROZEN_EXTREME, n_folds=5, seed=0, n_cand=4000):
    """Returns n_folds dicts {train, dev, test} of team sets. Fold i: test=i, dev=i+1."""
    teams, has_ext = _info(entities, extreme)
    n, n_ext = len(teams), sum(has_ext.values())
    bins = [f"f{i}" for i in range(n_folds)]

    def quotas(total, n_total_nonext=None):
        def fn(rng):
            q = {b: total // n_folds for b in bins}
            for i in rng.permutation(n_folds)[: total % n_folds]:
                q[bins[i]] += 1
            return q
        return fn

    def qe_fn(rng):
        return quotas(n_ext)(rng)

    sizes_cache = {}

    def qn_fn(rng):               # fill each fold up to its size; sizes differ by <= 1
        qe = qe_fn.last
        size = {b: n // n_folds for b in bins}
        order = list(rng.permutation(n_folds))
        # give the +1 remainder to folds that currently hold the most extreme teams last
        extra = n % n_folds
        for i in sorted(order, key=lambda i: qe[bins[i]])[:extra]:
            size[bins[i]] += 1
        return {b: size[b] - qe[b] for b in bins}

    def qe_wrapped(rng):
        q = qe_fn(rng)
        qe_fn.last = q
        return q

    fracs = {b: 1 / n_folds for b in bins}
    a = _best(teams, has_ext, {}, qe_wrapped, qn_fn, fracs, extreme, seed, n_cand)
    folds = [{t for t, bb in a.items() if bb == b} for b in bins]
    out = []
    for i in range(n_folds):
        j = (i + 1) % n_folds
        out.append({"test": folds[i], "dev": folds[j],
                    "train": set().union(*[folds[k] for k in range(n_folds) if k not in (i, j)])})
    return out


def entity_weights(entities):
    """Each TEAM gets equal total weight; entities share their team's weight equally."""
    teams, _ = _info(entities, set())
    return {e: 1.0 / (len(teams) * len(es)) for es in teams.values() for e in es}


def describe(split, entities, extreme=FROZEN_EXTREME):
    teams, has_ext = _info(entities, extreme)
    for b in ("train", "dev", "test"):
        ts = sorted(split[b])
        es = [e for t in ts for e in teams[t]]
        yrs = {y: sum(e.startswith(y) for e in es) for y in ("2014", "2016", "2017")}
        print(f"  {b:5s} {len(ts):2d} teams, {len(es):2d} entities "
              f"({sum(e in extreme for e in es)} extreme; years {yrs})")
        print("        " + ", ".join(t + ("*" if has_ext[t] else "") for t in ts))
