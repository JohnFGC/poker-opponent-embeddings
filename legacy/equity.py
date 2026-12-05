"""Vectorized 7-card poker evaluation and Monte Carlo equity against a RANDOM hand.

Used for the model INPUT feature: for each decision by bot X, `our` side is the other
player (we know our own cards at play time). eq_win / eq_tie = probability that our
hand beats / ties a uniformly random opponent hand on the current board (lose = 1-win-tie).
Unseen board cards are sampled (flop, turn) or enumerated exactly (river, preflop table).
"""
import numpy as np
import pandas as pd

RANKS, SUITS = "23456789TJQKA", "cdhs"
CODE = {r + s: i * 4 + j for i, r in enumerate(RANKS) for j, s in enumerate(SUITS)}
_B = 13
HI = np.full(1 << 14, -1, dtype=np.int64)
HI[1:] = np.floor(np.log2(np.arange(1, 1 << 14))).astype(np.int64)
POW = (1 << np.arange(13)).astype(np.int64)


def parse(strings, n_cards):
    """list of strings like 'QsAd' -> (N, n_cards) codes."""
    return np.array([[CODE[s[i:i + 2]] for i in range(0, 2 * n_cards, 2)] for s in strings],
                    dtype=np.int64).reshape(len(strings), n_cards)


def _straight_hi(m):
    e = (m << 1) | (m >> 12)                      # bit 0 = ace-low
    w = e & (e >> 1) & (e >> 2) & (e >> 3) & (e >> 4)
    h = HI[w]
    return np.where(h >= 0, h + 3, -1)


def _top(mask, k):
    out = np.empty((len(mask), k), dtype=np.int64)
    m = mask.copy()
    for j in range(k):
        h = HI[m]
        out[:, j] = h
        m = np.where(h >= 0, m & ~(1 << np.maximum(h, 0)), m)
    return out


def _pack(cat, ks):
    return cat * _B ** 5 + sum(np.maximum(k, 0) * _B ** (4 - i) for i, k in enumerate(ks))


def score7(card):
    """(N,7) card codes (rank*4+suit) -> int score; higher = better hand, equal = tie."""
    r, s = card >> 2, card & 3
    cnt = (r[:, :, None] == np.arange(13)).sum(1)
    m1, m2 = ((cnt >= 1) * POW).sum(1), ((cnt >= 2) * POW).sum(1)
    m3, m4 = ((cnt >= 3) * POW).sum(1), ((cnt >= 4) * POW).sum(1)
    suit_oh = s[:, :, None] == np.arange(4)
    sm = (suit_oh * np.left_shift(1, r)[:, :, None]).sum(1)
    fm = (sm * (suit_oh.sum(1) >= 5)).sum(1)
    clr = lambda m, x: m & ~np.left_shift(1, np.maximum(x, 0))

    best = _pack(0, _top(m1, 5).T)
    p = HI[m2]
    best = np.maximum(best, np.where(p >= 0, _pack(1, [p, *_top(clr(m1, p), 3).T]), -1))
    p2 = HI[clr(m2, p)]
    best = np.maximum(best, np.where(p2 >= 0, _pack(2, [p, p2, *_top(clr(clr(m1, p), p2), 1).T]), -1))
    t = HI[m3]
    best = np.maximum(best, np.where(t >= 0, _pack(3, [t, *_top(clr(m1, t), 2).T]), -1))
    sh = _straight_hi(m1)
    best = np.maximum(best, np.where(sh >= 0, _pack(4, [sh]), -1))
    best = np.maximum(best, np.where(fm > 0, _pack(5, _top(fm, 5).T), -1))
    pf = HI[clr(m2, t)]
    best = np.maximum(best, np.where((t >= 0) & (pf >= 0), _pack(6, [t, pf]), -1))
    q = HI[m4]
    best = np.maximum(best, np.where(q >= 0, _pack(7, [q, *_top(clr(m1, q), 1).T]), -1))
    sf = _straight_hi(fm)
    best = np.maximum(best, np.where(sf >= 0, _pack(8, [sf]), -1))
    return best


def equity_vs_random(hole, board, samples, rng, budget=200_000):
    """hole (N,2), board (N,k) with k in {0,3,4,5}. Returns (N,3): win, tie, lose."""
    N, k = len(hole), board.shape[1]
    need, avail_n = 5 - k, 50 - k
    out = np.zeros((N, 3))
    if k == 5:                                              # exact: all 990 opp hands
        i1, i2 = np.triu_indices(avail_n, 1)
        chunk = max(1, budget // len(i1))
    else:
        chunk = max(1, budget // samples)
    for a in range(0, N, chunk):
        h, b = hole[a:a + chunk], board[a:a + chunk]
        n = len(h)
        used = np.zeros((n, 52), bool)
        used[np.arange(n)[:, None], h] = True
        if k:
            used[np.arange(n)[:, None], b] = True
        avail = np.nonzero(~used)[1].reshape(n, avail_n)
        if k == 5:
            opp = np.stack([avail[:, i1], avail[:, i2]], -1)                # n,990,2
            fb = np.repeat(b[:, None, :], len(i1), 1)
            th = np.concatenate([opp, fb], -1)
            su1 = score7(np.concatenate([h, b], -1))             # our score: once per combo
            st = score7(th.reshape(-1, 7)).reshape(n, -1)
            w, ti = (su1[:, None] > st).mean(1), (su1[:, None] == st).mean(1)
            out[a:a + n] = np.stack([w, ti, 1 - w - ti], 1)
            continue
        else:
            m = 2 + need
            keys = rng.random((n, samples, avail_n))
            idx = np.argpartition(keys, m - 1, axis=-1)[..., :m]
            kk = np.take_along_axis(keys, idx, -1)
            idx = np.take_along_axis(idx, np.argsort(kk, -1), -1)           # random order
            picked = avail[np.arange(n)[:, None, None], idx]                 # n,S,m
            fb = np.concatenate([np.repeat(b[:, None, :], samples, 1), picked[..., 2:]], -1)
            us = np.concatenate([np.repeat(h[:, None, :], samples, 1), fb], -1)
            th = np.concatenate([picked[..., :2], fb], -1)
        su = score7(us.reshape(-1, 7)).reshape(n, -1)
        st = score7(th.reshape(-1, 7)).reshape(n, -1)
        w, ti = (su > st).mean(1), (su == st).mean(1)
        out[a:a + n] = np.stack([w, ti, 1 - w - ti], 1)
    return out


def _hole_class(h):
    r1, r2, s1, s2 = h[:, 0] >> 2, h[:, 1] >> 2, h[:, 0] & 3, h[:, 1] & 3
    return np.maximum(r1, r2) * 26 + np.minimum(r1, r2) * 2 + (s1 == s2)


def preflop_table(samples, rng, log=print):
    """class id -> (win, tie, lose) vs a random hand, for the 169 starting-hand classes."""
    reps, ids = [], []
    for hi in range(13):
        for lo in range(hi + 1):
            for suited in ((0, 1) if hi != lo else (0,)):
                reps.append([hi * 4 + 0, lo * 4 + (0 if suited else 1)])
                ids.append(hi * 26 + lo * 2 + suited)
    reps = np.array(reps)
    res = equity_vs_random(reps, np.zeros((len(reps), 0), dtype=np.int64), samples, rng)
    log(f"preflop table: {len(ids)} classes")
    return dict(zip(ids, map(tuple, res)))


def add_equity(df, samples=200, pre_samples=40000, seed=0, cache_dir=None, log=print):
    """Adds float32 columns eq_win, eq_tie (NaN where cards are missing).
    df needs: hole_opp (our cards), board (string), n_board. Results are cached per street."""
    from pathlib import Path
    rng = np.random.default_rng(seed)
    cd = Path(cache_dir) if cache_dir else None
    if cd:
        cd.mkdir(parents=True, exist_ok=True)
    key = df["hole_opp"].astype(str) + "|" + df["board"].astype(str)
    codes, uniq = pd.factorize(key)
    hole_s = [u.split("|")[0] for u in uniq]
    board_s = [u.split("|")[1] for u in uniq]
    nb = np.array([len(b) // 2 for b in board_s])
    W, T = np.full(len(uniq), np.nan), np.full(len(uniq), np.nan)
    ok = np.array([len(h) == 4 for h in hole_s])
    for k in (0, 3, 4, 5):
        sel = np.nonzero((nb == k) & ok)[0]
        if len(sel) == 0:
            continue
        f = cd / f"eq_k{k}_{len(sel)}.npy" if cd else None
        if f is not None and f.exists():
            res = np.load(f)
            log(f"street k={k}: loaded {len(sel)} cached")
        else:
            hole = parse([hole_s[i] for i in sel], 2)
            if k == 0:
                tab = preflop_table(pre_samples, rng, log)
                cls = _hole_class(hole)
                res = np.array([tab[c] for c in cls])
            else:
                board = parse([board_s[i] for i in sel], k)
                res = np.zeros((len(sel), 3))
                step = 50_000
                for a in range(0, len(sel), step):
                    res[a:a + step] = equity_vs_random(hole[a:a + step], board[a:a + step],
                                                       samples, rng)
                    log(f"street k={k}: {min(a + step, len(sel))}/{len(sel)}")
            if f is not None:
                np.save(f, res)
        W[sel], T[sel] = res[:, 0], res[:, 1]
    df["eq_win"] = W[codes].astype("float32")
    df["eq_tie"] = T[codes].astype("float32")
    return df
