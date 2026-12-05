"""Parse ACPC heads-up no-limit .phhs files into a per-decision table.

One row = one decision by one bot. Features describe the PUBLIC state just before the
action; the label is `cls`. Hole cards are kept only in `priv_hole` (analysis only,
never a model input).

Assumptions (verify on real data, see check_amount_mode / the sanity prints):
  * players[i] is seat p{i+1} within each hand (seats swap between hands).
  * The first betting action of a hand is by the small blind (button).
  * `cbr X` is a raise-TO amount. amount_mode="street": X is the total bet on the
    current street (pokerkit convention). amount_mode="hand": X is cumulative over
    the whole hand (ACPC wire convention). check_amount_mode() counts violations
    under each reading so you can pick the right one.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:                      # Python >= 3.11
    import tomllib
except ImportError:       # older SageMaker/Colab kernels: pip install tomli
    import tomli as tomllib

# ---- action classes (the prediction target) ---------------------------------------
FOLD, CALL, RAISE_S, RAISE_M, RAISE_L, RAISE_XL, ALLIN = range(7)
N_CLASSES = 7
CLASS_NAMES = ["FOLD", "CALL/CHECK", "RAISE_S", "RAISE_M", "RAISE_L", "RAISE_XL", "ALLIN"]
# Raise size = (raise-to minus current high bet) / (pot + amount to call); cutpoints:
RAISE_EDGES = (0.4, 0.75, 1.25)

_RANKS = "23456789TJQKA"
_KINDS = ("f", "cc", "cbr")


def raise_bucket(frac: float, edges=RAISE_EDGES) -> int:
    for i, e in enumerate(edges):
        if frac <= e:
            return RAISE_S + i
    return RAISE_S + len(edges)


def _cards(s: str) -> list[str]:
    return [s[i:i + 2] for i in range(0, len(s), 2)]


def _board_feats(board: list[str]) -> tuple[int, int, int]:
    if not board:
        return 0, 0, -1
    ranks = [_RANKS.index(c[0]) for c in board]
    suits = [c[1] for c in board]
    return (int(len(set(ranks)) < len(ranks)),
            max(suits.count(s) for s in set(suits)),
            max(ranks))


def match_key(filename: str) -> str:
    """Strip '.phhs' and a trailing '.0'/'.1' half marker (INFERRED, unverified)."""
    stem = re.sub(r"\.phhs$", "", filename)
    return re.sub(r"\.[01]$", "", stem)


# ---- one hand -> decision rows ----------------------------------------------------
def hand_to_rows(h: dict, amount_mode: str = "street") -> tuple[list[dict], int]:
    players = list(h["players"])
    stacks = list(h["starting_stacks"])
    sb_amt, bb_amt = min(h["blinds_or_straddles"]), max(h["blinds_or_straddles"])
    acts = [a.split() for a in h["actions"]]
    first = next((t for t in acts if t[0] != "d" and len(t) > 1 and t[1] in _KINDS), None)
    if first is None:
        return [], 0
    sb = int(first[0][1:]) - 1          # first actor preflop = small blind
    bb = 1 - sb

    pc = [0, 0]                          # chips committed on earlier streets
    sbet = [0, 0]                        # chips committed on this street
    sbet[sb], sbet[bb] = sb_amt, bb_amt
    street, board, bfeat = 0, [], _board_feats([])
    n_raises = n_act_st = n_act_hand = 0
    last = [-1, -1]
    last_inc = bb_amt            # size of the last raise on this street (min-raise rule)
    hole: dict[int, str] = {}
    rows, anomalies = [], 0

    for t in acts:
        if t[0] == "d":
            if t[1] == "dh":
                hole[int(t[2][1:]) - 1] = t[3]
            elif t[1] == "db":
                for i in (0, 1):
                    pc[i] += sbet[i]
                    sbet[i] = 0
                street += 1
                board += _cards(t[2])
                bfeat = _board_feats(board)
                n_raises = n_act_st = 0
                last_inc = bb_amt
            continue
        if len(t) < 2 or t[1] not in _KINDS:
            continue                     # showdown/muck tokens etc.

        s, kind = int(t[0][1:]) - 1, t[1]
        cur = max(sbet)
        to_call = cur - sbet[s]
        pot = sum(pc) + sum(sbet)
        left = max(stacks[s] - pc[s] - sbet[s], 0)
        oleft = max(stacks[1 - s] - pc[1 - s] - sbet[1 - s], 0)
        max_to = min(sbet[s] + left, sbet[1 - s] + oleft)   # most that can matter: effective stack
        min_to = min(cur + last_inc, max_to)                # smallest legal raise-to
        row = dict(
            cur_bet_bb=cur / bb_amt, min_raise_to_bb=min_to / bb_amt, max_raise_to_bb=max_to / bb_amt,
            hand_idx=-1, seat=s, actor=players[s], other=players[1 - s],
            is_sb=int(s == sb), street=street,
            pot_bb=pot / bb_amt, to_call_bb=to_call / bb_amt, to_call_pot=to_call / pot,
            stack_bb=left / bb_amt, spr=left / pot,
            n_raises_street=n_raises, n_act_street=n_act_st, n_act_hand=n_act_hand,
            facing_bet=int(to_call > 0), n_board=len(board),
            board_paired=bfeat[0], board_max_suit=bfeat[1], board_high=bfeat[2],
            last_own_class=last[s], last_opp_class=last[1 - s],
            priv_hole=hole.get(s, ""), hole_opp=hole.get(1 - s, ""), board="".join(board), raise_to_bb=np.nan, raise_frac_pot=np.nan,
        )
        if kind == "f":
            cls = FOLD
        elif kind == "cc":
            cls = CALL
            sbet[s] += min(to_call, left)
        else:
            amt = float(t[2])
            to = amt if amount_mode == "street" else amt - pc[s]
            total_after = pc[s] + to
            if to <= cur or total_after > stacks[s] + 1e-9:
                anomalies += 1
            frac = max(to - cur, 0) / (pot + to_call)
            cls = ALLIN if total_after >= stacks[s] else raise_bucket(frac)
            row["raise_to_bb"], row["raise_frac_pot"] = to / bb_amt, frac
            sbet[s] = min(to, sbet[s] + left)
            last_inc = max(last_inc, to - cur)
            n_raises += 1
        row["cls"] = cls
        rows.append(row)
        last[s] = cls
        n_act_st += 1
        n_act_hand += 1
        if kind == "f":
            break
    return rows, anomalies


def parse_phhs(text: str, year: int, match_id: str, filename: str = "",
               amount_mode: str = "street") -> tuple[pd.DataFrame, int, int]:
    """Returns (decision table, #anomalies, #hands)."""
    doc = tomllib.loads(text)
    hands = sorted((int(k), v) for k, v in doc.items() if k.isdigit() and isinstance(v, dict))
    if not hands and "actions" in doc:
        hands = [(1, doc)]
    rows, anomalies = [], 0
    for idx, h in hands:
        r, a = hand_to_rows(h, amount_mode)
        for x in r:
            x["hand_idx"] = idx
        rows += r
        anomalies += a
    df = pd.DataFrame(rows)
    if len(df):
        df["year"], df["match_id"], df["file"] = year, match_id, filename
        df["entity"] = df["year"].astype(str) + "/" + df["actor"]
        df["other_entity"] = df["year"].astype(str) + "/" + df["other"]
    return df, anomalies, len(hands)


def check_amount_mode(text: str) -> dict:
    """Violations under each reading of `cbr X`. The right one should be ~0."""
    return {m: parse_phhs(text, 0, "x", amount_mode=m)[1] for m in ("street", "hand")}


# ---- building the table (local dir or remotezip) ------------------------------------
def _safe(name: str) -> str:
    return re.sub(r"[^\w.\-]", "_", name)


_STR_COLS = ["actor", "other", "match_id", "file", "entity", "other_entity", "priv_hole", "hole_opp", "board"]


def _compact(df: pd.DataFrame, keep_hole: bool = False) -> pd.DataFrame:
    """Shrink memory ~5x: drop hole cards, downcast numbers, arrow-backed strings."""
    if not keep_hole:
        df = df.drop(columns=["priv_hole", "hole_opp"], errors="ignore")
    for c in df.columns:
        if c in _STR_COLS:
            df[c] = df[c].astype("string[pyarrow]")
        elif df[c].dtype.kind == "f":
            df[c] = df[c].astype("float32")
        elif df[c].dtype.kind == "i":
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df


def build_table(items, read_fn, cache_dir, amount_mode="street", verbose=True,
                keep_hole=False) -> pd.DataFrame:
    """items: iterable of (year, filename, handle); read_fn(handle) -> str.
    Each file is cached as parquet + a small json sidecar (hands, anomalies)."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    frames, report = [], []
    for year, fn, handle in items:
        stem = cache / _safe(f"{year}_{fn}")
        pq, js = stem.with_suffix(".parquet"), stem.with_suffix(".json")
        if pq.exists() and js.exists():
            df, meta = pd.read_parquet(pq), json.loads(js.read_text())
        else:
            df, anom, nh = parse_phhs(read_fn(handle), year, match_key(fn), fn, amount_mode)
            if len(df):
                df = _compact(df, keep_hole)
            meta = dict(file=fn, year=year, hands=nh, anomalies=anom, rows=len(df))
            if len(df):
                df.to_parquet(pq)
            js.write_text(json.dumps(meta))
        report.append(meta)
        if len(df):
            frames.append(df)
    rep = pd.DataFrame(report)
    if verbose and len(rep):
        print(f"parsed {len(rep)} files, {rep.hands.sum()} hands, "
              f"{rep.anomalies.sum()} amount anomalies")
    return pd.concat(frames, ignore_index=True)


def local_items(root):
    """root/<year>/**/*.phhs  (used by the synthetic test)."""
    for p in sorted(Path(root).glob("*/**/*.phhs")):
        yield int(p.relative_to(root).parts[0]), p.name, p


# ---- remotezip helpers (Colab) ---------------------------------------------------------
def peek_players(rz, member: str, nbytes: int = 8192):
    """Bot names from the head of a file (no filename conventions needed)."""
    with rz.open(member) as f:
        head = f.read(nbytes).decode("utf-8", "ignore")
    m = re.search(r"players\s*=\s*\[([^\]]*)\]", head)
    return tuple(re.findall(r"""['"]([^'"]+)['"]""", m.group(1))) if m else None


def sample_matches(peeks: dict, n_per_bot: int = 4, seed: int = 0):
    """peeks: {(year, filename): (botA, botB)}. Greedily picks matches so every
    (year, bot) gets ~n_per_bot matches. A match = both halves (same match_key).
    Returns (sorted list of (year, match_key), Counter of matches per entity)."""
    rng = random.Random(seed)
    by_match = defaultdict(set)
    for (year, fn), pl in peeks.items():
        if pl:
            by_match[(year, match_key(fn))].update(f"{year}/{p}" for p in pl)
    by_entity = defaultdict(list)
    for m, es in by_match.items():
        for e in es:
            by_entity[e].append(m)
    entities = sorted(by_entity)
    rng.shuffle(entities)
    counts, chosen = Counter(), set()
    for e in entities:
        cands = sorted(m for m in by_entity[e] if m not in chosen)
        rng.shuffle(cands)
        for m in cands:
            if counts[e] >= n_per_bot:
                break
            chosen.add(m)
            for x in by_match[m]:
                counts[x] += 1
    return sorted(chosen), counts