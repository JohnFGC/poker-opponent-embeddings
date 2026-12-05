"""Which scale should the 'aggressiveness' output use?

For every raise (any cbr, incl. all-in) define, with `cur` = highest bet on the street:
    inc     = raise_to - cur            (how much the bot raised BY)
    min_inc = min_raise_to - cur        (smallest legal raise)      -> 0
    max_inc = max_raise_to - cur        (all-in for effective stack) -> 1
Candidates map inc onto [0, 1]:
    linear : (inc - min_inc) / (max_inc - min_inc)
    sqrt   : sqrt(linear)
    log    : ln(inc / min_inc) / ln(max_inc / min_inc)
Raises where only an all-in is possible (min = max) are set to 1.

Criteria (printed per scale):
  * mass in the first / last 5% of [0,1]   - a good scale does not pile up at one end
  * normalized histogram entropy (20 bins) - spread of the target
  * style signal: share of variance explained by WHICH bot raised, after removing
    the situation (street x facing_bet) -> higher = bots separate more on this scale
Usage:  import agg_scale_test as t; t.run(df)     (df needs the new parser columns)
"""
import numpy as np
import pandas as pd

from phh_parse import RAISE_S

BINS = 20


def agg_scales(df: pd.DataFrame) -> pd.DataFrame:
    r = df[df.cls >= RAISE_S]
    cur = r.cur_bet_bb.to_numpy(float)
    inc = r.raise_to_bb.to_numpy(float) - cur
    mn = r.min_raise_to_bb.to_numpy(float) - cur
    mx = r.max_raise_to_bb.to_numpy(float) - cur
    span = mx - mn
    degen = span <= 1e-6
    safe_span = np.where(degen, 1.0, span)
    lin = np.clip((inc - mn) / safe_span, 0, 1)
    ratio = np.clip(inc / np.maximum(mn, 1e-9), 1.0, None)
    lg = np.clip(np.log(ratio) / np.log(np.where(degen, 2.0, mx / np.maximum(mn, 1e-9))), 0, 1)
    out = pd.DataFrame({"entity": r.entity.to_numpy(), "street": r.street.to_numpy(),
                        "facing": r.facing_bet.to_numpy(), "degenerate": degen,
                        "linear": np.where(degen, 1.0, lin),
                        "sqrt": np.where(degen, 1.0, np.sqrt(lin)),
                        "log": np.where(degen, 1.0, lg)})
    return out


def style_signal(d: pd.DataFrame, col: str) -> float:
    """Share of variance explained by entity, after removing street x facing means."""
    y = d[col] - d.groupby(["street", "facing"])[col].transform("mean")
    tot = (y ** 2).sum()
    between = (d.assign(y=y).groupby("entity").y.transform("mean") ** 2).sum()
    return float(between / tot) if tot > 0 else float("nan")


def run(df: pd.DataFrame, entities=None):
    chk = df[df.cls >= RAISE_S]
    viol = float((chk.raise_to_bb < chk.min_raise_to_bb - 1e-3).mean())
    over = float((chk.raise_to_bb > chk.max_raise_to_bb + 1e-3).mean())
    print(f"sanity: raises below my min-raise rule: {viol:.2%}; above max: {over:.2%} "
          f"(should be ~0; if not, the min-raise rule is wrong)")
    d = agg_scales(df)
    if entities is not None:
        d = d[d.entity.isin(entities)]
    print(f"{len(d)} raises; only-all-in-possible (degenerate): {d.degenerate.mean():.2%}; "
          f"all-in share of raises: {(d.linear >= 0.999).mean():.2%}")
    rows = []
    for c in ("linear", "sqrt", "log"):
        h, _ = np.histogram(d[c], bins=BINS, range=(0, 1))
        p = h / h.sum()
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(BINS))
        q = d[c].quantile([.05, .25, .5, .75, .95]).round(3).tolist()
        rows.append(dict(scale=c, q05_25_50_75_95=q, first5pct=float((d[c] < .05).mean()),
                         last5pct=float((d[c] > .95).mean()), entropy=round(ent, 3),
                         style_signal=round(style_signal(d, c), 4)))
    res = pd.DataFrame(rows).set_index("scale")
    print(res.to_string())
    print("\nhistogram (20 bins, share of raises):")
    for c in ("linear", "sqrt", "log"):
        h, _ = np.histogram(d[c], bins=BINS, range=(0, 1))
        print(f"{c:7s}", " ".join(f"{x:.2f}" for x in h / h.sum()))
    return res
