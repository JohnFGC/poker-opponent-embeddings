"""Synthetic end-to-end test for splits.py + b01.py (no network)."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import b01, equity, phh_parse as pp, test_pipeline as tp

with tempfile.TemporaryDirectory() as tmp:
    tp.write_corpus(tmp, n_hands=320)
    df = pp.build_table(pp.local_items(tmp), lambda p: p.read_text(), Path(tmp) / "c",
                        keep_hole=True, verbose=False)
    df = equity.add_equity(df, samples=40, pre_samples=2000, cache_dir=Path(tmp) / "eq",
                           log=lambda m: None)
    extreme = {"2014/Shover", "2014/Station", "2016/Nit", "2016/Maniac"}
    df2 = b01.add_targets_and_history(df.copy().reset_index(drop=True))
    # target sanity
    r = df2[df2.cls >= 2]
    assert r.a.between(0, 1).all() and df2[df2.cls < 2].a.isna().all()
    assert (df2[df2.cls == 6].a == 1).all()
    print("a on raises: median %.3f, share ==1: %.3f" % (r.a.median(), (r.a == 1).mean()))
    # last-action history: first decision of a hand has none; later ones are set
    f = df2[df2.n_act_hand == 0]
    assert (f.last_own3 == 0).all() and (f.last_opp3 == 0).all() and (f.last_own_a == -1).all()
    later = df2[df2.last_opp3 == 2]
    assert (later.last_opp_a >= 0).all()
    print("history features ok")
    res = b01.main(df, split="fixed", extreme=extreme, max_train_rows=20000,
                   out_csv=str(Path(tmp) / "r.csv"))
    res = b01.main(df, split="cv", extreme=extreme, max_train_rows=20000,
                   out_csv=str(Path(tmp) / "r2.csv"))
    t = res[(res.split == "test") & (res.group == "all")].groupby("model").logloss.mean()
    assert t["B1_state"] < t["B0_prior"], t
    print("\nOK: B1 beats B0 on synthetic test:", t.round(3).to_dict())
