"""Synthetic end-to-end test of seqdata.py + gru.py (no network)."""
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import b01, equity, gru, phh_parse as pp, seqdata as sd, splits as sp, test_pipeline as tp

torch.set_num_threads(2)
torch.manual_seed(0)
with tempfile.TemporaryDirectory() as tmp:
    tp.write_corpus(tmp, n_hands=320)
    df = pp.build_table(pp.local_items(tmp), lambda p: p.read_text(), Path(tmp) / "c",
                        keep_hole=True, verbose=False)
    df = equity.add_equity(df, samples=40, pre_samples=2000, cache_dir=Path(tmp) / "eq",
                           log=lambda m: None)
extreme = {"2014/Shover", "2014/Station", "2016/Nit", "2016/Maniac"}
ents = sorted(df.entity.unique())
fx = sp.make_fixed_split(ents, extreme, 0)
train_ents = [e for e in ents if sp.team_key(e) in fx["train"]]
dev_ents = [e for e in ents if sp.team_key(e) in fx["dev"]]
d = sd.prepare(df[b01.LOAD_COLS].copy(), train_ents)
print(f"rows {len(d.y)}, files {len(d.f_n)}, entities {len(d.enames)}, S {d.S.shape}, E {d.E.shape}")
assert np.isfinite(d.S).all() and np.isfinite(d.E).all()

# ---- sampler integrity -------------------------------------------------------
smp = sd.TrainSampler(d, fx["train"], seed=1, L=20, kmax=100)
cnt = Counter()
for _ in range(3000):
    ep = smp.episode()
    cnt[d.team[ep["e"]]] += 1
    assert d.team[ep["e"]] in fx["train"]
    if ep["K"] > 0:
        assert d.file_match[ep["wf"]] != d.file_match[ep["tf"]], "window from the target match"
        assert ep["ws"] + ep["K"] <= d.f_n[ep["wf"]] and ep["went"] == ep["e"]
    assert ep["ts"] + ep["L"] <= d.f_n[ep["tf"]]
share = np.array(list(cnt.values())) / 3000
print("team sampling shares:", dict(sorted((k, round(v / 3000, 3)) for k, v in cnt.items())))
assert share.max() / share.min() < 1.5, "teams not sampled ~equally"
smp2 = sd.TrainSampler(d, fx["train"], seed=2, p_same=1.0, kmax=100)
for _ in range(500):
    ep = smp2.episode()
    if ep["K"] > 0 and ep["wf"] == ep["tf"]:
        assert ep["ws"] + ep["K"] <= ep["ts"], "same-match window overlaps targets"
Ks = [smp.sample_K() for _ in range(5000)]
print("K: share zero %.2f, median %d, max %d" % (np.mean(np.array(Ks) == 0), np.median(Ks), max(Ks)))

# ---- batch contents ---------------------------------------------------------
b = smp.batch(16)
print("batch: X", tuple(b["X"].shape), "targets", len(b["y"]), "raise share %.2f" % (b["y"] == 2).float().mean())
for i in range(16):
    if b["lens"][i] > 0:
        assert b["X"][i, 0, sd.D_STATE - 1] == 1.0, "window must start at a hand's first decision"
        obs = b["X"][i, :b["lens"][i], sd.OBS_IDX]
        assert 0.2 < obs.mean() < 0.8
assert (b["a"][b["y"] == 2] >= 0).all() and torch.isnan(b["a"][b["y"] != 2]).all()

# ---- online dev/test episodes ---------------------------------------------------
dev_codes = [d.enames.index(e) for e in dev_ents]
eo = sd.online_episodes(d, dev_codes, K=25, L=200)
for ep in eo:
    assert ep["ws"] + ep["K"] == ep["ts"] and ep["wf"] == ep["tf"] and ep["ts"] >= 100
print("online episodes:", len(eo), "for", len(dev_codes), "dev bots")

# ---- model: shapes and sanity checks ---------------------------------------------
m = gru.Net(hid=32, emb=16)
lg, ah = m(b)
assert lg.shape == (len(b["y"]), 3) and ((ah > 0) & (ah < 1)).all()
first, last, mse = gru.overfit_tiny(d, sd.TrainSampler(d, fx["train"], seed=3, kmax=25), steps=300)
assert last < 0.35 * first, "cannot overfit a tiny batch"

dev_eps = {K: sd.online_episodes(d, dev_codes, K=K, L=200, starts=[100]) for K in (0, 10)}
model = gru.Net(hid=32, emb=16)
t = time.time()
hist = gru.train(model, d, sd.TrainSampler(d, fx["train"], seed=4, kmax=25), dev_eps, extreme,
                 steps=120, B=16, lr=2e-3, eval_every=60)
print(f"train 120 steps: {time.time() - t:.0f}s")
tab = gru.evaluate(model, d, {K: sd.online_episodes(d, dev_codes, K=K) for K in (0, 10, 25)}, extreme)
print(tab[tab.group == "all"].round(4).to_string(index=False))
sh = gru.evaluate(model, d, {25: sd.online_episodes(d, dev_codes, K=25, source="other_bot")}, extreme)
print("shuffle-control runs; K=25 logloss real vs other-bot window:",
      round(float(tab[(tab.K == 25) & (tab.group == "all")].logloss.iloc[0]), 4),
      round(float(sh[sh.group == "all"].logloss.iloc[0]), 4))
print("\nOK")
