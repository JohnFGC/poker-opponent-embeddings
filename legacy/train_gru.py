"""Train and evaluate the GRU opponent-style model on the fixed team split.

  python -u train_gru.py s3://cs230-poker-johngc/data/decisions_v2.parquet --k0_only --steps 800
  python -u train_gru.py s3://cs230-poker-johngc/data/decisions_v2.parquet --steps 1500 --kmax 25

Reference (dev set of the fixed split, all hands >= 101, same rows as the GRU's all-block eval):
B0 prior 1.014 | B1 state-only 0.7765  (extreme 0.843, near-eq 0.760).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

import b01
import gru
import seqdata as sd
import splits as sp

REF = {"B0": 1.0139, "B1": 0.7765}
EVAL_KS = (0, 5, 10, 25, 50, 100)


def run(df, steps=1000, B=32, kmax=100, hid=128, emb=64, lr=5e-4, lam=1.0, k0_only=False,
        eval_every=200, seed=0, out="gru", dev="cpu", extreme=sp.FROZEN_EXTREME, p_same=0.0,
        L=20, drop=0.2, pool="last+mean_obs", log=print):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    ents = sorted(df["entity"].unique())
    split = sp.make_fixed_split(ents, extreme, 0)
    sp.describe(split, ents, extreme)
    train_ents = [e for e in ents if sp.team_key(e) in split["train"]]
    t0 = time.time()
    d = sd.prepare(df, train_ents)
    log(f"prepared {len(d.y)} rows in {time.time() - t0:.0f}s; a variance {d.a_var:.4f}")
    codes = lambda teams: [i for i, n in enumerate(d.enames) if sp.team_key(n) in teams]
    dev_codes = codes(split["dev"])
    smp = sd.TrainSampler(d, split["train"], seed=seed, L=L, kmax=kmax, p_same=p_same,
                          k_mode="zero" if k0_only else "loguniform")
    gru.overfit_tiny(d, sd.TrainSampler(d, split["train"], seed=seed, kmax=min(kmax, 25)), log=log)

    mon_ks = (0,) if k0_only else (0, 10, 50)
    dev_eps = {K: sd.online_episodes(d, dev_codes, K=K, starts=[100, 1100, 2100]) for K in mon_ks}
    model = gru.Net(hid=hid, emb=emb, drop=drop, pool=pool).to(dev)
    log(f"model: {sum(p.numel() for p in model.parameters())} parameters, device {dev}")
    hist = gru.train(model, d, smp, dev_eps, extreme, steps=steps, B=B, lr=lr, lam=lam,
                     eval_every=eval_every, log=log, dev=dev)
    hist.to_csv(f"{out}_history.csv", index=False)
    torch.save(model.state_dict(), f"{out}_model.pt")

    ks = (0,) if k0_only else EVAL_KS
    full = gru.evaluate(model, d, {K: sd.online_episodes(d, dev_codes, K=K) for K in ks},
                        extreme, dev=dev)
    full.to_csv(f"{out}_dev_results.csv", index=False)
    log("\nDEV, all blocks (hands >= 101), GRU:")
    log(full.pivot(index="K", columns="group", values="logloss").round(4).to_string())
    log(f"reference: B0 {REF['B0']}  B1 {REF['B1']}")
    if not k0_only:
        k = 50 if 50 in ks else max(ks)
        sh = gru.evaluate(model, d, {k: sd.online_episodes(d, dev_codes, K=k, source="other_bot",
                                                           seed=1)}, extreme, dev=dev)
        real = full[(full.K == k) & (full.group == "all")].logloss.iloc[0]
        log(f"\nshuffle control at K={k}: own window {real:.4f} vs another bot's window "
            f"{sh[sh.group == 'all'].logloss.iloc[0]:.4f} (history is used if the second is worse)")
    return model, d, full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--kmax", type=int, default=100)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--k0_only", action="store_true")
    ap.add_argument("--p_same", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="gru")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    df = pd.read_parquet(a.table, columns=b01.LOAD_COLS)
    run(df, a.steps, a.batch, a.kmax, a.hid, a.emb, a.lr, a.lam, a.k0_only, a.eval_every, a.seed,
        a.out, a.device, p_same=a.p_same)
