"""GRU opponent-style model, loss, training loop, evaluation and sanity checks."""
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import seqdata as sd


class Net(nn.Module):
    """window tokens -> GRU -> embedding;  [embedding, state, equity/last-actions, K feats]
    -> MLP -> 3 action logits + a in (0,1).  K=0 uses a learned 'no history' embedding."""

    def __init__(self, hid=128, emb=64, drop=0.2, pool="last+mean_obs"):
        super().__init__()
        self.pool = pool
        self.inp = nn.Sequential(nn.Linear(sd.D_TOK, hid), nn.ReLU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.proj = nn.Linear(hid * (2 if pool == "last+mean_obs" else 1), emb)
        self.no_hist = nn.Parameter(torch.zeros(emb))
        self.head = nn.Sequential(nn.Linear(emb + sd.D_STATE + sd.D_EXTRA + 2, 128), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 4))

    def encode(self, X, lens):
        B, T = X.shape[0], X.shape[1]
        emb = self.no_hist.expand(B, -1).clone()
        nz = lens > 0
        if nz.any():
            x = self.inp(X[nz])
            ln = lens[nz]
            packed = pack_padded_sequence(x, ln.cpu(), batch_first=True, enforce_sorted=False)
            out, h = self.gru(packed)
            feat = h[0]
            if self.pool == "last+mean_obs":
                out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
                obs = X[nz][:, :, sd.OBS_IDX] > 0.5
                valid = torch.arange(T, device=X.device)[None, :] < ln[:, None]
                m = (obs & valid).float().unsqueeze(-1)
                feat = torch.cat([feat, (out * m).sum(1) / m.sum(1).clamp(min=1)], 1)
            emb[nz] = self.proj(feat)
        return emb

    def forward(self, b):
        e = self.encode(b["X"], b["lens"])
        h = torch.cat([e[b["ep"]], b["S"], b["E"], b["kf"][b["ep"]]], 1)
        o = self.head(h)
        return o[:, :3], torch.sigmoid(o[:, 3])


def loss_fn(logits, ahat, y, a, a_var, lam):
    ce = F.cross_entropy(logits, y)
    m = y == 2
    mse = ((ahat[m] - a[m]) ** 2).mean() / a_var if m.any() else logits.sum() * 0
    return ce + lam * mse, float(ce.detach()), float(mse.detach())


def to_dev(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def predict(model, d, eps, bs=32, dev="cpu"):
    model.eval()
    P, A, Y, AA, E, K = [], [], [], [], [], []
    for i in range(0, len(eps), bs):
        b = sd.make_batch(d, eps[i:i + bs])
        lg, ah = model(to_dev(b, dev))
        P.append(torch.softmax(lg, 1).cpu().numpy()); A.append(ah.cpu().numpy()); Y.append(b["y"].numpy())
        AA.append(b["a"].numpy()); E.append(b["ent"]); K.append(b["K"])
    c = np.concatenate
    return dict(p=c(P), ahat=c(A), y=c(Y), a=c(AA), ent=c(E), K=c(K))


def summarize(res, d, extreme):
    ext_by_ent = np.array([n in extreme for n in d.enames])
    ext = ext_by_ent[res["ent"]]
    ll = -np.log(np.maximum(res["p"][np.arange(len(res["y"])), res["y"]], 1e-9))
    rows = []
    for K in sorted(set(res["K"].tolist())):
        for g, mg in (("all", np.ones(len(ll), bool)), ("extreme", ext), ("near_eq", ~ext)):
            m = (res["K"] == K) & mg
            if m.sum() == 0:
                continue
            r = m & (res["y"] == 2)
            rows.append(dict(K=K, group=g, logloss=ll[m].mean(),
                             acc=float((res["p"][m].argmax(1) == res["y"][m]).mean()),
                             nmse_a=float(np.mean((res["ahat"][r] - res["a"][r]) ** 2) / d.a_var)
                             if r.sum() else np.nan, n=int(m.sum())))
    return pd.DataFrame(rows)


def evaluate(model, d, eps_by_K, extreme, dev="cpu"):
    out = []
    for K, eps in eps_by_K.items():
        out.append(summarize(predict(model, d, eps, dev=dev), d, extreme))
    return pd.concat(out, ignore_index=True)


def train(model, d, sampler, dev_eps, extreme, steps=1000, B=32, lr=5e-4, wd=0.01, lam=1.0,
          eval_every=200, clip=1.0, warmup=50, log=print, dev="cpu"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, hist, t0 = None, [], time.time()
    run = []
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / warmup)
        model.train()
        b = to_dev(sampler.batch(B), dev)
        lg, ah = model(b)
        loss, ce, mse = loss_fn(lg, ah, b["y"], b["a"], d.a_var, lam)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        run.append((ce, mse))
        if step % eval_every == 0 or step == steps:
            m = evaluate(model, d, dev_eps, extreme, dev=dev)
            allr = m[m.group == "all"].set_index("K").logloss
            score = float(allr.mean())
            hist.append(dict(step=step, train_ce=np.mean([r[0] for r in run[-eval_every:]]),
                             train_mse=np.mean([r[1] for r in run[-eval_every:]]), dev_mean=score,
                             **{f"dev_K{k}": v for k, v in allr.items()}))
            log(f"step {step:5d} | train ce {hist[-1]['train_ce']:.4f} nmse {hist[-1]['train_mse']:.3f}"
                f" | dev " + " ".join(f"K{k}={v:.4f}" for k, v in allr.items())
                + f" | {time.time() - t0:.0f}s")
            if best is None or score < best[0]:
                best = (score, copy.deepcopy(model.state_dict()))
    if best is not None:
        model.load_state_dict(best[1])
    return pd.DataFrame(hist)


def overfit_tiny(d, sampler, steps=300, B=8, lr=2e-3, hid=64, log=print):
    """Sanity check 1: the model must be able to memorize one small fixed batch."""
    torch.manual_seed(0)
    b = sampler.batch(B)
    model = Net(hid=hid, emb=32, drop=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for s in range(steps):
        lg, ah = model(b)
        loss, ce, mse = loss_fn(lg, ah, b["y"], b["a"], d.a_var, 1.0)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or ce
    log(f"overfit tiny batch ({len(b['y'])} rows): CE {first:.3f} -> {ce:.3f}, nmse_a -> {mse:.3f}")
    return first, ce, mse
