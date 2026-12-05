"""pipeline.py - the milestone model/training code as an importable module (no side effects on import).

Differences from milestone_pipeline.py (everything else is copied unchanged):
  * data comes from stage_a_loader.py output (cache_stageA/seqs_*.pkl) + the frozen whole-team split
    (splits_stageA.json); the validation set is the frozen milestone EV (ev_2016.pt)
  * Net takes hid / layers / drop / nhead (same defaults as the milestone)
  * train_model evaluates every `every` steps on val (frozen EV), train-dev and train (eval mode),
    keeps the best checkpoint by val NLL at K=k_mon, and reports val at all K for that checkpoint
  * train-dev = whole matches (files) held out from the training bots; it measures variance on seen bots
Python 3.10 compatible.
"""
import glob, json, os, pickle, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("NTHREADS", "1")))      # 1 thread per worker; run 2 workers on 2 vCPU

FACING_EDGES, COARSE = [1.0, 3.0, 10.0, 30.0], [3, 10, 30]
N_ACT = len(COARSE) + 4
KS = (5, 10, 25, 50, 100)
SPLIT_JSON, EV_PT, TEST_PT, TRAINDEV_JSON = "splits_stageA.json", "ev_2016.pt", "test_set.pt", "traindev.json"


# ------------------------------------------------------------------ data
def onehot(idx, n):
    """One-hot encode integer indices `idx` into `n` float32 columns."""
    return np.eye(n, dtype=np.float32)[idx]


def build(seqs, edges=COARSE):
    """Adds A (7 classes), S (N x 12), H = [S; onehot(A)] (N x 19) to every sequence (milestone code)."""
    n_act = len(edges) + 4
    for s in seqs:
        R = s["R"]
        kind = R[:, 3].astype(int)
        size = R[:, 4]
        A = np.where(kind == 0, 0, np.where(kind == 1, 1, 2 + np.searchsorted(edges, size)))
        A = np.where((kind == 2) & (size >= 200), n_act - 1, A).astype(np.int64)
        S = np.concatenate([onehot(R[:, 0].astype(int), 2), onehot(np.minimum(R[:, 1].astype(int), 4), 5),
                            onehot(np.searchsorted(FACING_EDGES, R[:, 2]), 5)], axis=1)
        s["A"], s["S"], s["H"] = A, S, np.concatenate([S, onehot(A, n_act)], axis=1)
    return n_act


def find_seqs_pkl():
    """Return the cached sequence pickle (cache_stageA/seqs_*.pkl) that covers the most years."""
    c = glob.glob("cache_stageA/seqs_*.pkl")
    assert c, "no cache_stageA/seqs_*.pkl: run stage_a_loader.py build first"
    return max(c, key=lambda p: (p.count("-"), os.path.getsize(p)))     # the one with the most years


def load_data(seqs_pkl=None, split_json=SPLIT_JSON):
    """Returns dict with train / val / test lists of featurised sequences (whole-team split)."""
    seqs = pickle.load(open(seqs_pkl or find_seqs_pkl(), "rb"))
    sp = json.load(open(split_json))
    keep = set(sp["train"]) | set(sp["val"]) | set(sp["test"])
    seqs = [s for s in seqs if s["team"] in keep]
    assert build(seqs) == N_ACT
    bot_id = {b: i for i, b in enumerate(sorted({s["bot"] for s in seqs}))}
    for s in seqs:
        s["bid"] = bot_id[s["bot"]]
    pool = {r: [s for s in seqs if s["team"] in set(sp[r])] for r in ("train", "val", "test")}
    pool["bot_id"], pool["split"] = bot_id, sp
    return pool


def split_traindev(train, path=TRAINDEV_JSON, seed=7):
    """Hold out one whole match (file) per training bot (only if every training bot in it keeps >= 2
    sequences). Returns (fit, traindev). Frozen to JSON."""
    if os.path.exists(path):
        held = set(json.load(open(path)))
    else:
        rng = random.Random(seed)
        by_match, by_bot = defaultdict(list), defaultdict(list)
        for s in train:
            by_match[s["match"]].append(s["bot"])
            by_bot[s["bot"]].append(s["match"])
        remaining = {b: len(m) for b, m in by_bot.items()}
        held = set()
        for b in sorted(by_bot):
            if any(m in held for m in by_bot[b]):
                continue                                       # already has a held-out match
            cands = sorted(by_bot[b])
            rng.shuffle(cands)
            for m in cands:
                bots_in = by_match[m]
                if all(remaining[x] >= 3 for x in bots_in):
                    held.add(m)
                    for x in bots_in:
                        remaining[x] -= 1
                    break
        json.dump(sorted(held), open(path, "w"))
    fit = [s for s in train if s["match"] not in held]
    td = [s for s in train if s["match"] in held]
    return fit, td


def sample(pool, n, rng, wmax):
    """Milestone sampler: sequence uniform, t uniform in [wmax, len). Returns hist, state, target, bot ids."""
    hs, st, tg, bi = [], [], [], []
    for _ in range(n):
        s = pool[rng.integers(len(pool))]
        t = rng.integers(wmax, len(s["A"]))
        hs.append(s["H"][t - wmax:t])
        st.append(s["S"][t])
        tg.append(s["A"][t])
        bi.append(s["bid"])
    return (torch.tensor(np.stack(hs)).to(dev), torch.tensor(np.stack(st)).to(dev),
            torch.tensor(np.array(tg)).to(dev), torch.tensor(np.array(bi)).to(dev))


def load_ev(path=EV_PT):
    """The frozen milestone validation set (2016 hitcz/hugh/nyx, 3,000 decisions, 100 history)."""
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                                          # older torch
        d = torch.load(path, map_location="cpu")
    return (d["hist"].to(dev), d["state"].to(dev), d["y"].to(dev)), d


def bot_order(fit, seed):
    """Seeded random permutation of the bots in `fit`; its prefixes are the nested subsets of the data-scale study."""
    bots = sorted({s["bot"] for s in fit})
    random.Random(seed).shuffle(bots)
    return bots                                                # prefixes of this list are nested subsets


def subset(seqs, bots):
    """Keep only the sequences that belong to the given bots."""
    b = set(bots)
    return [s for s in seqs if s["bot"] in b]


def class_freq_nll(fit, ev):
    """NLL on the evaluation targets of predicting the training action frequencies (ignores opponent and situation)."""
    y = np.concatenate([s["A"] for s in fit])
    pc = np.bincount(y, minlength=N_ACT) / len(y)
    return float(-np.log(pc[ev[2].cpu().numpy()] + 1e-9).mean())


# ------------------------------------------------------------------ model (milestone code + n_params)
class Net(nn.Module):
    """Prediction model: an optional history encoder (GRU, LSTM, Transformer, action-frequency statistics, or none) whose embedding is
    concatenated with the current state and fed to a small MLP head that outputs 7 action logits."""
    def __init__(self, arch, hid=64, layers=1, drop=0.1, nhead=4):
        super().__init__()
        self.arch = arch
        D = 12 + N_ACT
        zdim = {"state": 0, "stats": 2 * N_ACT}.get(arch, hid)
        rd = drop if layers > 1 else 0
        if arch == "gru":
            self.enc = nn.GRU(D, hid, layers, batch_first=True, dropout=rd)
        if arch == "lstm":
            self.enc = nn.LSTM(D, hid, layers, batch_first=True, dropout=rd)
        if arch == "tf":
            assert hid % nhead == 0, "hid must be divisible by nhead"
            self.inp = nn.Linear(D, hid)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, nhead, 2 * hid, drop, batch_first=True),
                                             layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(12 + zdim, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, N_ACT))

    def embed(self, hist):
        """Opponent embedding z from a history window (batch x K x 19); None for the state-only model."""
        if self.arch == "state":
            return None
        if self.arch == "stats":
            bb, sb, oh = hist[:, :, 0:1], hist[:, :, 1:2], hist[:, :, 12:]
            return torch.cat([(oh * sb).sum(1) / (sb.sum(1) + 1), (oh * bb).sum(1) / (bb.sum(1) + 1)], 1)
        if self.arch == "gru":
            return self.enc(hist)[1][-1]
        if self.arch == "lstm":
            return self.enc(hist)[1][0][-1]
        return self.enc(self.inp(hist)).mean(1)                # transformer: no positional encoding

    def forward(self, hist, state):
        """Return (logits over the 7 actions, embedding z) for a history window and the current state."""
        z = self.embed(hist)
        return self.head(state if z is None else torch.cat([state, z], 1)), z


def n_params(net):
    """Number of trainable parameters of a network."""
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def eval_nll(net, ev, k, chunk=500, acc=False):
    """Mean next-action NLL (and optionally top-1 accuracy) of `net` on an evaluation set, using only the last `k` history tokens."""
    net.eval()
    tot, hit, n = 0.0, 0, ev[2].shape[0]
    for i in range(0, n, chunk):
        lg = net(ev[0][i:i + chunk, -k:], ev[1][i:i + chunk])[0]
        tot += F.cross_entropy(lg, ev[2][i:i + chunk], reduction="sum").item()
        hit += (lg.argmax(1) == ev[2][i:i + chunk]).sum().item()
    net.train()
    return (tot / n, hit / n) if acc else tot / n


# ------------------------------------------------------------------ training
def train_model(arch, fit, evs, wmax=50, steps=4000, B=128, hid=64, layers=1, drop=0.1, lr=1e-3, wd=0.0,
                nhead=4, seed=0, every=250, clip=1.0, k_mon=25):
    """evs: dict with 'val' (required), optional 'td' (train-dev) and 'tr' (train, eval mode).
    Returns (net at best-val checkpoint, log, final). Selection uses val only."""
    ks = [k for k in KS if k <= wmax]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(arch, hid, layers, drop, nhead).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=wd)
    log = dict(step=[], train=[], val=[], td=[], tr=[])
    run, best = [], dict(val=float("inf"), step=0, state=None)
    for step in range(1, steps + 1):
        K = int(rng.choice(ks))
        h, s, y, _ = sample(fit, B, rng, wmax)
        loss = F.cross_entropy(net(h[:, -K:], s)[0], y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss at step %d" % step)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        opt.step()
        run.append(loss.item())
        if step % every == 0 or step == steps:
            v = eval_nll(net, evs["val"], k_mon)
            log["step"].append(step)
            log["train"].append(float(np.mean(run[-every:])))
            log["val"].append(v)
            log["td"].append(eval_nll(net, evs["td"], k_mon) if evs.get("td") else None)
            log["tr"].append(eval_nll(net, evs["tr"], k_mon) if evs.get("tr") else None)
            if v < best["val"]:
                best.update(val=v, step=step, state={k: x.detach().clone() for k, x in net.state_dict().items()})
    net.load_state_dict(best["state"])
    final = dict(best_step=best["step"], best_val=best["val"], last3_val=float(np.mean(log["val"][-3:])),
                 val_by_k={str(k): eval_nll(net, evs["val"], k) for k in ks if k <= evs["val"][0].shape[1]})
    final["val_nll"], final["val_acc"] = eval_nll(net, evs["val"], k_mon, acc=True)
    if evs.get("td"):
        final["td"] = eval_nll(net, evs["td"], k_mon)
    if evs.get("tr"):
        final["tr"] = eval_nll(net, evs["tr"], k_mon)
    final["n_params"] = n_params(net)
    return net, log, final