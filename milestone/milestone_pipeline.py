# Consolidated from the milestone notebook cells. Run with:  %run -i milestone/milestone_pipeline.py
import os, re, time, json, glob, random, pickle, traceback
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from remotezip import RemoteZip
try: import tomllib
except ModuleNotFoundError: import tomli as tomllib

SMOKE = False                      # True = just time each model for 50 steps and exit
STEPS, SEEDS, BUDGET_H = 4000, [0, 1, 2], 4.0
OUT, CACHE = "./cs230_runs", "raw2016.pkl"
URL = "https://zenodo.org/records/17136841/files/poker-hand-histories.zip"
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)

# ---------- 1. download (cached) ----------
if os.path.exists(CACHE):
    raw = pickle.load(open(CACHE, "rb")); print("loaded cache:", len(raw), "files")
else:
    random.seed(0)
    with RemoteZip(URL) as z: infos = z.infolist()
    paths = [i.filename for i in infos if "/competitions/2016/" in i.filename
             and "/logs_2pn_2016/logs_2pn_2016/" in i.filename
             and "processed" not in i.filename and i.filename.endswith(".phhs")]
    def bots_of(p):
        parts = os.path.basename(p)[:-5].split("."); return parts[0], parts[1]
    random.shuffle(paths); count = defaultdict(int); chosen = []
    for p in paths:
        a, b = bots_of(p)
        if count[a] < 12 or count[b] < 12:
            chosen.append(p); count[a] += 1; count[b] += 1
    raw = {}
    with RemoteZip(URL) as z:
        for p in chosen:
            try: raw[p] = z.read(p)
            except Exception as e: print("fail", p, e)
    pickle.dump(raw, open(CACHE, "wb")); print(len(raw), "files downloaded")

# ---------- 2. parse preflop decisions and split by team ----------
def team(name):
    n = re.sub(r"(_2pn|_iro|_tbr|_\d{4})", "", name.lower())
    return re.sub(r"\d+$", "", n).split("_")[0]

def parse_file(data):
    d = tomllib.loads(data.decode("utf-8", errors="ignore")); rows = defaultdict(list)
    for key in sorted(d, key=lambda k: int(k)):
        h = d[key]; bots = h["players"]; seat = {"p1": bots[0], "p2": bots[1]}
        facing, nraise = 100, 0
        for a in h["actions"]:
            if a.startswith("d db"): break
            if a.startswith("d "): continue
            t = a.split(); who, kind = t[0], t[1]
            if kind == "sm": break
            size = int(t[2]) if len(t) > 2 else 0
            kcode = 0 if kind == "f" else (1 if kind == "cc" else 2)
            # [small-blind flag, raises so far, size faced (bb), action kind, raise size (bb)]
            rows[seat[who]].append([1.0 if who == "p2" else 0.0, nraise, facing / 100, kcode, size / 100])
            if kind == "cbr": facing, nraise = size, nraise + 1
            if kind == "f": break
    return rows

seqs = []
for p, data in raw.items():
    try: rows = parse_file(data)
    except Exception as e: print("parse fail", os.path.basename(p), e); continue
    for bot, r in rows.items():
        r = np.array(r, dtype=np.float32)
        if len(r) > 200: seqs.append(dict(bot=bot, team=team(bot), match=p, R=r))
teams = sorted({s["team"] for s in seqs}); random.seed(1)
val_teams = set(random.sample(teams, 3))
train = [s for s in seqs if s["team"] not in val_teams]; val = [s for s in seqs if s["team"] in val_teams]
print(len(seqs), "sequences; teams:", teams); print("held-out teams:", val_teams, "(paper used hitcz, hugh, nyx)")
print(len(train), "train seqs,", len(val), "val seqs")

# ---------- 3. features, sampling, models ----------
FACING_EDGES, COARSE = [1.0, 3.0, 10.0, 30.0], [3, 10, 30]
def onehot(idx, n): return np.eye(n, dtype=np.float32)[idx]
def build(seqs, edges):
    n_act = len(edges) + 4
    for s in seqs:
        R = s["R"]; kind = R[:, 3].astype(int); size = R[:, 4]
        A = np.where(kind == 0, 0, np.where(kind == 1, 1, 2 + np.searchsorted(edges, size)))
        A = np.where((kind == 2) & (size >= 200), n_act - 1, A).astype(np.int64)
        S = np.concatenate([onehot(R[:, 0].astype(int), 2), onehot(np.minimum(R[:, 1].astype(int), 4), 5),
                            onehot(np.searchsorted(FACING_EDGES, R[:, 2]), 5)], axis=1)
        s["A"], s["S"], s["H"] = A, S, np.concatenate([S, onehot(A, n_act)], axis=1)
    return n_act
N_ACT = build(seqs, COARSE)
bot_id = {b: i for i, b in enumerate(sorted({s["bot"] for s in seqs}))}

def sample(pool, n, rng, wmax):
    hs, st, tg, bi = [], [], [], []
    for _ in range(n):
        s = pool[rng.integers(len(pool))]; t = rng.integers(wmax, len(s["A"]))
        hs.append(s["H"][t-wmax:t]); st.append(s["S"][t]); tg.append(s["A"][t]); bi.append(bot_id[s["bot"]])
    return (torch.tensor(np.stack(hs)).to(dev), torch.tensor(np.stack(st)).to(dev),
            torch.tensor(np.array(tg)).to(dev), bi)

EV = sample(val, 3000, np.random.default_rng(123), 100)      # fixed held-out evaluation set
ytr = np.concatenate([s["A"] for s in train]); pc = np.bincount(ytr, minlength=N_ACT) / len(ytr)
REF = float(-np.log(pc[EV[2].cpu().numpy()] + 1e-9).mean()); print("class-frequency NLL:", round(REF, 4))

class Net(nn.Module):
    def __init__(self, arch, hid=64, layers=1, drop=0.1, nhead=4):
        super().__init__(); self.arch = arch; D = 12 + N_ACT
        zdim = {"state": 0, "stats": 2 * N_ACT}.get(arch, hid); rd = drop if layers > 1 else 0
        if arch == "gru":  self.enc = nn.GRU(D, hid, layers, batch_first=True, dropout=rd)
        if arch == "lstm": self.enc = nn.LSTM(D, hid, layers, batch_first=True, dropout=rd)
        if arch == "tf":
            self.inp = nn.Linear(D, hid)
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, nhead, 2 * hid, drop, batch_first=True),
                                             layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(12 + zdim, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, N_ACT))
    def embed(self, hist):
        if self.arch == "state": return None
        if self.arch == "stats":
            bb, sb, oh = hist[:, :, 0:1], hist[:, :, 1:2], hist[:, :, 12:]
            return torch.cat([(oh * sb).sum(1) / (sb.sum(1) + 1), (oh * bb).sum(1) / (bb.sum(1) + 1)], 1)
        if self.arch == "gru":  return self.enc(hist)[1][-1]
        if self.arch == "lstm": return self.enc(hist)[1][0][-1]
        return self.enc(self.inp(hist)).mean(1)     # transformer: no positional encoding
    def forward(self, hist, state):
        z = self.embed(hist)
        return self.head(state if z is None else torch.cat([state, z], 1)), z

@torch.no_grad()
def eval_nll(net, k, chunk=1000):
    net.eval(); tot, n = 0.0, EV[2].shape[0]
    for i in range(0, n, chunk):
        lg = net(EV[0][i:i+chunk, -k:], EV[1][i:i+chunk])[0]
        tot += F.cross_entropy(lg, EV[2][i:i+chunk], reduction="sum").item()
    net.train(); return tot / n

def train_model(arch, wmax, steps=2000, B=128, hid=64, layers=1, drop=0.1, lr=1e-3, wd=0.0,
                nhead=4, seed=0, every=100, clip=1.0):
    ks = [k for k in (5, 10, 25, 50, 100) if k <= wmax]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(arch, hid, layers, drop, nhead).to(dev); opt = torch.optim.Adam(net.parameters(), lr, weight_decay=wd)
    log = dict(step=[], train=[], val_by_k=[]); run = []
    for step in range(1, steps + 1):
        K = int(rng.choice(ks)); h, s, y, _ = sample(train, B, rng, wmax)
        loss = F.cross_entropy(net(h[:, -K:], s)[0], y)
        if not torch.isfinite(loss): raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), clip); opt.step()
        run.append(loss.item())
        if step % every == 0:
            log["step"].append(step); log["train"].append(float(np.mean(run[-every:])))
            log["val_by_k"].append({str(k): eval_nll(net, k) for k in ks})
    return net, log

# ---------- 4. run the grid (resumable) ----------
MAIN = [(a, w) for w in (25, 50, 100) for a in ("gru", "lstm", "tf")]
BASE = [("state", 50)] + [("stats", w) for w in (25, 50, 100)]
def last3(r, k):
    v = [e[str(k)] for e in r["val_by_k"][-3:] if str(k) in e]; return float(np.mean(v)) if v else float("nan")

def print_summary():
    by = defaultdict(list)
    for f in sorted(glob.glob(f"{OUT}/*_seed*.json")):
        r = json.load(open(f)); by[r["name"]].append(last3(r, 25))
    print("class-frequency reference:", round(REF, 4))
    for n, v in sorted(by.items()):
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        print(f"{n:12s} runs={len(v)}  val@K25 mean={np.mean(v):.4f}  std={sd:.4f}")

def run_one(arch, wmax, seed):
    name = "state" if arch == "state" else f"{arch}_w{wmax}"; path = f"{OUT}/{name}_seed{seed}.json"
    if os.path.exists(path): return "skip"
    t = time.time(); _, log = train_model(arch, wmax, steps=STEPS, seed=seed)
    log.update(name=name, arch=arch, wmax=wmax, seed=seed, secs=time.time() - t, steps=STEPS)
    json.dump(log, open(path, "w"))
    return f"{name} seed{seed}: val@K25={last3(log, 25):.4f} ({log['secs']/60:.1f} min)"

if SMOKE:
    for arch, w in MAIN + BASE:
        t = time.time(); train_model(arch, w, steps=50, every=25)
        print(f"{arch:6s} window={w:3d}  {(time.time() - t) / 50 * 1000:6.1f} ms/step")
else:
    t0 = time.time()
    for seed in SEEDS:
        for arch, w in MAIN + BASE:
            if (time.time() - t0) / 3600 > BUDGET_H: print("time budget reached"); break
            try:
                msg = run_one(arch, w, seed)
                if msg != "skip": print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}")
            except Exception:
                err = traceback.format_exc(); print(f"FAILED {arch} w={w} seed={seed}\n{err[-400:]}")
                open(f"{OUT}/errors.log", "a").write(f"{arch} {w} {seed}\n{err}\n")
        else: continue
        break
    print_summary()