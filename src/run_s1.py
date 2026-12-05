"""run_s1.py - S1 data-scale sweep (resumable, safe to run as 2 parallel workers).

  python src/run_s1.py --prepare          # freeze the test set, print pool statistics (once, after build --freeze)
  python src/run_s1.py --smoke            # functional test of every architecture + timing + wall-time estimate
  nohup python -u src/run_s1.py > s1_w0.log 2>&1 &        # worker 0
  nohup python -u src/run_s1.py > s1_w1.log 2>&1 &        # worker 1 (same command; tasks are claimed via lock files)
  python src/run_s1.py --summary          # table of finished runs
  python src/run_s1.py --reclaim          # after a crash/kill: delete lock files that have no result

Conditions
  y2016  : training bots restricted to the 2016 entries of the training teams (link to the milestone, 1 seed)
  nest   : nested subsets of the training bots (prefixes of a seeded permutation); n distinct bots, 7 log-spaced sizes;
           3 independent permutations (draw 0, 1, 2; the seed is also the model seed); all 5 models on every draw
  *_long : 3x training steps at the largest scale (is a flat curve data saturation or too-short training?)
Fixed: window 50, hidden 64, 1 layer, dropout 0.1, Adam lr 1e-3, wd 0, batch 128, evaluate every 250 steps.
"""
import argparse, glob, json, os, pickle, time, traceback
import numpy as np
import pipeline as P

OUT = "s1_runs"
ARCHS = ("state", "stats", "gru", "lstm", "tf")
WMAX, EVERY, TD_N, TR_N = 50, 250, 2000, 2000


def load_train():
    """Training-team sequences only (workers never touch val/test sequences): about 25% less memory."""
    seqs = pickle.load(open(P.find_seqs_pkl(), "rb"))
    keep = set(json.load(open(P.SPLIT_JSON))["train"])
    seqs = [s for s in seqs if s["team"] in keep]
    assert P.build(seqs) == P.N_ACT
    bot_id = {b: i for i, b in enumerate(sorted({s["bot"] for s in seqs}))}
    for s in seqs:
        s["bid"] = bot_id[s["bot"]]
    return dict(train=seqs)


def sizes_for(n_all, n_sizes=7, lo=4):
    """About `n_sizes` log-spaced training-set sizes from `lo` bots up to `n_all`."""
    if n_all <= lo:
        return [n_all]
    return sorted({int(round(x)) for x in np.geomspace(lo, n_all, n_sizes)})


def make_tasks(n_all, steps):
    """S1 run list: the 2016-only reference, nested subsets x draws x models, and the 3x-steps runs at the largest size."""
    T = [dict(cond="y2016", n=None, draw=0, arch=a, steps=steps) for a in ARCHS]
    sizes = sizes_for(n_all)
    for draw in (0, 1, 2):
        for n in sizes:
            for a in ARCHS:
                T.append(dict(cond="nest", n=n, draw=draw, arch=a, steps=steps))
    for a in ("gru", "stats"):
        T.append(dict(cond="nest", n=n_all, draw=0, arch=a, steps=3 * steps, long=True))
    for t in T:
        base = "y2016_%s" % t["arch"] if t["cond"] == "y2016" else "n%03d_d%d_%s" % (t["n"], t["draw"], t["arch"])
        t["name"] = base + ("_long" if t.get("long") else "")
    return T


def datasets(t, fit, td):
    """Training and train-dev sequences plus bot names for one task (2016-only or a nested subset of bots)."""
    if t["cond"] == "y2016":
        bots = sorted({s["bot"] for s in fit if s["year"] == 2016})
    else:
        bots = P.bot_order(fit, 1000 + t["draw"])[:t["n"]]        # nested: prefixes of one permutation per draw
    return P.subset(fit, bots), P.subset(td, bots), bots


def run_task(t, fit, td, ev, steps_cfg):
    """Train one task (claimed through a lock file so two workers never repeat it) and save its JSON result; returns a log line."""
    path = "%s/%s.json" % (OUT, t["name"])
    lock = path + ".lock"
    if os.path.exists(path):
        return None
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))      # claim the task atomically
    except FileExistsError:
        return None
    try:
        f, d, bots = datasets(t, fit, td)
        evs = dict(val=ev,
                   td=P.sample(d, TD_N, np.random.default_rng(321), 100) if d else None,
                   tr=P.sample(f, TR_N, np.random.default_rng(654), 100))
        t0 = time.time()
        _, log, final = P.train_model(t["arch"], f, evs, wmax=WMAX, steps=t["steps"], seed=t["draw"], every=EVERY)
        rec = dict(t, n_bots=len(bots), n_teams=len({s["team"] for s in f}), n_seqs=len(f),
                   n_dec=int(sum(len(s["A"]) for s in f)), n_td_seqs=len(d), seed=t["draw"], wmax=WMAX,
                   hid=64, layers=1, drop=0.1, lr=1e-3, wd=0.0, secs=time.time() - t0, log=log, final=final,
                   bots=bots)
        json.dump(rec, open(path, "w"))
        fi = final
        return "%s: bots=%d val=%.4f (best step %d, last3 %.4f) td=%s tr=%.4f  %.1f min" % (
            t["name"], len(bots), fi["val_nll"], fi["best_step"], fi["last3_val"],
            "%.4f" % fi["td"] if "td" in fi else "n/a", fi["tr"], rec["secs"] / 60)
    except Exception:
        err = traceback.format_exc()
        open("%s/errors.log" % OUT, "a").write("%s\n%s\n" % (t["name"], err))
        return "FAILED %s\n%s" % (t["name"], err[-500:])
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def summary():
    """Print a table of the finished S1 runs."""
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % OUT))]
    print("%-22s %5s %6s %8s %8s %8s %8s %6s" % ("run", "bots", "teams", "val", "last3", "traindev", "train", "min"))
    for r in sorted(rows, key=lambda r: (r["cond"], r["draw"], r["arch"], r["n_bots"], r["steps"])):
        f = r["final"]
        print("%-22s %5d %6d %8.4f %8.4f %8s %8.4f %6.1f" % (
            r["name"], r["n_bots"], r["n_teams"], f["val_nll"], f["last3_val"],
            "%.4f" % f["td"] if "td" in f else "n/a", f["tr"], r["secs"] / 60))
    print(len(rows), "runs")


def pool_stats(pool, fit, td):
    """Print teams, bots, sequences and decisions per split and the planned sizes."""
    for r in ("train", "val", "test"):
        ss = pool[r]
        print("%-6s teams=%-3d bots=%-3d seqs=%-4d decisions=%d" % (
            r, len({s["team"] for s in ss}), len({s["bot"] for s in ss}), len(ss), sum(len(s["A"]) for s in ss)))
    print("train fit: bots=%d seqs=%d | train-dev: bots=%d seqs=%d" % (
        len({s["bot"] for s in fit}), len(fit), len({s["bot"] for s in td}), len(td)))
    print("sizes:", sizes_for(len({s["bot"] for s in fit})), "| 2016 train bots:",
          len({s["bot"] for s in fit if s["year"] == 2016}))


def prepare(pool, fit, td):
    """One-time setup: print pool statistics and freeze the team-balanced test set (400 decisions per test team)."""
    pool_stats(pool, fit, td)
    if os.path.exists(P.TEST_PT):
        print(P.TEST_PT, "already exists, not overwritten")
        return
    rng = np.random.default_rng(456)                                   # team-balanced: 400 decisions per test team
    parts = [P.sample([s for s in pool["test"] if s["team"] == t], 400, rng, 100)
             for t in sorted({s["team"] for s in pool["test"]})]
    ev = tuple(P.torch.cat([p[i] for p in parts]) for i in range(4))
    inv = {i: b for b, i in pool["bot_id"].items()}
    team_of = {s["bot"]: s["team"] for s in pool["test"]}
    bots = [inv[i] for i in ev[3].cpu().tolist()]
    teams = [team_of[b] for b in bots]
    P.torch.save(dict(hist=ev[0].cpu(), state=ev[1].cpu(), y=ev[2].cpu(), bots=bots, teams=teams), P.TEST_PT)
    print("saved", P.TEST_PT, "| test decisions per team:", {t: teams.count(t) for t in sorted(set(teams))})


def smoke(pool, fit, td, steps):
    """Functional test of every architecture, step timing, and a wall-time estimate for the whole sweep."""
    ev, evd = P.load_ev()
    pool_stats(pool, fit, td)
    print("class-frequency NLL on EV (train fit):", round(P.class_freq_nll(fit, ev), 4), "| milestone:",
          round(evd["ref_nll"], 4), "(differs: different training set)")
    rng = np.random.default_rng(0)
    t0 = time.time()
    for _ in range(10):
        P.sample(fit, 128, rng, WMAX)
    print("sample(128): %.1f ms" % ((time.time() - t0) / 10 * 1000))
    evs = dict(val=ev, td=P.sample(td, 300, np.random.default_rng(1), 100),
               tr=P.sample(fit, 300, np.random.default_rng(2), 100))
    ms = {}
    for a in ARCHS:                           # functional test + step timing
        _, log, fin = P.train_model(a, fit, evs, wmax=WMAX, steps=20, every=10)
        net = P.Net(a).to(P.dev)
        opt = P.torch.optim.Adam(net.parameters(), 1e-3)
        t0 = time.time()
        for _ in range(20):
            h, s, y, _b = P.sample(fit, 128, rng, WMAX)
            K = int(rng.choice([5, 10, 25, 50]))
            loss = P.F.cross_entropy(net(h[:, -K:], s)[0], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ms[a] = (time.time() - t0) / 20 * 1000
        print("%-6s ok: params=%d  %.1f ms/step (incl. sampling)  20-step val=%.3f best_step=%d" % (
            a, fin["n_params"], ms[a], fin["val_nll"], fin["best_step"]))
    n_all = len({s["bot"] for s in fit})
    T = make_tasks(n_all, steps)
    est = sum(ms[t["arch"]] * t["steps"] / 60000.0 * 1.25 for t in T)   # +25% for periodic evaluation
    print("%d tasks, estimated %.0f min of compute -> about %.0f min wall time with 2 workers" % (
        len(T), est, est / 2))


def main():
    """Command-line entry point (modes are listed in the module docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--budget_h", type=float, default=4.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.summary:
        return summary()
    if a.reclaim:
        for l in glob.glob("%s/*.lock" % OUT):
            if not os.path.exists(l[:-5]):
                os.remove(l)
                print("removed", l)
        return
    pool = P.load_data() if (a.prepare or a.smoke) else load_train()
    fit, td = P.split_traindev(pool["train"])
    if a.prepare:
        return prepare(pool, fit, td)
    if a.smoke:
        return smoke(pool, fit, td, a.steps)
    assert os.path.exists(P.TEST_PT), "run --prepare first (freezes the test set)"
    ev, _ = P.load_ev()
    n_all = len({s["bot"] for s in fit})
    T = make_tasks(n_all, a.steps)
    print("%d tasks, %d training bots, sizes %s" % (len(T), n_all, sizes_for(n_all)), flush=True)
    t0 = time.time()
    for t in T:
        if (time.time() - t0) / 3600 > a.budget_h:
            print("time budget reached")
            break
        msg = run_task(t, fit, td, ev, a.steps)
        if msg:
            print("[%5.1f min] %s" % ((time.time() - t0) / 60, msg), flush=True)
    summary()


if __name__ == "__main__":
    main()