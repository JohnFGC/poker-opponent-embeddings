"""run_s2.py - S2: model capacity per archetype (GRU / LSTM / Transformer), space-filling design instead of a grid.

  python src/run_s2.py --plan  --n_bots 57     # measure ms/step for every config, print estimated minutes (no files)
  python src/run_s2.py --n_bots 57             # run (resumable; start it twice for 2 parallel workers)
  python src/run_s2.py --summary               # table of finished runs
  python src/run_s2.py --reclaim               # delete lock files that have no result (after a crash/kill)

Design: ONE Latin-hypercube design of --n_points (hidden size log-uniform in [hid_lo, hid_hi] rounded to a multiple
of 4, layers in 1..layers_max), the best of 500 candidate designs by maximin distance, shared by all three archetypes.
Every archetype therefore sees n_points distinct hidden sizes (not a few repeated values as in a grid), so a trend of
NLL against capacity can be fitted. One run per cell; model seed = --seed; data = first --n_bots bots of the draw-0
permutation (nested with S1). Fixed: window 50, dropout 0.1, Adam lr 1e-3, wd 0, batch 128; evaluation every 100 steps
with best-checkpoint selection (S1 showed validation is best early).
Python 3.10 compatible.
"""
import argparse, glob, json, os, time, traceback
import numpy as np
import pipeline as P
import run_s1 as S1

OUT = "s2_runs"
ARCHS = ("gru", "lstm", "tf")


def design(n_points=8, hid_lo=8, hid_hi=128, layers_max=3, seed=11, n_cand=500):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_cand):
        u = np.stack([(rng.permutation(n_points) + rng.random(n_points)) / n_points for _ in range(2)], 1)
        d = min(np.linalg.norm(u[i] - u[j]) for i in range(n_points) for j in range(i + 1, n_points))
        if best is None or d > best[0]:
            best = (d, u)
    cfgs = []
    for u1, u2 in best[1]:
        hid = int(round(np.exp(np.log(hid_lo) + u1 * (np.log(hid_hi) - np.log(hid_lo))) / 4)) * 4
        cfgs.append([min(max(hid, 8), hid_hi), 1 + min(int(u2 * layers_max), layers_max - 1)])
    cfgs.sort()
    for i in range(1, len(cfgs)):                                    # distinct hidden sizes (steps of 4 so heads divide)
        if cfgs[i][0] <= cfgs[i - 1][0]:
            cfgs[i][0] = cfgs[i - 1][0] + 4
    return sorted((tuple(c) for c in cfgs), key=lambda c: (c[0] * c[1], c[0]))      # cheap configs first


def make_tasks(cfgs, steps):
    return [dict(arch=a, hid=h, layers=l, steps=steps, name="%s_h%03d_l%d" % (a, h, l))
            for h, l in cfgs for a in ARCHS]


def run_task(t, f, d, ev, args):
    path = "%s/%s.json" % (OUT, t["name"])
    lock = path + ".lock"
    if os.path.exists(path):
        return None
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return None
    try:
        evs = dict(val=ev,
                   td=P.sample(d, S1.TD_N, np.random.default_rng(321), 100) if d else None,
                   tr=P.sample(f, S1.TR_N, np.random.default_rng(654), 100))
        t0 = time.time()
        _, log, final = P.train_model(t["arch"], f, evs, wmax=S1.WMAX, steps=t["steps"], hid=t["hid"],
                                      layers=t["layers"], seed=args.seed, every=args.every)
        rec = dict(t, n_bots=args.n_bots, n_seqs=len(f), seed=args.seed, wmax=S1.WMAX, drop=0.1, lr=1e-3, wd=0.0,
                   secs=time.time() - t0, log=log, final=final)
        json.dump(rec, open(path, "w"))
        fi = final
        return "%s: params=%d val=%.4f (best step %d) td=%s tr=%.4f  %.1f min" % (
            t["name"], fi["n_params"], fi["val_nll"], fi["best_step"],
            "%.4f" % fi["td"] if "td" in fi else "n/a", fi["tr"], rec["secs"] / 60)
    except Exception:
        err = traceback.format_exc()
        open("%s/errors.log" % OUT, "a").write("%s\n%s\n" % (t["name"], err))
        return "FAILED %s\n%s" % (t["name"], err[-500:])
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def plan(tasks, f, steps):
    rng = np.random.default_rng(0)
    tot, rows = 0.0, []
    for t in tasks:
        net = P.Net(t["arch"], t["hid"], t["layers"]).to(P.dev)
        opt = P.torch.optim.Adam(net.parameters(), 1e-3)
        for i in range(12):
            if i == 2:
                t0 = time.time()                                    # first 2 steps are warm-up
            h, s, y, _b = P.sample(f, 128, rng, S1.WMAX)
            K = int(rng.choice([5, 10, 25, 50]))
            loss = P.F.cross_entropy(net(h[:, -K:], s)[0], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ms = (time.time() - t0) / 10 * 1000
        est = ms * steps / 60000.0 * 1.3                             # +30% for periodic evaluation
        tot += est
        print("%-14s params=%7d  %6.1f ms/step  est %5.1f min" % (t["name"], P.n_params(net), ms, est), flush=True)
    print("%d runs, estimated %.0f min of compute -> about %.0f min wall time with 2 workers" % (len(tasks), tot, tot / 2))


def summary():
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % OUT))]
    print("%-14s %8s %8s %6s %8s %8s %6s" % ("run", "params", "val", "best", "traindev", "train", "min"))
    for r in sorted(rows, key=lambda r: (r["arch"], r["final"]["n_params"])):
        f = r["final"]
        print("%-14s %8d %8.4f %6d %8s %8.4f %6.1f" % (r["name"], f["n_params"], f["val_nll"], f["best_step"],
                                                       "%.4f" % f["td"] if "td" in f else "n/a", f["tr"], r["secs"] / 60))
    print(len(rows), "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--n_bots", type=int, default=57)
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--n_points", type=int, default=8)
    ap.add_argument("--hid_lo", type=int, default=8)
    ap.add_argument("--hid_hi", type=int, default=128)
    ap.add_argument("--layers_max", type=int, default=3)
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
    cfgs = design(a.n_points, a.hid_lo, a.hid_hi, a.layers_max)
    tasks = make_tasks(cfgs, a.steps)
    print("design (hidden, layers):", cfgs, flush=True)
    pool = S1.load_train()
    fit, td = P.split_traindev(pool["train"])
    f, d, bots = S1.datasets(dict(cond="nest", draw=a.draw, n=a.n_bots), fit, td)
    print("training bots: %d, sequences: %d, train-dev sequences: %d" % (len(bots), len(f), len(d)), flush=True)
    if a.plan:
        return plan(tasks, f, a.steps)
    ev, _ = P.load_ev()
    t0 = time.time()
    for t in tasks:
        if (time.time() - t0) / 3600 > a.budget_h:
            print("time budget reached")
            break
        msg = run_task(t, f, d, ev, a)
        if msg:
            print("[%5.1f min] %s" % ((time.time() - t0) / 60, msg), flush=True)
    summary()


if __name__ == "__main__":
    main()
