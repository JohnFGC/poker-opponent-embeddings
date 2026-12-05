"""run_s3.py - S3: hyperparameter search for the chosen architecture and, with the SAME budget, the stats baseline.

  python src/run_s3.py --arch gru --hid 64 --layers 1 --plan      # print the trial table (no training)
  python src/run_s3.py --arch gru --hid 64 --layers 1             # run (resumable; start twice for 2 workers)
  python src/run_s3.py --summary                                  # table of finished trials, best first
  python src/run_s3.py --reclaim                                  # delete lock files that have no result

Searched (3 hyperparameters, plus an optional 4th with --batch):
  learning rate  log-uniform [1e-4, 1e-2]   (milestone: 1e-3; two decades, as the first thing to tune)
  weight decay   log-uniform [1e-6, 3e-3]   (Adam L2; milestone: 0)
  dropout        uniform     [0.0, 0.5]     (milestone: 0.1)
  batch size     log-uniform [32, 256], multiple of 8 (milestone: 128)   only with --batch
Design: a Latin hypercube of --trials points (best of 500 by maximin distance), so every trial has a distinct value on
every axis (no grid), plus trial 0 = the default configuration as an anchor. The same points are used for the chosen
architecture and for the stats baseline, so the comparison gets an equal tuning budget. Selection is on validation only;
the test set is not touched here. One seed per trial (the top trials are rerun with 3 seeds by the final script).
Python 3.10 compatible.
"""
import argparse, glob, json, os, time, traceback
import numpy as np
import pipeline as P
import run_s1 as S1

OUT = "s3_runs"
LR, WD, DROP, BATCH = (1e-4, 1e-2), (1e-6, 3e-3), (0.0, 0.5), (32, 256)
DEFAULT = dict(lr=1e-3, wd=0.0, drop=0.1, batch=128)


def design(n=12, seed=5, n_cand=500, batch=False):
    k = 4 if batch else 3
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_cand):
        u = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(k)], 1)
        d = min(np.linalg.norm(u[i] - u[j]) for i in range(n) for j in range(i + 1, n))
        if best is None or d > best[0]:
            best = (d, u)
    pts = [dict(DEFAULT)]
    for u in best[1]:
        p = dict(lr=float(np.exp(np.log(LR[0]) + u[0] * np.log(LR[1] / LR[0]))),
                 wd=float(np.exp(np.log(WD[0]) + u[1] * np.log(WD[1] / WD[0]))),
                 drop=float(DROP[0] + u[2] * (DROP[1] - DROP[0])), batch=128)
        if batch:
            p["batch"] = int(round(np.exp(np.log(BATCH[0]) + u[3] * np.log(BATCH[1] / BATCH[0])) / 8)) * 8
        pts.append(p)
    return pts


def make_tasks(arch, hid, layers, n_trials, steps, batch=False):
    T = []
    for i, h in enumerate(design(n_trials, batch=batch)):
        for a in (arch, "stats"):
            T.append(dict(arch=a, trial=i, hid=hid if a == arch else 64, layers=layers if a == arch else 1,
                          steps=steps, name="%s_t%02d" % (a, i), **h))
    return T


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
        _, log, final = P.train_model(t["arch"], f, evs, wmax=S1.WMAX, steps=t["steps"], hid=t["hid"], layers=t["layers"],
                                      drop=t["drop"], lr=t["lr"], wd=t["wd"], B=t.get("batch", 128), seed=args.seed,
                                      every=args.every)
        rec = dict(t, n_bots=args.n_bots, seed=args.seed, wmax=S1.WMAX, secs=time.time() - t0, log=log, final=final)
        json.dump(rec, open(path, "w"))
        return "%s: lr=%.2e wd=%.1e drop=%.2f batch=%d -> val=%.4f (best step %d) tr=%.4f  %.1f min" % (
            t["name"], t["lr"], t["wd"], t["drop"], t.get("batch", 128), final["val_nll"], final["best_step"], final["tr"], rec["secs"] / 60)
    except Exception:
        err = traceback.format_exc()
        open("%s/errors.log" % OUT, "a").write("%s\n%s\n" % (t["name"], err))
        return "FAILED %s\n%s" % (t["name"], err[-500:])
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def summary():
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % OUT))]
    for a in sorted({r["arch"] for r in rows}):
        rr = sorted([r for r in rows if r["arch"] == a], key=lambda r: r["final"]["val_nll"])
        print("%s: %d trials, best first (trial 0 = default)" % (a, len(rr)))
        print("  %-9s %9s %9s %6s %6s %8s %6s %8s %8s" % ("trial", "lr", "wd", "drop", "batch", "val", "best", "traindev", "train"))
        for r in rr:
            f = r["final"]
            print("  %-9s %9.2e %9.1e %6.2f %6d %8.4f %6d %8s %8.4f" % (
                "t%02d" % r["trial"], r["lr"], r["wd"], r["drop"], r.get("batch", 128), f["val_nll"], f["best_step"],
                "%.4f" % f["td"] if "td" in f else "n/a", f["tr"]))
    print(len(rows), "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gru", choices=["gru", "lstm", "tf"])
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--n_bots", type=int, default=57)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", action="store_true", help="add batch size as a 4th searched axis")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reclaim", action="store_true")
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
    tasks = make_tasks(a.arch, a.hid, a.layers, a.trials, a.steps, a.batch)
    if a.plan:
        for t in tasks:
            if t["arch"] == a.arch:
                print("t%02d  lr=%.2e  wd=%.1e  drop=%.2f  batch=%d" % (t["trial"], t["lr"], t["wd"], t["drop"], t.get("batch", 128)))
        print("%d runs (%s hid %d x %d layers, and stats, same %d points)" % (len(tasks), a.arch, a.hid, a.layers, a.trials + 1))
        return
    pool = S1.load_train()
    fit, td = P.split_traindev(pool["train"])
    f, d, bots = S1.datasets(dict(cond="nest", draw=0, n=a.n_bots), fit, td)
    ev, _ = P.load_ev()
    print("%d training bots, %d runs" % (len(bots), len(tasks)), flush=True)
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