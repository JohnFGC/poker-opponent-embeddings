"""run_s2b.py - S2b: extend the capacity sweep BELOW the smallest 1-layer size tested in S2 (hidden 16).

S2 found validation NLL flat or worse as models grow, with its best 1-layer configs at hidden 16 - the edge of the tested
range, so the optimum was not bracketed. S2b adds hidden 4, 8, 12 (1 layer) for GRU, LSTM and Transformer, 2 seeds each,
plus a second seed for the existing hidden-16 and hidden-24 points, so every size has >= 2 seeds. (Hidden 16/24 with seed 0
already exist in s2_runs/ with identical settings and are not rerun; hidden 64 has 3 seeds from S1.)

  python src/run_s2b.py --plan      # list the runs
  python src/run_s2b.py             # run (resumable; start it twice for 2 workers)
  python src/run_s2b.py --summary   # mean over seeds per (model, hidden size)
  python src/run_s2b.py --reclaim   # delete lock files that have no result
Same settings as S2: 57 bots (draw 0), window 50, dropout 0.1, lr 1e-3, wd 0, 4000 steps, evaluation every 200.
Python 3.10 compatible.
"""
import argparse, glob, json, os, time, traceback
import numpy as np
import pipeline as P
import run_s1 as S1

OUT = "s2b_runs"
ARCHS = ("gru", "lstm", "tf")
HIDS = (4, 8, 12, 16, 24)


def make_tasks(steps):
    T = []
    for seed in (0, 1):
        for h in HIDS:
            if seed == 0 and h in (16, 24):
                continue                                           # already in s2_runs/ (same settings)
            for a in ARCHS:
                T.append(dict(arch=a, hid=h, layers=1, seed=seed, steps=steps, name="%s_h%03d_l1_s%d" % (a, h, seed)))
    return T


def run_task(t, f, d, ev, every):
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
                                      seed=t["seed"], every=every)
        rec = dict(t, n_bots=len({q["bot"] for q in f}), wmax=S1.WMAX, drop=0.1, lr=1e-3, wd=0.0,
                   secs=time.time() - t0, log=log, final=final)
        json.dump(rec, open(path, "w"))
        return "%s: params=%d val=%.4f (best step %d) tr=%.4f  %.1f min" % (
            t["name"], final["n_params"], final["val_nll"], final["best_step"], final["tr"], rec["secs"] / 60)
    except Exception:
        err = traceback.format_exc()
        open("%s/errors.log" % OUT, "a").write("%s\n%s\n" % (t["name"], err))
        return "FAILED %s\n%s" % (t["name"], err[-500:])
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def summary():
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % OUT))]
    print("%-5s %4s %5s %8s %8s" % ("arch", "hid", "seeds", "val mean", "val sd"))
    for a in ARCHS:
        for h in HIDS:
            v = [r["final"]["val_nll"] for r in rows if r["arch"] == a and r["hid"] == h]
            if v:
                print("%-5s %4d %5d %8.4f %8.4f" % (a, h, len(v), np.mean(v), np.std(v, ddof=1) if len(v) > 1 else float("nan")))
    print(len(rows), "runs (hidden 16/24 seed 0 live in s2_runs/)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--n_bots", type=int, default=57)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=200)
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
    tasks = make_tasks(a.steps)
    if a.plan:
        for t in tasks:
            print(t["name"])
        print(len(tasks), "runs")
        return
    pool = S1.load_train()
    fit, td = P.split_traindev(pool["train"])
    f, d, bots = S1.datasets(dict(cond="nest", draw=0, n=a.n_bots), fit, td)
    ev, _ = P.load_ev()
    print("%d training bots, %d sequences, %d runs" % (len(bots), len(f), len(tasks)), flush=True)
    t0 = time.time()
    for t in tasks:
        if (time.time() - t0) / 3600 > a.budget_h:
            print("time budget reached")
            break
        msg = run_task(t, f, d, ev, a.every)
        if msg:
            print("[%5.1f min] %s" % ((time.time() - t0) / 60, msg), flush=True)
    summary()


if __name__ == "__main__":
    main()
