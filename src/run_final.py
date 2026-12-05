"""run_final.py - final models: the 3 best S3 trials per model x 3 seeds, pick by VALIDATION, score the test set once.

  python src/run_final.py --smoke        # 20-step end-to-end test into final_smoke/ (untrained models: numbers meaningless)
  python src/run_final.py                # train (resumable; start twice for 2 workers): checkpoints + results in final_runs/
  python src/run_final.py --summary      # table of finished training runs (validation only)
  python src/run_final.py --evaluate     # after ALL training is done: select, score val + test, figure, final_results.json

Models: gru / lstm / tf (sizes and hyperparameters taken from s3_runs/), stats (same search), state-only (default
hyperparameters, no search). For each searched model the 3 trials with the lowest S3 validation NLL are rerun with seeds
0, 1, 2 (guards against picking a lucky single run). --evaluate then picks, per model, the trial with the lowest MEAN
validation NLL over its seeds, and only for that trial scores the test set (team-balanced test_set.pt, 400 decisions per
test team) at K = 5, 10, 25, 50: per-seed NLL, the 3-seed ensemble (mean of predicted probabilities), top-1 accuracy and
per-team NLL. Python 3.10 compatible.
"""
import argparse, glob, json, os, time, traceback
import numpy as np
import pipeline as P
import run_s1 as S1

ARCHS = ("gru", "lstm", "tf", "stats")
ALL = ("state",) + ARCHS
SEEDS = (11, 12, 13)       # fresh seeds: seed 0 would replay the S3 run that was selected as best
KS = (5, 10, 25, 50)
LABEL = dict(state="state-only", stats="hand-crafted stats", gru="GRU", lstm="LSTM", tf="Transformer")
COLOR = dict(state="k", stats="C3", gru="C0", lstm="C1", tf="C2")
DEFAULT = dict(trial=-1, hid=16, layers=1, lr=1e-3, wd=0.0, drop=0.1, batch=128)


def top_trials(arch, k):
    """The k best S3 trials of a model by validation NLL plus the default trial; falls back to the default without S3 results."""
    rr = sorted([json.load(open(p)) for p in glob.glob("s3_runs/%s_t*.json" % arch)], key=lambda r: r["final"]["val_nll"])
    if rr:
        keep = rr[:k] + ([q for q in rr if q["trial"] == 0] if not any(q["trial"] == 0 for q in rr[:k]) else [])  # default is always a candidate
        return [dict(trial=r["trial"], hid=r["hid"], layers=r["layers"], lr=r["lr"], wd=r["wd"], drop=r["drop"],
                     batch=r.get("batch", 128)) for r in keep]
    return [dict(DEFAULT, hid=64 if arch == "stats" else 16)]            # no S3 results (smoke test only)


def make_tasks(out, steps, k):
    """All final runs: every candidate trial x 3 fresh seeds for every model."""
    T = []
    for a in ALL:
        cfgs = [dict(DEFAULT, hid=64)] if a == "state" else top_trials(a, k)
        for c in cfgs:
            for s in SEEDS:
                T.append(dict(c, arch=a, seed=s, steps=steps, name="%s_t%02d_s%d" % (a, c["trial"] % 100, s)))
    return T


def run_task(t, f, d, ev, out, every):
    """Train one final run (lock-file protected) and save its checkpoint and JSON result."""
    path = "%s/%s.json" % (out, t["name"])
    lock = path + ".lock"
    if os.path.exists(path):
        return None
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return None
    try:
        evs = dict(val=ev, td=P.sample(d, S1.TD_N, np.random.default_rng(321), 100) if d else None,
                   tr=P.sample(f, S1.TR_N, np.random.default_rng(654), 100))
        t0 = time.time()
        net, log, final = P.train_model(t["arch"], f, evs, wmax=S1.WMAX, steps=t["steps"], hid=t["hid"], layers=t["layers"],
                                        drop=t["drop"], lr=t["lr"], wd=t["wd"], B=t["batch"], seed=t["seed"], every=every)
        P.torch.save(net.state_dict(), "%s/%s.pt" % (out, t["name"]))
        json.dump(dict(t, secs=time.time() - t0, log=log, final=final), open(path, "w"))
        return "%s: val=%.4f (best step %d) tr=%.4f  %.1f min" % (t["name"], final["val_nll"], final["best_step"], final["tr"],
                                                                 (time.time() - t0) / 60)
    except Exception:
        err = traceback.format_exc()
        open("%s/errors.log" % out, "a").write("%s\n%s\n" % (t["name"], err))
        return "FAILED %s\n%s" % (t["name"], err[-500:])
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def summary(out):
    """Print a table of the finished final runs (validation only)."""
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % out))]
    print("%-14s %9s %9s %6s %6s %6s %8s" % ("run", "lr", "wd", "drop", "batch", "best", "val"))
    for r in sorted(rows, key=lambda r: (ALL.index(r["arch"]), r["trial"], r["seed"])):
        print("%-14s %9.2e %9.1e %6.2f %6d %6d %8.4f" % (r["name"], r["lr"], r["wd"], r["drop"], r["batch"],
                                                        r["final"]["best_step"], r["final"]["val_nll"]))
    print(len(rows), "runs")


def select(out):
    """Per model: the trial with the lowest mean validation NLL over its seeds."""
    rows = [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % out))]
    chosen = {}
    for a in ALL:
        by = {}
        for r in rows:
            if r["arch"] == a:
                by.setdefault(r["trial"], []).append(r)
        if by:
            tr = min(by, key=lambda k: np.mean([r["final"]["val_nll"] for r in by[k]]))
            chosen[a] = sorted(by[tr], key=lambda r: r["seed"])
    return chosen


def probs(net, ev, k, chunk=500):
    """Predicted action probabilities of `net` on an evaluation set, using the last `k` history tokens."""
    out = []
    with P.torch.no_grad():
        net.eval()
        for i in range(0, ev[2].shape[0], chunk):
            out.append(P.F.softmax(net(ev[0][i:i + chunk, -k:], ev[1][i:i + chunk])[0], 1))
    return P.torch.cat(out)


def nll_vec(p, y):
    """Per-decision NLL from predicted probabilities and targets."""
    return (-P.torch.log(p[P.torch.arange(len(y), device=p.device), y] + 1e-12)).cpu().numpy()


def load_net(r, out):
    """Rebuild a trained network from its saved weights."""
    net = P.Net(r["arch"], r["hid"], r["layers"], r["drop"]).to(P.dev)
    try:
        sd = P.torch.load("%s/%s.pt" % (out, r["name"]), map_location=P.dev, weights_only=True)
    except TypeError:
        sd = P.torch.load("%s/%s.pt" % (out, r["name"]), map_location=P.dev)
    net.load_state_dict(sd)
    return net.eval()


def score(nets, ev, teams=None):
    """Per-seed and ensemble NLL at each K, accuracy at K=25, per-team NLL at K=25 (mean over seeds)."""
    y = ev[2]
    res = dict(nll={}, ens={}, acc=None, team=None)
    for k in KS:
        pr = [probs(n, ev, k) for n in nets]
        res["nll"][k] = [float(nll_vec(p, y).mean()) for p in pr]
        res["ens"][k] = float(nll_vec(sum(pr) / len(pr), y).mean())
        if k == 25:
            res["acc"] = [float((p.argmax(1) == y).float().mean().item()) for p in pr]
            if teams is not None:
                per = np.mean([nll_vec(p, y) for p in pr], 0)
                res["team"] = {t: float(per[[i for i, x in enumerate(teams) if x == t]].mean()) for t in sorted(set(teams))}
    return res


def evaluate(out, f):
    """Pick the trial per model by mean validation NLL, then score validation and the frozen test set (once): NLL by K, ensemble,
    accuracy, per-team NLL, the figure and final_results.json."""
    chosen = select(out)
    missing = [a for a in ALL if a not in chosen or len(chosen[a]) < len(SEEDS)]
    if missing:
        print("training incomplete for:", missing, "- finish --train first")
        return
    ev, _ = P.load_ev()
    tev, td = P.load_ev(P.TEST_PT)                       # the frozen team-balanced test set: scored only here
    teams = td["teams"]
    ytr = np.concatenate([s["A"] for s in f])
    pc = np.bincount(ytr, minlength=P.N_ACT) / len(ytr)
    ref = dict(val=float(-np.log(pc[ev[2].cpu().numpy()] + 1e-9).mean()), test=float(-np.log(pc[tev[2].cpu().numpy()] + 1e-9).mean()))
    R = dict(class_freq=ref, models={})
    print("class-frequency NLL: val %.4f, test %.4f\n" % (ref["val"], ref["test"]))
    print("%-18s %-22s %-17s %-17s %9s %8s" % ("model", "chosen trial (lr, wd, drop, batch)", "val NLL@25", "test NLL@25", "ens test", "test acc"))
    for a in ALL:
        rr = chosen[a]
        nets = [load_net(r, out) for r in rr]
        v, t = score(nets, ev), score(nets, tev, teams)
        c = rr[0]
        R["models"][a] = dict(trial=c["trial"], hid=c["hid"], layers=c["layers"], lr=c["lr"], wd=c["wd"], drop=c["drop"],
                              batch=c["batch"], val=v, test=t)
        print("%-18s t%02d %.1e %.0e %.2f %-4d %.4f+-%.4f   %.4f+-%.4f  %9.4f %8.3f" % (
            LABEL[a], c["trial"] % 100, c["lr"], c["wd"], c["drop"], c["batch"], np.mean(v["nll"][25]), np.std(v["nll"][25], ddof=1),
            np.mean(t["nll"][25]), np.std(t["nll"][25], ddof=1), t["ens"][25], np.mean(t["acc"])))
    json.dump(R, open("final_results.json", "w"), indent=1)
    print("\ntest NLL by K (mean over seeds / ensemble):")
    for a in ALL:
        print("  %-18s" % LABEL[a], "  ".join("K=%d %.4f/%.4f" % (k, np.mean(R["models"][a]["test"]["nll"][k]), R["models"][a]["test"]["ens"][k]) for k in KS))
    print("\nper-team test NLL@25 (mean over seeds):")
    print("  %-18s" % "", " ".join("%10s" % t[:10] for t in sorted(set(teams))))
    for a in ALL:
        print("  %-18s" % LABEL[a], " ".join("%10.4f" % R["models"][a]["test"]["team"][t] for t in sorted(set(teams))))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: pip install matplotlib (final_results.json done)")
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for i, a in enumerate(ALL):
        m = R["models"][a]["test"]
        ax[0].bar(i, np.mean(m["nll"][25]), yerr=np.std(m["nll"][25], ddof=1), color=COLOR[a], capsize=3)
        ax[0].plot([i], [m["ens"][25]], "wD", mec="k", ms=6)
        ax[1].plot(KS, [np.mean(m["nll"][k]) for k in KS], "o-", color=COLOR[a], label=LABEL[a])
    ax[0].axhline(ref["test"], ls="--", c="gray", lw=1)
    ax[0].set_xticks(range(len(ALL))); ax[0].set_xticklabels([LABEL[a].replace("hand-crafted ", "") for a in ALL], fontsize=7)
    ax[0].set_title("Test NLL, K=25 (bar: mean+-sd of 3 seeds; diamond: ensemble)", fontsize=8); ax[0].set_ylabel("NLL")
    ax[1].set_title("Test NLL vs decisions observed K"); ax[1].set_xlabel("K"); ax[1].set_xscale("log"); ax[1].set_xticks(KS); ax[1].set_xticklabels(KS)
    ax[1].legend(fontsize=7)
    tl = sorted(set(teams)); w = 0.8 / len(ALL)
    for i, a in enumerate(ALL):
        ax[2].bar(np.arange(len(tl)) + i * w, [R["models"][a]["test"]["team"][t] for t in tl], w, color=COLOR[a], label=LABEL[a])
    ax[2].set_xticks(np.arange(len(tl)) + 0.4 - w / 2); ax[2].set_xticklabels(tl, rotation=45, ha="right", fontsize=7)
    ax[2].set_title("Per-team test NLL, K=25"); ax[2].set_ylim(bottom=0.5)
    fig.tight_layout(); fig.savefig("final_test.png", dpi=160); fig.savefig("final_test.pdf", bbox_inches="tight"); plt.close(fig)
    print("\nwrote final_results.json, final_test.png/.pdf")


def evaluate_val(out):
    """Validation only: the test set is NOT loaded. Per model: chosen trial, val NLL@25 mean +- sd over seeds, ensemble."""
    chosen = select(out)
    ev, _ = P.load_ev()
    print("%-18s %-7s %-17s %9s" % ("model", "trial", "val NLL@25", "ensemble"))
    for a in ALL:
        if a not in chosen or len(chosen[a]) < len(SEEDS):
            print("%-18s training incomplete" % LABEL[a])
            continue
        v = score([load_net(r, out) for r in chosen[a]], ev)
        print("%-18s t%02d     %.4f+-%.4f   %9.4f" % (LABEL[a], chosen[a][0]["trial"] % 100, np.mean(v["nll"][25]),
                                                    np.std(v["nll"][25], ddof=1), v["ens"][25]))


def main():
    """Command-line entry point (modes are listed in the module docstring)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--val_only", action="store_true", help="validation-only comparison; never loads the test set")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--every", type=int, default=200)
    a = ap.parse_args()
    out = "final_smoke" if a.smoke else "final_runs"
    os.makedirs(out, exist_ok=True)
    if a.summary:
        return summary(out)
    if a.val_only:
        return evaluate_val(out)
    if a.reclaim:
        for l in glob.glob("%s/*.lock" % out):
            if not os.path.exists(l[:-5]):
                os.remove(l)
                print("removed", l)
        return
    pool = S1.load_train()
    fit, td = P.split_traindev(pool["train"])
    f, d, bots = S1.datasets(dict(cond="nest", draw=0, n=57), fit, td)
    if a.evaluate:
        return evaluate(out, f)
    steps, every, top = (20, 10, 1) if a.smoke else (a.steps, a.every, a.top)
    tasks = make_tasks(out, steps, top)
    print("%d training bots, %d runs%s" % (len(bots), len(tasks), " (SMOKE: 20 steps)" if a.smoke else ""), flush=True)
    ev, _ = P.load_ev()
    t0 = time.time()
    for t in tasks:
        msg = run_task(t, f, d, ev, out, every)
        if msg:
            print("[%5.1f min] %s" % ((time.time() - t0) / 60, msg), flush=True)
    if a.smoke:
        print("\nsmoke: evaluating (untrained models, results meaningless)")
        evaluate(out, f)
    else:
        summary(out)


if __name__ == "__main__":
    main()