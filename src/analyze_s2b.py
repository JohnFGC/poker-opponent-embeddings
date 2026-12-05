"""analyze_s2b.py - choose the hidden size per architecture (1 layer) from S2 + S2b + S1.

  python src/analyze_s2b.py [--tol 0.005]

Per architecture and hidden size, collects every 1-layer run at 57 bots: s2b_runs/*, the hidden-16/24 seed-0 runs in
s2_runs/, and the hidden-64 default runs of S1 (3 seeds). Prints mean +- sd over seeds, the best size, the SMALLEST size
whose mean is within `tol` of the best mean, and the command for the S3 launch with those sizes.
Writes s2b_table.csv and s2b_sizes.png/.pdf. Python 3.10 compatible.
"""
import argparse, glob, json
from collections import defaultdict
import numpy as np

ARCHS = ["gru", "lstm", "tf"]
LABEL = dict(gru="GRU", lstm="LSTM", tf="Transformer")
COLOR = dict(gru="C0", lstm="C1", tf="C2")


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    runs = load("s2b_runs/*.json")
    runs += [r for r in load("s2_runs/*.json") if r["layers"] == 1 and r["hid"] in (16, 24)]
    s1 = load("s1_runs/*.json")
    nmax = max([r["n_bots"] for r in s1 if r["cond"] == "nest"] or [0])
    runs += [dict(r, hid=64, layers=1) for r in s1 if r["cond"] == "nest" and not r.get("long") and r["arch"] in ARCHS and r["n_bots"] == nmax]
    cell = defaultdict(list)
    for r in runs:
        cell[(r["arch"], r["hid"])].append(r)
    hids = sorted({h for _, h in cell})
    rows = ["arch,hid,n_seeds,params,val_mean,val_sd,train_end_mean,val_end_mean"]
    print("%-5s %4s %5s %8s %9s %7s %9s %9s" % ("arch", "hid", "seeds", "params", "val mean", "val sd", "tr_end", "val_end"))
    stat = {}
    for arch in ARCHS:
        for h in hids:
            rr = cell.get((arch, h))
            if not rr:
                continue
            v = np.array([r["final"]["val_nll"] for r in rr])
            tr = np.mean([r["log"]["tr"][-1] for r in rr])
            ve = np.mean([r["log"]["val"][-1] for r in rr])
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
            params = rr[0]["final"]["n_params"]
            stat[(arch, h)] = (float(v.mean()), sd, len(v), params, tr, ve, v)
            print("%-5s %4d %5d %8d %9.4f %7.4f %9.4f %9.4f" % (arch, h, len(v), params, v.mean(), sd, tr, ve))
            rows.append("%s,%d,%d,%d,%.5f,%.5f,%.5f,%.5f" % (arch, h, len(v), params, v.mean(), sd, tr, ve))
    open("s2b_table.csv", "w").write("\n".join(rows) + "\n")
    pick = {}
    print("\nChoice per architecture (1 layer; tol = %.3f on the mean over seeds):" % a.tol)
    for arch in ARCHS:
        cand = {h: stat[(arch, h)] for h in hids if (arch, h) in stat}
        if not cand:
            continue
        best_h = min(cand, key=lambda h: cand[h][0])
        small = min([h for h in cand if cand[h][0] <= cand[best_h][0] + a.tol])
        pick[arch] = small
        edge = " <- best size is at the EDGE of the tested range" if best_h in (min(cand), max(cand)) else ""
        print("  %-5s best hidden %d (%.4f) | smallest within tol: hidden %d (%.4f, %d params)%s" % (
            arch, best_h, cand[best_h][0], small, cand[small][0], cand[small][3], edge))
    if len(pick) == 3:
        print('\nS3 launch with these sizes:\n  nohup bash src/launch_job.sh s3 "bash src/s3_all.sh %d %d %d" > launch_s3.log 2>&1 &' % (pick["gru"], pick["lstm"], pick["tf"]))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: pip install matplotlib (table done)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for arch in ARCHS:
        hs = [h for h in hids if (arch, h) in stat]
        if not hs:
            continue
        m = np.array([stat[(arch, h)][0] for h in hs])
        sd = np.array([np.nan_to_num(stat[(arch, h)][1]) for h in hs])
        ax[0].errorbar(hs, m, yerr=sd, marker="o", capsize=3, color=COLOR[arch], label=LABEL[arch])
        for h in hs:
            ax[0].plot([h] * len(stat[(arch, h)][6]), stat[(arch, h)][6], ".", color=COLOR[arch], alpha=0.35)
        ax[1].plot(hs, [stat[(arch, h)][4] for h in hs], "o-", color=COLOR[arch], label=LABEL[arch])
    ax[0].set_title("Validation NLL vs hidden size (1 layer; mean, sd, seeds)")
    ax[1].set_title("Train NLL (eval mode, end of training)")
    for q in ax:
        q.set_xscale("log"); q.set_xticks(hids); q.set_xticklabels([str(h) for h in hids]); q.minorticks_off()
        q.set_xlabel("hidden size"); q.grid(alpha=0.3)
    ax[0].set_ylabel("NLL"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("s2b_sizes.png", dpi=160); fig.savefig("s2b_sizes.pdf", bbox_inches="tight"); plt.close(fig)
    print("wrote s2b_table.csv, s2b_sizes.png/.pdf")


if __name__ == "__main__":
    main()
