"""analyze_s3.py - read s3_runs/*.json (13-17 space-filling trials per model; trial 0 = default hyperparameters).

  python src/analyze_s3.py [--top 3]

Prints per model: the best trials, the gain of the best trial over the default (trial 0; one seed each, so gains below
~0.01 are noise), and the rank correlation between each hyperparameter and validation NLL (which knobs matter).
Writes s3_table.csv and s3_search.png/.pdf. Python 3.10 compatible.
"""
import argparse, glob, json
import numpy as np

ARCHS = ["gru", "lstm", "tf", "stats"]
LABEL = dict(gru="GRU", lstm="LSTM", tf="Transformer", stats="hand-crafted stats")
COLOR = dict(gru="C0", lstm="C1", tf="C2", stats="C3")


def ranks(x):
    x = np.asarray(x, float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    runs = [json.load(open(p)) for p in sorted(glob.glob("s3_runs/*.json"))]
    archs = [x for x in ARCHS if any(r["arch"] == x for r in runs)]
    has_batch = any(r.get("batch", 128) != 128 for r in runs)
    keys = ["lr", "wd", "drop"] + (["batch"] if has_batch else [])
    rows = ["arch,trial,lr,wd,drop,batch,hid,layers,val,val_last3,best_step,traindev,train"]
    print("%d runs, models %s, searched: %s" % (len(runs), archs, keys))
    for x in archs:
        rr = sorted([r for r in runs if r["arch"] == x], key=lambda r: r["final"]["val_nll"])
        d0 = [r for r in rr if r["trial"] == 0]
        print("\n%s (hidden %d, %d layer): %d trials" % (LABEL[x], rr[0]["hid"], rr[0]["layers"], len(rr)))
        print("  %-5s %9s %9s %6s %6s %8s %8s %6s %8s" % ("trial", "lr", "wd", "drop", "batch", "val", "last3", "best", "train"))
        show = rr[:a.top] + [r for r in d0 if r not in rr[:a.top]]
        for r in show:
            f = r["final"]
            print("  t%02d%s %9.2e %9.1e %6.2f %6d %8.4f %8.4f %6d %8.4f" % (
                r["trial"], "*" if r["trial"] == 0 else " ", r["lr"], r["wd"], r["drop"], r.get("batch", 128),
                f["val_nll"], f["last3_val"], f["best_step"], f["tr"]))
        for r in rr:
            f = r["final"]
            rows.append("%s,%d,%.6g,%.6g,%.4f,%d,%d,%d,%.5f,%.5f,%d,%.5f,%.5f" % (
                x, r["trial"], r["lr"], r["wd"], r["drop"], r.get("batch", 128), r["hid"], r["layers"], f["val_nll"],
                f["last3_val"], f["best_step"], f.get("td", float("nan")), f["tr"]))
        if d0:
            gain = d0[0]["final"]["val_nll"] - rr[0]["final"]["val_nll"]
            print("  best vs default (* = trial 0): %+.4f NLL (single seeds: below ~0.01 is noise)" % gain)
        v = [r["final"]["val_nll"] for r in rr]
        cors = ", ".join("%s %+.2f" % (k, spearman([r.get(k, 128) for r in rr], v)) for k in keys)
        print("  rank correlation with val NLL (negative = larger value is better): " + cors)
    open("s3_table.csv", "w").write("\n".join(rows) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: pip install matplotlib (table done)")
        return
    fig, ax = plt.subplots(len(archs), len(keys), figsize=(1.9 * len(keys), 1.55 * len(archs)), squeeze=False, sharey="row", sharex="col")
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ticks = dict(lr=([1e-4, 1e-3, 1e-2], ["1e-4", "1e-3", "1e-2"]), wd=([1e-6, 1e-5, 1e-4, 1e-3], ["1e-6", "1e-5", "1e-4", "1e-3"]),
                 drop=([0, 0.25, 0.5], ["0", ".25", ".5"]), batch=([32, 64, 128, 256], ["32", "64", "128", "256"]))
    names = dict(lr="learning rate", wd="weight decay", drop="dropout", batch="batch size")
    for i, x in enumerate(archs):
        rr = [r for r in runs if r["arch"] == x]
        for j, k in enumerate(keys):
            xs = [r.get(k, 128) for r in rr]
            ax[i, j].plot(xs, [r["final"]["val_nll"] for r in rr], "o", color=COLOR[x], ms=4)
            for r in rr:
                if r["trial"] == 0:
                    ax[i, j].plot([r.get(k, 128)], [r["final"]["val_nll"]], "*", color="k", ms=11)
            if k != "drop":
                ax[i, j].set_xscale("log")
            pos, lab = ticks[k]
            ax[i, j].xaxis.set_major_locator(FixedLocator(pos))
            ax[i, j].xaxis.set_major_formatter(FixedFormatter(lab))
            ax[i, j].xaxis.set_minor_locator(NullLocator())
            ax[i, j].tick_params(labelsize=6.5, length=2)
            ax[i, j].grid(alpha=0.3)
            if i == 0:
                ax[i, j].set_title(names[k], fontsize=8.5)
        ax[i, 0].set_ylabel("%s\nval NLL" % LABEL[x], fontsize=7.5)
    fig.suptitle("Hyperparameter search: one dot per trial, star = default configuration", fontsize=8.5)
    fig.tight_layout(); fig.savefig("s3_search.png", dpi=150); fig.savefig("s3_search.pdf", bbox_inches="tight"); plt.close(fig)
    print("\nwrote s3_table.csv, s3_search.png/.pdf")


if __name__ == "__main__":
    main()