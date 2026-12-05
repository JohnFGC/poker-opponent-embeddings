"""analyze_s1.py - read s1_runs/*.json and produce the data-scale analysis (numpy + matplotlib only).

  python src/analyze_s1.py [--arch gru] [--tol 0.005]

Writes s1_table.csv, s1_scale.png, s1_curves.png and prints:
  * mean +- std over the independent draws of val NLL (best checkpoint) per (model, number of training bots)
  * the plateau estimate per model: smallest n within `tol` of the best mean, and a fitted a + b*n^-c curve
  * the bias/variance gaps (train in eval mode, train-dev, val) at the largest scale
  * checks: the 3x-steps runs (is a flat curve data saturation or too-short training?) and the 2016-only runs
    against the milestone's Table 2
Python 3.10 compatible.
"""
import argparse, glob, json
from collections import defaultdict
import numpy as np

ARCHS = ["state", "stats", "gru", "lstm", "tf"]
LABEL = dict(state="state-only", stats="hand-crafted stats", gru="GRU", lstm="LSTM", tf="Transformer")
COLOR = dict(state="k", stats="C3", gru="C0", lstm="C1", tf="C2")          # same palette as the milestone figure
MILESTONE_W50 = dict(state=1.192, stats=1.111, gru=1.136, lstm=1.125, tf=1.147)      # Table 2, K=25, 2016 only


def load(out="s1_runs"):
    return [json.load(open(p)) for p in sorted(glob.glob("%s/*.json" % out))]


def agg(runs):
    """{(arch, n_bots): dict(val=[...], last3=[...], td=[...], tr=[...])} over the nested draws (no long runs)."""
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r["cond"] != "nest" or r.get("long"):
            continue
        f = r["final"]
        k = (r["arch"], r["n_bots"])
        g[k]["val"].append(f["val_nll"])
        g[k]["last3"].append(f["last3_val"])
        g[k]["tr"].append(f["tr"])
        if "td" in f:
            g[k]["td"].append(f["td"])
        g[k]["draw"].append(r["draw"])
    return g


def ms(x):
    x = np.asarray(x, float)
    return float(np.mean(x)), (float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"))


def fit_saturating(n, y):
    """y ~ a + b * n^-c; grid over c, linear least squares for (a, b). Returns (a, b, c) or None."""
    n, y = np.asarray(n, float), np.asarray(y, float)
    if len(n) < 4:
        return None
    best = None
    for c in np.linspace(0.05, 2.0, 80):
        X = np.stack([np.ones_like(n), n ** (-c)], 1)
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(np.sum((X @ coef - y) ** 2))
        if best is None or sse < best[0]:
            best = (sse, coef[0], coef[1], c)
    return best[1:]


def plateau(sizes, means, tol):
    """Smallest n whose mean is within tol of the best mean."""
    best = min(means)
    for n, m in zip(sizes, means):
        if m <= best + tol:
            return n
    return sizes[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default=None, help="model for the train/train-dev/val panel (default: best encoder at max n)")
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--out", default="s1_runs")
    a = ap.parse_args()
    runs = load(a.out)
    g = agg(runs)
    archs = [x for x in ARCHS if any(k[0] == x for k in g)]
    sizes = sorted({k[1] for k in g})
    print("%d runs | sizes %s | archs %s" % (len(runs), sizes, archs))

    # ---- table
    rows = ["arch,n_bots,n_draws,val_mean,val_std,last3_mean,traindev_mean,train_mean"]
    print("\n%-6s %5s %3s %14s %8s %8s %8s" % ("model", "bots", "dr", "val (mean+-sd)", "last3", "traindev", "train"))
    for x in archs:
        for n in sizes:
            if (x, n) not in g:
                continue
            d = g[(x, n)]
            vm, vs = ms(d["val"])
            l3 = ms(d["last3"])[0]
            tdm = ms(d["td"])[0] if d["td"] else float("nan")
            trm = ms(d["tr"])[0]
            print("%-6s %5d %3d %7.4f+-%.4f %8.4f %8.4f %8.4f" % (x, n, len(d["val"]), vm, vs, l3, tdm, trm))
            rows.append("%s,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f" % (x, n, len(d["val"]), vm, vs, l3, tdm, trm))
    open("s1_table.csv", "w").write("\n".join(rows) + "\n")

    # ---- plateau
    print("\nPlateau (tol=%.3f NLL): smallest n within tol of the best mean, and the fitted a + b*n^-c" % a.tol)
    for x in archs:
        ns = [n for n in sizes if (x, n) in g]
        mean = [ms(g[(x, n)]["val"])[0] for n in ns]
        n_np = plateau(ns, mean, a.tol)
        fit = fit_saturating(ns, mean)
        if fit:
            A, B, C = fit
            gain = B * (ns[-1] ** (-C)) - B * ((2 * ns[-1]) ** (-C))
            print("  %-6s non-parametric n*=%3d | fit: asymptote %.4f, c=%.2f, predicted gain from doubling the largest n: %.4f"
                  % (x, n_np, A, C, gain))
        else:
            print("  %-6s non-parametric n*=%3d | too few sizes to fit" % (x, n_np))

    # ---- bias / variance at the largest scale
    nmax = sizes[-1]
    print("\nBias/variance at n=%d (train = eval mode on training sequences; variance gap = traindev - train; "
          "shift gap = val - traindev)" % nmax)
    for x in archs:
        if (x, nmax) in g and g[(x, nmax)]["td"]:
            d = g[(x, nmax)]
            tr, td, v = ms(d["tr"])[0], ms(d["td"])[0], ms(d["val"])[0]
            print("  %-6s train %.4f | traindev %.4f | val %.4f | variance gap %+.4f | shift gap %+.4f" % (x, tr, td, v, td - tr, v - td))

    # ---- checks
    print("\n3x-steps check at n=%d (draw 0):" % nmax)
    for r in runs:
        if r.get("long"):
            base = [q for q in runs if q["cond"] == "nest" and not q.get("long") and q["arch"] == r["arch"]
                    and q["n_bots"] == r["n_bots"] and q["draw"] == r["draw"]]
            b = base[0]["final"] if base else None
            f = r["final"]
            print("  %-6s %5d steps: val %.4f (best step %d) | %5d steps: val %.4f (best step %d)" % (
                r["arch"], base[0]["steps"] if base else 0, b["val_nll"] if b else float("nan"),
                b["best_step"] if b else 0, r["steps"], f["val_nll"], f["best_step"]))
    print("\n2016-only runs vs milestone Table 2 (w=50, K=25; different training bots, so close but not equal):")
    for r in runs:
        if r["cond"] == "y2016":
            print("  %-6s bots=%d val %.4f (last3 %.4f) | milestone %.3f" % (
                r["arch"], r["n_bots"], r["final"]["val_nll"], r["final"]["last3_val"], MILESTONE_W50[r["arch"]]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib missing: pip install matplotlib   (tables above and s1_table.csv are done)")
        return

    # ---- figure 1: scale curves
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8.5})   # sized for a 5.5-inch-wide report page
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.6))
    for x in archs:
        ns = [n for n in sizes if (x, n) in g]
        m = np.array([ms(g[(x, n)]["val"])[0] for n in ns])
        s = np.array([np.nan_to_num(ms(g[(x, n)]["val"])[1]) for n in ns])
        ax[0].plot(ns, m, "o-", color=COLOR[x], label=LABEL[x])
        ax[0].fill_between(ns, m - s, m + s, color=COLOR[x], alpha=0.15)
    for r in runs:
        if r["cond"] == "y2016":
            ax[0].plot([r["n_bots"]], [r["final"]["val_nll"]], "x", color=COLOR[r["arch"]], ms=7, mew=1.6)
    ax[0].set_xscale("log"); ax[0].set_xlabel("distinct training bots"); ax[0].set_ylabel("val NLL (K=25)")
    ax[0].plot([], [], "kx", ms=7, mew=1.6, label="x: trained on the 5 bots of 2016 only"); ax[0].set_title("Validation NLL vs. training bots"); ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    if "state" in archs:
        for x in [y for y in archs if y != "state"]:
            ns = [n for n in sizes if (x, n) in g and ("state", n) in g]
            gain = [ms(g[("state", n)]["val"])[0] - ms(g[(x, n)]["val"])[0] for n in ns]
            ax[1].plot(ns, gain, "o-", color=COLOR[x], label=LABEL[x])
        ax[1].set_xscale("log"); ax[1].set_xlabel("distinct training bots"); ax[1].set_ylabel("gain over state-only (NLL)")
        ax[1].set_title("Gain over state-only"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    enc = [x for x in archs if x in ("gru", "lstm", "tf") and (x, nmax) in g]
    pick = a.arch or (min(enc, key=lambda x: ms(g[(x, nmax)]["val"])[0]) if enc else archs[0])
    ns = [n for n in sizes if (pick, n) in g and g[(pick, n)]["td"]]
    for key, lab in (("tr", "train (eval mode)"), ("td", "train-dev"), ("val", "val (unseen teams)")):
        ax[2].plot(ns, [ms(g[(pick, n)][key])[0] for n in ns], "o-", label=lab)
    ax[2].set_xscale("log"); ax[2].set_xlabel("distinct training bots"); ax[2].set_ylabel("NLL (K=25)")
    ax[2].set_title("%s: train / train-dev / val" % LABEL[pick]); ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    for axx in ax:
        axx.xaxis.set_major_locator(FixedLocator(sizes)); axx.xaxis.set_major_formatter(FixedFormatter([str(n) for n in sizes]))
        axx.xaxis.set_minor_locator(NullLocator()); axx.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig("s1_scale.png", dpi=160, bbox_inches="tight"); fig.savefig("s1_scale.pdf", bbox_inches="tight"); plt.close(fig)

    # ---- figure 2: training curves for the picked model at the smallest and largest scale (draw 0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, n in enumerate((sizes[0], nmax)):
        rr = [r for r in runs if r["cond"] == "nest" and not r.get("long") and r["arch"] == pick and r["n_bots"] == n and r["draw"] == 0]
        if not rr:
            continue
        lg = rr[0]["log"]
        ax[i].plot(lg["step"], lg["train"], label="train (running, dropout on)")
        ax[i].plot(lg["step"], lg["tr"], label="train (eval mode)")
        if lg["td"][0] is not None:
            ax[i].plot(lg["step"], lg["td"], label="train-dev")
        ax[i].plot(lg["step"], lg["val"], label="val")
        ax[i].set_title("%s, %d bots" % (LABEL[pick], n)); ax[i].set_xlabel("step")
    ax[0].set_ylabel("NLL"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("s1_curves.png", dpi=160); fig.savefig("s1_curves.pdf", bbox_inches="tight"); plt.close(fig)
    print("\nwrote s1_table.csv, s1_scale.png/.pdf, s1_curves.png/.pdf (panel model: %s)" % pick)


if __name__ == "__main__":
    main()