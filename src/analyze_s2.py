"""analyze_s2.py - capacity sweep analysis (numpy + matplotlib only).

  python src/analyze_s2.py [--tol 0.005]

Reads s2_runs/*.json (8 space-filling (hidden, layers) points per archetype) and, as a 9th point per archetype,
the S1 default model (hidden 64, 1 layer, 57 bots, mean of its 3 runs) from s1_runs/. Writes s2_table.csv and
s2_capacity.png/.pdf and prints per archetype: the best observed config, the smallest config within `tol` of it, a
quadratic trend of val NLL against log10(parameters), and a bias/variance reading (how train and val move with size).
Python 3.10 compatible.
"""
import argparse, glob, json
import numpy as np

ARCHS = ["gru", "lstm", "tf"]
LABEL = dict(state="state-only", stats="hand-crafted stats", gru="GRU", lstm="LSTM", tf="Transformer")
COLOR = dict(state="k", stats="C3", gru="C0", lstm="C1", tf="C2")


def load(pattern):
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]


def point(r, tag):
    f, lg = r["final"], r["log"]
    return dict(arch=r["arch"], hid=r.get("hid", 64), layers=r.get("layers", 1), params=f["n_params"], val=f["val_nll"],
                best_step=f["best_step"], td=f.get("td", np.nan), tr_best=f["tr"], tr_end=lg["tr"][-1],
                val_end=lg["val"][-1], steps=r["steps"], tag=tag, name=r["name"])


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0]) if len(x) >= 3 else float("nan")


def read(s):
    return "improves with size" if s < -0.01 else ("gets worse with size" if s > 0.01 else "roughly flat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    pts = [point(r, "s2") for r in load("s2_runs/*.json")]
    s1 = load("s1_runs/*.json")
    nmax = max([r["n_bots"] for r in s1 if r["cond"] == "nest"] or [0])
    for arch in ARCHS:                                           # S1 default = 9th point per archetype
        rr = [r for r in s1 if r["cond"] == "nest" and not r.get("long") and r["arch"] == arch and r["n_bots"] == nmax]
        if rr:
            p = point(rr[0], "s1_default")
            for k in ("val", "td", "tr_best", "tr_end", "val_end"):
                p[k] = float(np.mean([point(q, "")[k] for q in rr]))
            pts.append(p)
    ref = {}
    for arch in ("state", "stats"):
        rr = [r["final"]["val_nll"] for r in s1 if r["cond"] == "nest" and not r.get("long") and r["arch"] == arch and r["n_bots"] == nmax]
        if rr:
            ref[arch] = float(np.mean(rr))
    print("%d points (%d from S2, %d S1 defaults) | reference at %d bots: %s" % (
        len(pts), sum(p["tag"] == "s2" for p in pts), sum(p["tag"] == "s1_default" for p in pts), nmax,
        {k: round(v, 4) for k, v in ref.items()}))

    rows = ["arch,tag,hid,layers,params,val,best_step,traindev,train_best,train_end,val_end"]
    print("\n%-5s %-10s %4s %3s %8s %7s %5s %8s %8s %8s %8s" % ("arch", "source", "hid", "lay", "params", "val", "best", "traindev", "tr_best", "tr_end", "val_end"))
    best = {}
    for arch in ARCHS:
        P_ = sorted([p for p in pts if p["arch"] == arch], key=lambda p: p["params"])
        for p in P_:
            print("%-5s %-10s %4d %3d %8d %7.4f %5d %8.4f %8.4f %8.4f %8.4f" % (
                arch, p["tag"], p["hid"], p["layers"], p["params"], p["val"], p["best_step"], p["td"], p["tr_best"], p["tr_end"], p["val_end"]))
            rows.append("%s,%s,%d,%d,%d,%.5f,%d,%.5f,%.5f,%.5f,%.5f" % (arch, p["tag"], p["hid"], p["layers"], p["params"], p["val"], p["best_step"], p["td"], p["tr_best"], p["tr_end"], p["val_end"]))
        if P_:
            best[arch] = P_
    open("s2_table.csv", "w").write("\n".join(rows) + "\n")

    print("\nPer archetype (val = best checkpoint at K=25; tol = %.3f):" % a.tol)
    cand = {}
    for arch, P_ in best.items():
        x = np.log10([p["params"] for p in P_])
        v = np.array([p["val"] for p in P_])
        te = np.array([p["tr_end"] for p in P_])
        b = min(P_, key=lambda p: p["val"])
        small = min([p for p in P_ if p["val"] <= b["val"] + a.tol], key=lambda p: p["params"])
        cand[arch] = small
        txt = "  %-5s best %.4f (hid %d, %d layers, %d params) | smallest within tol: hid %d, %d layers, %.4f" % (
            arch, b["val"], b["hid"], b["layers"], b["params"], small["hid"], small["layers"], small["val"])
        if len(P_) >= 4:
            c = np.polyfit(x, v, 2)
            g = np.linspace(x.min(), x.max(), 200)
            fit = np.polyval(c, g)
            txt += " | quadratic fit minimum at ~%d params (%.4f)" % (10 ** g[int(np.argmin(fit))], fit.min())
        print(txt)
        print("        trend per decade of parameters: val %+.4f (%s), train(end) %+.4f (%s)" % (
            slope(x, v), read(slope(x, v)), slope(x, te), read(slope(x, te))))
    if cand:
        top = min(cand.values(), key=lambda p: p["val"])
        near = sorted([k for k, p in cand.items() if p["val"] <= top["val"] + a.tol], key=lambda k: cand[k]["params"])
        print("\nRecommendation: %s, hidden %d, %d layers (val %.4f, %d params). Within tol of the best: %s" % (
            LABEL[top["arch"]], top["hid"], top["layers"], top["val"], top["params"], ", ".join(near)))
        print("Reading: if val AND train(end) both improve with size, the models are bias-limited (tune towards less "
              "regularization / more capacity); if train improves but val does not, they are variance-limited (more "
              "regularization, lower lr, early stopping).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: pip install matplotlib (table done)")
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for arch, P_ in best.items():
        x = np.array([p["params"] for p in P_], float)
        for j, (key, title) in enumerate((("val", "Validation NLL (K=25, best ckpt)"), ("tr_end", "Train NLL, eval mode, end of training"))):
            y = np.array([p[key] for p in P_])
            ax[j].plot(x, y, "o", color=COLOR[arch], label=LABEL[arch])
            if len(P_) >= 4:
                c = np.polyfit(np.log10(x), y, 2)
                g = np.linspace(np.log10(x.min()), np.log10(x.max()), 100)
                ax[j].plot(10 ** g, np.polyval(c, g), "-", color=COLOR[arch], alpha=0.6)
            ax[j].set_title(title)
        d1 = [p for p in P_ if p["tag"] == "s1_default"]
        if d1:
            ax[0].plot([d1[0]["params"]], [d1[0]["val"]], "o", mfc="none", mew=1.8, ms=10, color=COLOR[arch])
        ax[2].plot(x, [p["val"] - p["tr_best"] for p in P_], "o-", color=COLOR[arch], label=LABEL[arch])
    ax[2].set_title("Gap: val - train (best ckpt)")
    for k, v in ref.items():
        ax[0].axhline(v, ls="--", color=COLOR[k], lw=1, label=LABEL[k] + " (57 bots)")
    for q in ax:
        q.set_xscale("log"); q.set_xlabel("parameters"); q.grid(alpha=0.3)
    ax[0].set_ylabel("NLL"); ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig("s2_capacity.png", dpi=160); fig.savefig("s2_capacity.pdf", bbox_inches="tight"); plt.close(fig)
    print("\nwrote s2_table.csv, s2_capacity.png/.pdf (hollow marker = S1 default model)")


if __name__ == "__main__":
    main()
