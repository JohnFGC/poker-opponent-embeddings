"""plot_final.py - redraw the final-test figures from final_results.json (does NOT touch the test set).

  python src/plot_final.py        # repo root; writes final_test_no_state.* and final_test_with_state.* (pdf and png) into figures/

Two variants of the same figure, sized for a 5.5-inch report page:
  final_test_no_state    left/middle zoom in on the four history models (state-only left out so their differences are visible)
  final_test_with_state  left/middle also show the state-only model and the class-frequency reference
Both have the same right panel layout: grouped bars of per-team test NLL, teams sorted by how much history helps (state-only
NLL minus the mean of the four history models, shown in brackets), so the teams that carry the headline gain come first;
the with-state variant adds the state-only bar (clipped at 2.0 and annotated).
The evaluation (run_final.py --evaluate) must only be run once; this script only re-plots its saved results. Python 3.10 compatible."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HIST = ["stats", "gru", "lstm", "tf"]
LABEL = dict(state="State-only", stats="Hand-crafted stats", gru="GRU", lstm="LSTM", tf="Transformer")
SHORT = dict(state="state", stats="stats", gru="GRU", lstm="LSTM", tf="Transf.")
COLOR = dict(state="k", stats="C3", gru="C0", lstm="C1", tf="C2")
KS = ("5", "10", "25", "50")
def find(name):
    """final_results.json is in the repo root while experiments run and in results/ in the organized repository."""
    for d in ("", "results/"):
        if os.path.exists(d + name):
            return d + name
    return name


OUT = "figures/" if os.path.isdir("figures") else ""      # write the figures into figures/ when that folder exists
R = json.load(open(find("final_results.json")))
M = R["models"]
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "axes.labelsize": 7.5})


def seeds(m, k="25"):
    return M[m]["test"]["nll"][k]


def draw(with_state, name):
    models = (["state"] if with_state else []) + HIST
    fig, ax = plt.subplots(1, 3, figsize=(7.8, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    # left: test NLL at K=25 (dot: mean +- sd over 3 seeds; diamond: ensemble of the 3 seeds)
    for i, m in enumerate(models):
        v = seeds(m)
        ax[0].errorbar([i], [np.mean(v)], yerr=[np.std(v, ddof=1)], fmt="o", color=COLOR[m], capsize=3, ms=5)
        ax[0].plot([i], [M[m]["test"]["ens"]["25"]], "D", mfc="white", mec=COLOR[m], ms=5)
    if with_state:
        ax[0].axhline(R["class_freq"]["test"], ls="--", c="gray", lw=0.8)
        ax[0].text(len(models) - 0.5, R["class_freq"]["test"] - 0.015, "class frequencies", ha="right", va="top", color="gray", fontsize=6.5)
    else:
        lo = min(M[m]["test"]["ens"]["25"] for m in models) - 0.012
        hi = max(np.mean(seeds(m)) + np.std(seeds(m), ddof=1) for m in models) + 0.012
        ax[0].set_ylim(lo, hi)
    ax[0].set_xticks(range(len(models)))
    ax[0].set_xticklabels([SHORT[m] for m in models], rotation=25, ha="right", fontsize=7)
    ax[0].set_xlim(-0.5, len(models) - 0.5)
    ax[0].set_ylabel("test NLL (K=25)")
    ax[0].set_title("Test NLL at K=25")
    ax[0].grid(axis="y", alpha=0.3)
    # middle: NLL against the number of observed decisions
    for m in models:
        ax[1].plot([int(k) for k in KS], [np.mean(seeds(m, k)) for k in KS], "o-", color=COLOR[m], ms=3, lw=1.2)
    ax[1].set_xscale("log")
    ax[1].set_xticks([5, 10, 25, 50])
    ax[1].set_xticklabels(["5", "10", "25", "50"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("observed decisions K")
    ax[1].set_ylabel("test NLL")
    ax[1].set_title("Test NLL vs. K")
    ax[1].grid(alpha=0.3)
    # right: per-team NLL as grouped bars; teams sorted by the gain from history (state-only minus mean of the four history
    # models, in brackets). The state-only bar (with-state variant only) is clipped at 2.0 and annotated.
    teams = sorted(M["gru"]["test"]["team"])
    tn = {m: np.array([M[m]["test"]["team"][t] for t in teams]) for m in M}
    gain = tn["state"] - np.mean([tn[m] for m in HIST], axis=0)
    order = np.argsort(-gain)
    top = 2.0
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = tn[m][order]
        xs = np.arange(len(teams)) + i * w
        ax[2].bar(xs, np.minimum(vals, top), w, color=COLOR[m])
        for x, v in zip(xs, vals):
            if v > top:
                ax[2].text(x, top, "%.2f" % v, ha="center", va="bottom", fontsize=6)
    ax[2].set_xticks(np.arange(len(teams)) + 0.4 - w / 2)
    ax[2].set_xticklabels(["%s (+%.2f)" % (teams[j], gain[j]) for j in order], rotation=40, ha="right", fontsize=6.5)
    if with_state:
        ax[2].set_ylim(0, top + 0.15)
    ax[2].set_ylabel("test NLL (K=25)")
    ax[2].set_title("Per team (bars: mean of 3 seeds)")
    ax[2].grid(axis="y", alpha=0.3)
    handles = [Line2D([], [], marker="o", color=COLOR[m], ls="", ms=4.5, label=LABEL[m]) for m in HIST]
    if with_state:
        handles.insert(0, Line2D([], [], marker="o", color=COLOR["state"], ls="", ms=4.5, label=LABEL["state"]))
    handles.append(Line2D([], [], marker="o", color="0.45", ls="", ms=4.5, label="dot: mean $\\pm$ sd of 3 seeds"))
    handles.append(Line2D([], [], marker="D", mfc="white", mec="0.45", ls="", ms=4.5, label="diamond: ensemble of 3 seeds"))
    fig.legend(handles=handles, loc="lower center", ncol=3 if with_state else 3, frameon=False, bbox_to_anchor=(0.5, -0.01), columnspacing=1.4, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight")
    fig.savefig(OUT + name + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


draw(False, "final_test_no_state")
draw(True, "final_test_with_state")
print("wrote %sfinal_test_no_state.pdf/.png and %sfinal_test_with_state.pdf/.png" % (OUT, OUT))