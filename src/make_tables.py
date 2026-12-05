"""make_tables.py - turn final_results.json (old data) and exp_more/final_results.json (new data) into report tables.

  python src/make_tables.py [--old final_results.json] [--new exp_more/final_results.json] [--headline old|new]

Prints (1) LaTeX rows for the main test table of the headline data version, (2) an old-vs-new comparison table, (3) the
per-team test NLL table. All numbers at K=25. Run only after both --evaluate steps. Python 3.10 compatible."""
import argparse, json
import numpy as np

ORDER = ["state", "stats", "gru", "lstm", "tf"]
NAME = dict(state="State-only", stats="Hand-crafted stats", gru="GRU", lstm="LSTM", tf="Transformer")

def ms(v):
    return "%.3f $\\pm$ %.3f" % (np.mean(v), np.std(v, ddof=1))

ap = argparse.ArgumentParser()
ap.add_argument("--old", default="final_results.json")
ap.add_argument("--new", default="exp_more/final_results.json")
ap.add_argument("--headline", default="old")
a = ap.parse_args()
R = {"old": json.load(open(a.old)), "new": json.load(open(a.new))}
H = R[a.headline]
print("%% ---- main table (%s data); class-frequency NLL: val %.3f, test %.3f" % (a.headline, H["class_freq"]["val"], H["class_freq"]["test"]))
for m in ORDER:
    d = H["models"][m]
    print("%s & %s & %s & %.3f & %.3f \\\\" % (NAME[m], ms(d["val"]["nll"]["25"]), ms(d["test"]["nll"]["25"]), d["test"]["ens"]["25"], np.mean(d["test"]["acc"])))
print("\n%% ---- old vs new data: ensemble NLL at K=25 (validation, test); difference = old - new (positive: larger data better)")
dv, dt = [], []
for m in ORDER:
    o, n = R["old"]["models"][m], R["new"]["models"][m]
    vo, vn, to, tn = o["val"]["ens"]["25"], n["val"]["ens"]["25"], o["test"]["ens"]["25"], n["test"]["ens"]["25"]
    if m != "state":
        dv.append(vo - vn); dt.append(to - tn)
    print("%s & %.3f & %.3f & %+.3f & %.3f & %.3f & %+.3f \\\\" % (NAME[m], vo, vn, vo - vn, to, tn, to - tn))
print("%% mean difference over GRU, LSTM, Transformer, stats: validation %+.4f (rule: new data wins if > 0.01), test %+.4f" % (np.mean(dv), np.mean(dt)))
print("\n%% ---- per-team test NLL at K=25 (%s data, mean over seeds)" % a.headline)
teams = sorted(H["models"]["gru"]["test"]["team"])
print("% " + " & ".join(["model"] + teams))
for m in ORDER:
    print(" & ".join([NAME[m]] + ["%.3f" % H["models"][m]["test"]["team"][t] for t in teams]) + " \\\\")
