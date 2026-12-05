"""verify_tables.py - check the numbers typed into the report's LaTeX tables against the result files.

  python src/verify_tables.py [report/main.tex]   # run from the repo root

Sources: final_results.json (original data), exp_more/final_results.json (doubled data), s1_table.csv, s2b_table.csv,
splits_stageA.json + traindev.json + cache_stageA/seqs_*.pkl (split table). For each table it prints OK or MISMATCH per
cell (tolerance: one unit in the last printed digit) and ends with a block of the headline numbers quoted in the text,
recomputed from the same files, so they can be compared by eye. Python 3.10 compatible."""
import csv, glob, json, os, pickle, re, sys
import numpy as np

TEX = sys.argv[1] if len(sys.argv) > 1 else "report/main.tex"


def find(name):
    """Result files live in the repo root while the experiments run and in results/ or tables/ in the organized repository."""
    for d in ("", "results/", "tables/"):
        if os.path.exists(d + name):
            return d + name
    return name
ORDER = ["state", "stats", "gru", "lstm", "tf"]
bad = 0


def table_rows(tex, label):
    """Rows (list of cell strings) of the table with this label, header row excluded."""
    j = tex.index("\\label{tab:%s}" % label)
    i = tex.rfind("\\begin{table}", 0, j)
    body = tex[i:j]
    body = body[body.index("\\midrule") + len("\\midrule"):body.index("\\bottomrule")]
    rows = [r.strip() for r in body.split("\\\\") if r.strip()]
    return [[c.strip() for c in r.split("&")] for r in rows]


def nums(cell):
    """Numbers in a table cell, e.g. '0.916 $\\pm$ 0.012' -> [0.916, 0.012]; '$-$0.017' -> [-0.017]; '$7.1\\cdot10^{-3}$' -> [0.0071]."""
    c = cell.replace("{,}", "").replace("$\\pm$", " ").replace("$-$", "-").replace("\\scriptsize", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*\\cdot\s*10\^\{(-?\d+)\}", c)
    if m:
        return [float(m.group(1)) * 10 ** int(m.group(2))]
    m = re.search(r"10\^\{(-?\d+)\}", c)
    if m:
        return [10.0 ** int(m.group(1))]
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", c)]


def check(tag, typed, expected, tol=0.0006, rel=False):
    global bad
    ok = (abs(typed - expected) <= tol * abs(expected)) if rel else abs(typed - expected) <= tol
    if not ok:
        bad += 1
        print("  MISMATCH %-34s typed %-10g expected %g" % (tag, typed, expected))
    return ok


def run(name, fn):
    global bad
    before = bad
    try:
        n = fn()
        print("%-22s %s (%d numbers checked)" % (name, "OK" if bad == before else "%d MISMATCH(ES)" % (bad - before), n))
    except FileNotFoundError as e:
        print("%-22s SKIPPED (missing file: %s)" % (name, e.filename))
    except Exception as e:  # keep going so one broken table does not hide the others
        bad += 1
        print("%-22s ERROR: %r" % (name, e))


tex = open(TEX).read()
R = json.load(open(find("final_results.json"))) if os.path.exists(find("final_results.json")) else None
RN = json.load(open("exp_more/final_results.json")) if os.path.exists("exp_more/final_results.json") else None


def ms(v):
    return float(np.mean(v)), float(np.std(v, ddof=1))


def t_final():
    n = 0
    rows = table_rows(tex, "final")
    for k, v in zip(("val", "test"), nums(rows[0][1]) + nums(rows[0][2])):
        n += check("class-freq " + k, v, R["class_freq"][k])
    for row, m in zip(rows[1:], ORDER):
        d = R["models"][m]
        exp = [*ms(d["val"]["nll"]["25"]), *ms(d["test"]["nll"]["25"]), d["test"]["ens"]["25"], float(np.mean(d["test"]["acc"]))]
        got = nums(row[1]) + nums(row[2]) + nums(row[3]) + nums(row[4])
        for lab, g, e in zip(("val", "val sd", "test", "test sd", "ens", "acc"), got, exp):
            n += check("%s %s" % (m, lab), g, e)
    return n


def t_team():
    n = 0
    for row, m in zip(table_rows(tex, "team"), ORDER):
        teams = sorted(R["models"][m]["test"]["team"])
        for t, c in zip(teams, row[1:]):
            n += check("%s %s" % (m, t), nums(c)[0], R["models"][m]["test"]["team"][t])
    return n


def t_hp():
    n = 0
    for row, m in zip(table_rows(tex, "hp"), ORDER):
        d = R["models"][m]
        if m in ("gru", "lstm", "tf"):
            n += check(m + " hidden", nums(row[1])[0], d["hid"])
        n += check(m + " lr", nums(row[2])[0], d["lr"], 0.06, rel=True)
        got_wd = nums(row[3])[0]
        n += check(m + " wd", got_wd, d["wd"], 0.06, rel=True) if d["wd"] else check(m + " wd", got_wd, 0.0)
        n += check(m + " dropout", nums(row[4])[0], d["drop"], 0.006)
        n += check(m + " batch", nums(row[5])[0], d["batch"])
    return n


def t_more():
    n = 0
    for row, m in zip(table_rows(tex, "more"), ORDER):
        o, w = R["models"][m], RN["models"][m]
        vo, vn, to, tn = o["val"]["ens"]["25"], w["val"]["ens"]["25"], o["test"]["ens"]["25"], w["test"]["ens"]["25"]
        exp = [vo, vn, vo - vn, to, tn, to - tn]
        for lab, c, e in zip(("val old", "val new", "val diff", "test old", "test new", "test diff"), row[1:], exp):
            n += check("%s %s" % (m, lab), nums(c)[0], e, 0.0011 if "diff" in lab else 0.0006)
    return n


def t_scale():
    n = 0
    rows = {(r["arch"], int(r["n_bots"])): r for r in csv.DictReader(open(find("s1_table.csv")))}
    for row, m in zip(table_rows(tex, "scale"), ORDER):
        for nb, c in zip((4, 10, 24, 57), row[1:]):
            r = rows[(m, nb)]
            got = nums(c)
            n += check("%s %d bots mean" % (m, nb), got[0], float(r["val_mean"]))
            n += check("%s %d bots sd" % (m, nb), got[1], float(r["val_std"]))
    return n


def t_size():
    n = 0
    rows = {(r["arch"], int(r["hid"])): r for r in csv.DictReader(open(find("s2b_table.csv")))}
    for row, m in zip(table_rows(tex, "size"), ("gru", "lstm", "tf")):
        for h, c in zip((4, 8, 12, 16, 24, 64), row[1:]):
            n += check("%s hidden %d" % (m, h), nums(c)[0], float(rows[(m, h)]["val_mean"]))
    return n


def t_splits():
    n = 0
    sp = json.load(open("splits_stageA.json"))
    pks = glob.glob("cache_stageA/seqs_*.pkl")
    if not pks:
        raise FileNotFoundError(2, "missing", "cache_stageA/seqs_*.pkl")
    pk = max(pks, key=lambda p: (p.count("-"), os.path.getsize(p)))
    seqs = pickle.load(open(pk, "rb"))
    held = set(json.load(open("traindev.json"))) if os.path.exists("traindev.json") else set()
    for row, role in zip(table_rows(tex, "splits"), ("train", "val", "test")):
        ss = [s for s in seqs if s["team"] in set(sp[role])]
        exp = [len({s["team"] for s in ss}), len({s["bot"] for s in ss}), len(ss), sum(len(s["R"]) for s in ss)]
        for lab, c, e in zip(("teams", "bots", "sequences", "decisions"), row[1:], exp):
            n += check("%s %s" % (role, lab), nums(c)[0], e, 0.0)
    if held:
        td = sum(1 for s in seqs if s["team"] in set(sp["train"]) and s["match"] in held)
        m = re.search(r"(\d+) \(one match per bot\) form the train-dev set", tex)
        n += check("train-dev sequences (caption)", float(m.group(1)), td, 0.0) if m else 0
    return n


for name, fn, need in (("final results", t_final, R), ("per-team", t_team, R), ("hyperparameters", t_hp, R),
                       ("more matches", t_more, R and RN), ("data scale", t_scale, True), ("model size", t_size, True),
                       ("splits", t_splits, True)):
    if need is None:
        print("%-22s SKIPPED (final_results.json files not found; run from the repo root)" % name)
    else:
        run(name, fn)

if R:
    print("\n---- headline numbers quoted in the text, recomputed (compare by eye)")
    hist = ["stats", "gru", "lstm", "tf"]
    tn = {m: ms(R["models"][m]["test"]["nll"]["25"])[0] for m in ORDER}
    acc = {m: float(np.mean(R["models"][m]["test"]["acc"])) for m in ORDER}
    print("state-only test NLL %.3f, accuracy %.1f%%" % (tn["state"], 100 * acc["state"]))
    print("history models test NLL %.3f-%.3f, accuracy %.1f-%.1f%%" % (min(tn[m] for m in hist), max(tn[m] for m in hist),
                                                                       100 * min(acc[m] for m in hist), 100 * max(acc[m] for m in hist)))
    print("ensemble gain (seed mean - ensemble): " + ", ".join("%s %.4f" % (m, tn[m] - R["models"][m]["test"]["ens"]["25"]) for m in hist))
    print("val -> test change: " + ", ".join("%s %+.4f" % (m, tn[m] - ms(R["models"][m]["val"]["nll"]["25"])[0]) for m in hist))
    nll_k = R["models"]["gru"]["test"]["nll"]
    print("GRU test NLL by K=5,10,25,50: " + ", ".join("%.3f" % np.mean(nll_k[k]) if k in nll_k else "n/a" for k in ("5", "10", "25", "50")))
    T = sorted(R["models"]["gru"]["test"]["team"])
    team = {m: np.array([R["models"][m]["test"]["team"][t] for t in T]) for m in ORDER}
    for m in ("gru", "lstm", "tf"):
        d = team[m] - team["stats"]
        print("%s - stats per team: mean %+.4f, s.e. %.4f, better on %d of 8" % (m, d.mean(), d.std(ddof=1) / np.sqrt(8), (d < 0).sum()))
    six = [i for i, t in enumerate(T) if t not in ("liacc", "simplerule")]
    print("six easier teams, macro mean: GRU %.3f vs state-only %.3f" % (team["gru"][six].mean(), team["state"][six].mean()))
    gain = team["state"] - np.mean([team[m] for m in hist], axis=0)
    print("state-only minus mean(history models) per team: " + ", ".join("%s %.2f" % (t, g) for t, g in zip(T, gain)))
    if RN:
        d = [R["models"][m]["val"]["ens"]["25"] - RN["models"][m]["val"]["ens"]["25"] for m in hist]
        e = [R["models"][m]["test"]["ens"]["25"] - RN["models"][m]["test"]["ens"]["25"] for m in hist]
        print("more matches, mean (old - new): validation %+.4f, test %+.4f" % (np.mean(d), np.mean(e)))
print("\n%s" % ("ALL CHECKED NUMBERS MATCH" if bad == 0 else "%d PROBLEM(S) FOUND - fix main.tex (or the source) before submitting" % bad))