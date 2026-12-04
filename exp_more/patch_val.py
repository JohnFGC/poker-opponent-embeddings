import hashlib
p = "run_final.py"
r = open(p).read()
if "def evaluate_val" in r:
    print("already patched")
else:
    func = '''def evaluate_val(out):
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
'''
    edits = [
        ("def main():\n", func),
        ('    ap.add_argument("--summary", action="store_true")\n', '    ap.add_argument("--summary", action="store_true")\n    ap.add_argument("--val_only", action="store_true", help="validation-only comparison; never loads the test set")\n'),
        ("    if a.summary:\n        return summary(out)\n", "    if a.summary:\n        return summary(out)\n    if a.val_only:\n        return evaluate_val(out)\n"),
    ]
    for o, n in edits:
        assert r.count(o) == 1, "pattern not found (count=%d): %s" % (r.count(o), o[:50])
        r = r.replace(o, n, 1)
    open(p, "w").write(r)
    print("patched")
print(hashlib.md5(open(p, "rb").read()).hexdigest(), sum(1 for _ in open(p)), "lines")
