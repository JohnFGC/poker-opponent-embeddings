import hashlib
p = "run_s1.py"
r = open(p).read()
if "def load_train" in r:
    print("already the new version")
else:
    edits = [
        ("def sizes_for(n_all, n_sizes=5, lo=4):", "def sizes_for(n_all, n_sizes=7, lo=4):"),
        ('''    for draw in (0, 1):
        for n in sizes:
            for a in ARCHS:
                if a == "tf" and draw == 1:
                    continue
                T.append(dict(cond="nest", n=n, draw=draw, arch=a, steps=steps))''',
         '''    for draw in (0, 1, 2):
        for n in sizes:
            for a in ARCHS:
                T.append(dict(cond="nest", n=n, draw=draw, arch=a, steps=steps))'''),
        ("n distinct bots, log-spaced;\n           2 independent permutations (draw 0, 1; the seed is also the model seed); Transformer on draw 0 only",
         "n distinct bots, 7 log-spaced sizes;\n           3 independent permutations (draw 0, 1, 2; the seed is also the model seed); all 5 models on every draw"),
        ("import argparse, glob, json, os, time, traceback", "import argparse, glob, json, os, pickle, time, traceback"),
        ("def sizes_for(", '''def load_train():
    """Training-team sequences only (workers never touch val/test sequences): about 25% less memory."""
    seqs = pickle.load(open(P.find_seqs_pkl(), "rb"))
    keep = set(json.load(open(P.SPLIT_JSON))["train"])
    seqs = [s for s in seqs if s["team"] in keep]
    assert P.build(seqs) == P.N_ACT
    bot_id = {b: i for i, b in enumerate(sorted({s["bot"] for s in seqs}))}
    for s in seqs:
        s["bid"] = bot_id[s["bot"]]
    return dict(train=seqs)


def sizes_for('''),
        ("    pool = P.load_data()\n", "    pool = P.load_data() if (a.prepare or a.smoke) else load_train()\n"),
    ]
    for o, n in edits:
        assert r.count(o) == 1, "pattern not found (count=%d): %s" % (r.count(o), o[:50])
        r = r.replace(o, n, 1)
    open(p, "w").write(r)
    print("patched")
print(hashlib.md5(open(p, "rb").read()).hexdigest(), sum(1 for _ in open(p)), "lines")
