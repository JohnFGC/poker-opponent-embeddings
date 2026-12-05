import hashlib
p = "run_final.py"
r = open(p).read()
if "(11, 12, 13)" in r:
    print("already patched")
else:
    edits = [
        ("SEEDS = (0, 1, 2)", "SEEDS = (11, 12, 13)       # fresh seeds: seed 0 would replay the S3 run that was selected as best"),
        ('    if rr:\n        return [dict(trial',
         '    if rr:\n        keep = rr[:k] + ([q for q in rr if q["trial"] == 0] if not any(q["trial"] == 0 for q in rr[:k]) else [])  # default is always a candidate\n        return [dict(trial'),
        ('batch=r.get("batch", 128)) for r in rr[:k]]', 'batch=r.get("batch", 128)) for r in keep]'),
    ]
    for o, n in edits:
        assert r.count(o) == 1, "pattern not found (count=%d): %s" % (r.count(o), o[:50])
        r = r.replace(o, n, 1)
    open(p, "w").write(r)
    print("patched")
print(hashlib.md5(open(p, "rb").read()).hexdigest(), sum(1 for _ in open(p)), "lines")
