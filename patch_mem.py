import hashlib, sys
p = sys.argv[1] if len(sys.argv) > 1 else "pipeline.py"
r = open(p).read()
if "astype(np.uint8)" in r:
    print("already patched")
else:
    edits = [
        ('        s["A"], s["S"], s["H"] = A, S, np.concatenate([S, onehot(A, n_act)], axis=1)\n',
         '        s["A"], s["S"], s["H"] = A, S.astype(np.uint8), np.concatenate([S, onehot(A, n_act)], axis=1).astype(np.uint8)\n        s["R"] = None                                          # raw rows no longer needed: saves memory\n'),
        ('    return (torch.tensor(np.stack(hs)).to(dev), torch.tensor(np.stack(st)).to(dev),',
         '    return (torch.tensor(np.stack(hs)).to(dev).float(), torch.tensor(np.stack(st)).to(dev).float(),'),
    ]
    for o, n in edits:
        assert r.count(o) == 1, "pattern not found (count=%d): %s" % (r.count(o), o[:60])
        r = r.replace(o, n, 1)
    open(p, "w").write(r)
    print("patched")
print(hashlib.md5(open(p, "rb").read()).hexdigest(), sum(1 for _ in open(p)), "lines")
