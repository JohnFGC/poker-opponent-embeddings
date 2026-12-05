"""collect_more.py - the 'more data' experiment: add matches for TRAINING teams only, in a separate folder ./exp_more/.

  python src/collect_more.py [--per_entry 8]    # run from the repo root (resumable; downloads are cached)

1. creates exp_more/ with src/ (copies of all scripts) and copies of the FROZEN files (splits_stageA.json, traindev.json,
   ev_2016.pt, test_set.pt) and verifies by checksum that the frozen files are identical
2. selects NEW files: not used before (compared by file name) and with BOTH entries on training teams, so no new match
   involves a validation or test team; --per_entry new matches per training entry and year (roughly doubles the data)
3. downloads (cache: cache_stageA/more_raw_<year>.pkl), parses, merges with the existing sequences
4. writes exp_more/cache_stageA/seqs_<years>.pkl and prints before/after statistics
The original repo folder is not modified except for the download caches. Validation and test sequences, the validation
tensor and the test tensor are untouched. Python 3.10 compatible.
"""
import argparse, collections, glob, hashlib, json, os, pickle, random, shutil
import numpy as np
import stage_a_loader as L

OUT = "exp_more"
FROZEN = ["splits_stageA.json", "traindev.json", "ev_2016.pt", "test_set.pt"]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def setup(out):
    """Create out/ with src/ (copies of the scripts) and the frozen files, and verify the frozen files by checksum."""
    src = os.path.dirname(os.path.abspath(__file__))              # folder with the scripts (src/)
    os.makedirs(os.path.join(out, "cache_stageA"), exist_ok=True)
    os.makedirs(os.path.join(out, "src"), exist_ok=True)
    for f in FROZEN:
        shutil.copy2(f, os.path.join(out, f))
        assert md5(f) == md5(os.path.join(out, f)), "frozen file changed: " + f
    n = 0
    for f in glob.glob(os.path.join(src, "*.py")) + glob.glob(os.path.join(src, "*.sh")):
        if os.path.basename(f) != "collect_more.py":
            shutil.copy2(f, os.path.join(out, "src"))
            n += 1
    print("copied %d scripts into %s/src and %d frozen files (checksums verified)" % (n, out, len(FROZEN)), flush=True)


def base_pkl():
    c = glob.glob("cache_stageA/seqs_*.pkl")
    assert c, "no cache_stageA/seqs_*.pkl in the repo root"
    return max(c, key=lambda p: (p.count("-"), os.path.getsize(p)))


def select_new(names, year, used, train_teams, per_entry, seed=2026):
    files = L.unique_raw_files(names, year)
    cand = []
    for fn in sorted(files):
        if fn in used:
            continue
        try:
            a, b = L.entries_from_filename(fn, year)
        except IndexError:
            continue
        if L.team(a) in train_teams and L.team(b) in train_teams:
            cand.append((fn, a, b))
    random.Random(seed * 1000 + year).shuffle(cand)
    cnt, chosen = collections.Counter(), []
    for strict in (True, False):
        for fn, a, b in cand:
            if fn in chosen:
                continue
            fits = [cnt[a] < per_entry, cnt[b] < per_entry]
            if all(fits) if strict else any(fits):
                chosen.append(fn)
                cnt[a] += 1
                cnt[b] += 1
    return [files[fn] for fn in chosen], cnt, len(cand)


def stats(seqs, train_teams, tag):
    tr = [s for s in seqs if s["team"] in train_teams]
    per_bot = collections.Counter(s["bot"] for s in tr)
    v = sorted(per_bot.values())
    print("%-7s training sequences %4d | training decisions %9d | matches per training bot: min %d, median %d, max %d" % (
        tag, len(tr), sum(len(s["R"]) for s in tr), v[0], v[len(v) // 2], v[-1]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_entry", type=int, default=8)
    a = ap.parse_args()
    setup(OUT)
    sp = json.load(open("splits_stageA.json"))
    train_teams = set(sp["train"])
    base = pickle.load(open(base_pkl(), "rb"))
    used = {os.path.basename(s["match"]) for s in base}
    stats(base, train_teams, "before")
    names = L.list_names()
    new = []
    for year in L.ALL_YEARS:
        paths, cnt, ncand = select_new(names, year, used, train_teams, a.per_entry)
        print("%d: %d eligible new files, selected %d (new matches per entry: min %s, max %s)" % (
            year, ncand, len(paths), min(cnt.values()) if cnt else 0, max(cnt.values()) if cnt else 0), flush=True)
        if not paths:
            continue
        data = L.fetch(paths, "cache_stageA/more_raw_%d.pkl" % year)
        for p, b in data.items():
            new += [s for s in L.parse_phhs(b.decode() if isinstance(b, bytes) else b, year, p) if s["team"] in train_teams]
    keys = {(os.path.basename(s["match"]), s["bot"]) for s in base}
    assert not any((os.path.basename(s["match"]), s["bot"]) in keys for s in new), "a new sequence duplicates an old one"
    merged = base + new
    assert all(s["team"] in train_teams for s in new)
    old_other = [s for s in base if s["team"] not in train_teams]
    now_other = [s for s in merged if s["team"] not in train_teams]
    assert len(now_other) == len(old_other) and all(x is y for x, y in zip(now_other, old_other)), "validation/test sequences changed"
    stats(merged, train_teams, "after")
    out_pkl = os.path.join(OUT, "cache_stageA", os.path.basename(base_pkl()))
    pickle.dump(merged, open(out_pkl, "wb"))
    print("added %d sequences; wrote %s" % (len(new), out_pkl))
    print("validation/test sequences unchanged: %d" % len(old_other))
    print("\nnext: cd %s   (run the scripts from there as `python src/run_s3.py ...`; the frozen validation and test files are identical copies)" % OUT)


if __name__ == "__main__":
    main()