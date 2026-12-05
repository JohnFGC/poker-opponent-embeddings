"""Stage A loader: 2014 + 2016 + 2017 heads-up NL ACPC logs -> `seqs` in the milestone format.

Output: list of dicts {bot, team, year, match, R}; R = float32 (N x 5) per bot per file, preflop only,
columns [sb flag, raises so far, size faced (bb), action kind (0 f / 1 call / 2 raise), raise-to size (bb)].
Sequences with <= 200 decisions are dropped (same as the milestone).

Usage (repo root, plain shell):
  python src/stage_a_loader.py listing [years]   # unique files / entries / sample paths per year
  python src/stage_a_loader.py inspect [years]   # hand fields / first actions per year
  python src/stage_a_loader.py search [--n 300]   # rank test-team seeds (after build --stage B)
  python src/stage_a_loader.py build [--stage B] [--seed N] [--freeze]   # --stage B = all years; freeze only with --freeze
  python src/stage_a_loader.py check     # regression: new parser vs the old 2016 `seqs` pickle (see check_against_old)
"""
import collections, json, os, pickle, random, re, sys, time
import numpy as np
try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib

ZIP_URL = "https://zenodo.org/records/17136841/files/poker-hand-histories.zip"
YEARS = (2014, 2016, 2017)                      # "Stage A"
ALL_YEARS = (2009, 2010, 2011, 2012, 2013, 2014, 2016, 2017)   # "Stage B" = full pool
CACHE = "cache_stageA"
VAL_TEAMS = ("hitcz", "hugh", "nyx")          # the milestone's validation teams (kept as a subset)
FAMILIES = ("hyperborean", "tartanian", "sartre")   # HyperboreanNL-BR/Eqm, Tartanian3RM, SartreNL/SartreNLExp ...
TEAM_ALIAS = {"little": "littlerock"}                # little_rock (2012) vs LittleRock (2013/14)
DROP_TEAMS = {"hitsz"}                         # unconfirmed whether same team as hitcz -> excluded everywhere
SPLIT_PATH = "splits_stageA.json"


# ---------------------------------------------------------------- names / teams
def team(name):
    """Map a bot / entry name to its research-group key, e.g. 'Hyperborean-2011-2p-nolimit-iro' -> 'hyperborean'."""
    n = name.lower()
    n = re.sub(r"-?\d{4}-2p-nolimit", "", n)           # 2011/2012: Hyperborean-2011-2p-nolimit-iro
    n = re.sub(r"-(iro|tbr)$", r"_\1", n)
    n = re.sub(r"(_2pn|_iro|_tbr|_\d{4})", "", n)
    n = re.sub(r"\d+$", "", n)
    n = re.sub(r"\d+$", "", n.split("_")[0])             # lucky7_12 -> lucky7 -> lucky
    for f in FAMILIES:
        if n.startswith(f):
            n = f
    return TEAM_ALIAS.get(n, n)


SUFFIX = re.compile(r"_2pn_\d{4}$")


def bot_name(raw, year):
    """Bot identifier = year and entry name, with the '_2pn_YYYY' suffix removed."""
    return f"{year}:{SUFFIX.sub('', raw)}"                  # bot = (year, name)


def entries_from_filename(fn, year):
    """Pattern-based (not year-based) so unseen years still work:
       2pn.A.B.<i>.<j>.phhs (2013/14) | A-B.<id>.dealer.phhs (2010) | YYYY-2p-nolimit.A.B.run-i.perm-j.phhs (2011/12)
       | nolimitHU.A.B.matchNfwd.phhs (2009) | A.B.<i>.<j>.phhs (2016/17)."""
    parts = os.path.basename(fn)[:-5].split(".")
    if parts[0] == "2pn" or re.fullmatch(r"\d{4}-2p-nolimit", parts[0]) or parts[0].lower() == "nolimithu":
        pair = (parts[1], parts[2])                      # 2013/2014, 2011/2012, 2009 (names may contain hyphens)
    elif "-" in parts[0]:
        pair = tuple(parts[0].split("-"))
    else:
        pair = (parts[0], parts[1])
    if len(pair) != 2 or not all(pair):
        raise IndexError(fn)
    return pair


# ---------------------------------------------------------------- parsing
def hand_rows(h):
    """Preflop decisions of both seats. Returns ({0: rows, 1: rows}) indexed by players[] position."""
    bb = float(max(h["blinds_or_straddles"]))
    rows = {0: [], 1: []}
    raises, faced, first = 0, 1.0, None        # faced = current bet level in bb (ASSUMPTION, see check)
    for a in h["actions"]:
        t = a.split()
        if t[0] == "d":
            if t[1] == "db":                    # board dealt -> preflop over
                break
            continue
        p = int(t[0][1:]) - 1                   # p1 -> players[0]
        if first is None:
            first = p                           # first actor preflop = small blind
        k = t[1]
        if k == "f":
            kind, size = 0, 0.0
        elif k == "cc":
            kind, size = 1, 0.0
        elif k == "cbr":
            kind, size = 2, float(t[2]) / bb
        else:
            continue
        rows[p].append([1.0 if p == first else 0.0, raises, faced, kind, size])
        if kind == 2:
            raises += 1
            faced = size
    return rows


def parse_phhs(text, year, match, min_len=201):
    """Parse one PHHS file (TOML, about 3000 hands) into per-bot preflop sequences; sequences with <= 200 decisions are dropped."""
    doc = tomllib.loads(text)
    acc = collections.defaultdict(list)
    for h in doc.values():
        if not isinstance(h, dict) or "actions" not in h:
            continue
        r = hand_rows(h)
        for p in (0, 1):
            acc[h["players"][p]] += r[p]
    out = []
    for raw, rows in acc.items():
        if team(raw) in DROP_TEAMS or len(rows) < min_len:
            continue
        out.append(dict(bot=bot_name(raw, year), team=team(raw), year=year, match=match,
                        R=np.asarray(rows, dtype=np.float32)))
    return out


# ---------------------------------------------------------------- listing / selection / download
def is_raw_2pn(p, year):
    """True for raw (not 'processed') heads-up no-limit .phhs files of the given year."""
    q = p.lower()
    return (f"/competitions/{year}/logs/" in q and "processed" not in q
            and (re.search(r"2p_?n", q) is not None or os.path.basename(q).startswith("nolimithu."))
            and q.endswith(".phhs"))      # 2pn / 2p_nolimit / 2pnolimit / 2009 nolimitHU


def list_names(cache=CACHE):
    """List the .phhs members of the Zenodo zip (cached in cache_stageA/names.json)."""
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, "names.json")
    if os.path.exists(f):
        return json.load(open(f))
    from remotezip import RemoteZip
    with RemoteZip(ZIP_URL) as rz:
        names = [n for n in rz.namelist() if n.lower().endswith(".phhs")]
    json.dump(names, open(f, "w"))
    return names


def unique_raw_files(names, year):
    """{file name: zip path} with one path per file name (folders duplicate each other)."""
    d = {}
    for p in sorted(n for n in names if is_raw_2pn(n, year)):
        d.setdefault(os.path.basename(p), p)    # folders duplicate each other -> one path per filename
    return d


def select_files(files, year, per_entry=8, seed=0):
    """Pick about `per_entry` files per entry (seeded) and skip the dropped team; returns zip paths and per-entry counts."""
    rng = random.Random(seed * 1000 + year)
    names = sorted(files)
    rng.shuffle(names)
    cnt, chosen = collections.Counter(), []
    for strict in (True, False):
        for fn in names:
            if fn in chosen:
                continue
            try:
                ents = entries_from_filename(fn, year)
            except IndexError:
                continue
            live = [e for e in ents if team(e) not in DROP_TEAMS]
            if not live:
                continue
            fits = [cnt[e] < per_entry for e in live]
            if all(fits) if strict else any(fits):
                chosen.append(fn)
                for e in live:
                    cnt[e] += 1
    return [files[fn] for fn in chosen], cnt


def fetch(paths, pkl, tries=6):
    """Download the given zip members (with retries) into a pickle cache and return {path: bytes}."""
    cache = pickle.load(open(pkl, "rb")) if os.path.exists(pkl) else {}
    missing = [p for p in paths if p not in cache]
    if missing:
        from remotezip import RemoteZip
        rz = RemoteZip(ZIP_URL)
        for i, p in enumerate(missing):
            for t in range(tries):
                try:
                    cache[p] = rz.read(p)
                    break
                except Exception as e:
                    if t == tries - 1:
                        raise
                    time.sleep(2 ** t)
                    rz = RemoteZip(ZIP_URL)
            if i % 10 == 9:
                pickle.dump(cache, open(pkl, "wb"))
                print(f"  fetched {i + 1}/{len(missing)}", flush=True)
        pickle.dump(cache, open(pkl, "wb"))
    return {p: cache[p] for p in paths}


def load_year(year, names, per_entry=8, raw2016="raw2016.pkl", cache=CACHE):
    """Parse the selected matches of one year (2016 reuses the milestone file raw2016.pkl)."""
    if year == 2016 and os.path.exists(raw2016):          # reuse the milestone files unchanged
        data = pickle.load(open(raw2016, "rb"))
    else:
        files = unique_raw_files(names, year)
        if not files:
            print(f"WARNING {year}: no files matched, skipping")
            return []
        paths, cnt = select_files(files, year, per_entry)
        print(f"{year}: {len(files)} unique files, selected {len(paths)}; per-entry counts:",
              dict(sorted(cnt.items())))
        data = fetch(paths, os.path.join(cache, f"raw{year}.pkl"))
    seqs = []
    for p, b in data.items():
        text = b.decode() if isinstance(b, bytes) else b
        seqs += parse_phhs(text, year, p)
    return seqs


def load_all(years=YEARS, **kw):
    """Parse all requested years into one list of sequences (2016 first)."""
    names = list_names()
    seqs = []
    for y in years:                                        # 2016 listed in `years` order; keep 2016 first for stable order
        seqs += load_year(y, names, **kw)
    seqs.sort(key=lambda s: s["year"] != 2016)             # stable: 2016 first, original order kept
    return seqs


# ---------------------------------------------------------------- split
def propose_split(teams, val_teams, n_test, seed):
    """Whole-team split: fixed validation teams, `n_test` random test teams (seeded), the rest train."""
    elig = [t for t in sorted(teams) if t not in val_teams]
    test = sorted(random.Random(seed).sample(elig, n_test))
    return dict(val=sorted(val_teams), test=test, train=[t for t in elig if t not in test], test_seed=seed)


def make_split(seqs, val_teams=VAL_TEAMS, n_test=None, test_seed=2, path=SPLIT_PATH, freeze=False):
    """Whole-team split. A frozen JSON is always honoured; otherwise a proposal is returned and
    written to disk only if freeze=True (inspect rates with report_rates() / search_splits() first)."""
    if os.path.exists(path):
        return json.load(open(path))
    teams = sorted({s["team"] for s in seqs})
    assert set(val_teams) <= set(teams), f"missing val teams: {set(val_teams) - set(teams)}"
    n_test = n_test or max(3, round(0.2 * len(teams)))
    sp = propose_split(teams, val_teams, n_test, test_seed)
    if freeze:
        json.dump(sp, open(path, "w"), indent=1)
    return sp


def rates(ss):
    """fold / limp (SB call, no raise yet) / raise (non all-in) / all-in rates over decisions."""
    R = np.concatenate([s["R"] for s in ss])
    kind, allin = R[:, 3], (R[:, 3] == 2) & (R[:, 4] >= 200)
    limp = (R[:, 0] == 1) & (R[:, 1] == 0) & (kind == 1)
    sb0 = (R[:, 0] == 1) & (R[:, 1] == 0)
    return dict(n=len(R), fold=(kind == 0).mean(), limp=limp.sum() / max(sb0.sum(), 1),
                raise_=((kind == 2) & ~allin).mean(), allin=allin.mean())


EXTREME = ("lucifer", "simplerule", "pppimc")
BIG = ("hyperborean", "tartanian", "sartre", "slumbot", "rembrant")      # multi-year families


def team_stats(seqs):
    """Per-team decision counts and action counts, used to score candidate splits."""
    st = collections.defaultdict(lambda: np.zeros(6))
    for s in seqs:
        R = s["R"]
        kind = R[:, 3]
        allin = (kind == 2) & (R[:, 4] >= 200)
        sb0 = (R[:, 0] == 1) & (R[:, 1] == 0)
        st[s["team"]] += [len(R), (kind == 0).sum(), sb0.sum(), (sb0 & (kind == 1)).sum(),
                          ((kind == 2) & ~allin).sum(), allin.sum()]
    return st


def search_splits(seqs, n_seeds=300, top=10, val_teams=VAL_TEAMS):
    """Score test-team draws: test share near 20%, no team dominating test, few multi-year families in test,
    extreme bots spread over splits, train/test action rates not wildly different."""
    st = team_stats(seqs)
    teams = sorted(st)
    n_test = max(3, round(0.2 * len(teams)))
    tot = sum(st[t][0] for t in teams)
    rt = lambda a: (a[1] / a[0], a[3] / max(a[2], 1), a[4] / a[0], a[5] / a[0])
    rows = []
    for seed in range(n_seeds):
        sp = propose_split(teams, val_teams, n_test, seed)
        role = {t: r for r in ("train", "val", "test") for t in sp[r]}
        agg = {r: sum((st[t] for t in sp[r]), np.zeros(6)) for r in ("train", "val", "test")}
        rtr, rte = rt(agg["train"]), rt(agg["test"])
        share = agg["test"][0] / tot
        mx = max(st[t][0] for t in sp["test"]) / agg["test"][0]
        ext = [role.get(t) for t in EXTREME if t in st]
        ext_ok = len(set(ext)) > 1 and "train" in ext
        big = sum(t in sp["test"] for t in BIG)
        gap = sum(abs(rtr[i] - rte[i]) for i in range(3))
        score = (abs(share - 0.20) * 10 + max(0.0, mx - 0.30) * 5 + gap * 3 + max(0, big - 2)
                 + (0 if ext_ok else 100))
        rows.append((score, seed, share, mx, big, rtr, rte, [role.get(t) for t in EXTREME], sp["test"]))
    rows.sort(key=lambda r: r[0])
    print("seed  score test%  maxteam%  big  | train fold/limp/raise | test fold/limp/raise | extremes(lucifer,simplerule,pppimc)")
    for sc, seed, share, mx, big, a, b, ext, test in rows[:top]:
        print(f"{seed:4d} {sc:6.2f} {share*100:5.1f} {mx*100:8.1f} {big:4d}  | "
              f"{a[0]:.2f}/{a[1]:.2f}/{a[2]:.2f}      | {b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f}     | {ext}")
        print("      test:", ",".join(test))


def report_rates(seqs, sp, extreme=("lucifer", "simplerule", "pppimc")):
    """Per-split rates plus where the extreme teams land. Redraw test_seed if they all share one split."""
    role = {t: r for r in ("train", "val", "test") for t in sp[r]}
    print(f"{'split':8s}{'n':>9s}{'fold':>7s}{'limp':>7s}{'raise':>7s}{'allin':>7s}")
    for r in ("train", "val", "test"):
        x = rates([s for s in seqs if role.get(s["team"]) == r])
        print(f"{r:8s}{x['n']:9d}{x['fold']:7.3f}{x['limp']:7.3f}{x['raise_']:7.3f}{x['allin']:7.3f}")
    print("extreme teams ->", {t: role.get(t, "absent") for t in extreme})


def apply_split(seqs, sp):
    """Return (train, val, test) sequence lists for a split dict."""
    g = lambda ts: [s for s in seqs if s["team"] in set(ts)]
    return g(sp["train"]), g(sp["val"]), g(sp["test"])


def report(seqs, sp=None):
    """Print a per-team table (role, years, bots, sequences, decisions)."""
    role = {}
    if sp:
        role = {t: r for r in ("train", "val", "test") for t in sp[r]}
    by = collections.defaultdict(list)
    for s in seqs:
        by[s["team"]].append(s)
    print(f"{'team':16s}{'role':7s}{'years':16s}{'bots':>5s}{'seqs':>6s}{'decisions':>11s}")
    for t in sorted(by):
        ss = by[t]
        print(f"{t:16s}{role.get(t, '-'):7s}{','.join(map(str, sorted({s['year'] for s in ss}))):16s}"
              f"{len({s['bot'] for s in ss}):5d}{len(ss):6d}{sum(len(s['R']) for s in ss):11d}")
    print(f"TOTAL teams={len(by)} bots={len({s['bot'] for s in seqs})} seqs={len(seqs)}")


# ---------------------------------------------------------------- verification helpers
def check_against_old(new_seqs, old_seqs):
    """Compare new parser with milestone `seqs` (same files). Matches on (match path, normalised bot)."""
    norm = lambda b: SUFFIX.sub("", b.split(":")[-1]).lower()
    new = {(s["match"], norm(s["bot"])): s["R"] for s in new_seqs}
    bad = 0
    for o in old_seqs:
        r = new.get((o["match"], norm(o["bot"])))
        if r is None or r.shape != o["R"].shape or not np.allclose(r, o["R"]):
            bad += 1
            if bad <= 3:
                print("MISMATCH", o["bot"], o["match"], None if r is None else (r.shape, o["R"].shape))
                if r is not None and r.shape == o["R"].shape:
                    i = int(np.argmax(~np.isclose(r, o["R"]).all(1)))
                    print("  first differing row new/old:", r[i], o["R"][i])
    print(f"{len(old_seqs) - bad}/{len(old_seqs)} sequences identical")
    return bad == 0


def listing(years=ALL_YEARS, show=3):
    """Per year: unique raw 2pn files, parsed entries, sample paths (verifies filename conventions)."""
    names = list_names()
    for y in years:
        files = unique_raw_files(names, y)
        ents, bad = collections.Counter(), []
        for fn in files:
            try:
                for e in entries_from_filename(fn, y):
                    ents[e] += 1
            except IndexError:
                bad.append(fn)
        print(f"{y}: {len(files)} unique raw files, {len(ents)} entries, {len(bad)} unparsed names")
        if not files:                                   # show what IS there so the filter can be fixed
            d = collections.Counter(os.path.dirname(n) for n in names if f"/competitions/{y}/" in n)
            print(f"    no match; .phhs folders under {y}: {len(d)}")
            for k, v in sorted(d.items())[:12]:
                ex = next(os.path.basename(n) for n in names if os.path.dirname(n) == k)
                print(f"     {v:6d}  {k}   e.g. {ex}")
        for fn in sorted(files)[:show]:
            print("    ", files[fn])
        print("    entries:", dict(sorted(ents.items())))
        if bad:
            print("    unparsed e.g.:", bad[:3])


def inspect(years=YEARS, n=2):
    """Print the hand fields and first actions of a few raw files per year (format check)."""
    names = list_names()
    T = tomllib
    for y in years:
        files = unique_raw_files(names, y)
        paths, _ = select_files(files, y, per_entry=1)
        data = fetch(paths[:n], os.path.join(CACHE, f"inspect{y}.pkl"))
        for p, b in data.items():
            doc = T.loads(b.decode())
            h = next(iter(doc.values()))
            print(y, os.path.basename(p), "hands:", len(doc))
            print("  keys:", sorted(h))
            print("  blinds", h.get("blinds_or_straddles"), "stacks", h.get("starting_stacks"),
                  "players", h.get("players"))
            print("  actions[:8]:", h["actions"][:8])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    yrs = tuple(int(a) for a in sys.argv[2:] if a.isdigit()) or None
    if cmd == "inspect":
        inspect(yrs or ALL_YEARS)
    elif cmd == "listing":
        listing(yrs or ALL_YEARS)
    elif cmd == "build":
        seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 2
        years = ALL_YEARS if "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "B" else (yrs or YEARS)
        pk = os.path.join(CACHE, "seqs_" + "-".join(map(str, years)) + ".pkl")
        if os.path.exists(pk) and "--reparse" not in sys.argv:
            seqs = pickle.load(open(pk, "rb"))               # parsed once, reused across seed redraws
        else:
            seqs = load_all(years=years)
            pickle.dump(seqs, open(pk, "wb"))
        report(seqs)                       # read the team list BEFORE trusting the split
        sp = make_split(seqs, test_seed=seed, freeze="--freeze" in sys.argv)
        print("split:", {k: sp[k] for k in ("train", "val", "test")})
        report(seqs, sp)
        report_rates(seqs, sp)
        if not os.path.exists(SPLIT_PATH):
            print("NOT FROZEN: rerun with --seed N to redraw, or add --freeze to write", SPLIT_PATH)
    elif cmd == "search":
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 300
        pk = os.path.join(CACHE, "seqs_" + "-".join(map(str, ALL_YEARS)) + ".pkl")
        search_splits(pickle.load(open(pk, "rb")), n_seeds=n)
    elif cmd == "check":
        old = pickle.load(open(sys.argv[2], "rb"))            # pickle of the milestone `seqs`
        check_against_old([s for s in load_all(years=(2016,))], old)