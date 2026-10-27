"""One pass: re-parse the 218 sampled files (new columns), add the equity input, save
decisions_v2.parquet to S3, then run the aggregation-scale test. Resumable: per-file parse
results and per-street equity results are cached, so rerunning continues where it stopped.

    python -u build_v2.py > run_v2.log 2>&1
"""
import json
import time

import pandas as pd
from remotezip import RemoteZip

import agg_scale_test as ast
import equity
import phh_parse as pp

URL = "https://zenodo.org/records/17136841/files/poker-hand-histories.zip?download=1"
S3_OUT = "s3://cs230-poker-johngc/data/decisions_v2.parquet"
rz = RemoteZip(URL)


def bots_from_name(fn, year):
    parts = fn[:-5].split(".")
    if parts[0] == "2pn":
        parts = parts[1:]
    if len(parts) < 4:
        return None
    a, b = parts[:2]
    if year == 2017:                       # in-file names carry this suffix
        a, b = f"{a}_2pn_2017", f"{b}_2pn_2017"
    return (a, b)


def read_fn(p, tries=6):
    global rz
    for i in range(tries):
        try:
            return rz.read(p).decode()
        except Exception as e:
            print(f"retry {i + 1} after {type(e).__name__}", flush=True)
            time.sleep(5 * 2 ** i)
            try:
                rz = RemoteZip(URL)
            except Exception:
                pass
    raise RuntimeError(f"gave up on {p}")


members = {(int(k.split("|")[0]), k.split("|", 1)[1]): v
           for k, v in json.load(open("cache/members.json")).items()}
peeks = {k: bots_from_name(k[1], k[0]) for k in members}
chosen, counts = pp.sample_matches(peeks, n_per_bot=4, seed=0)
wanted = set(chosen)
items = [(y, fn, p) for (y, fn), p in members.items() if (y, pp.match_key(fn)) in wanted]
print(len(chosen), "matches,", len(items), "files (expect 109 / 218)", flush=True)

t = time.time()
df = pp.build_table(items, read_fn, "cache/parsed_v2", keep_hole=True)
print(df.shape, f"parsed in {time.time() - t:.0f}s", flush=True)

t = time.time()
df = equity.add_equity(df, cache_dir="cache/equity", log=lambda m: print(m, flush=True))
print(f"equity done in {time.time() - t:.0f}s; NaN share:", float(df.eq_win.isna().mean()),
      flush=True)

df.to_parquet(S3_OUT)
print("saved", S3_OUT, round(df.memory_usage(deep=True).sum() / 1e9, 2), "GB", flush=True)
print(df[["eq_win", "eq_tie"]].describe().round(3).to_string(), flush=True)
ast.run(df)
print("ALL DONE", flush=True)
