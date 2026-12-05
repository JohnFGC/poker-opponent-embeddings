"""compare_s3_data.py - paired old-vs-new data comparison from the two S3 searches (validation only, no test set).

  python src/compare_s3_data.py ../s3_table.csv s3_table.csv        # from exp_more/ (old = repo root, new = exp_more)

Both searches used the same 17 hyperparameter points per model (the design is deterministic), so trial k of the old data
and trial k of the new data share every hyperparameter. For each model and overall, prints the mean of (old - new) NLL
over the paired trials (positive = the larger data is better), its standard error and a t value, for the best-checkpoint
validation NLL and for the end-of-training value (mean of the last 3 evaluations). One seed per trial, so single pairs
are noisy; the average over many pairs is not. Python 3.10 compatible."""
import csv, sys
import numpy as np

def load(p):
    return {(r["arch"], int(r["trial"])): (float(r["val"]), float(r["val_last3"])) for r in csv.DictReader(open(p))}

old, new = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(old) & set(new))
print("%d paired trials (%d old, %d new)" % (len(keys), len(old), len(new)))
for col, name in ((0, "best-checkpoint val"), (1, "end-of-training val (last 3)")):
    print("\n%s: mean of (old - new); positive = new (larger) data is better" % name)
    for a in ["gru", "lstm", "tf", "stats", "ALL"]:
        d = np.array([old[k][col] - new[k][col] for k in keys if a == "ALL" or k[0] == a])
        se = d.std(ddof=1) / np.sqrt(len(d))
        print("  %-6s n=%2d  mean %+.4f  se %.4f  t %+.1f   (new better in %d of %d pairs)" % (a, len(d), d.mean(), se, d.mean() / se, int((d > 0).sum()), len(d)))
