# Part C: error analysis. Breaks the test-set RMSLE down by trip length, hour of day,
# day type and month (and by pickup borough once Part B's features include it),
# comparing two configurations from the ablation run.
#
# Usage: python partC_errors.py chrono clean full
#        (split, the "before" configuration, the "after" configuration)
#
# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jason Kaminski.

import os
import sys

import numpy as np
import pandas as pd

RESULTS = "results"
BUCKETS = [0, 300, 600, 1200, 2400, 3600, np.inf]
BUCKET_LABELS = ["under 5 min", "5-10 min", "10-20 min", "20-40 min", "40-60 min", "over 60 min"]


def load_preds(split, name):
    z = np.load(f"{RESULTS}/pred_{split}_{name}.npz", allow_pickle=True)
    return pd.DataFrame({"id": z["id"], "y": z["y"], f"pred_{name}": z["pred"]})


def summarize(df, group, names):
    rows = []
    for key, g in df.groupby(group, observed=True):
        row = {group: key, "trips": len(g), "share": len(g) / len(df)}
        for n in names:
            err = g[f"pred_{n}"] - g["y"]
            row[f"rmsle_{n}"] = float(np.sqrt(np.mean(err ** 2)))
            row[f"bias_{n}"] = float(np.mean(err))   # > 0 means the model predicts too long
        rows.append(row)
    return pd.DataFrame(rows)


def main(split, before, after):
    trips = pd.read_csv("NYC.csv", usecols=["id", "pickup_datetime", "trip_duration"],
                        parse_dates=["pickup_datetime"])
    df = load_preds(split, before).merge(load_preds(split, after).drop(columns="y"), on="id")
    df = df.merge(trips, on="id", how="left")
    t = df["pickup_datetime"]
    df["trip length"] = pd.cut(df["trip_duration"], BUCKETS, labels=BUCKET_LABELS, right=False)
    df["hour"] = t.dt.hour
    df["day type"] = np.where(t.dt.weekday >= 5, "weekend", "weekday")
    df["month"] = t.dt.month_name()

    borough_file = f"{RESULTS}/borough_{split}.csv"     # written by Part B's features, if present
    groups = ["trip length", "hour", "day type", "month"]
    if os.path.exists(borough_file):
        df = df.merge(pd.read_csv(borough_file), on="id", how="left")
        groups.append("pickup_borough")

    names = [before, after]
    out = {}
    for g in groups:
        s = summarize(df, g, names)
        out[g] = s
        s.to_csv(f"{RESULTS}/errors_{split}_{g.replace(' ', '_')}.csv", index=False)
        print(f"\n== RMSLE by {g} ({split} split, {before} vs {after})")
        print(s.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:4])
