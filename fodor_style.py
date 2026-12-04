# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jae Ho Chung.

# Fodor-style reference run. Only for the "historical reference" row in our comparison.
# It is NOT our baseline. Differences from our pipeline (the reasons the score looks better):
#   - no cleaning
#   - the speed averages use the real trip_duration of ALL rows before the split, so the
#     validation rows leak into the features
#   - no tuning
# Sources: Fodor's notebook "From EDA to the Top (LB 0.367)"
#   PCA and distances: cells 18 and 21, time features: cell 23,
#   MiniBatchKMeans clusters: cells 28 and 29, speed averages: cells 25, 26 and 32,
#   trip counts: cells 33 and 34, feature list: cell 37, 80/20 split and xgb.train: cells 43 and 44
# What is different from Fodor:
#   - no OSRM features (the dataset link is dead)
#   - we only have the labeled file, so PCA, clusters and counts use these 1.46M rows only
#   - reg:squarederror instead of reg:linear (same thing, new name)
# We keep Fodor's weekofyear and pickup_dt here on purpose, to copy his feature list.
#
# Usage: python fodor_style.py

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

import baseline
import data_prep as dp


def f32(a):
    return np.asarray(a).astype("float32")


def add_group_columns(df, keys, g):
    # copy the columns of g (indexed by keys) onto df without copying the whole df (saves memory)
    joined = df[keys].merge(g, how="left", left_on=keys, right_index=True)
    for c in g.columns:
        df[c] = f32(joined[c].values)


def build(df):
    df = df.copy()
    rng = np.random.RandomState(dp.SEED)

    pick = df[["pickup_latitude", "pickup_longitude"]].values
    drop = df[["dropoff_latitude", "dropoff_longitude"]].values
    coords = np.vstack((pick, drop))
    pca = PCA().fit(coords)
    p, d = pca.transform(pick), pca.transform(drop)
    df["pickup_pca0"], df["pickup_pca1"] = f32(p[:, 0]), f32(p[:, 1])
    df["dropoff_pca0"], df["dropoff_pca1"] = f32(d[:, 0]), f32(d[:, 1])
    sample = coords[rng.permutation(len(coords))[:500000]]
    kmeans = MiniBatchKMeans(n_clusters=100, batch_size=10000, random_state=dp.SEED).fit(sample)
    df["pickup_cluster"] = kmeans.predict(pick)
    df["dropoff_cluster"] = kmeans.predict(drop)
    del coords, sample, p, d

    la1, lo1 = df["pickup_latitude"].values, df["pickup_longitude"].values
    la2, lo2 = df["dropoff_latitude"].values, df["dropoff_longitude"].values
    df["distance_haversine"] = f32(dp.haversine_array(la1, lo1, la2, lo2))
    df["distance_dummy_manhattan"] = f32(dp.dummy_manhattan_distance(la1, lo1, la2, lo2))
    df["direction"] = f32(dp.bearing_array(la1, lo1, la2, lo2))
    df["pca_manhattan"] = f32(np.abs(df["dropoff_pca1"] - df["pickup_pca1"]) + np.abs(df["dropoff_pca0"] - df["pickup_pca0"]))
    df["center_latitude"] = f32((la1 + la2) / 2)
    df["center_longitude"] = f32((lo1 + lo2) / 2)

    t = df["pickup_datetime"]
    df["pickup_date"] = t.dt.date
    df["pickup_weekday"] = t.dt.weekday
    df["pickup_hour_weekofyear"] = t.dt.isocalendar().week.astype(int)
    df["pickup_hour"] = t.dt.hour
    df["pickup_minute"] = t.dt.minute
    df["pickup_dt"] = (t - t.min()).dt.total_seconds()
    df["pickup_week_hour"] = df["pickup_weekday"] * 24 + df["pickup_hour"]

    # speed from the real duration (cell 25). This is the leaky part.
    df["avg_speed_h"] = f32(1000 * df["distance_haversine"] / df["trip_duration"])
    df["avg_speed_m"] = f32(1000 * df["distance_dummy_manhattan"] / df["trip_duration"])

    df["center_lat_bin"] = np.round(df["center_latitude"], 2)
    df["center_long_bin"] = np.round(df["center_longitude"], 2)
    df["pickup_dt_bin"] = df["pickup_dt"] // (3 * 3600)

    # averages by group (cell 32), on all rows including the 20% that become validation
    for col in ["pickup_hour", "pickup_date", "pickup_dt_bin", "pickup_week_hour",
                "pickup_cluster", "dropoff_cluster"]:
        g = df.groupby(col)[["avg_speed_h", "avg_speed_m", "log_trip_duration"]].mean()
        g.columns = [f"{c}_gby_{col}" for c in g.columns]
        add_group_columns(df, [col], g)
    for cols in [["center_lat_bin", "center_long_bin"],
                 ["pickup_hour", "center_lat_bin", "center_long_bin"],
                 ["pickup_hour", "pickup_cluster"], ["pickup_hour", "dropoff_cluster"],
                 ["pickup_cluster", "dropoff_cluster"]]:
        g = df.groupby(cols).agg(avg=("avg_speed_h", "mean"), cnt=("id", "count"))
        g = g[g["cnt"] > 100]
        name = "_".join(cols)
        g.columns = [f"avg_speed_h_{name}", f"cnt_{name}"]
        add_group_columns(df, cols, g)

    # trip counts over time (cells 33 and 34)
    freq = "60min"
    df["pickup_datetime_group"] = df["pickup_datetime"].dt.round(freq)
    counts = df.set_index("pickup_datetime")[["id"]].sort_index()
    counts["count_60min"] = counts.isnull().rolling(freq).count()["id"]
    counts = counts.drop_duplicates("id").set_index("id")
    df["count_60min"] = f32(df[["id"]].merge(counts, left_on="id", right_index=True, how="left")["count_60min"].values)
    del counts
    for cluster in ["dropoff_cluster", "pickup_cluster"]:
        c = (df.set_index("pickup_datetime")
               .groupby([pd.Grouper(freq=freq), cluster])
               .agg(n=("id", "count")).reset_index().set_index("pickup_datetime")
               .groupby(cluster).rolling("240min").mean()
               .drop(cluster, axis=1, errors="ignore")
               .reset_index().set_index("pickup_datetime").shift(freq="-120min").reset_index()
               .rename(columns={"pickup_datetime": "pickup_datetime_group", "n": cluster + "_count"}))
        df[cluster + "_count"] = f32(df[["pickup_datetime_group", cluster]]
                                     .merge(c, on=["pickup_datetime_group", cluster], how="left")
                                     [cluster + "_count"].fillna(0).values)
    return df


# columns not used for training (cell 37)
SKIP = ["id", "log_trip_duration", "pickup_datetime", "trip_duration", "pickup_date",
        "avg_speed_h", "avg_speed_m", "pickup_lat_bin", "pickup_long_bin",
        "center_lat_bin", "center_long_bin", "pickup_dt_bin", "pickup_datetime_group"]


if __name__ == "__main__":
    t0 = time.time()
    df = build(dp.load_data("NYC.csv"))
    names = [c for c in df.columns if c not in SKIP]
    x = df[names].values.astype("float32")
    y = df["log_trip_duration"].values
    xtr, xv, ytr, yv = train_test_split(x, y, test_size=0.2, random_state=dp.SEED)
    dtrain = xgb.DMatrix(xtr, label=ytr, feature_names=names)
    dvalid = xgb.DMatrix(xv, label=yv, feature_names=names)
    model = xgb.train(baseline.params, dtrain, baseline.rounds,
                      evals=[(dtrain, "train"), (dvalid, "valid")],
                      early_stopping_rounds=50, verbose_eval=10)
    result = {"name": "fodor_style", "split": "random", "features": len(names),
              "train_rows": len(ytr), "valid_rows": len(yv), "rounds": baseline.rounds,
              "valid_rmsle": float(model.best_score), "seconds": round(time.time() - t0)}
    json.dump(result, open("result_fodor_style_random.json", "w"), indent=1)
    print(result)
