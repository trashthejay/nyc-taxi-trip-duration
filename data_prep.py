# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jae Ho Chung.

# Part A data prep: load, split, clean, features.
# Sources:
#  - loading, haversine, dummy manhattan, bearing, time features: Fodor's notebook
#    "From EDA to the Top (LB 0.367)" (cells 9, 12, 21, 23)
#  - PCA and KMeans: class notebooks (PCA and kmeans), Fodor used MiniBatchKMeans (cells 28, 29)
#  - cleaning rules: Jason's Milestone 2 report and the work split doc
#  - speed limit and zero distance numbers are our own guesses, change them here

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

SEED = 1987
LAT = (40.6, 40.9)
LON = (-74.05, -73.70)
MAX_SPEED = 100      # km/h, our guess
MIN_DIST = 0.05      # km, our guess (with trip over 600 seconds)
USE_PICKUP_DT = False


def load_data(path="NYC.csv"):
    df = pd.read_csv(path)
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
    df["store_and_fwd_flag"] = 1 * (df["store_and_fwd_flag"].values == "Y")
    df = df.drop(columns=["dropoff_datetime"])   # gives away the answer
    df["log_trip_duration"] = np.log(df["trip_duration"].values + 1)
    return df


def split_random(df):
    return train_test_split(df, test_size=0.2, random_state=SEED)


def split_time(df, cut="2016-05-01"):
    # train before the cut date, test after
    cut = pd.Timestamp(cut)
    return df[df["pickup_datetime"] < cut], df[df["pickup_datetime"] >= cut]


def haversine_array(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(d))


def dummy_manhattan_distance(lat1, lng1, lat2, lng2):
    a = haversine_array(lat1, lng1, lat1, lng2)
    b = haversine_array(lat1, lng1, lat2, lng1)
    return a + b


def bearing_array(lat1, lng1, lat2, lng2):
    lng_delta_rad = np.radians(lng2 - lng1)
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    y = np.sin(lng_delta_rad) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lng_delta_rad)
    return np.degrees(np.arctan2(y, x))


def clean_test(df):
    # only things we know before the trip (box and passengers)
    n = len(df)
    box = (df.pickup_latitude.between(*LAT) & df.dropoff_latitude.between(*LAT) &
           df.pickup_longitude.between(*LON) & df.dropoff_longitude.between(*LON))
    df = df[box]
    print("  outside box:", n - len(df))
    n = len(df)
    df = df[(df.passenger_count >= 1) & (df.passenger_count <= 6)]
    print("  passenger count not 1 to 6:", n - len(df))
    return df


def clean_train(df):
    # same as test, plus filters that use trip_duration (training rows only)
    df = clean_test(df)
    n = len(df)
    df = df[df.trip_duration <= 12 * 3600]
    print("  over 12 hours:", n - len(df))

    dist = haversine_array(df.pickup_latitude.values, df.pickup_longitude.values,
                           df.dropoff_latitude.values, df.dropoff_longitude.values)
    speed = dist / (df.trip_duration.values / 3600)
    n = len(df)
    keep = speed <= MAX_SPEED
    df, dist = df[keep], dist[keep]
    print("  speed over", MAX_SPEED, "km/h:", n - len(df))

    n = len(df)
    df = df[~((dist < MIN_DIST) & (df.trip_duration.values > 600))]
    print("  almost zero distance but long trip:", n - len(df))
    return df


def fit_pca_km(train):
    # fit on the training rows only
    coords = np.vstack((train[["pickup_latitude", "pickup_longitude"]].values,
                        train[["dropoff_latitude", "dropoff_longitude"]].values))
    pca = PCA().fit(coords)
    np.random.seed(SEED)
    sample = coords[np.random.permutation(len(coords))[:500000]]
    km = KMeans(n_clusters=100, n_init=1, random_state=SEED).fit(sample)
    return pca, km


def make_features(df, pca, km):
    out = pd.DataFrame(index=df.index)
    for c in ["vendor_id", "passenger_count", "pickup_longitude", "pickup_latitude",
              "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag"]:
        out[c] = df[c]

    pick = df[["pickup_latitude", "pickup_longitude"]].values
    drop = df[["dropoff_latitude", "dropoff_longitude"]].values
    p, d = pca.transform(pick), pca.transform(drop)
    out["pickup_pca0"], out["pickup_pca1"] = p[:, 0], p[:, 1]
    out["dropoff_pca0"], out["dropoff_pca1"] = d[:, 0], d[:, 1]
    out["pca_manhattan"] = np.abs(d[:, 1] - p[:, 1]) + np.abs(d[:, 0] - p[:, 0])

    la1, lo1 = df.pickup_latitude.values, df.pickup_longitude.values
    la2, lo2 = df.dropoff_latitude.values, df.dropoff_longitude.values
    out["distance_haversine"] = haversine_array(la1, lo1, la2, lo2)
    out["distance_dummy_manhattan"] = dummy_manhattan_distance(la1, lo1, la2, lo2)
    out["direction"] = bearing_array(la1, lo1, la2, lo2)
    out["center_latitude"] = (la1 + la2) / 2
    out["center_longitude"] = (lo1 + lo2) / 2

    t = df.pickup_datetime
    out["pickup_weekday"] = t.dt.weekday
    out["pickup_hour"] = t.dt.hour
    out["pickup_minute"] = t.dt.minute
    out["pickup_week_hour"] = out["pickup_weekday"] * 24 + out["pickup_hour"]
    if USE_PICKUP_DT:
        out["pickup_dt"] = (t - pd.Timestamp("2016-01-01")).dt.total_seconds()

    out["pickup_cluster"] = km.predict(pick)
    out["dropoff_cluster"] = km.predict(drop)
    return out.astype("float32")
