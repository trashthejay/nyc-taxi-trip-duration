# Part B (Kevin). Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Kevin Sicat.

"""Leakage-safe pair target encoding of neighborhood (NTA) zone pairs.

Reads the pu_/do_ {nta,cdta,boro} columns (from zones.add_zones) and the
float target `log_trip_duration`. Training rows are encoded out-of-fold; test
rows use statistics from all training rows. `fit_encode` is the Part C handoff.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import data_prep as dp

LEVELS = ("nta", "cdta", "boro")
TARGET = "log_trip_duration"
BEST_K = 50  # lowest April valid_rmsle among fallback k (tuning_nta.csv)


def pair_stats(rows, level):
    """count/mean of the target per (pu_<level>, do_<level>) pair."""
    keys = [f"pu_{level}", f"do_{level}"]
    return rows.groupby(keys)[TARGET].agg(count="count", mean="mean")


def _lookup(rows, stats, level):
    """Per-row (count, mean) of the row's pair at `level`; count 0 if unseen."""
    key = pd.MultiIndex.from_arrays([rows[f"pu_{level}"].to_numpy(),
                                     rows[f"do_{level}"].to_numpy()])
    found = stats.reindex(key)
    return (found["count"].fillna(0).to_numpy(),
            found["mean"].to_numpy(dtype=float))


def encode(rows, stats, global_mean, k, fallback, min_count=1):
    """Encode `rows` from precomputed per-level pair `stats`.

    Without fallback, pairs with fewer than `min_count` training trips get NaN."""
    if fallback and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    counts, means = zip(*(_lookup(rows, stats[lv], lv) for lv in LEVELS))
    if not fallback:
        te = np.where(counts[0] >= max(min_count, 1), means[0], np.nan)
        return pd.DataFrame(
            {"nta_te": te.astype(np.float32),
             "nta_te_logcount": np.log1p(counts[0]).astype(np.float32)},
            index=rows.index)

    conds = [c >= k for c in counts]
    te = np.select(conds, list(means), default=global_mean)
    level = np.select(conds, [0, 1, 2], default=3)
    count = np.select(conds, list(counts), default=0)
    return pd.DataFrame(
        {"nta_te": te.astype(np.float32),
         "nta_te_level": level.astype(np.float32),
         "nta_te_logcount": np.log1p(count).astype(np.float32)},
        index=rows.index)


def _fit(rows):
    return {lv: pair_stats(rows, lv) for lv in LEVELS}, rows[TARGET].mean()


def fit_encode(train, test, k, fallback=True, n_folds=5, min_count=1):
    """Return (train_feats, test_feats); train is out-of-fold, test uses all train."""
    if fallback and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    parts = []
    kf = KFold(n_folds, shuffle=True, random_state=dp.SEED)
    for fit_idx, enc_idx in kf.split(train):
        stats, gmean = _fit(train.iloc[fit_idx])
        parts.append(encode(train.iloc[enc_idx], stats, gmean, k, fallback, min_count))
    train_feats = pd.concat(parts).reindex(train.index)

    stats, gmean = _fit(train)
    test_feats = encode(test, stats, gmean, k, fallback, min_count)
    return train_feats, test_feats


# ---------------------------------------------------------------------------
# Part C interface (see nta_features_stub.py, written by Jason).
MIN_TRIPS = BEST_K
BORO_CODES = {"Manhattan": 1, "Bronx": 2, "Brooklyn": 3, "Queens": 4, "Staten Island": 5}


def _part_c_frame(te, rows):
    """Pair average plus borough codes (0 = outside NYC).

    The fallback level and trip count are left out: on training rows they come from
    4/5 of the data (out-of-fold) and on test rows from all of it, so they do not mean
    the same thing in both and made the Part C time-split score worse (Jason's check).
    """
    out = te[["nta_te"]].rename(columns={"nta_te": "nta_pair_mean_log_dur"})
    out["pickup_borough_code"] = rows["pu_boro"].map(BORO_CODES).fillna(0).to_numpy()
    out["dropoff_borough_code"] = rows["do_boro"].map(BORO_CODES).fillna(0).to_numpy()
    return out.astype("float32")


def build_nta_features(train_df, other_dfs, fallback=True):
    """Part C entry point: (train_feats, [other_feats, ...]), same index as each input.

    fallback=False: NTA-pair averages only; pairs with fewer than MIN_TRIPS training
    trips are NaN. fallback=True: NTA pair -> CDTA pair -> borough pair -> global mean,
    taking the first level with at least MIN_TRIPS training trips.
    Training rows are out-of-fold (5 folds, seed 1987); other frames use all train rows.
    """
    import zones

    train = zones.add_zones(train_df)
    others = [zones.add_zones(o) for o in other_dfs]
    train_te, _ = fit_encode(train, train.iloc[:0], MIN_TRIPS, fallback, min_count=MIN_TRIPS)
    stats, gmean = _fit(train)
    other_te = [encode(o, stats, gmean, MIN_TRIPS, fallback, MIN_TRIPS) for o in others]
    return (_part_c_frame(train_te, train),
            [_part_c_frame(te, o) for te, o in zip(other_te, others)])
