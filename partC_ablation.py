# Part C: ablation runner. Adds one change at a time on top of Part A's baseline
# and scores every configuration on the SAME test rows.
#
# Builds on data_prep.py (Part A, Jae). Part B (Kevin) plugs in through nta_features.py,
# see the interface notes in nta_features_stub.py. Weather comes from weather.py.
#
# Method (same for every configuration, so the rows of the table are comparable):
#   1. Hyperparameters are fixed at Part A's tuned values for that split
#      (time split: max_depth 12, min_child_weight 50; random split: max_depth 10,
#      min_child_weight 10; eta 0.1, subsample 0.9, colsample_bytree 0.3).
#   2. The number of boosting rounds is picked for each configuration by early stopping
#      on validation rows only (time split: fit Jan-Mar, validate April;
#      random split: random 80/20 inside the training rows, as in Part A).
#   3. The model is refit on the full training period with that number of rounds and
#      the test rows are scored once. May-June is never used to choose anything.
#   4. Two scores are saved: the full test set (every test row, the official number)
#      and the cleaned test set (map box + passenger count, prediction-time filters only).
#
# Usage:
#   python partC_ablation.py chrono                 run every configuration on the time split
#   python partC_ablation.py chrono raw clean       run only the named configurations
#   python partC_ablation.py random clean full      e.g. baseline and final model on the random split
#   python partC_ablation.py table                  print the ablation table from saved results
#
# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jason Kaminski.

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import data_prep as dp

RESULTS = "results"
WEATHER_FILE = "weather_data_nyc_centralpark_2016.csv"
MAX_ROUNDS = 2000
EARLY_STOP = 50

BASE_PARAMS = {"eta": 0.1, "subsample": 0.9, "colsample_bytree": 0.3, "lambda": 1.0,
               "booster": "gbtree", "eval_metric": "rmse", "objective": "reg:squarederror",
               "tree_method": "hist", "seed": dp.SEED, "nthread": os.cpu_count()}
TUNED = {"chrono": {"max_depth": 12, "min_child_weight": 50},   # Part A retuned without week of year
         "random": {"max_depth": 10, "min_child_weight": 10}}   # (Part A report, section 4)

# Each configuration adds one change to the one before it.
#   clean    : Part A's training-row filters (box, passengers, 12 h, speed, zero distance)
#   weekofyr : keep pickup_weekofyear (ISO week, never seen for May-June on the time split)
#   nta      : None, "pair" (NTA-pair averages only) or "fallback" (NTA -> CDTA -> borough)
#   weather  : None, "prior_day" (known at pickup) or "same_day" (oracle, for reference only)
# Cleaning used from row "no_zero" on: Part A's filters minus the zero-distance filter,
# chosen on April validation (see the diagnostic rows), not on the test months.
BASE_CLEAN = ("box", "passengers", "12h", "speed")

CONFIGS = [
    dict(name="raw",        label="Part A features, no cleaning",     clean=False,      weekofyr=False, nta=None,       weather=None),
    dict(name="partA",      label="+ cleaning (Part A baseline)",     clean=True,       weekofyr=False, nta=None,       weather=None),
    dict(name="no_zero",    label="- zero-distance filter",           clean=BASE_CLEAN, weekofyr=False, nta=None,       weather=None),
    dict(name="wx",         label="+ prior-day weather",              clean=BASE_CLEAN, weekofyr=False, nta=None,       weather="prior_day"),
    dict(name="wx_oracle",  label="(same-day weather, oracle)",       clean=BASE_CLEAN, weekofyr=False, nta=None,       weather="same_day"),
    dict(name="nta",        label="+ NTA-pair averages",              clean=BASE_CLEAN, weekofyr=False, nta="pair",     weather=None),
    dict(name="fallback",   label="+ CDTA/borough fallback",          clean=BASE_CLEAN, weekofyr=False, nta="fallback", weather=None),
    dict(name="full",       label="+ prior-day weather (full model)", clean=BASE_CLEAN, weekofyr=False, nta="fallback", weather="prior_day"),
]

# Diagnostic runs: which training-row filter helps or hurts, and Part A's original features.
ALL_FILTERS = ("box", "passengers", "12h", "speed", "zero")
CONFIGS += [
    dict(name="f_predtime",  label="box + passengers only",               clean=("box", "passengers"),                  weekofyr=False, nta=None, weather=None),
    dict(name="f_no_12h",    label="all filters except 12-hour cap",      clean=("box", "passengers", "speed", "zero"), weekofyr=False, nta=None, weather=None),
    dict(name="f_no_speed",  label="all filters except speed",            clean=("box", "passengers", "12h", "zero"),   weekofyr=False, nta=None, weather=None),
    dict(name="with_week",   label="Part A baseline with week of year",   clean=True,                                   weekofyr=True,  nta=None, weather=None),
    dict(name="day_id",      label="(control: day of year, no weather)",  clean=BASE_CLEAN,                             weekofyr=False, nta=None, weather="day_id"),
]


def clean_rows(df, cfg):
    """Training-row cleaning. cfg['clean'] is True (all of Part A's filters), False or ()
    (none), or a tuple naming the filters to apply, in Part A's order and with its thresholds."""
    filters = ALL_FILTERS if cfg["clean"] is True else (cfg["clean"] or ())
    if filters == ALL_FILTERS:
        return dp.clean_train(df)
    if "box" in filters:
        df = df[df.pickup_latitude.between(*dp.LAT) & df.dropoff_latitude.between(*dp.LAT) &
                df.pickup_longitude.between(*dp.LON) & df.dropoff_longitude.between(*dp.LON)]
    if "passengers" in filters:
        df = df[(df.passenger_count >= 1) & (df.passenger_count <= 6)]
    if "12h" in filters:
        df = df[df.trip_duration <= 12 * 3600]
    dist = dp.haversine_array(df.pickup_latitude.values, df.pickup_longitude.values,
                              df.dropoff_latitude.values, df.dropoff_longitude.values)
    if "speed" in filters:
        keep = dist / (df.trip_duration.values / 3600) <= dp.MAX_SPEED
        df, dist = df[keep], dist[keep]
    if "zero" in filters:
        df = df[~((dist < dp.MIN_DIST) & (df.trip_duration.values > 600))]
    return df


def rmsle(y_log, pred_log):
    return float(np.sqrt(np.mean((pred_log - y_log) ** 2)))


def get_splits(split, df):
    """Return (fit, valid, train, test). fit/valid are inside train; test is never used to choose."""
    if split == "chrono":
        train, test = dp.split_time(df)
        fit, valid = dp.split_time(train, "2016-04-01")
    else:
        train, test = dp.split_random(df)
        fit, valid = dp.split_random(train)
    return fit, valid, train, test


def features(cfg, train_rows, other_rows, pca, km, weather_df):
    """Features for the training rows and for each frame in other_rows."""
    x_train = dp.make_features(train_rows, pca, km)
    x_others = [dp.make_features(o, pca, km) for o in other_rows]

    def week(x, rows):
        x = x.drop(columns=["pickup_weekofyear"], errors="ignore")
        if cfg["weekofyr"]:
            x["pickup_weekofyear"] = rows["pickup_datetime"].dt.isocalendar().week.astype("float32")
        return x
    x_train = week(x_train, train_rows)
    x_others = [week(x, o) for x, o in zip(x_others, other_rows)]

    if cfg["nta"]:
        import nta_features  # Part B (Kevin)
        f_train, f_others = nta_features.build_nta_features(
            train_rows, other_rows, fallback=(cfg["nta"] == "fallback"))
        x_train = x_train.join(f_train.astype("float32"))
        x_others = [x.join(f.astype("float32")) for x, f in zip(x_others, f_others)]

    if cfg["weather"]:
        import weather
        x_train = x_train.join(weather.weather_features(train_rows, weather_df, cfg["weather"]))
        x_others = [x.join(weather.weather_features(o, weather_df, cfg["weather"]))
                    for x, o in zip(x_others, other_rows)]
    return x_train, x_others


def dmatrix(x, y=None):
    return xgb.DMatrix(x.values, label=y, feature_names=list(x.columns))


def run_config(split, cfg, df, weather_df):
    t0 = time.time()
    params = dict(BASE_PARAMS, **TUNED[split])
    fit, valid, train, test = get_splits(split, df)
    test_clean = dp.clean_test(test)

    # 1) pick the number of rounds on validation rows only
    fit_rows = clean_rows(fit, cfg)
    valid_rows = dp.clean_test(valid)          # same validation rows for every configuration
    pca, km = dp.fit_pca_km(fit_rows)
    xf, (xv,) = features(cfg, fit_rows, [valid_rows], pca, km, weather_df)
    m = xgb.train(params, dmatrix(xf, fit_rows.log_trip_duration.values), MAX_ROUNDS,
                  evals=[(dmatrix(xv, valid_rows.log_trip_duration.values), "valid")],
                  early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    rounds = m.best_iteration + 1
    valid_score = float(m.best_score)

    # 2) refit on the full training period, score the test rows once
    train_rows = clean_rows(train, cfg)
    pca, km = dp.fit_pca_km(train_rows)
    xt, (x_full, x_clean) = features(cfg, train_rows, [test, test_clean], pca, km, weather_df)
    model = xgb.train(params, dmatrix(xt, train_rows.log_trip_duration.values), rounds)
    pred_full = model.predict(dmatrix(x_full))
    pred_clean = model.predict(dmatrix(x_clean))

    result = {"config": cfg["name"], "label": cfg["label"], "split": split,
              "params": TUNED[split], "rounds": rounds, "valid_rmsle": valid_score,
              "train_rows": len(train_rows), "n_features": xt.shape[1],
              "full_test_rows": len(test), "full_test_rmsle": rmsle(test.log_trip_duration.values, pred_full),
              "clean_test_rows": len(test_clean),
              "clean_test_rmsle": rmsle(test_clean.log_trip_duration.values, pred_clean),
              "minutes": round((time.time() - t0) / 60, 1)}
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(result, open(f"{RESULTS}/ablation_{split}_{cfg['name']}.json", "w"), indent=1)
    # predictions on the full test set, for the error analysis
    np.savez_compressed(f"{RESULTS}/pred_{split}_{cfg['name']}.npz",
                        id=test["id"].values, y=test.log_trip_duration.values, pred=pred_full)
    # pickup borough of each test trip, for the error analysis (needs Part B's borough column)
    if "pickup_borough_code" in x_full.columns:
        names = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island", 0: "outside NYC"}
        pd.DataFrame({"id": test["id"].values,
                      "pickup_borough": x_full["pickup_borough_code"].map(names).fillna("unknown").values}
                     ).to_csv(f"{RESULTS}/borough_{split}.csv", index=False)
    imp = model.get_score(importance_type="gain")
    pd.Series(imp).sort_values(ascending=False).to_csv(f"{RESULTS}/importance_{split}_{cfg['name']}.csv")
    print(json.dumps(result), flush=True)
    return result


def table():
    rows = []
    for split in ["chrono", "random"]:
        for cfg in CONFIGS:
            f = f"{RESULTS}/ablation_{split}_{cfg['name']}.json"
            if os.path.exists(f):
                r = json.load(open(f))
                rows.append([split, cfg["label"], r["train_rows"], r["rounds"], round(r["valid_rmsle"], 4),
                             round(r["full_test_rmsle"], 4), round(r["clean_test_rmsle"], 4)])
    out = pd.DataFrame(rows, columns=["split", "configuration", "train rows", "rounds",
                                      "valid RMSLE", "test RMSLE (full)", "test RMSLE (cleaned)"])
    print(out.to_string(index=False))
    out.to_csv(f"{RESULTS}/ablation_table.csv", index=False)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
        sys.exit()
    split = sys.argv[1]
    wanted = sys.argv[2:] or [c["name"] for c in CONFIGS]
    df = dp.load_data("NYC.csv")
    weather_df = None
    if any(c["weather"] for c in CONFIGS if c["name"] in wanted):
        import weather
        weather_df = weather.load_weather(WEATHER_FILE)
    for cfg in CONFIGS:
        if cfg["name"] in wanted:
            print(f"== {split}: {cfg['label']}", flush=True)
            run_config(split, cfg, df, weather_df)
