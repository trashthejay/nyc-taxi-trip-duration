# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jae Ho Chung.

# Part A baseline: XGBoost with Fodor's settings, then a small tuning loop.
# Sources:
#  - settings and xgb.train: Fodor's notebook cells 43 and 44
#    (reg:squarederror is the new name of reg:linear)
#  - validation rows to pick settings and test rows only at the end: class Module 9
#  - RMSLE is RMSE on log(duration + 1), Fodor cell 11
#
# Usage:  python baseline.py random        (untuned baseline)
#         python baseline.py chrono
#         python baseline.py random tune 8 10    (try max_depth 8 and 10, saved in tuning_random.csv)
#         python baseline.py random final        (train with the best tuned setting, score test once)

import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

import data_prep as dp

params = {"min_child_weight": 50, "eta": 0.3, "colsample_bytree": 0.3, "max_depth": 10,
          "subsample": 0.8, "lambda": 1.0, "nthread": 4, "booster": "gbtree",
          "eval_metric": "rmse", "objective": "reg:squarederror", "seed": dp.SEED}
rounds = 60


def get_split(split, df):
    if split == "random":
        return dp.split_random(df)
    return dp.split_time(df)


def rmsle(y, pred):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def run(split, name="baseline", params=params, rounds=rounds):
    df = dp.load_data("NYC.csv")
    train, test = get_split(split, df)
    print("train", len(train), "test", len(test))
    print("cleaning train rows:")
    train_c = dp.clean_train(train)
    print("cleaning test rows:")
    test_c = dp.clean_test(test)

    pca, km = dp.fit_pca_km(train_c)
    x = dp.make_features(train_c, pca, km)
    dtrain = xgb.DMatrix(x.values, label=train_c.log_trip_duration.values, feature_names=list(x.columns))
    model = xgb.train(params, dtrain, rounds)

    result = {"name": name, "split": split, "train_rows": len(train_c), "rounds": rounds}
    for label, part in [("full_test", test), ("clean_test", test_c)]:
        xt = dp.make_features(part, pca, km)
        pred = model.predict(xgb.DMatrix(xt.values, feature_names=list(xt.columns)))
        result[label + "_rows"] = len(part)
        result[label + "_rmsle"] = rmsle(part.log_trip_duration.values, pred)
    print(result)
    json.dump(result, open(f"result_{name}_{split}.json", "w"), indent=1)


def tune(split, depths):
    # tuning uses validation rows only. time split: Jan-Mar fit, April validate.
    # random split: a random 80/20 inside the training rows.
    df = dp.load_data("NYC.csv")
    train, _ = get_split(split, df)
    if split == "random":
        fit, valid = dp.split_random(train)
    else:
        fit, valid = dp.split_time(train, "2016-04-01")
    fit, valid = dp.clean_train(fit), dp.clean_test(valid)
    pca, km = dp.fit_pca_km(fit)
    xf, xv = dp.make_features(fit, pca, km), dp.make_features(valid, pca, km)
    dfit = xgb.DMatrix(xf.values, label=fit.log_trip_duration.values)
    dval = xgb.DMatrix(xv.values, label=valid.log_trip_duration.values)

    for depth in depths:
        for mcw in [10, 50]:
            p = dict(params, eta=0.1, subsample=0.9, max_depth=depth, min_child_weight=mcw)
            m = xgb.train(p, dfit, 1000, evals=[(dval, "valid")], early_stopping_rounds=50, verbose_eval=False)
            row = {"max_depth": depth, "min_child_weight": mcw,
                   "valid_rmsle": m.best_score, "rounds": m.best_iteration + 1}
            print(row)
            f = f"tuning_{split}.csv"
            pd.DataFrame([row]).to_csv(f, mode="a", header=not os.path.exists(f), index=False)


if __name__ == "__main__":
    split = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "tune":
        tune(split, [int(d) for d in sys.argv[3:]])
    elif len(sys.argv) > 2 and sys.argv[2] == "final":
        best = pd.read_csv(f"tuning_{split}.csv").sort_values("valid_rmsle").iloc[0]
        p = dict(params, eta=0.1, subsample=0.9, max_depth=int(best.max_depth),
                 min_child_weight=int(best.min_child_weight))
        run(split, "tuned", p, int(best.rounds))
    else:
        run(split)
