# Part B (Kevin). Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Kevin Sicat.

"""Part B experiment: tune the NTA fallback threshold on April, coverage, map.

Usage: py -3.10 nta_experiment.py tune|coverage|map
Never encodes or scores May-June (it loads NYC.csv and filters to before 2016-05-01).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import baseline
import data_prep as dp
import nta_features as nf
import zones

HERE = os.path.dirname(os.path.abspath(__file__))
LEVEL_COLS = ["share_nta", "share_cdta", "share_boro", "share_global"]


def april_rows(df):
    """fit = cleaned pickups before Apr 1; valid = clean_test of April pickups."""
    before_may, _ = dp.split_time(df, "2016-05-01")
    fit, april = dp.split_time(before_may, "2016-04-01")
    return dp.clean_train(fit), dp.clean_test(april)


def _level_shares(feats):
    if "nta_te_level" not in feats:
        return [np.nan] * 4
    return [float((feats["nta_te_level"] == lv).mean()) for lv in range(4)]


def tune(ks=(5, 25, 50, 100), out=os.path.join(HERE, "tuning_nta.csv")):
    t0 = time.time()
    df = dp.load_data(zones.CSV_PATH)
    df = df[df["pickup_datetime"] < pd.Timestamp("2016-05-01")]
    fit, valid = april_rows(df)
    fit, valid = zones.add_zones(fit), zones.add_zones(valid)
    print("fit rows %d, valid rows %d" % (len(fit), len(valid)), flush=True)

    pca, km = dp.fit_pca_km(fit)
    xf, xv = dp.make_features(fit, pca, km), dp.make_features(valid, pca, km)
    yf, yv = fit[nf.TARGET].values, valid[nf.TARGET].values

    configs = [("baseline", None, None), ("nta_only", None, False)]
    configs += [("fallback", k, True) for k in ks]
    rows = []
    for name, k, fb in configs:
        t1 = time.time()
        if fb is None:
            tr, va, shares = xf, xv, [np.nan] * 4
        else:
            ftr, fva = nf.fit_encode(fit, valid, k if fb else 1, fallback=fb)
            tr, va = pd.concat([xf, ftr], axis=1), pd.concat([xv, fva], axis=1)
            shares = _level_shares(fva)
        model = xgb.train(baseline.params, xgb.DMatrix(tr, label=yf), baseline.rounds)
        score = baseline.rmsle(yv, model.predict(xgb.DMatrix(va)))
        rows.append([name, k if name == "fallback" else np.nan, score] + shares)
        print("%s k=%s rmsle=%.5f (%.0fs)" % (name, k, score, time.time() - t1), flush=True)
    res = pd.DataFrame(rows, columns=["config", "k", "valid_rmsle"] + LEVEL_COLS)
    res.to_csv(out, index=False)
    print(res.to_string(index=False))
    print("tune runtime: %.0fs" % (time.time() - t0))
    return res


def coverage(out=os.path.join(HERE, "coverage_nta.csv")):
    t0 = time.time()
    df = dp.load_data(zones.CSV_PATH)
    splits = {"random": dp.split_random(df), "chrono": dp.split_time(df)}
    rows = []
    for name, (train, test) in splits.items():
        train = zones.add_zones(dp.clean_train(train))
        test = zones.add_zones(test)           # full test set, no cleaning
        _, fte = nf.fit_encode(train, test, k=nf.BEST_K, fallback=True)
        row = {"split": name, "k": nf.BEST_K, "n_test": len(test)}
        for col, s in zip(LEVEL_COLS, _level_shares(fte)):
            row[col] = s
        row["share_pickup_outside"] = float((test["pu_nta"] == zones.OUTSIDE).mean())
        rows.append(row)
        print(row, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print("coverage runtime: %.0fs" % (time.time() - t0))
    return res


def draw_map(out=os.path.join(HERE, "figures", "nta_map.png")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    df = dp.load_data(zones.CSV_PATH)
    before, _ = dp.split_time(df, "2016-05-01")
    del df
    tr = zones.add_zones(dp.clean_train(before))
    tr = tr[tr["pu_nta"] != zones.OUTSIDE]
    g = tr.groupby("pu_nta")["trip_duration"].agg(["count", "median"])
    g["minutes"] = g["median"] / 60
    g.loc[g["count"] < 50, "minutes"] = np.nan
    ntas = zones.load_ntas().merge(g[["minutes"]], left_on="nta2020",
                                   right_index=True, how="left")
    fig, ax = plt.subplots(figsize=(9, 10))
    ntas.plot(ax=ax, column="minutes", cmap="viridis", vmin=0, vmax=20,
              edgecolor="white", linewidth=0.2,
              missing_kwds={"color": "lightgrey"})
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0, vmax=20))
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, extend="max")
    cb.set_label("Median trip time (minutes, scale capped at 20)")
    ax.legend(handles=[Patch(facecolor="lightgrey", edgecolor="grey",
                             label="fewer than 50 pickups, Jan-Apr")],
              loc="lower right", frameon=True)
    ax.set_title("Median taxi trip time by pickup NTA (Jan-Apr 2016, cleaned)")
    ax.set_axis_off()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out, "| NTAs grey:", int(ntas["minutes"].isna().sum()),
          "of", len(ntas))


if __name__ == "__main__":
    cmds = {"tune": tune, "coverage": coverage, "map": draw_map}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit("usage: py -3.10 nta_experiment.py tune|coverage|map")
    cmds[sys.argv[1]]()
