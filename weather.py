# Part C: weather features from the daily Central Park file
# (Mathijs Waegemakers, "Weather data in New York City - 2016", Kaggle;
#  the same file Dadhich used in "Strength of Visualization").
#
# A daily summary includes weather from after the pickup (a storm at 6 pm is in the
# record of a 9 am trip), so the model uses the PREVIOUS day's values ("prior_day"),
# which were all known before any trip of that day started. "same_day" is kept only
# as an oracle reference row, to show how much the leaked information would add.
#
# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jason Kaminski.

import numpy as np
import pandas as pd

COLS = ["max_temp", "min_temp", "avg_temp", "precipitation", "snow_fall", "snow_depth"]


def _num(s):
    # "T" means a trace amount (less than 0.01 in), treated as 0, as Dadhich did
    return pd.to_numeric(s.astype(str).str.strip().replace({"T": "0"}), errors="coerce")


def load_weather(path):
    w = pd.read_csv(path)
    w.columns = [c.strip().lower() for c in w.columns]
    rename = {}
    for c in w.columns:
        if c == "date":
            rename[c] = "date"
        elif c.startswith("max"):
            rename[c] = "max_temp"
        elif c.startswith("min"):
            rename[c] = "min_temp"
        elif c.startswith("av"):
            rename[c] = "avg_temp"
        elif c.startswith("prec"):
            rename[c] = "precipitation"
        elif "fall" in c:
            rename[c] = "snow_fall"
        elif "depth" in c:
            rename[c] = "snow_depth"
    w = w.rename(columns=rename)
    w["date"] = pd.to_datetime(w["date"], dayfirst=True).dt.normalize()   # file uses d-m-yyyy
    for c in COLS:
        w[c] = _num(w[c])
    return w.set_index("date")[COLS].sort_index()


def weather_features(rows, w, mode="prior_day"):
    if mode == "day_id":
        # control run, not weather: the day of the year alone, to test whether daily
        # weather helps on the random split mainly by telling the model which day it is
        return pd.DataFrame({"day_of_year": rows["pickup_datetime"].dt.dayofyear.astype("float32")},
                            index=rows.index)
    day = rows["pickup_datetime"].dt.normalize()
    if mode == "prior_day":
        day = day - pd.Timedelta(days=1)
    out = w.reindex(day.values)
    out.index = rows.index
    out.columns = [f"wx_{mode}_{c}" for c in COLS]
    return out.astype("float32")
