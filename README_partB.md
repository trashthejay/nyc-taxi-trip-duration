Part B: NTA neighborhood features (Kevin)

The Part B code was written with the help of Claude (Anthropic's AI assistant). Experiments chosen and results checked by Kevin Sicat.

Part B replaces arbitrary location clusters with NYC's official neighborhoods. Every pickup and dropoff point is placed in a 2020 Neighborhood Tabulation Area (NTA), its Community District Tabulation Area (CDTA) and its borough. For each pickup/dropoff pair the model gets the average log trip duration of past trips between the two areas. When an NTA pair has too few training trips, it falls back to the CDTA pair, then the borough pair, then the overall average.

Files

zones.py                 assigns each trip's pickup and dropoff to NTA, CDTA and borough; caches all trips in zones.parquet
nta_features.py          the pair averages (out-of-fold on training rows); build_nta_features() is what partC_ablation.py calls
nta_experiment.py        Part B's own runs on April validation: tune, coverage, map
boundaries/nta2020.geojson   the 262 NYC 2020 NTAs, NYC Open Data dataset 9nt8-h7nd
tuning_nta.csv           April validation score for each threshold
coverage_nta.csv         share of test trips that use the NTA, CDTA, borough or global average
figures/nta_map.png      median trip duration by pickup NTA (Jan-Apr), for the report

How to run (NYC.csv in this folder)

pip install -r requirements.txt
python zones.py                        build zones.parquet for all 1,458,644 trips (about 10 seconds, not in the repo)
python nta_experiment.py tune          April validation, writes tuning_nta.csv
python nta_experiment.py coverage      writes coverage_nta.csv
python nta_experiment.py map           writes figures/nta_map.png
python partC_ablation.py chrono nta fallback full     the Part C rows that use Part B

zones.parquet is built automatically the first time it is needed, so the last line also works on its own.

Choices

Boundaries: 2020 NTAs on 2016 trips. The 2020 NTAs nest exactly inside CDTAs (community districts), which nest inside boroughs, so the NTA -> CDTA -> borough fallback works as planned; zones.check_nesting() verifies it. The 2010 NTAs, the ones in use in 2016, nest inside PUMAs instead, so the middle level would change. For travel times only the geography matters, not which year's labels are used.
Rikers Island: the data labels NTA QN0151 as Bronx, but it sits inside a Queens CDTA. We count it as Queens so every CDTA has one borough. Almost no trips touch it.
Outside NYC: points in no NTA are snapped to the nearest NTA if it is within 200 m (piers, shoreline). The rest get the code OUTSIDE (Newark, Westchester, water): 0.07% of pickups and 0.41% of dropoffs.
Speed: coordinates are rounded to 4 decimals (about 11 m) and each unique point is joined once.
Threshold: an NTA pair needs at least 50 training trips (MIN_TRIPS = BEST_K = 50), tuned on April (fit Jan-Mar), never on May-June.

How the features work

Training rows get out-of-fold values: the rows are split into 5 folds (seed 1987) and each fold's averages come only from the other 4, so no trip ever sees its own duration. Other frames (validation or test) use averages from all training rows.

build_nta_features(train_df, other_dfs, fallback=True) returns (train_feats, [other_feats, ...]), each with the same index as its input, numeric columns only:

nta_pair_mean_log_dur    average log trip duration of the pair
pickup_borough_code      1 Manhattan, 2 Bronx, 3 Brooklyn, 4 Queens, 5 Staten Island, 0 outside NYC
dropoff_borough_code     same codes

fallback=True: the first level with at least 50 training trips is used, so there are no NaN.
fallback=False ("+ NTA-pair averages"): NTA pair only; pairs with fewer than 50 training trips are NaN (XGBoost handles NaN).
The borough codes are model features in both rows, and partC_errors.py uses pickup_borough_code for the error breakdown by borough.
The fallback level and the pair's trip count are not returned. On training rows they come from 4/5 of the data (out-of-fold) and on test rows from all of it, so they do not mean the same thing in both; with them the time-split score got worse (0.4020 -> 0.4038). Dropping them was Jason's finding in the PR #2 review.

Result (April validation, fit on cleaned Jan-Mar, RMSLE, tuning_nta.csv)

baseline (no NTA features)          0.3993
NTA pair only, unseen pairs NaN     0.4001
fallback, k = 5                     0.3998
fallback, k = 25                    0.4001
fallback, k = 50 (chosen)           0.3994
fallback, k = 100                   0.4007

These are single runs with the fast settings (baseline.params, 60 rounds), so they are not comparable to Part A's tuned scores. The differences are smaller than the spread across k, so the NTA features did not beat the baseline on April. The baseline already has exact coordinates, PCA coordinates and 100 KMeans clusters; our hypothesis (not tested) is that the model already learns the same location effects from them. The May-June scores come from Part C's runner (results/ablation_<split>_nta.json and _fallback.json).

Coverage (k = 50, full test rows, coverage_nta.csv)

split    test rows   NTA pair   CDTA pair   borough pair   global
random   291,729     95.3%      3.4%        1.3%           0.04%
time     482,803     94.3%      4.0%        1.6%           0.04%

Map: most of the Bronx and Staten Island are grey (fewer than 50 pickups Jan-Apr), because yellow cabs mostly pick up in Manhattan and at the airports.

Notes

tuning_nta.csv was made with fit_encode(), which also gives the level and count columns; build_nta_features() returns only the pair average and borough codes.
If NYC.csv changes, delete zones.parquet so it is rebuilt.
Environment used for tuning_nta.csv and coverage_nta.csv: Python 3.10, XGBoost 3.2.0, scikit-learn 1.3.0, pandas 2.0.3, numpy 1.26.3, geopandas 1.1.4, shapely 2.1.2.
