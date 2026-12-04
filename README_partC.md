Part C: ablation, cleaning, weather and error analysis (Jason)

The Part C code was written with the help of Claude (Anthropic's AI assistant). Experiments chosen and results checked by Jason Kaminski.

Builds on Part A's data_prep.py. Every configuration is scored on the same test rows, with Part A's tuned hyperparameters and the number of rounds picked on validation rows only (time split: fit Jan-Mar, validate April). May-June is scored once per configuration.

Files

partC_ablation.py      runs the configurations, saves results/ablation_<split>_<config>.json
weather.py             daily Central Park weather, joined as the PREVIOUS day's values
partC_errors.py        RMSLE and bias by trip length, hour, day type, month (and borough once Part B adds it)
partC_plots.py         the error-analysis figure for the report
nta_features_stub.py   the function signature partC_ablation.py expects from Part B (nta_features.py)
weather_data_nyc_centralpark_2016.csv   Mathijs Waegemakers, "Weather data in New York City - 2016", Kaggle
results/               JSON per run, ablation_table.csv, error tables, feature importance, figure

How to run (NYC.csv in this folder)

pip install -r requirements.txt matplotlib
python partC_ablation.py chrono                      every configuration, time split
python partC_ablation.py chrono raw partA no_zero wx  only the named ones
python partC_ablation.py random partA no_zero wx day_id
python partC_ablation.py table                       print and save the ablation table
python partC_errors.py chrono partA wx               error analysis, Part A baseline vs best model
python partC_plots.py chrono partA wx "Part A baseline" "Best model"

The NTA rows (nta, fallback, full) need Part B's nta_features.py with build_nta_features(train_df, other_dfs, fallback); see nta_features_stub.py.

Note: .gitignore excludes *.csv, so the weather file and results CSVs need git add -f (or change .gitignore to ignore only NYC.csv).

Environment used for every result in results/: XGBoost 3.4.1, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3. Scores differ slightly from runs with other library versions (the Part A baseline is 0.4044 here and 0.4065 on the machine used for Part A).
