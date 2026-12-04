# Interface that partC_ablation.py expects from Part B (Kevin).
# Save your real code as nta_features.py with a function of this name and signature.
# This stub only documents the contract; it is not used by the runner.
#
# def build_nta_features(train_df, other_dfs, fallback=True):
#     """
#     train_df  : training rows (a DataFrame from data_prep, already cleaned or not).
#                 Has pickup/dropoff latitude/longitude and log_trip_duration.
#     other_dfs : list of DataFrames to transform with what was learned on train_df
#                 (validation rows, or the full test rows and the cleaned test rows).
#     fallback  : False -> NTA-pair averages only (pairs with too few trips are left NaN)
#                 True  -> NTA pair, then CDTA pair, then borough pair when a pair has
#                          fewer than MIN_TRIPS training trips
#
#     Returns (train_feats, [other_feats, ...]):
#       - each a DataFrame with the SAME index as its input frame
#       - numeric columns only (XGBoost handles NaN), for example:
#           nta_pair_mean_log_dur, nta_pair_count, pickup_borough_code, dropoff_borough_code
#       - train_feats must be OUT-OF-FOLD: split train_df into K folds (K=5, seed 1987),
#         and for each fold compute the averages from the other K-1 folds only,
#         so no training row ever sees its own trip_duration
#       - other_feats use averages from ALL of train_df
#     """
#
# Please also include a column named pickup_borough_code with NYC's BoroCode
# (1 Manhattan, 2 Bronx, 3 Brooklyn, 4 Queens, 5 Staten Island, 0 = outside NYC):
# the Part C error analysis breaks RMSLE down by borough.
#
# Written with the help of Claude (Anthropic's AI assistant).
# Experiments chosen and results checked by Jason Kaminski.
