DS675 Milestone 4 - NYC Taxi Trip Duration

Group project (Jason Kaminski, Kevin Sicat, Jae ho Chung). The goal is to predict taxi trip duration, scored with RMSLE.

This part (Part A) is the data prep and the baseline model that the other parts build on.

Files

data_prep.py        load the data, split, clean, make features
baseline.py         XGBoost baseline and a small tuning loop
fodor_style.py      our run of Fodor's feature set (reference only, it leaks, see below)
partA.ipynb         walks through everything with the outputs
result_*.json       test scores of the baseline and the tuned model (and the Fodor-style run)
tuning_*.csv        validation scores of the settings we tried

The data file NYC.csv is not in the repo (too big). Use the NYC.csv in the Data folder of the group drive and put it in this folder before running anything. Please do not use train.csv or test.csv for this (the train.csv went through Excel and lost the seconds in the timestamps).

How to run

pip install -r requirements.txt
python baseline.py random              untuned baseline, random 80/20 split
python baseline.py chrono              untuned baseline, train Jan-Apr and test May-Jun
python baseline.py random tune 8 10 12 try max_depth 8, 10, 12 (saved in tuning_random.csv)
python baseline.py random final        train with the best setting and score the test rows once

Same for chrono. In your own code you can use the same data prep:

import data_prep as dp
df = dp.load_data("NYC.csv")
train, test = dp.split_time(df)
train = dp.clean_train(train)

Settings we may still change are at the top of data_prep.py (map box, speed limit, zero distance, USE_PICKUP_DT).

Where things came from

- Fodor's notebook "From EDA to the Top (LB 0.367)": loading, distance and direction functions, time features, XGBoost settings
- class notebooks: PCA, KMeans, and Module 9 (use validation rows to pick settings, test rows only at the end)
- Jason's Milestone 2 report and the work split doc: map box, 12 hour limit, passenger rules, cleaning only the training rows for anything that uses trip_duration
- the speed limit (100 km/h) and the zero distance numbers (0.05 km, 600 seconds) are our own guesses

Results (RMSLE, lower is better, full test set)

                 random split   time split
untuned          0.4050         0.4165
tuned            0.3956         0.4065

Week of the year is left out (ISO week 53 for Jan 1-3, and May-June weeks never appear in the Jan-Apr training rows).

Fodor-style reference (python fodor_style.py): 0.3939 on its own 20% validation rows. It uses Fodor's speed averages, which are made from the real trip durations of all rows, so it leaks. Only a reference.

We left out Fodor's speed averages (they use the real trip duration) and the OSRM features (the data link is dead).

Code written with the help of Claude (Anthropic's AI assistant). Experiments chosen and results checked by Jae Ho Chung.
