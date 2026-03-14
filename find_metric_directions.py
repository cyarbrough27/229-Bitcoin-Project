# imports needed to see direction for each on-chain metric 
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import json

# read in merged data
df = pd.read_csv("data/merged_data.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date
df = df.sort_values("date").reset_index(drop=True)

# only consider information from the train set to avoid data leakage
total_days = len(df)
train_end = int(total_days * 0.60)
train_mask = df.index < train_end

# compare on-chain metrics to price deviation rather than pure price as raw price has issue of massively trending up over this time period regardless
df["deviation"] = np.log(df["price"] / df["realized_price"])

onchain_columns = [col for col in pd.read_csv("data/onchain_metrics_all.csv").columns if col != "date"]
direction_map = {}

for column in sorted(onchain_columns):
    if column in df.columns:
        train_data = df.loc[train_mask, [column, "deviation"]].dropna()
        if len(train_data) > 30:
            correlation, _ = spearmanr(train_data[column], train_data["deviation"])
            # true means higher value for current on-chain metric implies BTC overvalued
            direction_map[column] = bool(correlation > 0)

# store direction map into file for overreaction file to use
with open("data/direction_map.json", "w") as file:
    json.dump(direction_map, file, indent = 2)

print(f"Saved json with {len(direction_map)} metrics")
print("First few:", list(direction_map.items())[:5])