import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

# loads in the fully merged data (with on-chain metrics, price data, etc.)
df = pd.read_csv("data/merged_data.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date
df = df.sort_values("date").reset_index(drop = True)

# 60/20/20 chronological train/val/test split (by days)
total_days = len(df)
train_end_index = int(total_days * 0.60)
val_end_index = int(total_days * 0.80)

train_mask = df.index < train_end_index

print(f"Train: {train_end_index:,} days, Val: {val_end_index - train_end_index - 1:,} days, Test: {total_days - val_end_index:,} days")

# loads in direction map: on-chain metric key to bool val where true means higher value for metric implies BTC overvalued and vice versa
with open("data/direction_map.json", "r") as file:
    direction_map = json.load(file)

# gets all on-chain columns (metrics) from direction map
onchain_columns = list(direction_map.keys())
print(f"Found {len(onchain_columns)} on-chain metrics")
print(onchain_columns)

for column in onchain_columns:
    if column in df.columns:
        train_data_values = df.loc[train_mask, column].dropna()
        if len(train_data_values) > 0:
            # normalize columns to have mean 0, std 1 for future ML model
            mean = train_data_values.mean()
            std = train_data_values.std()
            if std > 1e-8:
                df[f"{column}_norm"] = (df[column] - mean) / std
            else:
                print(f"Dropping {column} — near-zero std ({std:.6f})")


            # BINNING LOGIC NO LONGER USED (NOW JUST FOR REFERNECE TO MILESTONE IDEA): NOW USE PURE NORMALIZED ON-CHAIN METRICS
            # low val gives 33rd percentile of this metric in the train data
            low_val = train_data_values.quantile(0.33)
            # high val gives 67th percentile of this metric in the train data
            high_val = train_data_values.quantile(0.67)

            # gets direction for cur metric from map
            higher_means_overvalued = direction_map[column]

            # 0 for current on chain metric means current on-chain metric implies roughly fair value for BTC
            df[f"{column}_bin"] = 0
            # -1 for current on chain metric means current on-chan metric implies BTC undervalued (uses direction map) and vice versa
            if higher_means_overvalued:
                df.loc[df[column] < low_val, f"{column}_bin"] = -1
                df.loc[df[column] > high_val, f"{column}_bin"] = 1
            else:
                df.loc[df[column] < low_val, f"{column}_bin"] = 1
                df.loc[df[column] > high_val, f"{column}_bin"] = -1

# calculates fair value metric from all on-chain metric (ranges from -1 to 1 where -1 very undervalued, 0 fair, 1 very overvalued)
value_cols = [column for column in df.columns if column.endswith("_bin")]
df["implied_fair_value"] = df[value_cols].mean(axis = 1)

# compute deviation between price and realized price
df["deviation"] = np.log(df["price"] / df["realized_price"])

# ranks today's deviation against prev 44 days
df["dev_rank"] = df["deviation"].expanding(min_periods = 45).rank(pct = True)
df = df.sort_values("date").reset_index(drop=True)

# fill first 44 days with 0.5
df["dev_rank"] = df["dev_rank"].fillna(0.5)

df["overreaction"] = 0
df.loc[df["dev_rank"] > 0.93,  "overreaction"] = 1   
df.loc[df["dev_rank"] < 0.07,  "overreaction"] = 1   

print(f"\nOverreaction happens ({df['overreaction'].mean():.2%} of days)")
print("Balance by year:")
print(df.groupby(pd.to_datetime(df["date"]).dt.year)["overreaction"].mean().round(4))

# save final csv
df.to_csv("data/final_labeled_data.csv", index=False)








fig, ax1 = plt.subplots(figsize = (16, 11))

# implied fair value (by binned on-chain metrics) on the left axis
ax1.plot(df["date"], df["implied_fair_value"], label = "Implied Fair Value Score", color = "steelblue", linewidth = 1.5)
ax1.axhline(y = 0, color = "black", linestyle = "--", alpha = 0.6, label = "Fair Value (0)")
ax1.set_ylabel("Implied Fair Value Score\n(-1 = strongly undervalued, +1 = strongly overvalued)", fontsize = 15)
ax1.set_xlabel("Date", fontsize = 15)

# dev_rank on right axis
ax2 = ax1.twinx()
ax2.plot(df["date"], df["dev_rank"], label = "Dev Rank", color = "gray", linewidth = 0.9, alpha = 0.65)
ax2.fill_between(df["date"], 0, df["dev_rank"].clip(upper = 0.07),
                 color = "seagreen", alpha = 0.3, label = "Undervalued Overreaction (dev_rank < 0.07)")
ax2.fill_between(df["date"], 1, df["dev_rank"].clip(lower = 0.93),
                 color = "darkorange", alpha = 0.3, label = "Overvalued Overreaction (dev_rank > 0.93)")
ax2.set_ylabel("Dev Rank\n(0 = historically low vs realized price, 1 = historically high)", fontsize = 15)
ax2.set_ylim(0, 1)

# bigger tick numbers on both axes
ax1.tick_params(axis = "both", labelsize = 13)
ax2.tick_params(axis = "both", labelsize = 13)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc = "upper left", fontsize = 13)

plt.title("Implied Fair Value Score vs Price Deviation Rank Over Time", fontsize = 20, pad = 20)
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.savefig("implied_fair_value_over_time.png", dpi = 1000, bbox_inches = "tight")