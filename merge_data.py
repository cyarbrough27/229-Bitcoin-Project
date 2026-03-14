import pandas as pd

# load in sentiment and price data to merge together
sentiment_data = pd.read_csv("data/daily_sentiment_filled.csv")
sentiment_data["date"] = pd.to_datetime(sentiment_data["date"]).dt.date

price_data = pd.read_csv("data/bitcoin-daily-price-performance.csv")
price_data["date"] = pd.to_datetime(price_data["DateTime"], errors = "coerce").dt.date
price_data["price"] = pd.to_numeric(price_data["Bitcoin Price"], errors = "coerce")
price_data["daily performance"] = pd.to_numeric(price_data["Daily Performance"], errors = "coerce")

# only care about data from 2018-2022 (ignore prices outside this range)
price_data = price_data[["date", "price", "daily performance"]].dropna().sort_values("date")
price_data = price_data[(price_data["date"].apply(lambda d: d.year) >= 2018) &
              (price_data["date"].apply(lambda d: d.year) <= 2022)]

# merge sentiment and price data together
merged = sentiment_data.merge(price_data, on = "date", how = "left")

# check for any missing prices, daily performance data
print("Missing prices:", merged["price"].isna().sum())
print("Missing daily performances:", merged["daily performance"].isna().sum())

onchain_data = pd.read_csv("data/onchain_metrics_all.csv")
# converts date col to same format for merge if not already in that
onchain_data["date"] = pd.to_datetime(onchain_data["date"]).dt.date

# only merge dates in onchain data from 2018-2022
merged = merged.merge(onchain_data, on = "date", how = "left")

onchain_columns = [col for col in onchain_data.columns if col != "date"]
# forward fill any missing onchain metrics (no data leakage)
merged[onchain_columns] = merged[onchain_columns].ffill()
# back fill any very early nans if any in onchain metrics (technically mild data leakage but unavoidable and data seems roughly full from 2018-2022)
merged[onchain_columns] = merged[onchain_columns].bfill()

print("Shape after adding on-chain metrics:", merged.shape)

# write the merged data to csv file (this csv has all data: sentiment, prices / daily performance, and on-chain metrics)
merged.to_csv("data/merged_data.csv", index=False)