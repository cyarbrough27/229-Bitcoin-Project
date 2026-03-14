import pandas as pd

# loads in average daily sentiment score for tweets from 2018-2022
df = pd.read_csv("data/daily_sentiment.csv")

df["date"] = pd.to_datetime(df["date"])

# get all days from 2018-2022 fo fill in missing data
entire_range = pd.date_range(start = "2018-01-01", end = "2022-12-31", freq = "D")

# fill in missing days with 0 (entire 2020 missing)
df_filled = df.set_index("date").reindex(entire_range, fill_value = 0)

df_filled.index.name = "date"
df_filled = df_filled.reset_index()

print("Shape: ", df_filled.shape)
df_filled.to_csv("data/daily_sentiment_filled.csv", index = False)