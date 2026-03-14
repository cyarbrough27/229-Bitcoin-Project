# needed imports to load data
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings
import numpy as np
from tqdm import tqdm
warnings.filterwarnings("ignore")

tweets_data_path = "data/raw_tweets.csv"
# loads in Vader sentiment model
analyzer = SentimentIntensityAnalyzer()

daily_chunks = []
chunksize = 100000

# print out number of chunks we have (also stores for tqdm progress bar)
with open(tweets_data_path, "r", encoding = "utf-8", errors = "ignore") as f:
    total_lines = sum(1 for _ in f)
total_data_rows = total_lines - 1
total_chunks = (total_data_rows + chunksize - 1) // chunksize
print(f"Will process about {total_chunks:,} chunks\n")

chunks_to_process = pd.read_csv(
    tweets_data_path,
    chunksize = chunksize,
    low_memory = False,
    on_bad_lines = "skip",
    encoding = "utf-8",
    sep = ";",
    engine = "c"
)

# since file is very large, load it in chunks
for chunk in tqdm(chunks_to_process, total = total_chunks, desc = "Processing chunks", unit = "chunk"):
    # format date col consistently, drop any NAs
    chunk["date"] = pd.to_datetime(chunk["date"], errors = "coerce")
    chunk = chunk.dropna(subset=["date"])
    # only care about data from 2018 to 2022
    chunk = chunk[(chunk["date"].dt.year >= 2018) & (chunk["date"].dt.year <= 2022)]

    if chunk.empty:
        continue

    chunk["date"] = chunk["date"].dt.date

    # computes sentiment value from tweet
    chunk["compound"] = chunk["text"].astype(str).apply(lambda x: analyzer.polarity_scores(x)["compound"])
    chunk["compound"] = pd.to_numeric(chunk["compound"], errors = "coerce")

    # averages for each day, adds average to daily_chunks list
    daily_agg = chunk.groupby("date").agg(mean_compound = ("compound", "mean"), tweet_count = ("compound", "count")).reset_index()
    daily_chunks.append(daily_agg)

daily_sentiment = pd.concat(daily_chunks, ignore_index=True)

# average sentiment by each day
daily_sentiment = (
    daily_sentiment.groupby("date")
    .apply(lambda x: pd.Series({
        "mean_compound": np.average(x["mean_compound"], weights = x["tweet_count"]),
        "tweet_count": x["tweet_count"].sum()
    }))
    .reset_index()
)

daily_sentiment["date"] = pd.to_datetime(daily_sentiment["date"])
daily_sentiment = daily_sentiment.set_index("date").sort_index()

print(daily_sentiment.head())

# store average per day in seperate csv file
output_path = "data/daily_sentiment.csv"
daily_sentiment = daily_sentiment.reset_index()       
daily_sentiment.to_csv(output_path, index = False)

print(f"Saved daily sentiment to {output_path}")
print(f"{len(daily_sentiment):,} rows ({daily_sentiment["date"].min().date()} to {daily_sentiment["date"].max().date()})")