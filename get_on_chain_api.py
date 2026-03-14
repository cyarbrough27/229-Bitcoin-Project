# imports needed to get on-chain metrics from newhedge api
import requests
import pandas as pd
import time
import os
from dotenv import load_dotenv

# load API_TOKEN var from .env so it does not show in this file
load_dotenv()  
API_TOKEN = os.getenv("API_TOKEN")

# all 40 on-chain metrics: (prefix_query_part, metric_name, column_name) where column_name is how we store it in our data
metrics_list = [
    # Spent Outputs group
    ("average-spent-output-lifespan", "asol", "asol"),
    ("median-spent-output-lifespan", "msol", "msol"),

    # Lifespan group
    ("coin-days-destroyed", "coin_days_destroyed", "coin_days_destroyed"),
    ("liveliness", "liveliness_activity", "liveliness_activity"),
    ("reserve-risk", "reserve_risk", "reserve_risk"),
    ("value-days-destroyed-multiple", "vdd_multiple", "vdd_multiple"),

    # Hot Supply group
    ("hot-supply-btc", "supply_hot_btc", "supply_hot_btc"),
    ("hot-supply-usd", "supply_hot_usd", "supply_hot_usd"),

    # MVRV-Z group
    ("long-term-holder-mvrv-z-score", "mvrv_z_lth", "mvrv_z_lth"),
    ("mvrv-z-score", "mvrv_z", "mvrv_z"),
    ("short-term-holder-mvrv-z-score", "mvrv_z_sth", "mvrv_z_sth"),

    # Realized Loss group
    ("long-term-holder-realized-loss", "realized_loss_lth", "realized_loss_lth"),
    ("realized-loss", "realized_loss", "realized_loss"),
    ("short-term-holder-realized-loss", "realized_loss_sth", "realized_loss_sth"),

    # Realized Price group
    ("long-term-holder-realized-price", "realized_price_lth", "realized_price_lth"),
    ("realized-price", "realized_price", "realized_price"),
    ("short-term-holder-realized-price", "realized_price_sth", "realized_price_sth"),

    # Realized Profit group
    ("long-term-holder-realized-profit", "realized_profit_lth", "realized_profit_lth"),
    ("realized-profit", "realized_profit", "realized_profit"),
    ("short-term-holder-realized-profit", "realized_profit_sth", "realized_profit_sth"),

    # SOPR group
    ("long-term-holder-sopr", "sopr_lth", "sopr_lth"),
    ("short-term-holder-sopr", "sopr_sth", "sopr_sth"),
    ("spent-output-profit-ratio", "sopr", "sopr"),

    # Onchain Supply group
    ("long-term-holder-supply", "supply_lth", "supply_lth"),
    ("percent-supply-in-profit", "supply_in_profit_percent", "supply_in_profit_percent"),
    ("short-term-holder-supply", "supply_sth", "supply_sth"),
    ("total-supply-in-loss", "supply_in_loss", "supply_in_loss"),
    ("total-supply-in-profit", "supply_in_profit", "supply_in_profit"),

    # Supply Dynamics group
    ("long-term-holder-supply-change", "supply_change_lth", "supply_change_lth"),
    ("short-term-holder-supply-change", "supply_change_sth", "supply_change_sth"),

    # MVRV group
    ("mvrv", "mvrv", "mvrv"),
    ("mvrv-lth", "mvrv_lth", "mvrv_lth"),
    ("mvrv-sth", "mvrv_sth", "mvrv_sth"),

    # Net Realized Profit/Loss group
    ("net-realized-profit-loss", "net_realized_profit_loss", "net_realized_profit_loss"),
    ("net-realized-profit-loss-lth", "net_realized_profit_loss_lth", "net_realized_profit_loss_lth"),
    ("net-realized-profit-loss-sth", "net_realized_profit_loss_sth", "net_realized_profit_loss_sth"),

    # Unrealized Profit/Loss group
    ("net-unrealized-profit-loss", "net_unrealized_profit_loss", "net_unrealized_profit_loss"),
    ("short-term-holders-unrealized-loss", "sth_unrealized_loss", "sth_unrealized_loss"),

    # NVT group
    ("network-value-to-transaction-ratio", "nvt_raw", "nvt_ratio"),

    # HODL group
    ("realized-hodl-ratio", "rhold_ratio", "rhodl_ratio"),
]

# will have one dataframe per on-chain metric
all_dataframes = []

# loop over all the on-chain metrics above
for prefix_query_part, metric_name, column_name in metrics_list:
    print(f"Currently gathering {metric_name} from API")
    # gets url for current request following API documentation
    url = f"https://newhedge.io/api/v2/metrics/{prefix_query_part}/{metric_name}?api_token={API_TOKEN}"

    try:
        # make request to API for current metric (one request per metric)
        response = requests.get(url, timeout = 30)
        response.raise_for_status()
        data = response.json()
        
        # formats data for current metric, adds to all_dataframes
        df = pd.DataFrame(data, columns = ["timestamp_ms", column_name])
        df["date"] = pd.to_datetime(df["timestamp_ms"], unit = "ms").dt.date
        df = df[["date", column_name]].drop_duplicates("date").dropna(subset = [column_name])

        all_dataframes.append(df)
        print(f"Successfully added {metric_name} data of length {len(df)} days")
    
    # print error if potential API problems
    except Exception as e:
        print(f"Failed to gather {metric_name} from API: {e}")
    
    # to avoid potential rate limits
    time.sleep(1)

if all_dataframes:
    # merges all the on-chain dataframes together
    merged_df = all_dataframes[0]
    for cur_df in all_dataframes[1:]:
        merged_df = merged_df.merge(cur_df, on = "date", how = "outer")
    merged_df = merged_df.sort_values("date").reset_index(drop = True)

    # outputs merged all on-chain data (for all dates, not filtered to 2018-2022 yet) to csv file
    merged_df.to_csv("data/onchain_metrics_all.csv", index = False)
    print(f"Download finished. Saved {merged_df.shape[0]} days and {merged_df.shape[1]-1} on-chain metrics to data/onchain_metrics_all.csv")
    print("Columns found:", merged_df.columns.tolist())

else:
    print("No data downloaded")