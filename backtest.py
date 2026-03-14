import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

# load the labeled data (with predictions, price data, etc.)
df = pd.read_csv("data/final_labeled_data.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date
df = df.sort_values("date").reset_index(drop = True)

# 60/20/20 train/val/test split
total_days = len(df)
train_end = int(total_days * 0.6)
val_end = int(total_days * 0.8)
test_df = df.iloc[val_end:].copy().reset_index(drop = True)

# 0.2% round trip fee per trade (includes estimated slippage, etc): assumed, apply to every transaction
FEE = 0.002

# set to the BTC price column in the data for backtesting
price_col = "price"

with open("model_results_full.json", "r") as f:
    results = json.load(f)

print(f"Test set period: {test_df['date'].iloc[0]} to {test_df['date'].iloc[-1]}")
print(f"Models available: {list(results.keys())}\n")

print("Learned Strategy (go long all overreact and deemed undervalued) by dev_rank")
print("Trade all overreacts baseline = trades every day model flags overreaction (both directions, always long)")
print("Buy & Hold = bought at start of test set, sold at end (also equivalent to trading everyday if no slippage, transaction costs, etc.)\n")
print(f"{'Model':<15} | {'Trades':>6} | {'Win Rate':>8} | {'Strategy':>10} | {'All overreact':>14} | {'Buy & Hold':>10} | {'Sharpe':>6}")

# collect daily portfolio values for each model type for plotting
equity_curves = {}
strategy_metrics = {}

# loop over all the model types (sentiment only, on-chain only, multimodal)
for model_type in list(results.keys()):
    prediction_path = f"predictions/{model_type}_test_predictions.csv"

    prediction_df = pd.read_csv(prediction_path)

    # ensures model cant make prediction for first seq_len days of test data
    seq_len = results[model_type]["best_params"]["seq_len"]
    aligned_test = test_df.iloc[seq_len:].reset_index(drop = True)

    assert len(prediction_df) == len(aligned_test), (f"{model_type}: pred length {len(prediction_df)} does not equal aligned_test length {len(aligned_test)}")
    aligned_test = pd.concat([aligned_test, prediction_df.reset_index(drop=True)], axis=1)

    # learned model strategy using predicted overreact label and undervalue signal to go long
    money = 1.0
    daily_equity = [1.0]
    returns = []
    for i in range(len(aligned_test) - 1):
        model_predicted_overreaction = aligned_test.loc[i, "y_pred_label"] == 1
        undervalued_signal = aligned_test.loc[i, "dev_rank"] < 0.07
        # need both conditions here to go long
        if model_predicted_overreaction and undervalued_signal:
            daily_return = (aligned_test.loc[i + 1, price_col] / aligned_test.loc[i, price_col]) - 1
            # simulate reinvesting all capital each trade (for simplicity)
            money *= (1 + daily_return - FEE)
            returns.append(daily_return)
        daily_equity.append(money)
    equity_curves[model_type] = {
        "dates": aligned_test["date"].tolist(),
        "strategy": daily_equity,
        "buy_and_hold": [(x / aligned_test[price_col].iloc[0] - 1 - FEE) * 100 for x in aligned_test[price_col].values]
    }

    # started with 1 (choice of 1 doesnt matter, could be 100,000 and below results still same)
    total_strategy_return = money - 1
    # calculates number of times we turned a profit that we traded
    win_rate = np.mean(np.array(returns) > 0)
    # calculates number of times we traded
    n_trades = len(returns)

    all_daily_returns = []
    for i in range(len(aligned_test) - 1):
        model_predicted_overreaction = aligned_test.loc[i, "y_pred_label"] == 1
        undervalued_signal = aligned_test.loc[i, "dev_rank"] < 0.07
        if model_predicted_overreaction and undervalued_signal:
            all_daily_returns.append((aligned_test.loc[i + 1, price_col] / aligned_test.loc[i, price_col]) - 1 - FEE)
        else:
            # no return if didnt trade
            all_daily_returns.append(0.0)  
    # calculate sharpe ratio using daily returns
    all_daily_returns = np.array(all_daily_returns)
    sharpe = (np.mean(all_daily_returns) / np.std(all_daily_returns)) * np.sqrt(365) if np.std(all_daily_returns) > 0 else 0.

    # tracks performance metrics for each model to graph later
    strategy_metrics[model_type] = {
        "sharpe": sharpe,
        "win_rate": win_rate * 100,
        "number_trades": n_trades
    }

    # trade every predicted overreaction, always long regarldess of undervalue/overvalue signal (test to see if that signal is meaningful for trading)
    trade_all_overreacts_return = 1.0
    for i in range(len(aligned_test) - 1):
        if aligned_test.loc[i, "y_pred_label"] == 1:
            daily_return = (aligned_test.loc[i + 1, price_col] / aligned_test.loc[i, price_col]) - 1
            trade_all_overreacts_return *= (1 + daily_return - FEE)
    trade_all_overreacts_return = trade_all_overreacts_return - 1

    # buy and hold (buy on first day of test set, sell on last)
    buy_and_hold_return = (aligned_test[price_col].iloc[-1] / aligned_test[price_col].iloc[0]) - 1 - FEE

    print(f"{model_type:<15} | {n_trades:>6} | {win_rate*100:>7.1f}% | {total_strategy_return*100:>9.2f}% | {trade_all_overreacts_return*100:>13.2f}% | {buy_and_hold_return*100:>9.2f}% | {sharpe:>6.2f}")


# make plot showing equity curves for each model type over test set
plt.rcParams.update({
    "font.size": 16,          
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14
})

plt.figure(figsize = (16, 9))  
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for i, (model_type, data) in enumerate(equity_curves.items()):
    color = colors[i % len(colors)]
    plt.plot(data["dates"], [(x - 1) * 100 for x in data["strategy"]], 
             label = model_type, color = color, linewidth = 2.5)
    plt.plot(data["dates"], data["buy_and_hold"], 
             label = f"Buy & Hold ({model_type} window)", 
             linestyle = "--", color = color, alpha = 0.65, linewidth = 2)

plt.axhline(0, color = "gray", linewidth = 1.3, linestyle = ":")
plt.title("Cumulative Returns Over Test Set")
plt.xlabel("Date")
plt.ylabel("Return (%)")
plt.legend(loc = "upper left")
plt.grid(True, alpha = 0.3)
plt.tight_layout()
plt.savefig("backtest_equity_curves.png", dpi = 1000)
plt.show()


model_types = list(strategy_metrics.keys())
sharpes = [strategy_metrics[x]["sharpe"] for x in model_types]
win_rates = [strategy_metrics[x]["win_rate"] for x in model_types]
n_trades = [strategy_metrics[x]["number_trades"] for x in model_types]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize = (18, 8))

# Sharpe
ax1.bar(model_types, sharpes, color = "steelblue", alpha = 0.75, width = 0.6)
ax1.axhline(0, color = "gray", linewidth = 1.2, linestyle = ":")
ax1.set_title("Sharpe Ratio")
ax1.set_ylabel("Sharpe Ratio")
ax1.tick_params(axis = "x", rotation = 0)

# Win Rate
ax2.bar(model_types, win_rates, color = "darkorange", alpha = 0.75, width = 0.6)
ax2.axhline(50, color = "black", linewidth = 1.3, linestyle = ":", label = "50% baseline")
ax2.set_title("Win Rate")
ax2.set_ylabel("Win Rate (%)")
ax2.legend()

# Number of Trades
ax3.bar(model_types, n_trades, color = "seagreen", alpha = 0.75, width = 0.6)
ax3.set_title("Number of Trades")
ax3.set_ylabel("# Trades")

for ax in (ax1, ax2, ax3):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("Strategy Metrics by Model Type", fontsize = 20, fontweight = "bold")
plt.tight_layout()
plt.savefig("strategy_metrics.png", dpi = 1000)
plt.show()