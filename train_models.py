import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
import os
import random
import warnings
import optuna
import json

warnings.filterwarnings("ignore")

# setting a seed so results are reproducible
SEED = 2
# use same seed for all random processes
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# just training on cpu (dataset fairly small)
device = "cpu"

# reads in labeled dataset (with overreaction labels), formats date col
df = pd.read_csv("data/final_labeled_data.csv")
df["date"] = pd.to_datetime(df["date"]).dt.date
df = df.sort_values("date").reset_index(drop=True)

# 60/20/20 train/val/test split for data (as in other files)
total_days = len(df)
train_end = int(total_days * 0.6)
val_end   = int(total_days * 0.8)
# sets train/val/test
train_mask = df.index < train_end
val_mask   = (df.index >= train_end) & (df.index < val_end)
test_mask  = df.index >= val_end

# z-score normalize tweet count so training more stable (using z score since on chain metrics also used z score normalization)
tweet_count_mean = df.loc[train_mask, "tweet_count"].mean()
tweet_count_std  = df.loc[train_mask, "tweet_count"].std()
df["tweet_count"] = (df["tweet_count"] - tweet_count_mean) / tweet_count_std
# target var is overreaction label (0 or 1)
y = df["overreaction"].values.astype(float)

print(f"Overreaction percentage on train: ({y[train_mask].mean()*100:.2f}%)")
print(f"Overreaction percentage on val: ({y[val_mask].mean()*100:.2f}%)")
print(f"Overreaction percentage on test: ({y[test_mask].mean()*100:.2f}%)")

# target rate is what we want overreaction prediction amount to be (arbitrary)
TARGET_RATE = 0.20
# dont want overreaction rate that is less than 5% or greater than 60% (based on train distribution)
MIN_RATE = 0.05
MAX_RATE = 0.60
# window size sets rolling window amount in window technique used later
WINDOW_SIZE = 45

# all on-chain metrics (~40) are z-score normalized
# onchain_norm_cols = [col for col in df.columns if col.endswith("_norm")]
onchain_norm_cols = [
    col for col in df.columns if col.endswith("_norm") and col != "realized_price_norm"
]
# only two features for sentiment data: mean_compound giving average sentiment on a given day (-1 to 1) and tweet_count (now normalized)
sentiment_cols = ["mean_compound", "tweet_count"]

# have 3 models: one using just sentiment features, one using just on-chain data, one using both (multimodal)
feature_sets = {
    "sentiment_only": sentiment_cols,
    "onchain_only": onchain_norm_cols,
    "multimodal": sentiment_cols + onchain_norm_cols
}

# ensures convolution at time t only uses current and past inputs (never future ones)
class CausalConvolution1d(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, dilation):
        super().__init__()
        # computes how much left padding is needed so convolution doesnt see future values
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size, dilation = dilation, padding = 0)

    # adds 0's only to left side of sequence
    def forward(self, x):
        x = F.pad(x, (self.pad, 0))
        return self.conv(x)

class TCNBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, dilation, dropout):
        super().__init__()
        # have two causal convolutions each with batch norm, dropout (for regularization / robustness), and relu activation
        self.conv1 = CausalConvolution1d(input_channels, output_channels, kernel_size, dilation)
        self.conv2 = CausalConvolution1d(output_channels, output_channels, kernel_size, dilation)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.BatchNorm1d(output_channels)
        self.norm2 = nn.BatchNorm1d(output_channels)

        # have residual connections to ensure more stable gradients (adds residual input to output)
        self.residual = nn.Conv1d(input_channels, output_channels, kernel_size = 1) if input_channels != output_channels else nn.Identity()

    def forward(self, x):
        # apply relu and dropout
        output = self.relu(self.norm1(self.conv1(x)))
        output = self.dropout(output)
        output = self.relu(self.norm2(self.conv2(output)))
        output = self.dropout(output)
        # adds residual then take relu activation
        return self.relu(output + self.residual(x))


class TCN(nn.Module):
    def __init__(self, num_features, num_channels, kernel_size = 3, dropout = 0.2):
        super().__init__()
        layers = []
        # stacks multiple layers with increasing dilation to capture long range dependencies
        for i, output_channel in enumerate(num_channels):
            if i == 0:
                input_channel = num_features
            else:
                input_channel = num_channels[i - 1]
            # exponential increases
            dilation = 2 ** i
            layers.append(TCNBlock(input_channel, output_channel, kernel_size, dilation, dropout))
        
        # last linear layer maps last feature representation to one output value 
        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], 1)

    def forward(self, x):
        x = x.transpose(1, 2)
        # pass through the TCN blocks, take last timestep features
        x = self.network(x)
        x = x[:, :, -1]
        # linear layer gives back scalar prediction from TCN
        return self.linear(x).squeeze(-1)


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, seq_len = 30):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.X) - self.seq_len)

    def __getitem__(self, idx):
        return self.X[idx:idx + self.seq_len], self.y[idx + self.seq_len]


def find_best_threshold(predictions_arr, trues_arr):
    best_score = -1
    best_threshold = 0.5
    best_rate = 0.0
    
    # try many thresholds from 0.05 to 0.95
    for threshold in np.arange(0.05, 0.95, 0.005):
        # converts prediction_arr to labels (0/1) based on cur threshold
        labels = (predictions_arr > threshold)
        # rate gives number of overreaction labels with cur threshold
        rate = labels.mean()
        # if cur threshold gives valid overreaction rate 
        if MIN_RATE <= rate <= MAX_RATE:
            f1 = f1_score(trues_arr, labels, zero_division = 0)
            # penalize thresholds that give a rate far from target rate
            rate_deviation_penalty = abs(rate - TARGET_RATE)
            score = f1 / (1 + 10 * rate_deviation_penalty)
            
            # update new best info
            if score > best_score:
                best_score = score
                best_rate = rate
                best_threshold = threshold

    # if no valid threshold (that gives rate in range) or the best rate still far from target
    if best_score == -1 or abs(best_rate - TARGET_RATE) > 0.08:
        # set it so that roughly target rate percentage of predictions are positive using quantile if no best threshold
        best_threshold = float(np.quantile(predictions_arr, 1 - TARGET_RATE))
    
    final_f1 = f1_score(trues_arr, predictions_arr > best_threshold, zero_division = 0)
    return best_threshold, final_f1

def sliding_window_threshold(predictions_arr, val_predictions_arr, window_size = WINDOW_SIZE):
    # initial window for test set starts with latest window_size predictions in val set
    window = list(val_predictions_arr[-window_size:])

    y_predictions_binary = np.zeros(len(predictions_arr), dtype = int)

    for i, probability in enumerate(predictions_arr):
        threshold = np.quantile(window, 1 - TARGET_RATE)
        y_predictions_binary[i] = int(probability > threshold)

        # add current probability after predicting to avoid data leakage
        window.append(probability)
        # remove first elem in window if window now too large (preserve window size)
        if len(window) > window_size:
            window.pop(0)

    return y_predictions_binary

def objective(trial, X_train, y_train, X_val, y_val, name):
    # sequence length set between 20 and 60 (found via optuna trials)
    seq_len = trial.suggest_int("seq_len", 20, 60)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log = True)
    # drouput for robustness / regularization
    dropout = trial.suggest_float("dropout", 0.2, 0.5)
    num_layers = trial.suggest_int("num_layers", 1, 5)
    channels = trial.suggest_int("channels", 16, 256, step = 16)
    kernel_size = trial.suggest_int("kernel_size", 1, 7, step = 1)

    # pos_count gives number of overrreaction labels in train data
    pos_count = y_train.sum()
    # increases importance of (rare) overreaction class (capped at 2.5)
    weight_pos = min(2.5, (len(y_train) - pos_count) / pos_count if pos_count > 0 else 1.0)

    train_ds = TimeSeriesDataset(X_train, y_train, seq_len)
    val_ds   = TimeSeriesDataset(X_val, y_val, seq_len)

    effective_len = len(train_ds)
    weights = [weight_pos if y_train[i + seq_len] == 1 else 1.0 for i in range(effective_len)]

    # oversamples overreaction examples during training to handle class imbalance
    sampler = WeightedRandomSampler(weights, effective_len, replacement = True, generator = torch.Generator().manual_seed(SEED))

    # train_dl uses sampler for balanced batches
    train_dl = DataLoader(train_ds, batch_size = 64, sampler = sampler)
    # no oversampling on val
    val_dl = DataLoader(val_ds, batch_size = 64)

    # initialize TCN model with below params
    model = TCN(
        X_train.shape[1],
        num_channels = [channels] * num_layers,
        kernel_size = kernel_size,
        dropout = dropout
    ).to(device)

    # adam optimizer for hyperparam updates
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight = torch.tensor([weight_pos]).to(device))

    # patience of 10 for early stopping
    PATIENCE = 10
    patience_count = 0
    best_val_f1 = 0.0
    best_threshold = 0.5
    best_epoch = 0

    # run 200 epochs before early stopping to try to converge
    for epoch in range(200):
        model.train()
        for x, y in train_dl:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            # clip gradient for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        predictions = [] 
        trues = []


        with torch.no_grad():
            for x, y in val_dl:
                x = x.to(device)
                output = model(x)
                cur = torch.sigmoid(output).cpu().numpy()
                predictions.extend(cur)
                trues.extend(y.cpu().numpy())

        preds_arr = np.array(predictions)
        threshold, val_f1 = find_best_threshold(preds_arr, trues)
        
        # update if new best val f1 score
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_threshold = threshold
            best_epoch = epoch
            patience_count = 0
        else:
            patience_count += 1
            # early stopping condition met
            if patience_count >= PATIENCE:
                break

    prediction_rate = (np.array(predictions) > best_threshold).mean() * 100
    print(f"Trial. Val F1 Score: {best_val_f1:.4f}, threshold = {best_threshold:.3f}, overreaction prediction rate: {prediction_rate:.1f}%, stopped at epoch {epoch + 1}, best epoch: {best_epoch+1}")

    trial.set_user_attr("best_epoch", int(best_epoch))
    trial.set_user_attr("best_threshold", float(best_threshold))
    return best_val_f1



def train_final_and_evaluate(name, X_train, y_train, X_val, y_val, X_test, y_test, params):
    # load in all otpimal hyperparams after Optuna trials
    learning_rate = params["learning_rate"]
    seq_len = params["seq_len"]
    dropout = params["dropout"]
    num_layers = params["num_layers"]
    channels = params["channels"]
    kernel_size = params["kernel_size"]
    best_epoch = params["best_epoch"]

    pos_count = y_train.sum()
    weight_pos = min(2.5, (len(y_train) - pos_count) / pos_count if pos_count > 0 else 1.0)

    # now training on both train and val
    X_trainval_combined = np.concatenate([X_train, X_val])
    y_trainval_combined = np.concatenate([y_train, y_val])

    # all below is same as before but just for train + val
    trainval_ds = TimeSeriesDataset(X_trainval_combined, y_trainval_combined, seq_len)
    val_ds = TimeSeriesDataset(X_val, y_val, seq_len)
    test_ds = TimeSeriesDataset(X_test, y_test, seq_len)

    effective_len = len(trainval_ds)
    weights = [weight_pos if y_trainval_combined[i + seq_len] == 1 else 1.0 for i in range(effective_len)]

    sampler = WeightedRandomSampler(weights, effective_len, replacement = True, generator = torch.Generator().manual_seed(SEED))

    trainval_dl = DataLoader(trainval_ds, batch_size=64, sampler=sampler)
    val_dl = DataLoader(val_ds, batch_size=64, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=64, num_workers=0)

    model = TCN(
        X_train.shape[1],
        num_channels = [channels] * num_layers,
        kernel_size = kernel_size,
        dropout = dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight = torch.tensor([weight_pos]).to(device))

    # models saves model params for each model, predictions saves predictions for each model
    os.makedirs("predictions", exist_ok = True)
    os.makedirs("models", exist_ok = True)

    print(f"Final training on train and val for {best_epoch + 1} epochs (no early stopping here).")
    # all still same as before but without early stopping now (train for 50% more epochs than originally stopped at since now have more data)
    for _ in range(int(best_epoch * 1.5) + 1):
        model.train()
        for x, y in trainval_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # saves respective model in model dir
    torch.save({x: v.cpu().clone() for x, v in model.state_dict().items()},
               f"models/{name}_best.pth")

    # collect val predictionss to start the sliding window on test
    model.eval()
    val_predictions = [] 
    val_trues = []
    with torch.no_grad():
        for x, y in val_dl:
            x = x.to(device)
            output = model(x)
            cur = torch.sigmoid(output).cpu().numpy()
            val_predictions.extend(cur)
            val_trues.extend(y.cpu().numpy())
    val_preds_arr = np.array(val_predictions)

    # collect test predictions
    predictions = []
    trues = []
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(device)
            output = model(x)
            cur = torch.sigmoid(output).cpu().numpy()
            predictions.extend(cur)
            trues.extend(y.cpu().numpy())

    preds_arr = np.array(predictions)
    trues_arr = np.array(trues)

    # sliding window computes threshold from recent window so roughly get target rate of overreact predictions
    y_pred_bin = sliding_window_threshold(preds_arr, val_preds_arr, window_size = WINDOW_SIZE)

    # calculate various performance stats on test set
    test_accuracy = accuracy_score(trues_arr, y_pred_bin)
    test_precision = precision_score(trues_arr, y_pred_bin, zero_division=0)
    test_recall    = recall_score(trues_arr, y_pred_bin, zero_division=0)
    test_prediction_rate = y_pred_bin.mean() * 100
    test_f1_score = f1_score(trues_arr, y_pred_bin, zero_division = 0)
    confusion_matrix_var = confusion_matrix(trues_arr, y_pred_bin)

    # save all prediciions for each model to csv for future potential analysis
    pd.DataFrame({
        "y_true":      trues,
        "y_pred_probability": predictions,
        "y_pred_label":  y_pred_bin
    }).to_csv(f"predictions/{name}_test_predictions.csv", index=False)

    print(f"Test Set —— F1: {test_f1_score:.4f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f} "
          f", Accuracy: {test_accuracy:.4f}, Overreaction prediction rate: {test_prediction_rate:.1f}% (using sliding window)")

    print("Baselines (always predict all overreact or never overreact)")
    y_pred_always_0 = np.zeros_like(trues_arr)
    f1_0   = f1_score(trues_arr, y_pred_always_0, zero_division = 0)
    prec_0 = precision_score(trues_arr, y_pred_always_0, zero_division = 0)
    rec_0  = recall_score(trues_arr, y_pred_always_0, zero_division = 0)
    acc_0  = accuracy_score(trues_arr, y_pred_always_0)
    print(f"Always predict no overreact. Test Set —— F1: {f1_0:.4f}, Precision: {prec_0:.4f}, Recall: {rec_0:.4f}, Accuracy: {acc_0:.4f},  Overreaction prediction rate: 0.0%")

    y_pred_always_1 = np.ones_like(trues_arr)
    f1_1   = f1_score(trues_arr, y_pred_always_1, zero_division = 0)
    prec_1 = precision_score(trues_arr, y_pred_always_1, zero_division = 0)
    rec_1  = recall_score(trues_arr, y_pred_always_1, zero_division = 0)
    acc_1  = accuracy_score(trues_arr, y_pred_always_1)
    print(f" Always predict overreact. Test Set —— F1: {f1_1:.4f}, Precision: {prec_1:.4f}, Recall: 1.0000 , Accuracy: {acc_1:.4f}, Overreaction prediction rate: 100.0%")

    return {
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_accuracy": test_accuracy,
        "overreaction_prediction_rate": test_prediction_rate,
        "test_f1_score": test_f1_score,
        "confusion_matrix": confusion_matrix_var.tolist()
    }

results = {}

for cur_model_name, cols in feature_sets.items():
    print(f"Now on {cur_model_name} model")

    X = df[cols].values
    y = df["overreaction"].values.astype(float)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val   = X[val_mask],   y[val_mask]
    X_test, y_test  = X[test_mask],  y[test_mask]

    study = optuna.create_study(
        direction="maximize",
        sampler = optuna.samplers.TPESampler(seed = SEED)
    )

    # run 100 trials of optuna to find optimal hyperparams for each model
    study.optimize(lambda t: objective(t, X_train, y_train, X_val, y_val, cur_model_name), n_trials = 100)

    best_params = study.best_params
    best_params["best_epoch"] = study.best_trial.user_attrs["best_epoch"]
    print(f"Best parameters: {best_params}")

    test_summary_metrics = train_final_and_evaluate(
        cur_model_name, X_train, y_train, X_val, y_val, X_test, y_test, best_params
    )

    results[cur_model_name] = {
        "best_params": best_params,
        **test_summary_metrics
    }

print("Final results on test set: ")

for cur_model_name, r in results.items():
    print(f"{cur_model_name:15} F1 Score: {r['test_f1_score']:.4f}, Precision: {r['test_precision']:.4f}, Recall: {r['test_recall']:.4f}, Accuracy: {r['test_accuracy']:.4f}, Overreaction prediction rate: {r['overreaction_prediction_rate']:.1f}%")

with open("model_results_full.json", "w") as f:
    json.dump(results, f, indent = 4)