"""
PM2.5 Air Quality Prediction using LSTM and ANN
================================================
Goal   : Predict the PM2.5 pollution level of the NEXT hour using the
         previous 24 hours of weather + pollution data (Beijing, 2010-2014).
Models : 1) ANN  (simple fully-connected network)
         2) LSTM (recurrent network that understands time sequences)
Metrics: MSE (Mean Squared Error) and MAE (Mean Absolute Error)

Run    : python pm25_prediction.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # lets us save plots without a screen
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ---- Reproducibility: same random numbers every run -> same results ----
np.random.seed(42)
tf.random.set_seed(42)

os.makedirs("results", exist_ok=True)
WINDOW = 24          # use the last 24 hours to predict the next hour

# ---------------------------------------------------------------------
# STEP 1: LOAD DATA
# ---------------------------------------------------------------------
df = pd.read_csv("data/pollution.csv")
print("Raw data shape:", df.shape)

# The UCI file has separate year/month/day/hour columns -> combine into one
# proper timestamp and use it as the index (row label).
df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
df = df.set_index("date")

# Keep only the pollution value + weather columns and give them clear names.
df = df[["pm2.5", "DEWP", "TEMP", "PRES", "cbwd", "Iws", "Is", "Ir"]]
df.columns = ["pollution", "dew", "temp", "press", "wnd_dir", "wnd_spd", "snow", "rain"]
print(df.head())

# ---------------------------------------------------------------------
# STEP 2: PREPROCESSING
# ---------------------------------------------------------------------
# 2a) Missing-value handling.
#     'pollution' is empty (NA) for some hours. The first 24 hours of the file
#     have no reading at all, so we drop those leading rows. For the remaining
#     gaps we use forward-fill (copy the last known reading) - a sensible
#     choice for time series because pollution changes smoothly.
print("\nMissing values before cleaning:\n", df.isna().sum()[df.isna().sum() > 0])
first_valid = df["pollution"].first_valid_index()
df = df.loc[first_valid:]
df = df.ffill()
print("Missing values after cleaning :", int(df.isna().sum().sum()))

# 2b) 'wnd_dir' (wind direction) is text (NE, SE, cv...). Neural networks need
#     numbers, so we label-encode it.
df["wnd_dir"] = LabelEncoder().fit_transform(df["wnd_dir"])

# 2c) Put 'pollution' as the first column (it's our target).
cols = ["pollution"] + [c for c in df.columns if c != "pollution"]
df = df[cols]

# 2d) MinMax scaling: squeeze every column to the range 0..1.
#     Neural nets train much better when features have a similar scale.
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(df.values)

# ---------------------------------------------------------------------
# STEP 3: CREATE SLIDING WINDOWS
# ---------------------------------------------------------------------
# For every hour t we build:
#   X = data of hours (t-24 ... t-1)   -> shape (24, n_features)
#   y = pollution at hour t            -> single number
def make_windows(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i, :])    # previous 24 hours, all features
        y.append(data[i, 0])               # next hour pollution (column 0)
    return np.array(X), np.array(y)

X, y = make_windows(scaled, WINDOW)
n_features = X.shape[2]

# ---------------------------------------------------------------------
# STEP 4: TRAIN / TEST SPLIT (chronological!)
# ---------------------------------------------------------------------
# For time series we must NOT shuffle: we train on the past (first 80 %)
# and test on the future (last 20 %). Shuffling would leak future info.
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")

# ---------------------------------------------------------------------
# STEP 5: DEFINE THE MODELS
# ---------------------------------------------------------------------
def build_ann():
    """ANN: flattens the 24x8 window into one long vector and feeds it
    through dense layers. It has NO notion of time order."""
    m = models.Sequential([
        layers.Input(shape=(WINDOW, n_features)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),                      # 1 output = next-hour PM2.5
    ], name="ANN")
    m.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return m

def build_lstm():
    """LSTM: reads the 24 hours one after another and keeps a 'memory',
    so it can learn trends like 'pollution has been rising for 5 hours'."""
    m = models.Sequential([
        layers.Input(shape=(WINDOW, n_features)),
        layers.LSTM(50),
        layers.Dense(1),
    ], name="LSTM")
    m.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return m

# ---------------------------------------------------------------------
# STEP 6: TRAIN + EVALUATE
# ---------------------------------------------------------------------
def inverse_pm25(values):
    """Undo the MinMax scaling for the pollution column only, so the
    errors are reported in real units (ug/m3)."""
    dummy = np.zeros((len(values), df.shape[1]))
    dummy[:, 0] = values
    return scaler.inverse_transform(dummy)[:, 0]

results, predictions, histories = {}, {}, {}
for name, builder in [("ANN", build_ann), ("LSTM", build_lstm)]:
    print(f"\n===== Training {name} =====")
    model = builder()
    model.summary()
    # EarlyStopping stops training when validation loss stops improving
    # (prevents over-fitting and saves time).
    stop = callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                   restore_best_weights=True)
    hist = model.fit(X_train, y_train, epochs=20, batch_size=72,
                     validation_split=0.1, shuffle=False,
                     callbacks=[stop], verbose=2)
    histories[name] = hist.history

    pred_scaled = model.predict(X_test, verbose=0).ravel()
    pred = inverse_pm25(pred_scaled)             # back to real PM2.5 units
    actual = inverse_pm25(y_test)

    results[name] = {
        "MSE": float(mean_squared_error(actual, pred)),
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
    }
    predictions[name] = pred
    print(f"{name}: MSE={results[name]['MSE']:.2f}  MAE={results[name]['MAE']:.2f}")

# Naive baseline: "next hour = this hour". Any good model must beat this.
naive = inverse_pm25(X_test[:, -1, 0])
results["Naive baseline (previous hour)"] = {
    "MSE": float(mean_squared_error(actual, naive)),
    "MAE": float(mean_absolute_error(actual, naive)),
    "RMSE": float(np.sqrt(mean_squared_error(actual, naive))),
}

# ---------------------------------------------------------------------
# STEP 7: SAVE RESULTS + PLOTS
# ---------------------------------------------------------------------
with open("results/metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nFINAL RESULTS (test set, units: ug/m3)")
print(pd.DataFrame(results).T.round(2))

# Plot 1: training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, h in histories.items():
    ax[0].plot(h["loss"], label=f"{name} train")
    ax[1].plot(h["val_loss"], label=f"{name} validation")
ax[0].set_title("Training loss (MSE)"); ax[1].set_title("Validation loss (MSE)")
for a in ax: a.set_xlabel("Epoch"); a.legend()
plt.tight_layout(); plt.savefig("results/training_curves.png", dpi=120); plt.close()

# Plot 2: predictions vs actual for the first 200 test hours
n = 200
plt.figure(figsize=(12, 4.5))
plt.plot(actual[:n], label="Actual", color="black", linewidth=2)
plt.plot(predictions["ANN"][:n], label="ANN", alpha=0.8)
plt.plot(predictions["LSTM"][:n], label="LSTM", alpha=0.8)
plt.title("PM2.5 prediction vs actual (first 200 test hours)")
plt.xlabel("Hour"); plt.ylabel("PM2.5 (ug/m3)"); plt.legend()
plt.tight_layout(); plt.savefig("results/predictions.png", dpi=120); plt.close()

# Plot 3: metric comparison bar chart
names = ["ANN", "LSTM"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
ax[0].bar(names, [results[n]["MSE"] for n in names], color=["#4c72b0", "#dd8452"])
ax[0].set_title("MSE (lower is better)")
ax[1].bar(names, [results[n]["MAE"] for n in names], color=["#4c72b0", "#dd8452"])
ax[1].set_title("MAE (lower is better)")
plt.tight_layout(); plt.savefig("results/model_comparison.png", dpi=120); plt.close()
print("\nSaved metrics.json and 3 plots in the results/ folder.")
