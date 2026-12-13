# 🌫️ PM2.5 Air Quality Prediction (LSTM vs ANN)

Predicts the **next hour's PM2.5** concentration in Beijing from the **previous 24 hours** of pollution + weather data.

## Dataset
[UCI Beijing PM2.5 Data](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) – 43,824 hourly records (2010–2014). Included in `data/pollution.csv`.
Features: PM2.5, dew point, temperature, pressure, wind direction, wind speed, hours of snow, hours of rain.

## Pipeline
1. **Missing values:** 2,067 empty PM2.5 readings → leading empty rows dropped, the rest forward-filled.
2. **Encoding:** wind direction (text) → numbers with `LabelEncoder`.
3. **MinMax scaling** of all columns to 0–1.
4. **Sliding window:** 24 h × 8 features → predict next-hour PM2.5.
5. **Chronological 80/20 split** (no shuffling – train on past, test on future).
6. **Models:** ANN (Flatten → Dense64 → Dense32 → 1) and LSTM (LSTM50 → 1), Adam optimiser, MSE loss, early stopping.
7. **Metrics:** MSE and MAE in real units (µg/m³) after inverse-scaling.

## Results (test set, real output – `results/metrics.json`)
| Model | MSE | MAE | RMSE |
|-------|-----|-----|------|
| ANN | 499.10 | 13.67 | 22.34 |
| **LSTM** | **465.43** | 12.47 | **21.57** |
| Naive baseline (next hour = this hour) | 484.59 | **11.82** | 22.01 |

**Takeaways:** LSTM beats ANN on both metrics. Against the naive "repeat last hour" baseline, LSTM is only slightly better on MSE and *worse* on MAE – pollution changes slowly hour to hour, so one-hour-ahead forecasting is already easy. A harder, more useful task would be 6–24 h ahead, where the models should help more.

Plots: `results/predictions.png`, `training_curves.png`, `model_comparison.png`.

## Run it
```bash
pip install -r requirements.txt
python pm25_prediction.py      # ≈ 2–3 min on CPU
```
