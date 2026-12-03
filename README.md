# 🏏 IPL Live Win Probability Predictor

🔗 **Live demo:** https://ipl-win-predictor-hy35ev8igz2zkfrs37fhsy.streamlit.app/

A Streamlit app that predicts, ball by ball, the probability that the **chasing team wins** an IPL match. It uses a calibrated Random Forest trained on 623 IPL chases.

## Features
- **Live mode:** tap 0 / 1 / 2 / 3 / 4 / 6 / W / Wide / No-ball and the win-probability gauges and chart update instantly. Undo the last ball if you mis-tap.
- **What-if mode:** sliders for score, overs and wickets re-predict instantly.
- **Model insights:** metrics, feature importance and a calibration chart.

## Results (held-out matches)
| Accuracy | ROC-AUC | Log-loss | Brier score |
|---|---|---|---|
| 77.3% | 0.869 | 0.450 | 0.148 |

5-fold grouped cross-validation: 74.4% accuracy, 0.837 ROC-AUC, 0.500 log-loss.

## How it works
- **Features:** batting team, bowling team, city, runs left, balls left, wickets in hand, target, current run rate and required run rate.
- **Model:** one-hot encoding → Random Forest → isotonic probability calibration, saved as a single scikit-learn pipeline.
- **No leakage:** train/test split and cross-validation are grouped by match. One match has about 120 near-identical rows, so a random split would inflate the scores.
- **Calibrated:** when the model says 70%, the batting team wins about 70% of the time.
- **Cleaning:** merged renamed teams, removed rain-affected and no-result matches, counted only legal balls, grouped small venues as `Other`.

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
python test_model.py   # 7 sanity tests on the saved model
```
`pipe.pkl` must be loaded with the same scikit-learn version it was trained with (pinned in `requirements.txt`).

## Files
`app.py` (Streamlit app) · `IPL_winner_team_prediction.ipynb` (data cleaning, training, evaluation) · `pipe.pkl` and `metrics.json` (trained model and metrics) · `test_model.py` (tests)

To retrain, run the notebook in Colab with the Kaggle IPL `matches.csv` and `deliveries.csv`, then replace `pipe.pkl` and `metrics.json`.

## Limitations
- Second-innings chases only; no player, toss or pitch information.
- Predictions in the first couple of overs are noisy, because the run rate over a few balls is extreme.
- Trained on one historical dataset, so it needs retraining for newer seasons.

**Tech:** Python · pandas · scikit-learn · Streamlit · Plotly