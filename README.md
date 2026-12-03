# 🏏 IPL Live Win Probability Predictor

A Streamlit app that estimates, ball by ball, the probability that the **chasing team wins** an IPL match. It is powered by a calibrated Random Forest trained on 623 IPL chases (2008–2019).

## ✨ Features
- **🔴 Live ball-by-ball mode:** tap 0 / 1 / 2 / 3 / 4 / 6 / W / Wide / No-ball and the score, overs, run rates, win-probability gauges and win-probability chart update instantly. Undo the last ball if you mis-tap.
- **🎛️ What-if mode:** sliders for score, overs and wickets re-predict instantly, plus a chart showing how the win chance changes with wickets in hand.
- **📊 Model insights tab:** evaluation metrics, feature importance and a calibration chart ("when the model says 70%, does the team really win 70% of the time?").
- Dark UI, team colours, and automatic contrast when two teams have similar colours.

## 🧠 How the model works
**Task:** for every ball of the second innings, predict whether the batting (chasing) team wins.

**Features (9)**

| Feature | Meaning |
|---|---|
| `batting_team`, `bowling_team`, `city` | Teams and venue (one-hot encoded; small venues grouped as `Other`) |
| `runs_left` | Target minus current score |
| `balls_left` | Legal balls remaining (wides and no-balls not counted) |
| `wickets` | Wickets in hand |
| `total_runs_x` | Target score |
| `crr` | Current run rate |
| `rrr` | Required run rate |

**Pipeline:** one-hot encoding → Random Forest → **isotonic probability calibration**, saved as one scikit-learn `Pipeline` (`pipe.pkl`).

**Why these choices**
- **Grouped train/test split by match** (`GroupShuffleSplit`, and `GroupKFold` for cross-validation). A match produces about 120 nearly identical rows, so a random row split would put the same match in both train and test and inflate the scores.
- **Calibration** (`CalibratedClassifierCV`, isotonic). Raw Random Forest probabilities are not true probabilities. Calibration makes "70%" mean about 70%.
- **Judged on log-loss and Brier score,** not only accuracy, because the goal is good probabilities, not just a win/lose label.

**Data cleaning**
- Merged renamed franchises (Delhi Daredevils → Delhi Capitals, Deccan Chargers → Sunrisers Hyderabad) and kept matches between the 8 current teams.
- Removed rain-affected (Duckworth-Lewis) matches and matches with no result.
- Merged Bengaluru and Bangalore.
- Counted only legal deliveries for balls left.
- Dropped states where the result was already decided (target reached, all out, no balls left).
- Grouped venues with fewer than 10 matches as `Other`.

## 📈 Results (held-out matches)
| Metric | Value |
|---|---|
| Accuracy | 77.3% |
| ROC-AUC | 0.869 |
| Log-loss | 0.450 |
| Brier score | 0.148 |
| 5-fold grouped CV (accuracy / ROC-AUC / log-loss) | 74.4% / 0.837 / 0.500 |

Trained on 71,717 ball-states from 623 matches.

## 📁 Project structure
```
├── app.py                 # Streamlit app
├── test_model.py          # 7 sanity tests for the model
├── pipe.pkl               # trained pipeline (created by the notebook)
├── metrics.json           # metrics, importances, calibration (created by the notebook)
├── requirements.txt
├── IPL_winner_team_prediction.ipynb   # data cleaning, features, training, evaluation
├── matches.csv, deliveries.csv        # raw data (only needed to retrain)
```

## ▶️ Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Run it from the folder that contains `app.py`, `pipe.pkl` and `metrics.json`.

> **Version note:** `pipe.pkl` must be loaded with the same scikit-learn version it was trained with. Check it in the notebook with `import sklearn; print(sklearn.__version__)` and make `requirements.txt` match.

## 🔁 Retrain the model
1. Put `matches.csv` and `deliveries.csv` in the Colab `/content` folder.
2. Choose **Runtime → Restart session and run all** in the notebook.
3. Download the new `pipe.pkl` and `metrics.json` and replace the old ones.

## ✅ Test the model
```bash
python test_model.py
```
The script runs 7 checks: a match against the notebook's own output, an easy chase that should be high, a hopeless chase that should be very low, three "more wickets / more runs / bigger target" direction checks, and a real match from the data (RCB chasing 208 in match 1, which they lost). Each test prints PASS or FAIL with the probabilities it saw.

## ⚠️ Limitations
- Chases (second innings) only; no first-innings prediction.
- No player-level information (who is batting or bowling), toss, pitch or dew.
- Data covers 2008–2019. Retrain on newer seasons for current accuracy.
- Predictions in the first couple of overs are noisy, because the run rate over only a few balls is extreme.
- Not a betting tool. The numbers are statistical estimates from past matches.

## 🔭 Future work
- Gradient boosting compared with the Random Forest, and player-strength features.
- Live score feed instead of manual ball taps.
- FastAPI endpoint plus Docker deployment.

## 🛠 Tech stack
Python · pandas · NumPy · scikit-learn · Streamlit · Plotly · joblib