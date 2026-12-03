"""
Sanity tests for the IPL win-probability model (7 test cases).

Run from the folder that contains pipe.pkl:
    python test_model.py

Each test prints PASS/FAIL with the probabilities it saw, so a failure tells you
*what* the model did, not just that something is wrong.
"""
import sys
import warnings

import joblib
import pandas as pd

warnings.filterwarnings("ignore")
pipe = joblib.load("pipe.pkl")


def prob_from_row(row):
    """Probability that the BATTING (chasing) team wins, from a dict of the 9 model inputs."""
    p = float(pipe.predict_proba(pd.DataFrame([row]))[0][1])
    assert 0.0 <= p <= 1.0, "probability outside 0..1"
    return p


def win_prob(bat, bowl, city, target, score, wickets_fallen, balls_bowled):
    """Same feature maths as app.py."""
    balls_left = 120 - balls_bowled
    runs_left = target - score
    return prob_from_row({
        "batting_team": bat, "bowling_team": bowl, "city": city,
        "runs_left": runs_left, "balls_left": balls_left,
        "wickets": 10 - wickets_fallen, "total_runs_x": target,
        "crr": score * 6 / max(balls_bowled, 1),
        "rrr": runs_left * 6 / balls_left,
    })


def is_monotonic(values, increasing, tol=0.03):
    """Allow tiny wiggles (random forests are not perfectly smooth)."""
    return all(
        (b - a) >= -tol if increasing else (a - b) >= -tol
        for a, b in zip(values, values[1:])
    )


def pct(values):
    return " -> ".join(f"{v * 100:.0f}%" for v in values)


MI, CSK, RCB, SRH = "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore", "Sunrisers Hyderabad"
results = []


def check(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {detail}")


# 1. Reload check: the exact row from the last notebook cell (notebook printed 91.4%).
#    If you retrain the model, update EXPECTED with the new number from that cell.
EXPECTED = 0.914
p = prob_from_row({
    "batting_team": MI, "bowling_team": CSK, "city": "Mumbai",
    "runs_left": 45, "balls_left": 36, "wickets": 6, "total_runs_x": 180,
    "crr": 9.64, "rrr": 7.5,
})
check("1. pipe.pkl matches the notebook", abs(p - EXPECTED) <= 0.01,
      f"got {p * 100:.1f}%, notebook said {EXPECTED * 100:.1f}%")

# 2. Easy chase: 30 needed off 24 balls with 8 wickets in hand -> clearly favourite.
p = win_prob(MI, CSK, "Mumbai", target=170, score=140, wickets_fallen=2, balls_bowled=96)
check("2. Easy chase (30 off 24, 8 wkts in hand) is high", p >= 0.70, f"got {p * 100:.1f}% (want >= 70%)")

# 3. Hopeless chase: 100 needed off 30 balls with 3 wickets in hand -> almost no chance.
p = win_prob(MI, CSK, "Mumbai", target=180, score=80, wickets_fallen=7, balls_bowled=90)
check("3. Hopeless chase (100 off 30, 3 wkts in hand) is very low", p <= 0.05, f"got {p * 100:.1f}% (want <= 5%)")

# 4. More wickets lost (everything else equal) -> win chance should fall.
ps = [win_prob(MI, CSK, "Mumbai", 170, 90, w, 60) for w in range(10)]
check("4. More wickets fallen lowers the win chance",
      is_monotonic(ps, increasing=False) and ps[0] - ps[-1] >= 0.10,
      f"0..9 wickets fallen: {pct(ps)}")

# 5. More runs scored (everything else equal) -> win chance should rise.
ps = [win_prob(MI, CSK, "Mumbai", 170, s, 3, 60) for s in (50, 70, 90, 110, 130)]
check("5. More runs scored raises the win chance",
      is_monotonic(ps, increasing=True) and ps[-1] - ps[0] >= 0.30,
      f"score 50/70/90/110/130: {pct(ps)}")

# 6. Bigger target (everything else equal) -> win chance should fall.
ps = [win_prob(MI, CSK, "Mumbai", t, 70, 2, 48) for t in (130, 150, 170, 190, 210)]
check("6. A bigger target lowers the win chance",
      is_monotonic(ps, increasing=False) and ps[0] - ps[-1] >= 0.30,
      f"target 130/150/170/190/210: {pct(ps)}")

# 7. Real match from your data: match 1, RCB chased 208 at Hyderabad and LOST to SRH.
#    State after 5 balls is the one printed in the notebook (7 runs, 0 wickets).
p = win_prob(RCB, SRH, "Hyderabad", target=208, score=7, wickets_fallen=0, balls_bowled=5)
check("7. Real match 1 (RCB chasing 208, lost) starts low", p <= 0.40, f"got {p * 100:.1f}% (want <= 40%)")

print(f"\n{sum(results)}/{len(results)} tests passed")
sys.exit(0 if all(results) else 1)