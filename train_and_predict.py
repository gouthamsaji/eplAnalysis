import os
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

MATCH_CUTOFF = "2025-11-09 16:30:00"  # kickoff for Man City vs Liverpool in UK time
# This fixture is Manchester City (home) vs Liverpool at the Etihad on Nov 9, 2025.

MODEL_FEATURES = os.path.join("data", "clean", "model_features.csv")
TEAM_FORM = os.path.join("data", "clean", "team_form_long.csv")
PLOT_PATH = os.path.join("figs", "prediction_plot.png")

HOME_TEAM = "Manchester City"
AWAY_TEAM = "Liverpool"

def get_latest_form(long_df, team_name, cutoff_dt, is_home=None):
    """
    Get the most recent rolling form for a team BEFORE cutoff_dt.
    If is_home=1, we care about how this team plays as 'home'.
    If is_home=0, we care about how this team plays as 'away'.
    Realistically, for prediction we treat Man City as home (is_home=1)
    and Liverpool as away (is_home=0).
    """
    sub = long_df[(long_df["team"] == team_name) & (long_df["kickoff_dt"] < cutoff_dt)]
    if is_home is not None:
        sub = sub[sub["is_home"] == is_home]

    sub = sub.sort_values("kickoff_dt")
    if len(sub) == 0:
        raise ValueError(f"No history for {team_name} before {cutoff_dt}")

    last_row = sub.iloc[-1]
    return {
        "gf_avg5": last_row["gf_avg5"],
        "ga_avg5": last_row["ga_avg5"],
        "ppg_avg5": last_row["ppg_avg5"],
        "last_match_dt": last_row["kickoff_dt"],
    }

def main():
    # 1. load data
    df_matches = pd.read_csv(MODEL_FEATURES, parse_dates=["kickoff_dt"])
    long_df = pd.read_csv(TEAM_FORM, parse_dates=["kickoff_dt"])

    # 2. training data cut
    cutoff_dt = pd.Timestamp(MATCH_CUTOFF)
    train_df = df_matches[df_matches["kickoff_dt"] < cutoff_dt].copy()

    feature_cols = [
        "home_gf_avg5", "home_ga_avg5", "home_ppg_avg5",
        "away_gf_avg5", "away_ga_avg5", "away_ppg_avg5",
    ]

    label_to_idx = {"home_win": 0, "draw": 1, "away_win": 2}
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    # y labels
    y = train_df["result_label"].map(label_to_idx).values
    X = train_df[feature_cols].values

    # 3. fit model (multiclass logistic regression)
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(multi_class="multinomial", max_iter=2000)),
    ])
    clf.fit(X, y)

    # 4. build feature row for Man City vs Liverpool
    city_form = get_latest_form(long_df, HOME_TEAM, cutoff_dt, is_home=1)
    liv_form = get_latest_form(long_df, AWAY_TEAM, cutoff_dt, is_home=0)

    predict_row = pd.DataFrame([{
        "home_gf_avg5": city_form["gf_avg5"],
        "home_ga_avg5": city_form["ga_avg5"],
        "home_ppg_avg5": city_form["ppg_avg5"],
        "away_gf_avg5": liv_form["gf_avg5"],
        "away_ga_avg5": liv_form["ga_avg5"],
        "away_ppg_avg5": liv_form["ppg_avg5"],
    }])

    probs = clf.predict_proba(predict_row[feature_cols].values)[0]

    results = {
        "cutoff_dt_used": str(cutoff_dt),
        "home_team": HOME_TEAM,
        "away_team": AWAY_TEAM,
        "home_form_last_seen": str(city_form["last_match_dt"]),
        "away_form_last_seen": str(liv_form["last_match_dt"]),
        "features_used": predict_row.to_dict(orient="records")[0],
        "predicted_probabilities": {
            "home_win": float(probs[0]),
            "draw": float(probs[1]),
            "away_win": float(probs[2]),
        },
        "most_likely_outcome": [
            "home_win", "draw", "away_win"
        ][np.argmax(probs)],
    }

    # 5. print to console (for README screenshots / logs)
    print(json.dumps(results, indent=4))

    # 6. plot and save bar chart
    os.makedirs("figs", exist_ok=True)

    labels = ["Man City win", "Draw", "Liverpool win"]
    plt.figure(figsize=(5,4))
    plt.bar(labels, [
        results["predicted_probabilities"]["home_win"],
        results["predicted_probabilities"]["draw"],
        results["predicted_probabilities"]["away_win"],
    ])
    plt.ylabel("Predicted probability")
    plt.title("Match Outcome Probabilities:\nMan City vs Liverpool (Nov 9, 2025)")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    print(f"Saved plot to {PLOT_PATH}")

if __name__ == "__main__":
    main()
