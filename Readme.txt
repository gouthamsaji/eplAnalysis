# Premier League Match Outcome Predictor

This project predicts the outcome probabilities (home win / draw / away win) from historical Premier League data. 

## Problem
We generate calibrated probabilities for:
- Home win
- Draw
- Away win

This is how real football analytics and betting models work.

## Data Pipeline
1. `clean_data.py`
   - Combines multiple raw Premier League CSVs (2016 → Oct 2025).
   - Cleans team names.
   - Parses match datetime.
   - Drops unplayed fixtures.
   - Saves `data/clean/epl_clean.csv`.

2. `feature_engineering.py`
   - Builds rolling 5-game "form" features for every team:
     - goals scored per match (last 5)
     - goals conceded per match (last 5)
     - points per game (last 5)
   - Merges those into match-level features.
   - Saves:
     - `data/clean/model_features.csv`
     - `data/clean/team_form_long.csv`

3. `train_and_predict.py`
   - Trains a multinomial logistic regression model on all matches **before**
     the target kickoff.
   - Generates probabilities for Man City vs Liverpool.
   - Saves a bar chart to `figs/prediction_plot.png`.

## Model
- Input features:
  - Home team last-5 avg goals for / against / points per game
  - Away team last-5 avg goals for / against / points per game
- Model: Multiclass logistic regression with softmax
- Output: P(home_win), P(draw), P(away_win)

## Result (example)
```json
{
    "predicted_probabilities": {
        "home_win": 0.66,
        "draw": 0.19,
        "away_win": 0.15
    },
    "most_likely_outcome": "home_win"
}
