import os
import pandas as pd

DATA_CLEAN = os.path.join("data", "clean", "epl_clean.csv")
OUT_MATCH_FEATURES = os.path.join("data", "clean", "model_features.csv")
OUT_TEAM_FORM = os.path.join("data", "clean", "team_form_long.csv")

def points_from_score(gf, ga):
    if gf > ga:
        return 3
    elif gf == ga:
        return 1
    else:
        return 0

def build_team_long(df_matches: pd.DataFrame) -> pd.DataFrame:
    """
    Turn each match into two rows:
    - one row from the home team POV
    - one row from the away team POV
    Then compute rolling last-5 form features for each team.
    """
    # Home view
    home_long = df_matches[[
        "kickoff_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "match_id"
    ]].copy()

    home_long.rename(columns={
        "HomeTeam": "team",
        "AwayTeam": "opponent",
        "FTHG": "goals_for",
        "FTAG": "goals_against",
    }, inplace=True)

    home_long["is_home"] = 1

    # Away view
    away_long = df_matches[[
        "kickoff_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "match_id"
    ]].copy()

    away_long.rename(columns={
        "AwayTeam": "team",
        "HomeTeam": "opponent",
        "FTAG": "goals_for",
        "FTHG": "goals_against",
    }, inplace=True)

    away_long["is_home"] = 0

    long_df = pd.concat([home_long, away_long], ignore_index=True)

    # points column
    long_df["points"] = long_df.apply(
        lambda r: points_from_score(r["goals_for"], r["goals_against"]),
        axis=1
    )

    # rolling form per team
    def add_rolling(team_slice: pd.DataFrame) -> pd.DataFrame:
        team_slice = team_slice.sort_values("kickoff_dt").copy()

        # rolling average of last 5 *before this match* (shift(1))
        rolled = (
            team_slice[["goals_for", "goals_against", "points"]]
            .rolling(window=5, min_periods=1)
            .mean()
            .shift(1)
        )

        team_slice["gf_avg5"] = rolled["goals_for"]
        team_slice["ga_avg5"] = rolled["goals_against"]
        team_slice["ppg_avg5"] = rolled["points"]

        return team_slice

    long_df = long_df.groupby("team", group_keys=False).apply(add_rolling)

    return long_df


def merge_back_to_matches(df_matches: pd.DataFrame, long_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each match, attach:
      - the home team's rolling form before that game
      - the away team's rolling form before that game
    """
    home_feats = long_df[long_df["is_home"] == 1][[
        "match_id", "gf_avg5", "ga_avg5", "ppg_avg5"
    ]].copy()

    home_feats.rename(columns={
        "gf_avg5": "home_gf_avg5",
        "ga_avg5": "home_ga_avg5",
        "ppg_avg5": "home_ppg_avg5",
    }, inplace=True)

    away_feats = long_df[long_df["is_home"] == 0][[
        "match_id", "gf_avg5", "ga_avg5", "ppg_avg5"
    ]].copy()

    away_feats.rename(columns={
        "gf_avg5": "away_gf_avg5",
        "ga_avg5": "away_ga_avg5",
        "ppg_avg5": "away_ppg_avg5",
    }, inplace=True)

    merged = (
        df_matches
        .merge(home_feats, on="match_id")
        .merge(away_feats, on="match_id")
    )

    return merged


def main():
    # 1. load clean match data
    df = pd.read_csv(DATA_CLEAN, parse_dates=["kickoff_dt"])

    # ensure chronological + unique id
    df = df.sort_values("kickoff_dt").reset_index(drop=True)
    df["match_id"] = df.index

    # 2. build team-form long dataframe
    long_df = build_team_long(df)

    # 3. merge back into match-level features
    model_df = merge_back_to_matches(df, long_df)

    # 4. drop matches that don't have enough history yet
    feature_cols = [
        "home_gf_avg5", "home_ga_avg5", "home_ppg_avg5",
        "away_gf_avg5", "away_ga_avg5", "away_ppg_avg5",
    ]
    model_df = model_df.dropna(subset=feature_cols)

    # 5. save outputs
    os.makedirs(os.path.dirname(OUT_MATCH_FEATURES), exist_ok=True)
    model_df.to_csv(OUT_MATCH_FEATURES, index=False)

    long_df.to_csv(OUT_TEAM_FORM, index=False)

    print("Wrote:")
    print("  ", OUT_MATCH_FEATURES)
    print("  ", OUT_TEAM_FORM)
    print("Preview:")
    print(model_df.head())


if __name__ == "__main__":
    main()
