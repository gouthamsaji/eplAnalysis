import os
import glob
import pandas as pd

###
# 1. CONFIG
###

RAW_DATA_FOLDER = os.path.join("data", "raw")
OUTPUT_FOLDER = os.path.join("data", "clean")
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "epl_clean.csv")

# Map common shorthand team names to consistent names
TEAM_RENAME = {
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Nott'm Forest": "Nottingham Forest",
    "Nottm Forest": "Nottingham Forest",
    "Spurs": "Tottenham",
    "Wolves": "Wolverhampton",
    "Brighton": "Brighton & Hove Albion",
    "West Ham": "West Ham United",
    "Newcastle": "Newcastle United",
    "Leeds": "Leeds United",
    "Leeds Utd": "Leeds United",
}

###
# 2. HELPER FUNCTIONS
###

def load_all_csvs(raw_folder: str) -> pd.DataFrame:
    """Read every CSV in data/raw and stack them vertically."""
    csv_files = glob.glob(os.path.join(raw_folder, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSVs found in {raw_folder}")

    frames = []
    for path in csv_files:
        df = pd.read_csv(path)
        df["source_file"] = os.path.basename(path)  # keep season info
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    return full


def fix_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise HomeTeam / AwayTeam names and strip whitespace."""
    df["HomeTeam"] = (
        df["HomeTeam"]
        .astype(str)
        .str.strip()
        .replace(TEAM_RENAME)
    )
    df["AwayTeam"] = (
        df["AwayTeam"]
        .astype(str)
        .str.strip()
        .replace(TEAM_RENAME)
    )
    return df


def create_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a real kickoff_dt timestamp for every match using Date + Time.
    """

    # Ensure Time exists and is string like "20:00"
    df["Time"] = df.get("Time", "00:00")  # if Time column doesn't exist, create it
    df["Time"] = df["Time"].fillna("00:00").astype(str).str.strip()

    # Clean Date text
    df["Date_clean"] = df["Date"].astype(str).str.strip()

    dt_try1 = pd.to_datetime(
        df["Date_clean"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )
    dt_try2 = pd.to_datetime(
        df["Date_clean"] + " " + df["Time"],
        format="%d/%m/%y %H:%M",
        errors="coerce"
    )
    dt_try3 = pd.to_datetime(
        df["Date_clean"],
        format="%d/%m/%Y",
        errors="coerce"
    )
    dt_try4 = pd.to_datetime(
        df["Date_clean"],
        format="%d/%m/%y",
        errors="coerce"
    )

    df["kickoff_dt"] = (
        dt_try1
        .fillna(dt_try2)
        .fillna(dt_try3)
        .fillna(dt_try4)
    )
    before = len(df)
    df = df[~df["kickoff_dt"].isna()].copy()
    after = len(df)
    if after < before:
        print(f"WARNING: Dropped {before - after} rows with unparseable Date/Time.")

    return df


def convert_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert obvious numeric columns to numeric types
    """
    numeric_cols_common = [
        "FTHG", "FTAG",            # full-time goals
        "HTHG", "HTAG",            # half-time goals
        "HS", "AS", "HST", "AST",  # shots / shots on target
        "HC", "AC",                # corners
        "HY", "AY", "HR", "AR",    # cards
        "B365H", "B365D", "B365A", # Bet365 odds
    ]

    for col in numeric_cols_common:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def drop_unplayed_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove matches that don't have final scores yet.
    """
    before = len(df)
    df = df.dropna(subset=["FTHG", "FTAG"])
    after = len(df)
    print(f"Dropped {before - after} rows with no final score.")
    return df


def add_result_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a label column for ML:
    - home_win
    - draw
    - away_win
    """
    def outcome(row):
        if row["FTHG"] > row["FTAG"]:
            return "home_win"
        elif row["FTHG"] < row["FTAG"]:
            return "away_win"
        else:
            return "draw"

    df["result_label"] = df.apply(outcome, axis=1)
    return df


def final_column_selection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the columns we care about.
    You can add/remove columns here, but be consistent later in feature engineering.
    """
    keep_cols = [
        "kickoff_dt",
        "Date",
        "Time",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",          # H / D / A from source
        "result_label", # our label
        "HS", "AS", "HST", "AST",
        "HC", "AC",
        "HY", "AY", "HR", "AR",
        "B365H", "B365D", "B365A",
        "source_file",
    ]

    existing_cols = [c for c in keep_cols if c in df.columns]
    df_clean = df[existing_cols].copy()
    return df_clean


###
# 3. MAIN PIPELINE
###

def main():
    # 1. load raw CSVs and combine
    df = load_all_csvs(RAW_DATA_FOLDER)

    # 2. clean team names
    df = fix_team_names(df)

    # 3. parse kickoff datetime robustly
    df = create_datetime(df)

    # 4. convert numeric columns
    df = convert_numeric(df)

    # 5. remove unplayed (no final score yet)
    df = drop_unplayed_rows(df)

    # 6. add ML label
    df = add_result_label(df)

    # 7. remove accidental duplicates (same match saved twice)
    df = df.drop_duplicates(
        subset=["kickoff_dt", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )

    # 8. select final columns for modelling
    df = final_column_selection(df)

    # 9. sort chronologically (critical for rolling form later)
    df = df.sort_values("kickoff_dt").reset_index(drop=True)

    # 10. save to disk
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved cleaned data to {OUTPUT_FILE}")
    print(df.head(10))


if __name__ == "__main__":
    main()
