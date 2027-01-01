"""Step 3: create features from current and past observations only.

Run from the project folder: python -m src.feature_engineering
"""
import numpy as np
import pandas as pd

from src.data_loader import DATASET_FILE, FEATURES_FILE, load_processed

NEW_FEATURES = ["PAST_DWIND_6H", "PAST_DWIND_12H", "PAST_DWIND_24H",
                "MOVE_NORTH", "MOVE_EAST", "MOVE_SPEED", "SEASON_SIN", "SEASON_COS"]


def value_hours_ago(frame, columns, hours):
    """Return each row's values from exactly `hours` earlier in the same storm."""
    past = frame[["SID", "ISO_TIME"] + columns].copy()
    past["ISO_TIME"] = past["ISO_TIME"] + pd.to_timedelta(hours, unit="h")
    matched = frame[["SID", "ISO_TIME"]].merge(past, on=["SID", "ISO_TIME"], how="left", validate="one_to_one")
    return matched[columns].set_index(frame.index)


def add_features(data):
    """Add past wind change, movement and season features."""
    data = data.copy()

    # Past wind change: how much the storm has already strengthened
    for h in [6, 12, 24]:
        data[f"PAST_DWIND_{h}H"] = data["USA_WIND"] - value_hours_ago(data, ["USA_WIND"], h)["USA_WIND"]

    # Movement over the past 6 h, in knots (1 degree of latitude = 60 nautical miles)
    prev = value_hours_ago(data, ["LAT", "LON"], 6)
    dlon = (data["LON"] - prev["LON"] + 180) % 360 - 180      # handles crossing the 180 degree line
    data["MOVE_NORTH"] = (data["LAT"] - prev["LAT"]) * 60 / 6
    data["MOVE_EAST"] = dlon * 60 * np.cos(np.radians(data["LAT"])) / 6
    data["MOVE_SPEED"] = np.hypot(data["MOVE_NORTH"], data["MOVE_EAST"])

    # Season: shift the Southern Hemisphere by 6 months, then encode as a circle
    month = data["ISO_TIME"].dt.month + np.where(data["LAT"] < 0, 6, 0)
    data["SEASON_SIN"] = np.sin(2 * np.pi * month / 12)
    data["SEASON_COS"] = np.cos(2 * np.pi * month / 12)
    return data


def main():
    data = add_features(load_processed(DATASET_FILE))
    print("Rows and columns:", data.shape)
    print("\nMissing % (fill after the split, using the training set only):")
    print(data[NEW_FEATURES].isna().mean().mul(100).round(1).to_string())

    change = pd.cut(data["PAST_DWIND_12H"], [-200, -1, 14, 200],
                    labels=["weakening", "0 to 14 kt", "15 kt or more"])
    print("\nRI rate by past 12-hour wind change:")
    print(data.groupby(change, observed=True)["RI"].agg(rows="size", ri_rate="mean").round(3).to_string())

    data.to_csv(FEATURES_FILE, index=False)
    print("\nSaved", FEATURES_FILE.name)


if __name__ == "__main__":
    main()
