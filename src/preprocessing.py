"""Step 2: clean the data, create the RI target and save the charts.

Run from the project folder: python -m src.preprocessing
"""
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import DATASET_FILE, FIGURES_DIR, load_raw

COLUMNS = ["SID", "SEASON", "BASIN", "NAME", "ISO_TIME", "NATURE", "LAT", "LON",
           "TRACK_TYPE", "DIST2LAND", "USA_WIND", "USA_PRES"]
NUMERIC = ["SEASON", "LAT", "LON", "DIST2LAND", "USA_WIND", "USA_PRES"]
RI_THRESHOLD = 30   # knots gained in 24 hours


def clean(df):
    """Keep main tracks, 6-hourly rows and rows with a known wind speed."""
    data = df[COLUMNS].copy()
    data["ISO_TIME"] = pd.to_datetime(data["ISO_TIME"])
    data[NUMERIC] = data[NUMERIC].apply(pd.to_numeric, errors="coerce")
    data = data[data["TRACK_TYPE"] == "main"]           # drop spur and provisional tracks
    data = data[(data["ISO_TIME"].dt.hour % 6 == 0) & (data["ISO_TIME"].dt.minute == 0)]
    return data.dropna(subset=["USA_WIND"]).drop_duplicates(["SID", "ISO_TIME"])


def add_ri_target(data):
    """Add RI = 1 when the wind rises by 30 kt or more in the next 24 hours."""
    # Match on the exact time 24 h later, within the same storm
    future = data[["SID", "ISO_TIME", "USA_WIND"]].rename(columns={"USA_WIND": "WIND_24H"})
    future["ISO_TIME"] = future["ISO_TIME"] - pd.to_timedelta(24, unit="h")
    data = data.merge(future, on=["SID", "ISO_TIME"], how="inner", validate="one_to_one")
    data["RI"] = (data["WIND_24H"] - data["USA_WIND"] >= RI_THRESHOLD).astype(int)
    return data.drop(columns=["WIND_24H", "TRACK_TYPE"])   # WIND_24H contains the answer


def bar_chart(values, title, ylabel, filename, xlabel=""):
    """Save a bar chart of percentages in reports/figures."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(values.index.astype(str), values.values, color="#2a78d6", width=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.margins(y=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def save_charts(data):
    """Save the class balance, basin and wind charts."""
    balance = data["RI"].value_counts(normalize=True).mul(100).rename({0: "No RI", 1: "RI"})
    bar_chart(balance, "RI is the rare class", "% of observations", "class_balance.png")

    # SA has too few rows to give a reliable rate
    basin = data[data["BASIN"] != "SA"].groupby("BASIN")["RI"].mean().mul(100).sort_values(ascending=False)
    bar_chart(basin, "RI rate by basin", "% of observations with RI", "ri_rate_by_basin.png", "Basin")

    wind_band = pd.cut(data["USA_WIND"], [0, 34, 64, 96, 200], right=False,
                       labels=["<34", "34-63", "64-95", "96+"])
    wind = data.groupby(wind_band, observed=True)["RI"].mean().mul(100)
    bar_chart(wind, "RI rate by current wind speed", "% of observations with RI",
              "ri_rate_by_wind.png", "Current wind (kt)")


def main():
    data = clean(load_raw())
    print("Rows after cleaning:", len(data))
    data = add_ri_target(data)
    print("Rows with a known target:", len(data))
    print(data["RI"].value_counts().to_string())
    save_charts(data)
    data.to_csv(DATASET_FILE, index=False)
    print("Saved", DATASET_FILE.name, "and 3 charts")


if __name__ == "__main__":
    main()
