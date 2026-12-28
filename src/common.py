"""Lap cleaning shared by the tyre scripts."""
import pandas as pd

TYRES = ["SOFT", "MEDIUM", "HARD"]
WEAR = [f"is_{t}" for t in TYRES] + [f"wear_{t}" for t in TYRES]
FEATURES = ["lap"] + WEAR


def load_laps(path="data/laps.csv"):
    return pd.read_csv(path, dtype={"track_status": str})


def clean_laps(laps):
    """Keep normal racing laps from dry races."""
    wet = laps.loc[laps["tyre"].isin(["INTERMEDIATE", "WET"]), "race"].unique()
    clean = laps[
        ~laps["race"].isin(wet)
        & laps["tyre"].isin(TYRES)
        & (laps["lap"] > 1)                  # the start is crowded and slow
        & (laps["track_status"] == "1")      # no danger on track
        & laps["pit_in"].isna()
        & laps["pit_out"].isna()
        & laps["lap_seconds"].notna()
        & laps["tyre_age"].notna()
    ].copy()
    typical = clean.groupby(["race", "driver"])["lap_seconds"].transform("median")
    clean = clean[clean["lap_seconds"] < typical * 1.07].copy()   # mistakes, damage
    for tyre in TYRES:
        clean[f"is_{tyre}"] = (clean["tyre"] == tyre).astype(float)
        clean[f"wear_{tyre}"] = clean[f"is_{tyre}"] * clean["tyre_age"]
    return clean


def within_driver(clean):
    """How far each value is from that driver's average in that race."""
    columns = ["lap_seconds"] + FEATURES
    means = clean.groupby(["race", "driver"])[columns].transform("mean")
    return clean[columns] - means
