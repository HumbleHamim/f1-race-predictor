"""The race winner model: testing it on past seasons and forecasting the next race."""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

# Known before qualifying
EARLY = ["driver_form", "team_form", "driver_wins", "driver_points", "team_wins",
         "dnf_rate", "circuit_wins", "circuit_avg"]
# Known after qualifying: the starting position is added
FULL = ["grid", "is_pole"] + EARLY


def train(rows, features):
    return LogisticRegression(max_iter=2000).fit(rows[features], rows["won"])


def backtest(df, first_season=2018):
    """Predict each season using only earlier seasons. One row per race."""
    races = []
    for year in range(first_season, int(df["season"].max()) + 1):
        past, season = df[df["season"] < year], df[df["season"] == year].copy()
        for key, features in (("early", EARLY), ("full", FULL)):
            season[key] = train(past, features).predict_proba(season[features])[:, 1]
        for number, race in season.groupby("round"):
            # scale so the chances in one race add up to 1
            chance = race["full"] / race["full"].sum()
            top = race.assign(chance=chance).nlargest(3, "chance")
            winner = race[race["won"] == 1].iloc[0]
            before = df[(df["season"] * 100 + df["round"] < year * 100 + number) & (df["won"] == 1)]
            races.append({
                "season": year, "round": int(number), "race": race["race_name"].iloc[0],
                "winner": winner["driver"],
                "teams": dict(zip(race["driver"], race["constructor"])),
                "real": race.nsmallest(3, "position")["driver"].tolist(),
                "picks": [[d, round(float(c), 3)] for d, c in zip(top["driver"], top["chance"])],
                "hit": bool(top["driver"].iloc[0] == winner["driver"]),
                "early_hit": bool(race.loc[race["early"].idxmax(), "won"] == 1),
                "pole_hit": bool(winner["grid"] == 1),
                "last_hit": bool(before["driver"].iloc[-1] == winner["driver"]),
            })
    return races


def forecast(df, next_race):
    """Features for every driver entered in the next race, plus both trained models."""
    from features import build_features
    races = pd.read_csv("data/races.csv")
    upcoming = pd.DataFrame([{
        "season": next_race["season"], "round": next_race["round"], "circuit": next_race["circuit"],
        "driver": e["driver"], "constructor": e["constructor"],
    } for e in next_race["entries"]])
    table = build_features(pd.concat([races, upcoming], ignore_index=True))
    table = table[table["season"] == next_race["season"]].set_index("driver")
    models = {}
    for key, features in (("early", EARLY), ("full", FULL)):
        model = train(df, features)
        models[key] = {"features": features, "intercept": float(model.intercept_[0]),
                       "weights": [float(w) for w in model.coef_[0]]}
    drivers = [{"name": e["name"], "team": e["team"], "id": e["constructor"],
                "values": {f: round(float(table.loc[e["driver"], f]), 3) for f in EARLY}}
               for e in next_race["entries"]]
    return {"race": next_race["race_name"], "date": next_race["date"],
            "models": models, "drivers": drivers}


def load_next_race():
    return json.loads(Path("data/next_race.json").read_text(encoding="utf-8"))
