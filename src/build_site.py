"""Create docs/data.js, the numbers shown on the website."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import load_laps
from strategy import best_plans, race_models, winner_stops

FEATURES = ["grid", "is_pole", "driver_form", "team_form", "driver_wins",
            "driver_points", "team_wins", "dnf_rate", "circuit_wins", "circuit_avg"]


def name(driver_id):
    return driver_id.replace("_", " ").title()


def winner_predictions():
    """For each season, train on earlier seasons only and pick a winner for every race."""
    df = pd.read_csv("data/features_v2.csv")
    races = []
    for year in range(2018, int(df["season"].max()) + 1):
        train, test = df[df["season"] < year], df[df["season"] == year].copy()
        model = LogisticRegression(max_iter=2000).fit(train[FEATURES], train["won"])
        test["p"] = model.predict_proba(test[FEATURES])[:, 1]
        for _, race in test.groupby("round"):
            top = race.nlargest(3, "p")
            winner = race[race["won"] == 1].iloc[0]
            races.append({
                "season": year,
                "race": race["race_name"].iloc[0],
                "date": race["date"].iloc[0],
                "winner": name(winner["driver"]),
                "pole_won": bool(winner["grid"] == 1),
                "hit": bool(top["won"].iloc[0] == 1),
                "picks": [[name(d), round(float(p), 3)] for d, p in zip(top["driver"], top["p"])],
            })
    return races


def strategies():
    laps = load_laps()
    out = []
    for race, model in race_models(laps).items():
        model["race"] = race
        leader, stops = winner_stops(laps, race)
        model["leader"] = {"driver": leader, "stops": stops}
        model["best"] = [{"seconds": round(float(s), 1), "plan": p} for s, p in best_plans(model)]
        out.append(model)
    return out


if __name__ == "__main__":
    data = {"predictions": winner_predictions(), "strategies": strategies()}
    with open("docs/data.js", "w", encoding="utf-8") as f:
        f.write("const DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print("Saved docs/data.js")
