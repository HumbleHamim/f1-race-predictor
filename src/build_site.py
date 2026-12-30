"""Create docs/data.js, the numbers shown on the website."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from common import load_laps
from model import backtest, forecast, load_next_race
from strategy import best_plans, race_models, winner_stops


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    df = pd.read_csv("data/features_v2.csv")
    names = read("data/driver_names.json")
    past = backtest(df)
    for race in past:
        race["winner"] = names.get(race["winner"], race["winner"])
        teams = race.pop("teams")
        race["picks"] = [[names.get(d, d), c, teams[d]] for d, c in race["picks"]]
        race["real"] = [[names.get(d, d), teams[d]] for d in race["real"]]
    today = datetime.now(timezone(timedelta(hours=6))).date()   # Bangladesh time
    data = {
        "updated": today.isoformat(),
        "results_up_to": pd.read_csv("data/races.csv")["date"].max(),
        "predictions": past,
        "next": forecast(df, load_next_race()),
        "champions": read("data/champions.json"),
        "strategies": strategies(),
    }
    with open("docs/data.js", "w", encoding="utf-8") as f:
        f.write("const DATA = " + json.dumps(data, ensure_ascii=False) + ";\n")
    print("Saved docs/data.js")
