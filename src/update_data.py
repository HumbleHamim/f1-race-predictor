"""Add new race results and the 2027 entry list from F1DB (https://github.com/f1db/f1db, CC BY 4.0).

Usage: git clone --depth 1 https://github.com/f1db/f1db ../f1db
       python src/update_data.py ../f1db
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

SEASON, NEXT = 2026, 2027
source = Path(sys.argv[1]) / "src" / "data"


def read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


races = pd.read_csv("data/races.csv")

# Learn how F1DB names map to the names already in our data, using races both have
driver_votes, team_votes = defaultdict(Counter), defaultdict(Counter)
folders = {}
for year in range(2014, SEASON + 1):
    for folder in sorted((source / "seasons" / str(year) / "races").iterdir()):
        if not (folder / "race-results.yml").exists():
            continue
        number = int(folder.name.split("-")[0])
        folders[year, number] = folder
        ours = races[(races["season"] == year) & (races["round"] == number)]
        by_position = ours.set_index("position")
        for position, result in enumerate(read(folder / "race-results.yml"), start=1):
            if position in by_position.index:
                driver_votes[result["driverId"]][by_position.at[position, "driver"]] += 1
                team_votes[result["constructorId"]][by_position.at[position, "constructor"]] += 1
drivers = {k: v.most_common(1)[0][0] for k, v in driver_votes.items()}
teams = {k: v.most_common(1)[0][0] for k, v in team_votes.items()}
circuits = {read(folders[key] / "race.yml")["circuitId"]: circuit
            for key, circuit in races.set_index(["season", "round"])["circuit"].items()}


def full_name(f1db_id):
    return read(source / "drivers" / f"{f1db_id}.yml")["name"]


def team_name(f1db_id):
    return read(source / "constructors" / f"{f1db_id}.yml")["name"]


def race_name(race):
    return read(source / "grands-prix" / f"{race['grandPrixId']}.yml")["fullName"]


# Add the races we do not have yet
new_rows = []
for (year, number), folder in folders.items():
    if ((races["season"] == year) & (races["round"] == number)).any():
        continue
    race = read(folder / "race.yml")
    for position, r in enumerate(read(folder / "race-results.yml"), start=1):
        grid = r.get("gridPosition")
        new_rows.append({
            "season": year, "round": number, "race_name": race_name(race),
            "date": str(race["date"]), "circuit": circuits[race["circuitId"]],
            "driver": drivers.get(r["driverId"], r["driverId"].replace("-", "_")),
            "constructor": teams[r["constructorId"]],
            "grid": grid if isinstance(grid, int) else 0, "position": position,
            "status": r.get("reasonRetired") or "Finished", "points": float(r.get("points") or 0),
        })
races = pd.concat([races, pd.DataFrame(new_rows)], ignore_index=True)
races.to_csv("data/races.csv", index=False)
print("Added", len(new_rows), "results")

# The next race and who is entered in it
first = sorted((source / "seasons" / str(NEXT) / "races").iterdir())[0]
race = read(first / "race.yml")
entries = []
for entrant in read(source / "seasons" / str(NEXT) / "entrants.yml"):
    for d in entrant["drivers"]:
        if d.get("testDriver"):
            continue
        entries.append({
            "driver": drivers.get(d["driverId"], d["driverId"].replace("-", "_")),
            "name": full_name(d["driverId"]),
            "constructor": teams.get(entrant["constructorId"],
                                     entrant["constructorId"].replace("-", "_")),
            "team": team_name(entrant["constructorId"]),
        })
next_race = {"season": NEXT, "round": 1, "race_name": race_name(race), "date": str(race["date"]),
             "circuit": circuits[race["circuitId"]], "entries": entries}
Path("data/next_race.json").write_text(json.dumps(next_race, indent=1, ensure_ascii=False), encoding="utf-8")

names = {ours: full_name(theirs) for theirs, ours in drivers.items()}
Path("data/driver_names.json").write_text(json.dumps(names, indent=1, ensure_ascii=False), encoding="utf-8")
print("Next race:", next_race["race_name"], next_race["date"], len(entries), "drivers")

season = source / "seasons" / str(SEASON)
drivers_table = read(season / "driver-standings.yml")[:3]
champions = {
    "season": SEASON,
    "drivers": [{"name": full_name(r["driverId"]), "points": r["points"]} for r in drivers_table],
    "team": team_name(read(season / "constructor-standings.yml")[0]["constructorId"]),
}
Path("data/champions.json").write_text(json.dumps(champions, indent=1, ensure_ascii=False), encoding="utf-8")
