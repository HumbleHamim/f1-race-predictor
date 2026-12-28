"""Step 1: download every lap of the 24 races of 2024 and save it as a CSV.

Data: https://github.com/TracingInsights/2024 (MIT licence), a public copy of F1 timing data.
"""
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/TracingInsights/2024/main/"
RACES = [
    "Bahrain", "Saudi Arabian", "Australian", "Japanese", "Chinese", "Miami",
    "Emilia Romagna", "Monaco", "Canadian", "Spanish", "Austrian", "British",
    "Hungarian", "Belgian", "Dutch", "Italian", "Azerbaijan", "Singapore",
    "United States", "Mexico City", "São Paulo", "Las Vegas", "Qatar", "Abu Dhabi",
]
NAMES = {"drv": "driver", "lap": "lap", "time": "lap_seconds", "compound": "tyre",
         "life": "tyre_age", "stint": "stint", "status": "track_status",
         "pin": "pit_in", "pout": "pit_out"}



def download(path):
    response = requests.get(BASE + quote(path), timeout=30)
    response.raise_for_status()
    return response.json()


frames = []
for race in RACES:
    folder = f"{race} Grand Prix/Race"
    for entry in download(f"{folder}/drivers.json")["drivers"]:
        data = download(f"{folder}/{entry['driver']}/laptimes.json")
        frame = pd.DataFrame({new: data[old] for old, new in NAMES.items()})
        frame.insert(0, "race", race)
        frames.append(frame)
    print("Downloaded", race)

laps = pd.concat(frames, ignore_index=True).replace("None", pd.NA)
Path("data").mkdir(exist_ok=True)
laps.to_csv("data/laps.csv", index=False)
print("Saved", len(laps), "laps from", laps["race"].nunique(), "races")
