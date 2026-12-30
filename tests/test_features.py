import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from features import build_features  # noqa: E402


def test_inputs_never_use_the_race_being_predicted():
    races = pd.read_csv(Path(__file__).parents[1] / "data" / "races.csv")
    changed = races.copy()
    last = (changed["season"] == 2026) & (changed["round"] == 23)
    changed.loc[last, "position"] = changed.loc[last, "position"].to_numpy()[::-1]
    changed.loc[last, "points"] = 0

    columns = ["driver_form", "team_form", "driver_wins", "driver_points", "team_wins",
               "dnf_rate", "circuit_wins", "circuit_avg"]
    before, after = (build_features(d).set_index(["season", "round", "driver"])[columns].sort_index()
                     for d in (races, changed))
    pd.testing.assert_frame_equal(before, after)
