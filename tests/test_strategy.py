import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from strategy import best_plans, plan_time  # noqa: E402

MODEL = {
    "laps": 50,
    "pit_loss": 20.0,
    "tyres": {
        "SOFT": {"offset": -0.5, "wear": 0.10, "max_laps": 25},
        "HARD": {"offset": 0.0, "wear": 0.05, "max_laps": 40},
    },
}


def test_time_by_hand():
    # one stop (20) + soft 2 laps (-1 + 0.3) + hard 1 lap (0.05)
    assert round(plan_time(MODEL, [("SOFT", 2), ("HARD", 1)]), 2) == 19.35


def test_plans_follow_the_rules():
    for _, plan in best_plans(MODEL):
        assert sum(length for _, length in plan) == MODEL["laps"]
        assert len({tyre for tyre, _ in plan}) >= 2
        assert all(length <= MODEL["tyres"][tyre]["max_laps"] for tyre, length in plan)


def test_fastest_comes_first():
    times = [seconds for seconds, _ in best_plans(MODEL)]
    assert times == sorted(times)
