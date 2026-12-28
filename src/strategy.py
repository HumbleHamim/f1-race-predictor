"""Pit stop simulator: estimate tyre behaviour per race and try every sensible plan."""
from itertools import product

import numpy as np
import pandas as pd

from common import FEATURES, TYRES, clean_laps, within_driver

SHRINK = 100      # how strongly a race with little data leans on the all-race average
MIN_LAPS = 40     # ignore a tyre type that was barely used in a race
MIN_STINT = 8     # shortest sensible run on one set of tyres
MIN_WEAR = 0.02   # tyres never get faster with age


def fit(X, y, prior, penalty):
    """Least squares, pulled towards `prior` (ridge regression)."""
    A = X.T @ X + np.diag(penalty)
    return np.linalg.solve(A, X.T @ y + penalty * prior)


def race_models(laps):
    """One small tyre model for each dry race."""
    clean = clean_laps(laps)
    diff = within_driver(clean)
    X, y = diff[FEATURES].to_numpy(), diff["lap_seconds"].to_numpy()
    average = np.linalg.lstsq(X, y, rcond=None)[0]
    penalty = SHRINK * (X ** 2).mean(axis=0)

    models = {}
    for race, rows in clean.groupby("race", sort=False):
        d = diff.loc[rows.index]
        coef = dict(zip(FEATURES, fit(d[FEATURES].to_numpy(), d["lap_seconds"].to_numpy(),
                                      average, penalty)))
        everything = laps[laps["race"] == race]
        total_laps = int(everything["lap"].max())
        longest = (everything.groupby(["driver", "stint", "tyre"])["tyre_age"].max()
                   .groupby("tyre").quantile(0.95))
        tyres = {}
        for tyre in TYRES:
            if (rows["tyre"] == tyre).sum() >= MIN_LAPS:
                tyres[tyre] = {
                    "offset": float(coef[f"is_{tyre}"]),
                    "wear": float(max(coef[f"wear_{tyre}"], MIN_WEAR)),
                    "max_laps": int(longest[tyre]),
                }
        models[race] = {"laps": total_laps, "pit_loss": pit_loss(everything),
                        "fuel": float(coef["lap"]), "tyres": tyres}
    return models


def pit_loss(race_laps):
    """Extra seconds a pit stop costs: (lap in + lap out) minus two normal laps."""
    d = race_laps.sort_values(["driver", "lap"]).copy()
    normal = d[d["track_status"] == "1"].groupby("driver")["lap_seconds"].median()
    d["next_time"] = d.groupby("driver")["lap_seconds"].shift(-1)
    d["next_status"] = d.groupby("driver")["track_status"].shift(-1)
    stops = d[d["pit_in"].notna() & (d["track_status"] == "1") & (d["next_status"] == "1")]
    loss = stops["lap_seconds"] + stops["next_time"] - 2 * stops["driver"].map(normal)
    return float(loss.median())


def plan_time(model, plan):
    """Seconds for a plan like [("MEDIUM", 20), ("HARD", 37)], compared with a base pace."""
    total = model["pit_loss"] * (len(plan) - 1)
    for tyre, length in plan:
        t = model["tyres"][tyre]
        total += length * t["offset"] + t["wear"] * length * (length + 1) / 2
    return total


def best_plans(model):
    """Try every plan. Return the fastest one-stop and two-stop plans, best first."""
    laps, tyres = model["laps"], model["tyres"]
    found = {}
    for stints in (2, 3):
        for combo in product(tyres, repeat=stints):
            if len(set(combo)) < 2:          # dry races require two tyre types
                continue
            ranges = [range(MIN_STINT, tyres[t]["max_laps"] + 1) for t in combo[:-1]]
            for lengths in product(*ranges):
                last = laps - sum(lengths)
                if not MIN_STINT <= last <= tyres[combo[-1]]["max_laps"]:
                    continue
                plan = list(zip(combo, (*lengths, last)))
                key = tuple(sorted(plan))    # same stints in another order cost the same
                if key not in found:
                    found[key] = (plan_time(model, plan), plan)
    best = {}
    for seconds, plan in sorted(found.values(), key=lambda item: item[0]):
        best.setdefault(len(plan), (seconds, plan))
    return list(best.values())


def winner_stops(laps, race):
    """Number of pit stops the real winner made (first to complete the last lap)."""
    d = laps[laps["race"] == race]
    finish = d[d["lap"] == d["lap"].max()].copy()
    total = d.groupby("driver")["lap_seconds"].sum()
    winner = total[finish["driver"]].idxmin()
    return winner, int(d[d["driver"] == winner]["stint"].nunique() - 1)
