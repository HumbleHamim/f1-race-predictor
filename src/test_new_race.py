"""Learn from all dry races but one, then test on the race left out."""
import numpy as np
import pandas as pd

from common import FEATURES, WEAR, clean_laps, load_laps, within_driver

clean = clean_laps(load_laps())
diff = within_driver(clean)

models = {"Driver's average only": [], "+ fuel effect": ["lap"], "+ tyre type and wear": FEATURES}
rows = []
for race in clean["race"].unique():
    test = clean["race"] == race
    row = {"race": race, "laps": int(test.sum())}
    for name, features in models.items():
        prediction = 0
        if features:
            coef = np.linalg.lstsq(diff.loc[~test, features].to_numpy(),
                                   diff.loc[~test, "lap_seconds"].to_numpy(), rcond=None)[0]
            prediction = diff.loc[test, features].to_numpy() @ coef
        row[name] = np.abs(diff.loc[test, "lap_seconds"] - prediction).mean()
    rows.append(row)

results = pd.DataFrame(rows)
results.to_csv("data/unseen_race_test.csv", index=False)
print(results.round(3).to_string(index=False))
print("\nAverage error in seconds on unseen races (lower is better):")
for name in models:
    print(f"  {name}: {results[name].mean():.3f}")
better = (results["+ tyre type and wear"] < results["+ fuel effect"]).sum()
print(f"Tyre information helped in {better} of {len(results)} races")
