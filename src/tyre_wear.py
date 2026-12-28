"""Step 2: clean the laps and measure how much tyres slow down as they age."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

laps = pd.read_csv("data/laps.csv", dtype={"track_status": str})
laps = laps[laps["race"] == "Bahrain"]

# Keep normal racing laps only
clean = laps[
    (laps["lap"] > 1)                    # the start is crowded and slow
    & (laps["track_status"] == "1")      # "1" means no danger on track
    & laps["pit_in"].isna()              # not driving into a pit stop
    & laps["pit_out"].isna()             # not driving out of a pit stop
    & laps["lap_seconds"].notna()
].copy()
print("Kept", len(clean), "of", len(laps), "laps")

# Model: lap time = driver speed + tyre type + tyre wear + fuel effect
X = pd.get_dummies(clean["driver"], prefix="driver", dtype=float)
tyres = sorted(clean["tyre"].unique())
for tyre in tyres:
    on = (clean["tyre"] == tyre).astype(float)
    if tyre != tyres[0]:
        X[f"is_{tyre}"] = on
    X[f"wear_{tyre}"] = on * clean["tyre_age"]
X["lap"] = clean["lap"]                  # the car burns fuel and gets lighter
coef, *_ = np.linalg.lstsq(X.to_numpy(float), clean["lap_seconds"].to_numpy(), rcond=None)
coef = pd.Series(coef, index=X.columns)

print("\nSeconds lost per lap of tyre age:")
for tyre in tyres:
    print(f"  {tyre}: {coef['wear_' + tyre]:+.3f}")
print(f"Seconds gained per race lap as fuel burns off: {-coef['lap']:.3f}")

# Chart: remove the fuel effect, then average by tyre age
clean["adjusted"] = clean["lap_seconds"] - coef["lap"] * clean["lap"]
plt.figure(figsize=(8, 5))
for tyre, color in [("SOFT", "red"), ("HARD", "gray")]:
    g = clean[clean["tyre"] == tyre].groupby("tyre_age")["adjusted"].agg(["mean", "count"])
    g = g[g["count"] >= 5]               # skip ages with very few laps
    plt.plot(g.index, g["mean"], marker="o", color=color, label=tyre.title() + " tyre")
plt.xlabel("Tyre age (laps)")
plt.ylabel("Lap time in seconds, fuel effect removed (lower is faster)")
plt.title("Older tyres are slower: Bahrain 2024")
plt.legend()
plt.tight_layout()
plt.savefig("docs/tyre_wear.png", dpi=150)
