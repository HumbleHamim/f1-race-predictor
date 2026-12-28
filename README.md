# F1 Race Lab

Machine learning on Formula 1: **who wins a race, and when should a driver stop for new tyres?**

### [▶ Open the live website](https://humblehamim.github.io/f1-race-predictor/)

![Screenshot of the website](docs/screenshot.png)

## Results

**Winner prediction** (191 races, 2018 to 25 October 2026; each season is predicted using earlier seasons only)

| Method | Winners picked correctly |
|---|---|
| Logistic regression | **57.6%** |
| Gradient boosting | 55.5% |
| Baseline: the driver who starts first wins | 53.9% |

The gain over the baseline is small (7 races), so it could be luck. Starting first is very hard to beat.

**Lap time on unseen races** (21 dry races of 2024, one race left out each time)

| Model | Average error per lap (seconds) |
|---|---|
| Driver's average only | 0.862 |
| + fuel effect | 0.598 |
| + tyre type and wear | **0.557** |

The model predicts how far a lap is from the driver's average in that race. That average comes from the tested race.

**Pit stop simulator:** its fastest plan has the same number of stops as the first car across the line in 18 of 21 races.
This is a check in hindsight, because each race model learns from that same race.

## Skills shown
Data collection from an API, cleaning, feature engineering without future information, baselines,
walk-forward backtesting, leave-one-race-out testing, ridge regression, simulation, tests and a web app.

## Run it
    pip install -r requirements.txt
    python src/features.py       # winner features
    python src/train_v2.py       # adds reliability and track features
    python src/backtest.py       # winner results
    python src/test_new_race.py  # lap time results
    python src/build_site.py     # website numbers
    pytest

The data is included. To download it again, run `src/download_data.py` (results) and `src/get_laps.py` (laps).

## Limits
- No traffic, weather or safety cars.
- Tyre wear is treated as a straight line.
- The last races of 2026 are not included.
- Wet races are left out of the tyre work.

## Data
[Jolpica F1 API](https://api.jolpi.ca) and [TracingInsights/2024](https://github.com/TracingInsights/2024) (MIT licence).
This is a student project, not affiliated with Formula 1.
