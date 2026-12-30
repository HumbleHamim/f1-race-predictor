# F1 Race Lab

Machine learning on Formula 1: **who wins a race, and when should a driver stop for new tyres?**

### [▶ Open the live website](https://humblehamim.github.io/f1-race-predictor/)

![Screenshot of the website](docs/screenshot.png)

The website explains F1 for beginners, forecasts the next race with a podium view, lets you build your own starting grid, shows every past prediction and has a pit stop game.

## Results

**Winner prediction** (196 races, 2018 to 2026; each season is predicted using earlier seasons only)

| Method | Winners picked correctly |
|---|---|
| Model, after qualifying (logistic regression) | **57.1%** |
| Baseline: the driver who starts first wins | 53.6% |
| Model, before qualifying | 45.4% |
| Baseline: last race's winner wins again | 35.7% |

The lead over the starting-first rule is small (7 races), so it could be luck.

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
    python src/features.py       # model inputs
    python src/backtest.py       # compare logistic regression and boosting
    python src/test_new_race.py  # lap time results
    python src/build_site.py     # website numbers and next race forecast
    pytest

To add new results: `git clone --depth 1 https://github.com/f1db/f1db ../f1db`, then `python src/update_data.py ../f1db`.

Tried and left out: adding each driver's qualifying time gap did not help (111 correct with it, 112 without).

## Limits
- No weather, traffic or safety cars. Car upgrades and new season changes are unknown to the model.
- The next race forecast uses 2026 form, so it is an early guess.
- Tyre wear is treated as a straight line, and wet races are left out of the tyre work.

## Data
[F1DB](https://github.com/f1db/f1db) (CC BY 4.0), [Jolpica F1 API](https://api.jolpi.ca) and [TracingInsights/2024](https://github.com/TracingInsights/2024) (MIT licence).
This is a student project, not affiliated with Formula 1.
